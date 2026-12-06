"""Property tests: fuzz arbitrary strategy output through the gate against a venue
model whose event delivery is reordered (within a bound), duplicated and, for acks,
dropped. Truth lives in the venue model; the gate only sees delivered events.

Not covered by design: dropped FILLS. A lost fill makes position unobservable;
that is what reconcile_position() is for (unit-tested).
"""
from hypothesis import HealthCheck, given, settings, strategies as st

from mm.core.types import (BookSnapshot, CancelAck, CancelOrder, Level, OrderAck, OrderReject,
                           OwnFill, PlaceOrder, ReplaceOrder, Side, Tick)
from mm.risk.config import SEC, RiskConfig
from mm.risk.gate import RiskGate

MS = 1_000_000
B, S = Side.BUY, Side.SELL

# Passive placements (never cross the touch) are the productive case for exposure and
# fill bookkeeping; "cross" placements exist to exercise the self-cross guard.
_place = st.tuples(st.just("place"), st.sampled_from([B, S]), st.integers(0, 18), st.integers(1, 8))
_cross = st.tuples(st.just("cross"), st.sampled_from([B, S]), st.integers(-3, 3), st.integers(-1, 14))
_far = st.tuples(st.just("far"), st.sampled_from([B, S]), st.integers(15, 60), st.integers(1, 14))
_fill = st.tuples(st.just("vfill"), st.integers(0, 10**6), st.integers(1, 6))
_deliver = st.tuples(st.just("deliver"), st.integers(0, 10**6), st.sampled_from(["ok", "ok", "dup", "drop"]))
OPS = st.one_of(
    _place, _place, _place, _fill, _fill, _fill, _deliver, _deliver,
    _cross, _far,
    st.tuples(st.just("cancel"), st.integers(0, 10**6)),
    st.tuples(st.just("replace"), st.integers(0, 10**6), st.integers(0, 18), st.integers(1, 8)),
    st.tuples(st.just("dupcid"), st.integers(0, 10**6)),
    st.tuples(st.just("vreject")),
    st.tuples(st.just("tick"), st.integers(0, 120)),
    st.tuples(st.just("book"), st.integers(-6, 6)),
)

CFGS = st.builds(
    lambda lim, mq, d, dd, fm, rm, stale, msgs, nt: (lim, mq, d, dd, fm, rm, stale, msgs, nt),
    st.integers(2, 20), st.integers(1, 8), st.integers(0, 60),
    st.sampled_from([10**12, 400]), st.sampled_from([10**9, 4]), st.sampled_from([10**9, 3]),
    st.sampled_from([10**15, 300 * MS]), st.integers(5, 40), st.sampled_from([10**6, 4000]))


class Venue:
    def __init__(self):
        self.live = {}          # cid -> [side, price, remaining]
        self.pos = 0
        self.cash = 0
        self.queue = []         # [ts, event, is_copy]
        self.fills = 0
        self.violations = []
        self.reject_next = False

    def emit(self, now, ev):
        self.queue.append([now, ev, False])

    def place(self, now, cid, side, px, qty):
        if self.reject_next:
            self.reject_next = False
            self.emit(now, OrderReject(now, cid, "venue_reject"))
            return
        for o in self.live.values():
            if o[0] is not side and (px >= o[1] if side is B else px <= o[1]):
                self.violations.append(("self_trade", cid))
        self.live[cid] = [side, px, qty]
        self.emit(now, OrderAck(now, cid))

    def apply(self, now, a):
        if isinstance(a, PlaceOrder):
            self.place(now, a.client_order_id, a.side, a.price, a.qty)
        elif isinstance(a, CancelOrder):
            if a.client_order_id in self.live:
                del self.live[a.client_order_id]
                self.emit(now, CancelAck(now, a.client_order_id))
            else:
                self.emit(now, OrderReject(now, a.client_order_id, "unknown_order"))
        elif isinstance(a, ReplaceOrder):
            old = self.live.pop(a.client_order_id, None)
            if old is None:
                self.emit(now, OrderReject(now, a.new_client_order_id, "unknown_order"))
            else:
                self.emit(now, CancelAck(now, a.client_order_id))
                self.place(now, a.new_client_order_id, old[0], a.price, a.qty)

    def fill(self, now, idx, q):
        if not self.live:
            return
        cid = sorted(self.live)[idx % len(self.live)]
        o = self.live[cid]
        q = min(q, o[2])
        o[2] -= q
        s = o[0].value
        self.pos += s * q
        self.cash += -s * o[1] * q
        self.fills += 1
        self.emit(now, OwnFill(now, "X", cid, f"f{self.fills}", o[0], o[1], q, 0))
        if o[2] == 0:
            del self.live[cid]


def run_script(cfgt, ops):
    lim, mq, dms, max_dd, fill_max, rej_max, stale, msgs, max_nt = cfgt
    D = dms * MS
    cfg = RiskConfig(position_limit=lim, max_order_qty=mq, max_notional=max_nt, price_band_ticks=20,
                     max_msgs_per_sec=msgs, cancel_reserve=min(2, msgs - 1), max_open_orders=60,
                     cancel_grace_ns=D + 1, cancel_retry_ns=50 * MS, max_drawdown=max_dd,
                     stale_ns=stale, reject_window_ns=SEC, reject_max=rej_max, fill_window_ns=SEC,
                     fill_max=fill_max, cooldown_ns=100 * MS)
    g, v = RiskGate(cfg), Venue()
    now, mid, n = 1, 1000, 0
    cids: list[str] = []
    approved_times: list[int] = []

    def snapshot():
        return BookSnapshot(now, "X", (Level(mid - 1, 5),), (Level(mid + 1, 5),))

    def deliver(entry):
        v.queue.remove(entry)
        g.observe(entry[1])

    def force_flush(new_now):
        while True:
            due = [e for e in v.queue if e[0] + D < new_now]
            if not due:
                return
            deliver(min(due, key=lambda e: e[0]))

    g.observe(snapshot())

    def strategy(actions):
        nonlocal n
        before = g.safe
        approved = g.filter(actions, now)
        for a in approved:
            approved_times.append(now)
            if isinstance(a, (PlaceOrder, ReplaceOrder)):
                assert not g.safe, "new risk approved while a kill switch is tripped"
                px, q = a.price, a.qty
                assert 0 < q <= mq and px > 0 and px * q <= max_nt
                assert abs(px - g.fair("X")) <= 20
            v.apply(now, a)
        for c in g.safety_cancels(now):      # exempt from the rate limit by design
            v.apply(now, c)

    for op in ops:
        k = op[0]
        if k in ("place", "cross", "far"):
            n += 1
            cid = f"o{n}"
            cids.append(cid)
            if k == "place":   # passive: buys below the touch, sells above
                px = mid - 1 - op[2] if op[1] is B else mid + 1 + op[2]
            elif k == "far":   # possibly outside the price band
                px = mid - op[2] if op[1] is B else mid + op[2]
            else:
                px = mid + op[2]
            strategy([PlaceOrder(cid, "X", op[1], px, op[3])])
        elif k == "cancel" and cids:
            strategy([CancelOrder(cids[op[1] % len(cids)])])
        elif k == "replace" and cids:
            n += 1
            cid = f"o{n}"
            cids.append(cid)
            old = cids[op[1] % (len(cids) - 1 or 1)]
            strategy([ReplaceOrder(old, cid, mid + 1 + op[2], op[3])])
        elif k == "dupcid" and cids:
            strategy([PlaceOrder(cids[op[1] % len(cids)], "X", B, mid, 1)])
        elif k == "vfill":
            v.fill(now, op[1], op[2])
        elif k == "vreject":
            v.reject_next = True
        elif k == "deliver" and v.queue:
            lo = min(e[0] for e in v.queue)
            cand = [e for e in v.queue if e[0] <= lo + D]
            e = cand[op[1] % len(cand)]
            if op[2] == "drop" and isinstance(e[1], (OrderAck, CancelAck)):
                v.queue.remove(e)
            else:
                if op[2] == "dup" and not e[2]:
                    v.queue.append([e[0], e[1], True])
                deliver(e)
        elif k == "tick":
            new = now + op[1] * MS
            force_flush(new)
            now = new
            g.observe(Tick(now))
            strategy([])
        elif k == "book":
            mid += op[1]
            g.observe(snapshot())
        # ---- invariants after every step ----
        assert abs(v.pos) <= lim, f"true position {v.pos} breached limit {lim}"
        assert not v.violations, v.violations
    # rate limit on strategy-approved traffic (safety cancels are exempt), any 1s window
    ts = approved_times
    j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] >= SEC:
            j += 1
        assert i - j + 1 <= msgs, "message rate exceeded"
    # flush everything left and check accounting identity
    for e in sorted(list(v.queue), key=lambda e: e[0]):
        if e in v.queue:
            deliver(e)
    assert g.pos.get("X", 0) == v.pos, "gate position diverged (double-count or loss)"
    assert g.cash == v.cash, "gate cash diverged"
    return g, v


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(CFGS, st.lists(OPS, min_size=40, max_size=250))
def test_limits_never_breached_under_chaos(cfgt, ops):
    run_script(cfgt, ops)


def test_known_nasty_sequence_reordered_cancelack_before_fill():
    """Partial fill, then cancel; the CancelAck overtakes the fill. Without the
    tombstone the gate forgets the 3 lots that already filled at the venue."""
    cfgt = (5, 5, 10, 10**12, 10**9, 10**9, 10**15, 40, 10**6)
    ops = [("place", B, 0, 5), ("deliver", 0, "ok"),            # ack
           ("vfill", 0, 3),                                      # venue fills 3 (not yet delivered)
           ("cancel", 0),                                        # venue cancels remaining 2 -> CancelAck
           ("deliver", 1, "ok"),                                 # CancelAck overtakes the fill
           ("place", B, 0, 5),                                   # gate must still see 3 lots in flight
           ("vfill", 0, 5)]                                      # if admitted, true pos = 8 > 5
    run_script(cfgt, ops)


def test_known_nasty_sequence_single_reject_is_ambiguous():
    """Full fill at the venue, then a cancel is refused (order already gone). The reject
    overtakes the fill; one reject must not release the order's exposure."""
    cfgt = (5, 5, 10, 10**12, 10**9, 10**9, 10**15, 40, 10**6)
    ops = [("place", B, 0, 5),
           ("vfill", 0, 5),                                      # fully filled, fill not delivered
           ("cancel", 0),                                        # venue: unknown_order reject
           ("deliver", 2, "ok"),                                 # reject delivered before the fill
           ("place", B, 0, 5),                                   # must be refused (5 + 5 > 5)
           ("vfill", 0, 5)]
    run_script(cfgt, ops)
