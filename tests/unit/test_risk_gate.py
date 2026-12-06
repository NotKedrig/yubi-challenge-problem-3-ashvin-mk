import pytest

from mm.core.interfaces import Strategy
from mm.core.types import (BookSnapshot, CancelAck, CancelOrder, Level, OrderAck, OrderReject,
                           OwnFill, PlaceOrder, PublicTrade, ReplaceOrder, Side, Tick, TimeInForce)
from mm.risk.config import SEC, RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy

B, S = Side.BUY, Side.SELL


def cfg(**kw):
    base = dict(position_limit=10, max_order_qty=5, max_notional=10**7, price_band_ticks=20,
                max_msgs_per_sec=100, cancel_reserve=5, stale_ns=5 * SEC, cooldown_ns=10 * SEC)
    base.update(kw)
    return RiskConfig(**base)


def snap(ts=1, bid=1000, ask=1002):
    return BookSnapshot(ts, "X", (Level(bid, 10),), (Level(ask, 10),))


def mk(**kw):
    g = RiskGate(cfg(**kw))
    g.observe(snap())
    return g


def P(cid, side=B, px=1000, qty=1):
    return PlaceOrder(cid, "X", side, px, qty)


def test_position_limit_counts_resting_orders():
    g = mk()
    assert len(g.filter([P("a", B, 1000, 5), P("b", B, 1000, 5)])) == 2
    assert g.filter([P("c", B, 1000, 1)]) == []                       # 10 resting + 1 > 10
    assert g.counters["rej:position_limit"] == 1
    assert len(g.filter([P("d", S, 1005, 5)])) == 1                   # other side unaffected


def test_position_limit_includes_filled_position():
    g = mk()
    g.filter([P("a", B, 1000, 5)])
    g.observe(OwnFill(2, "X", "a", "f1", B, 1000, 5, 0))
    assert g.pos["X"] == 5
    assert len(g.filter([P("b", B, 1000, 5)])) == 1
    assert g.filter([P("c", B, 1000, 1)]) == []


def test_order_size_notional_band_and_malformed():
    g = mk(max_notional=3000)
    assert g.filter([P("a", B, 1000, 6)]) == []                       # qty > 5
    assert g.filter([P("b", B, 1000, 4)]) == []                       # notional 4000
    g2 = mk()
    assert g2.filter([P("c", B, 1030, 1)]) == []                      # band 20 from 1001
    assert g2.counters["rej:price_band"] == 1
    assert g2.filter([P("d", B, 1000, 0), P("e", B, -3, 1), P("f", B, 1000.5, 1), "junk", None]) == []


def test_no_fair_value_fails_closed():
    g = RiskGate(cfg())
    assert g.filter([P("a")]) == []
    assert g.counters["rej:no_fair_value"] == 1


def test_self_cross_blocked_including_cancel_pending():
    g = mk()
    g.filter([P("s", S, 1002, 1)])
    assert g.filter([P("b", B, 1002, 1)]) == []                       # would trade with own ask
    g.filter([CancelOrder("s")])
    assert g.filter([P("b2", B, 1002, 1)]) == []                      # cancel not yet acked
    g.observe(CancelAck(3, "s"))
    assert len(g.filter([P("b3", B, 1002, 1)])) == 1


def test_duplicate_client_ids_never_reused():
    g = mk()
    assert len(g.filter([P("a")])) == 1
    assert g.filter([P("a")]) == []
    g.observe(CancelAck(2, "a"))
    assert g.filter([P("a")]) == []                                   # even after it died


def test_rate_limit_and_cancel_reserve():
    g = mk(max_msgs_per_sec=10, cancel_reserve=3)
    ok = g.filter([P(f"o{i}", B, 1000, 1) for i in range(20)], now=2)
    assert len(ok) == 7                                               # 10 - reserve
    assert len(g.filter([CancelOrder("o0"), CancelOrder("o1"), CancelOrder("o2")])) == 3
    assert g.filter([CancelOrder("o3")]) == []                        # now at 10
    assert len(g.filter([CancelOrder("o3")], now=2 + SEC)) == 1       # window slid


def test_replace_counts_both_orders_until_ack():
    g = mk()
    g.filter([P("a", B, 1000, 5)])
    r = ReplaceOrder("a", "a2", 1001, 5)
    assert len(g.filter([r])) == 1                                    # 5 + 5 = 10 ok
    assert g.filter([P("z", B, 1000, 1)]) == []                       # 11 > 10
    g.observe(CancelAck(3, "a"))
    assert len(g.filter([P("z", B, 1000, 1)])) == 1


def test_fills_deduped_by_fill_id():
    g = mk()
    g.filter([P("a", B, 1000, 5)])
    f = OwnFill(2, "X", "a", "f1", B, 1000, 2, 0)
    g.observe(f); g.observe(f)
    assert g.pos["X"] == 2 and g.open["a"].remaining == 3
    assert g.counters["dup_fill_ignored"] == 1


def test_cancel_reject_is_ambiguous_exposure_kept():
    g = mk()
    g.filter([P("a", B, 1000, 5)])
    g.filter([CancelOrder("a")])
    g.observe(OrderReject(3, "a", "unknown_order"))
    assert "a" in g.open                                              # could still be live
    g.observe(OrderReject(4, "a", "x"))
    assert "a" not in g.open
    g.filter([P("b", B, 1000, 1)]);  g.observe(OrderReject(5, "b", "bad"))
    assert "b" not in g.open                                          # placement refused


def test_cancel_grace_tombstone_blocks_until_expiry():
    g = mk(cancel_grace_ns=SEC)
    g.filter([P("a", B, 1000, 5), P("b", B, 1000, 5)])
    g.observe(CancelAck(2, "a"))
    assert g.filter([P("c", B, 1000, 5)], now=3) == []                # late fill still possible
    assert len(g.filter([P("c", B, 1000, 5)], now=2 + SEC + 1)) == 1


# ---- kill switches ----
def test_drawdown_trip_blocks_places_allows_cancels_then_rearms_and_latches():
    g = mk(max_drawdown=50, cooldown_ns=10 * SEC, drawdown_max_trips=2)
    g.filter([P("a", B, 1000, 5)])
    g.observe(OwnFill(2, "X", "a", "f1", B, 1000, 5, 0))
    g.observe(snap(3, 900, 902))                                      # -500 on 5 lots
    assert g.sw["drawdown"].tripped and g.safe
    assert g.filter([P("b", S, 910, 1)]) == []
    assert g.counters["rej:safe_mode:drawdown"] == 1
    assert g.filter([CancelOrder("a")]) == []                         # "a" fully filled: unknown
    assert [c.client_order_id for c in g.safety_cancels(4)] == []
    # re-arm after cooldown
    g.observe(snap(3 + 10 * SEC, 900, 902)); g.observe(Tick(3 + 10 * SEC))
    assert not g.sw["drawdown"].tripped and g.peak == g.pnl()
    # second trip, then latched (max_trips=2) and not re-armed
    g.observe(snap(3 + 10 * SEC + 1, 800, 802))
    assert g.sw["drawdown"].tripped
    g.observe(snap(3 + 100 * SEC, 800, 802))
    assert g.sw["drawdown"].tripped and g.sw["drawdown"].latched
    g.reset(); assert not g.safe


def test_stale_data_trips_and_rearms_on_fresh_data():
    g = mk(stale_ns=SEC, cooldown_ns=SEC)
    g.observe(Tick(2 * SEC))                      # last data at ts=1 -> stale
    assert g.sw["stale"].tripped
    assert g.filter([P("a")]) == []
    g.observe(snap(4 * SEC))                      # fresh data, cooldown (1s) elapsed
    assert not g.safe
    assert len(g.filter([P("a")])) == 1
    g.observe(Tick(4 * SEC + SEC // 2))           # 0.5s of silence: still fine
    assert not g.safe
    g.observe(Tick(6 * SEC))                      # 2s of silence: trips again, cooldown doubled
    assert g.sw["stale"].tripped and g.sw["stale"].trips == 2
    g.observe(snap(7 * SEC))                      # fresh, but doubled cooldown (2s) not over
    assert g.safe
    g.observe(snap(8 * SEC + 1))
    assert not g.safe


def test_reject_storm_and_fill_rate_trip():
    g = mk(reject_max=3, fill_max=3)
    for i in range(3):
        g.observe(OrderReject(10 + i, f"x{i}", "bad"))
    assert g.sw["rejects"].tripped
    g2 = mk(fill_max=3)
    g2.filter([P("a", B, 1000, 5)])
    for i in range(3):
        g2.observe(OwnFill(10 + i, "X", "a", f"f{i}", B, 1000, 1, 0))
    assert g2.sw["fill_rate"].tripped


def test_safety_cancels_resend_after_retry_interval():
    g = mk(max_drawdown=1)
    g.filter([P("a", B, 1000, 5), P("b", S, 1005, 5)])
    g.enter_safe("test", 5)
    assert sorted(c.client_order_id for c in g.safety_cancels(6)) == ["a", "b"]
    assert g.safety_cancels(7) == []
    assert len(g.safety_cancels(6 + SEC)) == 2


def test_reconcile_mismatch_trips():
    g = mk()
    g.reconcile_position("X", 3)
    assert g.pos["X"] == 3 and g.sw["reconcile"].tripped


# ---- fail-safe ----
class Boom(Strategy):
    def on_event(self, event):
        raise RuntimeError("bug")


class Garbage(Strategy):
    def on_event(self, event):
        return [None, 3, "x", P("g", B, 1000, 1), object()]


class Rng:  # unused placeholder to satisfy Strategy ctor
    pass


def test_exception_cancels_all_and_latches_without_raising():
    import numpy as np
    g = mk()
    g.filter([P("a", B, 1000, 2), P("b", S, 1005, 2)])
    gs = GuardedStrategy(Boom(np.random.default_rng(0)), g)
    out = gs.on_event(Tick(5))
    assert sorted(c.client_order_id for c in out) == ["a", "b"]
    assert g.sw["exception"].latched and g.safe
    assert gs.on_event(Tick(5 + 1000 * SEC)) is not None
    assert g.safe                                                     # never auto re-arms


def test_garbage_actions_are_rejected_not_raised():
    import numpy as np
    g = mk()
    out = GuardedStrategy(Garbage(np.random.default_rng(0)), g).on_event(Tick(2))
    assert [a.client_order_id for a in out] == ["g"]


def test_gate_internal_failure_is_contained():
    import numpy as np
    g = mk()
    gs = GuardedStrategy(Garbage(np.random.default_rng(0)), g)
    g.views = None                                                    # corrupt the gate
    out = gs.on_event(snap(5))
    assert isinstance(out, list) and g.safe
