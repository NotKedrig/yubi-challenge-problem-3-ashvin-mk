import ast
import pathlib

import numpy as np
import pytest

from mm.core.types import (BookSnapshot, CancelAck, Level, OrderAck, OwnFill, PlaceOrder,
                           PublicTrade, ReplaceOrder, Side, Tick)
from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.baseline.adverse import OnlineRLS, build_features
from mm.strategy.baseline.fair_value import FairValueFilter
from mm.strategy.baseline.inventory import inventory_cost, urgency
from mm.strategy.baseline.mm_baseline import BaselineMM, BaselineParams
from mm.strategy.baseline.quote_engine import QuoteEngine

MS = 1_000_000


# ---- fair value ----
def test_kalman_converges_and_uncertainty_shrinks():
    f = FairValueFilter()
    rng = np.random.default_rng(0)
    for i in range(300):
        f.predict(0.01)
        f.update_book(1000.0 + rng.normal(0, 0.7), 2.0)
    assert abs(f.x - 1000.0) < 0.5
    assert f.sigma < 0.8


def test_kalman_tracks_a_level_shift():
    f = FairValueFilter()
    for _ in range(100):
        f.predict(0.5); f.update_book(1000.0, 2.0)
    for _ in range(40):
        f.predict(0.5); f.update_book(1010.0, 2.0)
    assert f.x > 1007


def test_flow_tilt_is_bounded():
    f = FairValueFilter(w_flow=0.3)
    f.update_book(1000.0, 2.0)
    assert f.value(5.0, 4.0) == pytest.approx(1000.0 + 0.3 * 1 * 4 / 2)
    assert f.value(-5.0, 4.0) < 1000.0


# ---- adverse-selection model ----
def test_rls_learns_a_linear_target_and_adapts_after_a_shift():
    rng = np.random.default_rng(1)
    m = OnlineRLS(lam=0.99)
    w1 = np.array([-0.5, 1.0, 0, 0, 0, 0, 0, 0])
    for _ in range(600):
        x = np.r_[1.0, rng.uniform(-1, 1), np.zeros(6)]
        m.update(x, float(w1 @ x + rng.normal(0, 0.1)))
    assert m.w[1] == pytest.approx(1.0, abs=0.15) and m.w[0] == pytest.approx(-0.5, abs=0.15)
    w2 = np.array([-0.5, -1.0, 0, 0, 0, 0, 0, 0])             # regime change: sign flips
    for _ in range(600):
        x = np.r_[1.0, rng.uniform(-1, 1), np.zeros(6)]
        m.update(x, float(w2 @ x + rng.normal(0, 0.1)))
    assert m.w[1] == pytest.approx(-1.0, abs=0.25)           # forgetting lets it re-learn


def test_rls_robust_to_outliers_and_bounded():
    m = OnlineRLS()
    phi = build_features(1, 0.2, 0.1, 0.0, 2.0, 1.0, 3.0, 1.0)
    for y in [1e6, -1e6, 0.0] * 50:
        m.update(phi, y)
    assert abs(m.predict(phi)) <= 8.0 and np.isfinite(m.w).all() and np.isfinite(m.P).all()


# ---- inventory ----
def test_inventory_cost_monotone_odd_and_urgency_ramps():
    xs = np.linspace(-1, 1, 41)
    c = [inventory_cost(float(u), 2.0) for u in xs]
    assert all(b >= a for a, b in zip(c, c[1:]))
    assert inventory_cost(0.5, 2.0) == -inventory_cost(-0.5, 2.0)
    assert urgency(0.2, 0.3, 0.9) == 0 and urgency(0.9, 0.3, 0.9) == 1 and urgency(-1, 0.3, 0.9) == 1


# ---- quote engine ----
def test_quote_engine_minimizes_messages_and_replaces_when_needed():
    q = QuoteEngine(levels=2, ack_timeout_ns=100 * MS)
    a1 = q.reconcile(1, [(100, 3), (99, 4)], 0, 1, hysteresis=1, min_gap=3)
    assert [type(a) for a in a1] == [PlaceOrder, PlaceOrder]
    for s in q.live[1]:
        q.on_ack(s.cid, 1)
    assert q.reconcile(1, [(100, 3), (99, 4)], 10, 2, 1, 3) == []              # unchanged: silent
    assert q.reconcile(1, [(101, 3), (99, 4)], 10, 2, 1, 3) == []              # within hysteresis
    a = q.reconcile(1, [(98, 3), (99, 4)], 10, 5, 1, 3)                        # edge violated? bid lower: not aggressive
    assert len(a) == 1 and isinstance(a[0], ReplaceOrder)
    old = q.live[1][1].cid
    a = q.reconcile(1, [(98, 3), (101, 4)], 10, 5, 1, 3)                       # live 99 below desired 101 within min_gap? changed_step=5
    assert all(not isinstance(x, PlaceOrder) for x in a)
    assert q.live[1][1].cid == old or isinstance(a[0], ReplaceOrder)


def test_quote_engine_too_aggressive_quote_is_replaced_immediately():
    q = QuoteEngine(1, 100 * MS)
    q.reconcile(1, [(100, 3)], 0, 1, 1, 50)
    q.on_ack(q.live[1][0].cid, 1)
    a = q.reconcile(1, [(98, 3)], 1, 2, 1, 50)         # live bid 100 > desired 98: adverse, fix now
    assert len(a) == 1 and isinstance(a[0], ReplaceOrder)


def test_unacked_slot_expires_and_late_ack_is_cancelled():
    q = QuoteEngine(1, 100 * MS)
    a = q.reconcile(1, [(100, 3)], 0, 1, 1, 3)
    cid = a[0].client_order_id
    q.housekeeping(50 * MS)
    assert q.live[1][0] is not None
    q.housekeeping(150 * MS)
    assert q.live[1][0] is None                         # gate/venue never confirmed it
    late = q.on_ack(cid, 200 * MS)
    assert len(late) == 1 and late[0].client_order_id == cid


def test_retiring_gives_up_after_retries_and_clears_on_cancel_ack():
    q = QuoteEngine(1, 100 * MS)
    a = q.reconcile(1, [(100, 3)], 0, 1, 1, 3)
    q.on_ack(a[0].client_order_id, 1)
    q.reconcile(1, [], 0, 2, 1, 3)                      # cancel
    n = 0
    for t in range(1, 10):
        n += len(q.housekeeping(t * 150 * MS))
    assert n == q.max_retries - 1 and not q.retiring
    a = q.reconcile(1, [(100, 3)], 2000 * MS, 9, 1, 3)
    q.reconcile(1, [], 2000 * MS, 10, 1, 3)
    cid = a[0].client_order_id
    q.on_dead(cid)
    assert cid not in q.retiring


# ---- strategy ----
def snap(ts, bid=1000, ask=1002, q=20):
    return BookSnapshot(ts, "X", (Level(bid, q), Level(bid - 1, q)), (Level(ask, q), Level(ask + 1, q)))


def drive(strat, n=60, start=0):
    acts = []
    strat.on_event(snap(start))
    for i in range(1, n):
        strat.on_event(Tick(start + i * 10 * MS))
    return acts


def test_two_sided_quotes_with_positive_edge_and_never_crossing():
    s = BaselineMM(np.random.default_rng(0), limit=40)
    s.on_event(snap(0))
    out = []
    for i in range(1, 30):
        out += list(s.on_event(Tick(i * 10 * MS)))
    places = [a for a in out if isinstance(a, PlaceOrder)]
    bids = [a for a in places if a.side is Side.BUY]
    asks = [a for a in places if a.side is Side.SELL]
    assert bids and asks
    assert all(a.price < 1002 for a in bids) and all(a.price > 1000 for a in asks)


def test_inventory_long_skews_quotes_down_and_shrinks_buy_size():
    def run(pos):
        s = BaselineMM(np.random.default_rng(3), limit=40, params=BaselineParams(levels=1))
        s.pos = pos
        s.on_event(snap(0))
        acts = []
        for i in range(1, 8):
            acts += list(s.on_event(Tick(i * 10 * MS)))
        pl = [a for a in acts if isinstance(a, PlaceOrder)]
        b = [a for a in pl if a.side is Side.BUY]
        k = [a for a in pl if a.side is Side.SELL]
        return b, k
    b0, a0 = run(0)
    b1, a1 = run(25)
    assert (not b1) or b1[0].qty < b0[0].qty or b1[0].price <= b0[0].price
    assert a1 and a0 and a1[0].price <= a0[0].price      # more eager to sell when long


def test_strategy_respects_own_inventory_cap_on_resting_orders():
    s = BaselineMM(np.random.default_rng(1), limit=10, params=BaselineParams(size_base=5, levels=3))
    s.on_event(snap(0))
    for i in range(1, 40):
        s.on_event(Tick(i * 10 * MS))
        for sign in (1, -1):
            assert s.q.resting(sign) <= s.inv_limit        # resting + position never beyond own cap


def test_no_cross_dump_when_touch_is_far_from_fair():
    p = BaselineParams(u_cross=0.5, max_cross_cost=0.4)
    s = BaselineMM(np.random.default_rng(1), limit=10, params=p)
    s.pos = 7
    s.on_event(snap(0, bid=995, ask=1005))                 # wide: selling at the bid costs 5 ticks
    acts = []
    for i in range(1, 40):
        acts += list(s.on_event(Tick(i * 10 * MS)))
    assert not [a for a in acts if isinstance(a, PlaceOrder) and a.tif.value == "ioc"]


def test_strategy_is_deterministic_given_seed_and_events():
    def go():
        s = BaselineMM(np.random.default_rng(5), limit=40)
        s.on_event(snap(0))
        trace = []
        for i in range(1, 80):
            if i % 7 == 0:
                s.on_event(PublicTrade(i * 10 * MS, "X", 1001, 3, Side.BUY if i % 2 else Side.SELL))
            trace.append(repr(list(s.on_event(Tick(i * 10 * MS)))))
        return trace
    assert go() == go()


def test_baseline_never_imports_adapters_or_sim():
    root = pathlib.Path(__file__).resolve().parents[2] / "src" / "mm"
    for pkg in ("strategy", "core", "risk"):
        for f in (root / pkg).rglob("*.py"):
            for node in ast.walk(ast.parse(f.read_text())):
                mod = node.module if isinstance(node, ast.ImportFrom) else None
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [mod or ""]
                for n in names:
                    assert not (n or "").startswith(("mm.sim", "mm.adapters")), (f, n)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_baseline_in_simulator_stays_within_limits_and_never_trips_exception(kind):
    ss = np.random.SeedSequence(321)
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 3)]
    cfg = MatchConfig.sample(rs[-1], n_steps=1500)
    agents = {kind: make_rival(kind, rs[0])}
    gate = RiskGate(RiskConfig(position_limit=15, max_order_qty=8, max_notional=10**7,
                               price_band_ticks=40, max_msgs_per_sec=300, cancel_reserve=30))
    agents["B"] = GuardedStrategy(BaselineMM(rs[-2], 15, max_order_qty=8), gate)
    res = Match(cfg, agents, 11).run()
    assert int(np.abs(res.agents["B"].pos_series).max()) <= 15
    assert not gate.sw["exception"].tripped
    assert gate.pos.get("X", 0) == res.agents["B"].pos
