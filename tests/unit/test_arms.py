import numpy as np
import pytest

from mm.core.types import BookSnapshot, Level, OwnFill, PlaceOrder, PublicTrade, Side, Tick
from mm.strategy.arms.arms import MS, ForcedFlattenFade, VolLag
from mm.strategy.arms.armed import ArmedMM
from mm.strategy.arms.controller import ArmController
from mm.strategy.baseline.mm_baseline import BaselineParams


def snap(ts=0):
    return BookSnapshot(ts, "X", (Level(1000, 20), Level(999, 20)), (Level(1002, 20), Level(1003, 20)))


# ---- arms: explicit triggers ----
def test_fade_triggers_on_equal_size_same_direction_run_only():
    a = ForcedFlattenFade()
    for i, (agg, q) in enumerate([(-1, 4), (-1, 4), (-1, 4)]):
        a.on_trade(i * 100 * MS, agg, q, step=i)
    assert a.active() and a.side == 1                       # forced SELLING -> we lean BUY
    b = ForcedFlattenFade()
    for i, (agg, q) in enumerate([(-1, 4), (1, 4), (-1, 4)]):   # mixed directions
        b.on_trade(i * 100 * MS, agg, q, step=i)
    assert not b.active()
    c = ForcedFlattenFade()
    for i, q in enumerate([2, 5, 3]):                       # same direction but varying size (noise-like)
        c.on_trade(i * 100 * MS, 1, q, step=i)
    assert not c.active()
    d = ForcedFlattenFade()
    for i in range(3):                                      # too slow: gaps > 500 ms
        d.on_trade(i * 600 * MS, 1, 4, step=i)
    assert not d.active()


def test_fade_expires_after_hold():
    a = ForcedFlattenFade()
    for i in range(3):
        a.on_trade(i * 100 * MS, 1, 4, step=10 + i)
    class S: step = 12 + a.hold_steps + 5
    a.update(S())
    assert not a.active()


def test_vol_lag_trigger_and_edge_overlay():
    class S:
        v_fast, v_slow = 0.1, 1.0
        edge_mult = fade_side = fade_extra = 0
    s = S()
    v = VolLag()
    v.update(s); v.apply(s)
    assert v.active() and s.edge_mult == pytest.approx(0.7)
    s.v_fast = 1.0
    v.update(s); v.apply(s)
    assert not v.active() and s.edge_mult == 1.0


# ---- arms: bounded exposure ----
def test_fade_overlay_respects_arm_budget_and_inventory_cap():
    m = ArmedMM(np.random.default_rng(0), 40, BaselineParams(size_base=2, levels=1), 12, mode="fade")
    m.on_event(snap())
    for i in range(3):
        m.on_event(PublicTrade(i * 100 * MS, "X", 1001, 4, Side.SELL))
    placed = []
    for i in range(1, 6):
        placed += [a for a in m.on_event(Tick(i * 10 * MS)) if isinstance(a, PlaceOrder)]
    bids = [a for a in placed if a.side is Side.BUY]
    assert bids and max(a.qty for a in bids) <= 2 + m.fade.budget_lots
    for sign in (1, -1):
        assert m.q.resting(sign) <= m.inv_limit


def test_neutral_overlay_equals_baseline_behaviour():
    from mm.strategy.baseline.mm_baseline import BaselineMM
    p = BaselineParams()
    a = BaselineMM(np.random.default_rng(4), 40, p)
    b = ArmedMM(np.random.default_rng(4), 40, p, mode="base")
    a.on_event(snap()); b.on_event(snap())
    for i in range(1, 30):
        assert repr(a.on_event(Tick(i * 10 * MS))) == repr(b.on_event(Tick(i * 10 * MS)))


# ---- controller ----
def test_controller_prefers_better_arm_and_keeps_exploration_bounded():
    rng = np.random.default_rng(0)
    c = ArmController(["good", "bad"], np.random.default_rng(1), max_explore=0.5)
    counts = {"base": 0, "good": 0, "bad": 0}
    for t in range(400):
        a = c.choose(0)
        counts[a] += 1
        mu = {"base": 0.0, "good": 20.0, "bad": -30.0}[a]
        c.update(0, a, float(rng.normal(mu, 10)))
    assert counts["good"] > counts["bad"] and counts["good"] > 100
    assert c.n_explore <= 0.5 * c.t + 1                    # exploration cap holds
    assert all("arm" in e for e in c.log if "event" not in e)   # decisions are logged


def test_controller_disables_arm_that_is_statistically_worse_than_base():
    rng = np.random.default_rng(2)
    c = ArmController(["bad"], np.random.default_rng(3), min_n=6, cooldown=15)
    for t in range(80):
        a = "base" if t % 2 else "bad"
        c.t += 1
        c.update(0, a, float(rng.normal(0 if a == "base" else -60, 10)))
    ev = [e for e in c.log if e.get("event") == "disabled"]
    assert ev and ev[0]["arm"] == "bad"
    c.t = c.disabled_until[(0, "bad")] - 1
    assert c.choose(0) == "base"                             # fallback while disabled


def test_controller_always_has_a_fallback():
    c = ArmController([], np.random.default_rng(0))
    assert c.choose(0) == "base" and c.choose(1) == "base"
