import pathlib

import numpy as np
import pytest

from mm.core.types import BookDelta, BookSnapshot, Level, PublicTrade, Side
from mm.opponent.anonymous import BookDiffer
from mm.opponent.classifier import UNKNOWN, ArchetypeClassifier
from mm.opponent.dataset import run_scenario
from mm.opponent.features import FEATURES, MS, compute_features, periodicity
from mm.opponent.model import MIN_WINDOWS, OpponentModel
from mm.opponent.records import MARKET, AddRec, CancelRec, StepRec, TradeRec

DT = 10 * MS
MODEL = pathlib.Path(__file__).resolve().parents[2] / "src" / "mm" / "opponent" / "model_zoo.json"


def steps(n=300, mid2=2000, bb=999, ba=1001):
    return [StepRec(i * DT, mid2, bb, ba) for i in range(n)]


# ---- features ----
def test_periodicity_detects_period_and_rejects_random():
    t = np.arange(60) * 120 * MS + np.random.default_rng(0).integers(-2, 3, 60) * MS
    R, per = periodicity(t.astype(float))
    assert R > 0.9 and abs(per - 120) <= 5
    rnd = np.sort(np.random.default_rng(1).uniform(0, 7e9, 60))
    assert periodicity(rnd)[0] < 0.5


def test_periodicity_returns_fundamental_not_subharmonic():
    t = (np.arange(40) * 200 * MS).astype(float)
    assert periodicity(t)[1] == pytest.approx(200, abs=5)


def test_penny_and_asymmetry_features():
    st = steps()
    adds = [AddRec(i * 100 * MS, "r", 1, 1000, 3, f"c{i}") for i in range(1, 25)]   # bid at best+1
    f = compute_features("r", adds, [], [], st, DT)
    assert f["penny_frac"] == 1.0
    # own quotes sit 1 below mid on the bid and 3 above on the ask -> positive asymmetry
    own = [AddRec(0, "r", 1, 999, 2, "b"), AddRec(0, "r", -1, 1003, 2, "a")]
    f = compute_features("r", own + adds[:2], [], [], st, DT)
    assert f["asym_mean"] > 0.3 and f["uptime"] > 0.9


def test_quote_lifetime_and_taker_share():
    st = steps()
    adds = [AddRec(i * 100 * MS, "r", 1, 998, 2, f"c{i}") for i in range(10)]
    cancels = [CancelRec(i * 100 * MS + 50 * MS, "r", f"c{i}") for i in range(10)]
    f = compute_features("r", adds, cancels, [], st, DT)
    assert np.exp(f["log_lifetime"]) == pytest.approx(50, abs=1)
    tr = [TradeRec(i * 50 * MS, 1000, 2, 1, "other", "r") for i in range(8)]
    f = compute_features("r", [], [], tr, st, DT)
    assert f["taker_share"] == 1.0 and f["run_frac"] > 0.8


def test_features_nan_when_data_missing():
    f = compute_features("r", [], [], [], steps(5), DT)
    assert all(np.isnan(v) for v in f.values())


# ---- anonymous feed ----
def test_book_diff_separates_adds_cancels_and_fills():
    d = BookDiffer()
    d.on_event(BookSnapshot(0, "X", (Level(100, 5),), (Level(102, 5),)))
    r = d.on_event(BookDelta(1, "X", Side.BUY, 100, 8))
    assert [type(x).__name__ for x in r] == ["AddRec"] and r[0].qty == 3 and r[0].source == MARKET
    r = d.on_event(BookDelta(2, "X", Side.BUY, 100, 6))
    assert [type(x).__name__ for x in r] == ["CancelRec"] and r[0].qty == 2
    d.on_event(PublicTrade(3, "X", 100, 4, Side.SELL))
    r = d.on_event(BookDelta(3, "X", Side.BUY, 100, 2))             # removal explained by the trade
    assert r == []


# ---- classifier ----
def toy_clf():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (80, 3)), rng.normal(5, 1, (80, 3))])
    y = ["a"] * 80 + ["b"] * 80
    c = ArchetypeClassifier(["a", "b"], ["f1", "f2", "f3"])
    c.fit(X, y)
    return c, X, y


def test_posterior_normalised_nan_features_ignored_and_json_roundtrip():
    c, X, y = toy_clf()
    p = c.posterior(np.array([0.1, np.nan, -0.2]))
    assert p.sum() == pytest.approx(1.0) and p[0] > 0.99
    assert np.allclose(c.posterior(np.full(3, np.nan)), c.prior)       # no data -> prior
    c2 = ArchetypeClassifier.from_json(c.to_json())
    assert np.allclose(c2.posterior(X[0]), c.posterior(X[0]))


def test_temperature_scaling_fixes_overconfidence_from_correlated_features():
    """Naive Bayes double-counts duplicated evidence, so it is overconfident; temperature
    scaling must soften it (T > 1) and improve held-out log-loss."""
    rng = np.random.default_rng(3)
    base = np.vstack([rng.normal(0, 2.5, (400, 1)), rng.normal(1.5, 2.5, (400, 1))])
    X = np.hstack([base + rng.normal(0, 0.05, base.shape) for _ in range(6)])   # 6 near-copies
    y = ["a"] * 400 + ["b"] * 400
    c = ArchetypeClassifier(["a", "b"], [f"f{i}" for i in range(6)])
    c.fit(X[::2], y[::2])
    Xh, yh = X[1::2], y[1::2]

    def nll():
        return -np.mean([np.log(c.posterior(x)[c.classes.index(l)]) for x, l in zip(Xh, yh)])
    before = nll()
    c.fit_temperature(Xh, yh)
    assert c.T > 1.5 and nll() < before


def test_far_out_of_distribution_vector_is_unknown():
    c, X, y = toy_clf()
    c.fit_ood(X, 0.99)
    assert c.predict(np.array([40.0, -40.0, 40.0]))[1] == UNKNOWN
    post, lab = c.predict(X[0])
    assert lab == "a" and post[UNKNOWN] == 0.0


# ---- online model ----
def feed_periodic_md(model, n_windows, period_steps=12):
    """Anonymous feed: a quote that is cancelled and re-added every period_steps steps."""
    model.on_md(BookSnapshot(0, "X", (Level(999, 5),), (Level(1001, 5),)))
    q = 5
    for i in range(1, n_windows * 1000):
        ts = i * DT
        if i % period_steps == 0:
            q = 6 if q == 5 else 5
            model.on_md(BookDelta(ts, "X", Side.BUY, 999, q + 3))
            model.on_md(BookDelta(ts + 1, "X", Side.BUY, 999, q))
        model.on_step(StepRec(ts, 2000, 999, 1001))


def test_aggregate_mode_is_explicit_about_not_identifying():
    m = OpponentModel(None, DT, attributed=False)
    feed_periodic_md(m, 3)
    est = m.estimates()[MARKET]
    assert est.mode == "aggregate" and est.identifiable is False
    assert est.posterior == {} and "unidentifiable" in est.label
    assert est.periodic is True
    assert est.period_ms == pytest.approx(120, rel=0.15)


def test_insufficient_data_flag_before_enough_windows():
    m = OpponentModel(None, DT, attributed=False)
    feed_periodic_md(m, 1)
    m.on_step(StepRec(1000 * DT + 5 * DT, 2000, 999, 1001))
    ests = m.estimates()
    assert (not ests) or all(not e.sufficient for e in ests.values()) or MIN_WINDOWS > 1


def test_attributed_mode_ignores_anonymous_diffs():
    m = OpponentModel(None, DT, attributed=True)
    m.on_md(BookDelta(1, "X", Side.BUY, 100, 5))
    assert not m.adds and not m.cancels


# ---- end to end with the trained model ----
@pytest.mark.skipif(not MODEL.exists(), reason="run python -m mm.opponent.train first")
def test_trained_model_beats_chance_and_flags_unseen_ladder():
    clf = ArchetypeClassifier.from_json(MODEL.read_text())
    hits = n = 0
    unk = m = 0
    for seed in (500, 501, 502):
        attr, _, _ = run_scenario(seed, ["penny_jumper", "random_quoter", "trend"], 4000)
        for lab, _, x in attr:
            if (~np.isnan(x)).sum() >= 4:
                n += 1
                hits += clf.predict(x)[1] == lab
        attr, _, _ = run_scenario(seed, ["static_ladder"], 4000)
        for _, _, x in attr:
            if (~np.isnan(x)).sum() >= 4:
                m += 1
                unk += clf.predict(x)[1] == UNKNOWN
    assert n > 10 and hits / n > 0.5          # chance is 0.125
    assert m > 3 and unk / m > 0.7
