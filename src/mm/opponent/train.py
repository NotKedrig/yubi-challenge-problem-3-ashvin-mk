"""Train, calibrate and evaluate the archetype classifier.

Splits (all seeds disjoint, every match re-samples market + rival parameters):
  train       seeds 0..59       fit class-conditional Gaussians
  validation  seeds 100..139    fit temperature + unknown threshold (never the test set)
  test        seeds 200..259    held-out configurations of KNOWN archetypes
  unseen      seeds 300..339    archetypes NOT in the zoo (must come out "unknown")
Run: python -m mm.opponent.train
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

from mm.opponent.classifier import UNKNOWN, ArchetypeClassifier
from mm.opponent.dataset import TRAIN_KINDS, run_scenario
from mm.opponent.features import FEATURES
from mm.sim.rivals.unseen import UNSEEN

MODEL_PATH = pathlib.Path(__file__).with_name("model_zoo.json")
MIN_FEATS = 4


def _combos(seeds, pool, n=3):
    for s in seeds:
        rng = np.random.default_rng(s + 99)
        yield s, [pool[i] for i in rng.choice(len(pool), n, replace=False)]


def collect(seeds, pool, steps=6000, cache=None):
    if cache is not None and pathlib.Path(cache).exists():
        d = np.load(cache, allow_pickle=True)
        return d['X'], list(d['y'])
    X, y = [], []
    for s, kinds in _combos(seeds, pool):
        attr, _, _ = run_scenario(s, kinds, steps)
        for lab, _, x in attr:
            if (~np.isnan(x)).sum() >= MIN_FEATS:
                X.append(x); y.append(lab)
    if cache is not None:
        np.savez(cache, X=np.array(X), y=np.array(y, dtype=object))
    return np.array(X), y


def fit_ood_loo(clf, Xtr, ytr, Xva, yva, max_false_unknown=0.03):
    """Pick the unknown threshold WITHOUT looking at any unseen archetype: for each known
    class c, refit without c and treat c's validation windows as pseudo-unseen. Choose the
    threshold with best pseudo-unseen detection subject to a cap on false unknowns for
    in-distribution windows (full classifier)."""
    d_in = np.array([clf.distance(x) for x in Xva])
    d_in = d_in[np.isfinite(d_in)]
    d_out = []
    for c in clf.classes:
        keep = [i for i, l in enumerate(ytr) if l != c]
        sub = ArchetypeClassifier([k for k in clf.classes if k != c], list(clf.features))
        sub.fit(Xtr[keep], [ytr[i] for i in keep])
        for x, l in zip(Xva, yva):
            if l == c:
                d_out.append(sub.distance(x))
    d_out = np.array([d for d in d_out if np.isfinite(d)])
    cands = np.quantile(d_in, np.linspace(0.80, 0.999, 80))
    best, thr = -1.0, cands[-1]
    for t in cands:
        if (d_in > t).mean() <= max_false_unknown:
            det = (d_out > t).mean()
            if det > best:
                best, thr = det, float(t)
    clf.ood_thr = thr
    return best


def metrics(clf, X, y):
    K = len(clf.classes)
    probs, correct, brier, conf = [], [], [], []
    for x, l in zip(X, y):
        p = clf.posterior(x)
        probs.append(p)
        oh = np.zeros(K); oh[clf.classes.index(l)] = 1
        brier.append(float(((p - oh) ** 2).sum()))
        correct.append(clf.classes[int(p.argmax())] == l)
        conf.append(float(p.max()))
    conf, correct = np.array(conf), np.array(correct)
    bins = np.linspace(0, 1, 11)
    rel, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rel.append((lo, hi, int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return dict(acc=float(correct.mean()), brier=float(np.mean(brier)), ece=float(ece), rel=rel,
                brier_uniform=1 - 1 / K, n=len(y))


def evaluate_aggregate(steps: int = 6000, n_seeds: int = 12):
    """Anonymous feed: ONE aggregate source, no archetype classification. Can it still tell
    that a fixed refresh cadence exists, and recover its period?"""
    periodic = ["penny_jumper", "random_quoter", "adaptive"]
    non = ["trend", "sniper", "momentum_quoter"]
    R_pos, R_neg, errs = [], [], []
    for kinds, bucket in ((periodic, R_pos), (non, R_neg)):
        for k in kinds:
            for sd in range(400, 400 + n_seeds):
                _, anon, truth = run_scenario(sd, [k], steps)
                for _, _, x, per in anon:
                    r = x[list(FEATURES).index("period_R")]
                    if not np.isnan(r):
                        bucket.append(float(r))
                        if bucket is R_pos and not np.isnan(per):
                            true_ms = list(truth.values())[0][1]["refresh"] * 10.0
                            errs.append(abs(per - true_ms) / true_ms)
    pos, neg = np.array(R_pos), np.array(R_neg)
    auc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else float("nan")
    return dict(n_pos=len(pos), n_neg=len(neg), auc=auc, R_pos=float(pos.mean()) if len(pos) else float("nan"),
                R_neg=float(neg.mean()) if len(neg) else float("nan"),
                within15=float(np.mean(np.array(errs) <= 0.15)) if errs else float("nan"),
                coverage_neg=len(neg))


def main(steps: int = 6000) -> str:
    cd = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    c = (lambda n: str(cd / n)) if cd else (lambda n: None)
    Xtr, ytr = collect(range(0, 60), TRAIN_KINDS, steps, c("tr.npz"))
    clf = ArchetypeClassifier(TRAIN_KINDS, list(FEATURES))
    clf.fit(Xtr, ytr)
    Xva, yva = collect(range(100, 140), TRAIN_KINDS, steps, c("va.npz"))
    pre = metrics(clf, Xva, yva)
    clf.fit_temperature(Xva, yva)
    loo_det = fit_ood_loo(clf, Xtr, ytr, Xva, yva)
    post_val = metrics(clf, Xva, yva)
    Xte, yte = collect(range(200, 260), TRAIN_KINDS, steps, c("te.npz"))
    test = metrics(clf, Xte, yte)
    # confusion + unknown gate on held-out known types
    conf = {c: {d: 0 for d in TRAIN_KINDS + [UNKNOWN]} for c in TRAIN_KINDS}
    for x, l in zip(Xte, yte):
        _, lab = clf.predict(x)
        conf[l][lab] += 1
    gate_known = np.mean([clf.predict(x)[1] == UNKNOWN for x in Xte])
    fam = {"as_skew": "mm", "imbalance_mm": "mm", "vpin_mm": "mm"}
    fam_acc = float(np.mean([fam.get(clf.classes[int(clf.posterior(x).argmax())], clf.classes[int(clf.posterior(x).argmax())])
                             == fam.get(l, l) for x, l in zip(Xte, yte)]))
    # unseen archetypes
    Xun, yun = collect(range(300, 340), list(UNSEEN), steps, c("un.npz"))
    labs = [clf.predict(x)[1] for x in Xun]
    maxp = [clf.posterior(x).max() for x in Xun]
    unk = float(np.mean([l == UNKNOWN for l in labs]))
    confident_wrong = float(np.mean([(l != UNKNOWN) and mp >= 0.8 for l, mp in zip(labs, maxp)]))
    naive_confident_wrong = float(np.mean([m >= 0.8 for m in maxp]))
    per_type = {}
    for t in UNSEEN:
        idx = [i for i, l in enumerate(yun) if l == t]
        dec = [labs[i] for i in idx]
        per_type[t] = (len(idx), float(np.mean([d == UNKNOWN for d in dec])),
                       float(np.mean([(labs[i] != UNKNOWN) and maxp[i] >= 0.8 for i in idx])),
                       {d: dec.count(d) for d in sorted(set(dec))})
    MODEL_PATH.write_text(clf.to_json())
    lines = ["# Opponent model evaluation (auto-generated by `python -m mm.opponent.train`)", "",
             f"Features: {', '.join(FEATURES)}", "",
             f"Samples: train {len(ytr)}, validation {len(yva)}, held-out test {len(yte)}, unseen {len(yun)} "
             "(each sample = one participant over one 10 s window; MIN_FEATS=%d)." % MIN_FEATS, "",
             "## Held-out known archetypes (attributed feed)", "",
             f"- accuracy {test['acc']:.3f} (chance {1/len(TRAIN_KINDS):.3f}), Brier {test['brier']:.3f} "
             f"(uniform guess {test['brier_uniform']:.3f}), ECE {test['ece']:.3f}",
             f"- before temperature scaling on validation: ECE {pre['ece']:.3f}, Brier {pre['brier']:.3f}; "
             f"after: ECE {post_val['ece']:.3f}, Brier {post_val['brier']:.3f}; fitted T = {clf.T:.2f}",
             f"- known samples wrongly flagged unknown by the OOD gate: {gate_known:.3f} "
             f"(threshold chosen by leave-one-class-out on validation, pseudo-unseen detection {loo_det:.3f})",
             f"- family-level accuracy (as_skew/imbalance_mm/vpin_mm merged into one 'inventory-MM' family; "
             f"they differ only in fair value and a pull rule): {fam_acc:.3f}", "",
             "### Reliability (test set, top-label confidence)", "",
             "| conf bin | n | mean conf | accuracy |", "|---|---|---|---|"]
    for lo, hi, n, mc, acc in test["rel"]:
        lines.append(f"| {lo:.1f}-{hi:.1f} | {n} | {mc:.2f} | {acc:.2f} |")
    lines += ["", "### Confusion matrix (rows = truth, cols = decision incl. unknown)", "",
              "| truth | " + " | ".join(TRAIN_KINDS + [UNKNOWN]) + " |", "|---|" + "---|" * (len(TRAIN_KINDS) + 1)]
    for c in TRAIN_KINDS:
        lines.append(f"| {c} | " + " | ".join(str(conf[c][d]) for d in TRAIN_KINDS + [UNKNOWN]) + " |")
    lines += ["", "## Archetypes NOT in the training zoo", "",
              f"types: {', '.join(UNSEEN)}; samples {len(yun)}", "",
              f"- decision = unknown: **{unk:.3f}**",
              f"- confident mislabel (decision != unknown and max posterior >= 0.8): **{confident_wrong:.3f}**",
              f"- same metric WITHOUT the unknown gate: {naive_confident_wrong:.3f}", "",
              "| unseen type | n | unknown | confident mislabel | decisions |", "|---|---|---|---|---|"]
    for t, (n, u, cw, dec) in per_type.items():
        lines.append(f"| {t} | {n} | {u:.2f} | {cw:.2f} | {dec} |")
    agg = evaluate_aggregate(steps)
    lines += ["", "## Aggregate (anonymous-feed) mode", "",
              "No participant ids: all adds/cancels/trades are one `market` source, archetype classification is "
              "NOT attempted (`identifiable=False`). Test: can the aggregate still detect a fixed refresh cadence?",
              "", f"- windows with a measurable periodicity: {agg['n_pos']} (cadenced rivals: penny_jumper, "
              f"random_quoter, adaptive) vs {agg['n_neg']} (non-cadenced: trend, sniper, momentum_quoter)",
              f"- mean periodicity strength R: {agg['R_pos']:.2f} vs {agg['R_neg']:.2f}; AUC for 'has a fixed cadence': **{agg['auc']:.3f}**",
              f"- period recovered within 15% of the true refresh interval (cadenced windows): {agg['within15']:.3f}",
              "- caveat: noise-trader limit orders also hit the book, so the market-level signal is diluted"]
    text = "\n".join(lines)
    pathlib.Path("docs/OPPONENT_EVAL.md").write_text(text)
    return text


if __name__ == "__main__":
    print(main())
