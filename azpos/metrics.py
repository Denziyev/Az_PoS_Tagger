"""Evaluation metrics and significance tests."""
import collections
import math

import numpy as np

from .data import PUNCT_TAG


def _pairs(gold_sents, pred_sents):
    for g, p in zip(gold_sents, pred_sents):
        for (w, gt), pt in zip(g, p):
            yield w, gt, pt


def accuracy(gold_sents, pred_sents, skip_punct=False):
    ok = n = 0
    for _, gt, pt in _pairs(gold_sents, pred_sents):
        if skip_punct and gt == PUNCT_TAG:
            continue
        ok += gt == pt
        n += 1
    return ok / n


def oov_split(train, gold_sents, pred_sents):
    """Accuracy on in-vocabulary and out-of-vocabulary tokens."""
    vocab = {w.lower() for s in train for w, _ in s}
    c = {"iv": [0, 0], "oov": [0, 0]}
    for w, gt, pt in _pairs(gold_sents, pred_sents):
        k = "iv" if w.lower() in vocab else "oov"
        c[k][0] += gt == pt
        c[k][1] += 1
    out = {k: v[0] / v[1] if v[1] else float("nan") for k, v in c.items()}
    out["oov_rate"] = c["oov"][1] / (c["iv"][1] + c["oov"][1])
    return out


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "folds": [float(v) for v in values]}


def mcnemar(gold_sents, pred_a, pred_b):
    """McNemar's test with continuity correction on token-level correctness."""
    b = c = 0
    for g, pa, pb in zip(gold_sents, pred_a, pred_b):
        for (_, gt), ta, tb in zip(g, pa, pb):
            b += ta == gt and tb != gt
            c += ta != gt and tb == gt
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    p = math.erfc(math.sqrt(chi2 / 2))  # chi-square, 1 dof
    return {"a_only_correct": b, "b_only_correct": c, "chi2": chi2, "p_value": p}


def paired_bootstrap(gold_sents, pred_a, pred_b, n_samples=10000, seed=0):
    """Sentence-level paired bootstrap for accuracy(b) - accuracy(a)."""
    rng = np.random.default_rng(seed)
    ca, cb, n = [], [], []
    for g, pa, pb in zip(gold_sents, pred_a, pred_b):
        gt = [t for _, t in g]
        ca.append(sum(x == y for x, y in zip(pa, gt)))
        cb.append(sum(x == y for x, y in zip(pb, gt)))
        n.append(len(gt))
    ca, cb, n = map(np.array, (ca, cb, n))
    idx = rng.integers(0, len(n), size=(n_samples, len(n)))
    diff = (cb[idx].sum(1) - ca[idx].sum(1)) / n[idx].sum(1)
    observed = (cb.sum() - ca.sum()) / n.sum()
    return {"delta": float(observed), "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "p_value": float((diff <= 0).mean())}


def confusion(gold_sents, pred_sents):
    """Counter of (gold, predicted) pairs for wrong predictions."""
    return collections.Counter((gt, pt) for _, gt, pt in _pairs(gold_sents, pred_sents) if gt != pt)


def per_tag_f1(gold_sents, pred_sents):
    tp, fp, fn, support = (collections.Counter() for _ in range(4))
    for _, gt, pt in _pairs(gold_sents, pred_sents):
        support[gt] += 1
        if gt == pt:
            tp[gt] += 1
        else:
            fp[pt] += 1
            fn[gt] += 1
    out = {}
    for t in support:
        p = tp[t] / (tp[t] + fp[t]) if tp[t] + fp[t] else 0.0
        r = tp[t] / (tp[t] + fn[t]) if tp[t] + fn[t] else 0.0
        out[t] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": support[t]}
    return out
