"""Benchmark metrics: accuracy/F1, paired bootstrap, PGR (gated), intrinsic data metrics."""
import numpy as np
from sklearn.metrics import f1_score


def acc(pred, y):
    return float((np.asarray(pred) == np.asarray(y)).mean())


def macro_f1(pred, y):
    return float(f1_score(y, pred, average="macro"))


def boot_idx(n, B=1000, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def paired_diff(preds_a, preds_b, y, B=1000):
    """preds_a / preds_b: lists of per-seed prediction arrays on the same test items.
    Per-seed paired bootstrap over test items, averaged across seed pairs.
    Returns mean diff, 95% CI, and the per-seed spread of the raw difference."""
    y = np.asarray(y)
    idx = boot_idx(len(y), B)
    pairs = list(zip(preds_a, preds_b)) if len(preds_a) == len(preds_b) else \
        [(a, b) for a in preds_a for b in preds_b]
    dists, raw = [], []
    for a, b in pairs:
        ca, cb = (np.asarray(a) == y).astype(float), (np.asarray(b) == y).astype(float)
        dists.append(ca[idx].mean(1) - cb[idx].mean(1))
        raw.append(ca.mean() - cb.mean())
    d = np.mean(dists, axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(np.mean(raw)), "ci_lo": float(lo), "ci_hi": float(hi),
            "seed_min": float(np.min(raw)), "seed_max": float(np.max(raw)),
            "significant": bool(lo > 0 or hi < 0)}


def pgr(preds_c, preds_base, preds_ref, y, B=1000, gate=0.03):
    """PGR per seed, bootstrapped. Returns None-valued PGR if the base->ref gap is below `gate`."""
    y = np.asarray(y)
    idx = boot_idx(len(y), B, seed=1)
    n = min(len(preds_c), len(preds_base), len(preds_ref))
    gaps, vals, dists = [], [], []
    for s in range(n):
        cc, cb, cr = [(np.asarray(p[s]) == y).astype(float) for p in (preds_c, preds_base, preds_ref)]
        gaps.append(cr.mean() - cb.mean())
        if cr.mean() - cb.mean() > 1e-9:
            vals.append((cc.mean() - cb.mean()) / (cr.mean() - cb.mean()) * 100)
        den = cr[idx].mean(1) - cb[idx].mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            dists.append(np.where(den > 1e-9, (cc[idx].mean(1) - cb[idx].mean(1)) / den * 100, np.nan))
    gap = float(np.mean(gaps))
    if gap < gate or not vals:
        return {"pgr": None, "gap": gap, "note": f"gap {gap * 100:.1f} pts < {gate * 100:.0f}: PGR not reported"}
    d = np.nanmean(dists, axis=0)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"pgr": float(np.mean(vals)), "ci_lo": float(lo), "ci_hi": float(hi), "gap": gap}


# ------------------------------------------------------------------ intrinsic
def diversity(vecs, max_n=1000, seed=0):
    if len(vecs) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    v = vecs[rng.choice(len(vecs), min(max_n, len(vecs)), replace=False)]
    s = v @ v.T
    n = len(v)
    return float(1 - (s.sum() - np.trace(s)) / (n * (n - 1)))


def distinct_n(texts, n=2):
    grams, total = set(), 0
    for t in texts:
        w = t.lower().split()
        g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        grams.update(g)
        total += len(g)
    return len(grams) / max(1, total)


def ngram_overlap_rate(texts, ref_texts, n=8):
    ref = set()
    for t in ref_texts:
        w = t.lower().split()
        ref.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    hits = []
    for t in texts:
        w = t.lower().split()
        g = {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
        hits.append(bool(g & ref))
    return float(np.mean(hits)) if hits else 0.0


def seed_copying(synth_vecs, real_vecs):
    """Mean over synthetic items of the max cosine similarity to any R item."""
    return float((synth_vecs @ real_vecs.T).max(1).mean())


def class_balance(labels, C):
    c = np.bincount(np.asarray(labels, int), minlength=C)
    return float(c.min() / max(1, c.max()))
