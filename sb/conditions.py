"""Builds the training set for each named condition. The only place conditions are defined."""
import numpy as np
import pandas as pd

from .config import stable_int
from .data import load_split, n_classes
from .generate import load_synth

REAL_CONDS = ["R", "R_ref", "R_draw1", "R_draw2", "R+aug500"]
SYNTH_CONDS = ["S", "R+S", "R+S_filtered", "R+S_randomdrop", "R+S_llmfiltered", "R_up+S"]


def eda_augment(R, n_total, task, seed=0):
    """Q4 baseline: word dropout p=0.1 then one random swap. Exactly n_total items, class-balanced."""
    rng = np.random.default_rng(seed)
    C = n_classes(task)
    per_class = [n_total // C + (1 if y < n_total % C else 0) for y in range(C)]
    rows = []
    for y in range(C):
        src = R[R["label"] == y]["text"].tolist()
        for i in range(per_class[y]):
            w = src[i % len(src)].split()  # each R item used floor/ceil(n/(C*k)) times
            kept = [t for t in w if rng.random() > 0.1] or w
            if len(kept) > 1:
                a, b = rng.choice(len(kept), 2, replace=False)
                kept[a], kept[b] = kept[b], kept[a]
            rows.append({"text": " ".join(kept), "label": y})
    return pd.DataFrame(rows)


def _sub(df, size, i, cid):
    rng = np.random.default_rng(stable_int("sub", cid, i))
    return df.iloc[rng.choice(len(df), size=min(size, len(df)), replace=False)]


def build(cfg, task, cond, cid=None):
    """Returns a DataFrame(text, label). cond may end with '#sub<i>' for a 400-of-500 subsample of S."""
    sub = None
    if "#sub" in cond:
        cond, sub = cond.split("#sub")
        sub = int(sub)
    if cond.startswith("curve_k"):
        return load_split(cfg, task, cond)[["text", "label"]]
    if cond in ("R", "R_ref", "R_draw1", "R_draw2"):
        return load_split(cfg, task, cond)[["text", "label"]]
    R = load_split(cfg, task, "R")[["text", "label"]]
    if cond == "R+aug500":
        return pd.concat([R, eda_augment(R, 500, task)], ignore_index=True)
    kind = {"S": "raw", "R+S": "raw", "R_up+S": "raw", "R+S_filtered": "filtered",
            "R+S_randomdrop": "randomdrop", "R+S_llmfiltered": "llmfiltered"}[cond]
    S = load_synth(cfg, cid, kind)
    if S is None or S.empty:
        raise FileNotFoundError(f"{cid} ({kind}) not available")
    S = S[["text", "label"]].astype({"label": int})
    if sub is not None:
        S = _sub(S, cfg["synth_subsample_size"], sub, cid)
    if cond == "S":
        return S.reset_index(drop=True)
    if cond == "R_up+S":  # R duplicated to ~50% of the training set
        reps = max(1, round(len(S) / len(R)))
        return pd.concat([R] * reps + [S], ignore_index=True)
    return pd.concat([R, S], ignore_index=True)
