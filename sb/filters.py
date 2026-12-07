"""Q3 filtering. Uses ONLY R (never R_ref or test). Writes filtered + size-matched random-drop sets."""
import json

import numpy as np
import pandas as pd

from .config import dump_json, stable_int
from .data import n_classes
from .generate import load_synth, synth_dir
from .llm import get_llm
from .prompts import classify_prompt, parse_label
from .students import tfidf_checker


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _write(df, path):
    with open(path, "w") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps({k: _jsonable(v) for k, v in r.items()}) + "\n")


def filter_config(cfg, task, cid, R, embedder, log=print):
    S = load_synth(cfg, cid)
    if S is None or S.empty:
        raise SystemExit(f"no synthetic data for {cid}")
    S = S.reset_index(drop=True)
    C = n_classes(task)
    report = {"config_id": cid, "n_raw": len(S), "per_class": {}, "per_topic": {}}
    keep = np.ones(len(S), bool)

    # stage 2: near-duplicates (against earlier synthetic items and against R)
    vs = embedder.encode(S["text"].tolist())
    vr = embedder.encode(R["text"].tolist())
    sim_r = (vs @ vr.T).max(1)
    dup = sim_r > cfg["dedup_cosine"]
    sim_s = vs @ vs.T
    for i in range(len(S)):
        if not dup[i] and i > 0 and (sim_s[i, :i][~dup[:i]] > cfg["dedup_cosine"]).any():
            dup[i] = True
    keep &= ~dup

    # stage 3: fixed label checker = TF-IDF+LR trained on R only; drop if p(intended) < 1/C
    checker = tfidf_checker(R)
    proba = checker.predict_proba(S["text"].tolist())
    p_int = proba[np.arange(len(S)), S["label"].values]
    wrong = p_int < 1.0 / C
    S["checker_p"] = p_int
    keep_final = keep & ~wrong

    for y in range(C):
        m = S["label"].values == y
        report["per_class"][int(y)] = {"raw": int(m.sum()), "dup": int((dup & m).sum()),
                                       "label_check": int((keep & wrong & m).sum()),
                                       "kept": int((keep_final & m).sum())}
    if "topic" in S and S["topic"].notna().any():
        for t, g in S.groupby("topic"):
            idx = g.index.values
            report["per_topic"][str(t)] = {"raw": len(idx), "kept": int(keep_final[idx].sum())}
    report["n_kept"] = int(keep_final.sum())
    report["dup_rate"] = float(dup.mean())
    report["label_check_rate"] = float((keep & wrong).sum() / max(1, keep.sum()))

    filt = S[keep_final]
    # size-matched control: same per-class counts, random items from the RAW set
    rng = np.random.default_rng(stable_int("randomdrop", cid))
    parts = []
    for y in range(C):
        pool = S[S["label"] == y]
        n = int((filt["label"] == y).sum())
        parts.append(pool.iloc[rng.choice(len(pool), size=n, replace=False)])
    rdrop = pd.concat(parts)

    d = synth_dir(cfg)
    _write(filt, d / f"{cid}.filtered.jsonl")
    _write(rdrop, d / f"{cid}.randomdrop.jsonl")
    dump_json(report, d / f"{cid}.filter_report.json")
    log(f"[{cid}] filter: {len(S)} -> {len(filt)} (dup {int(dup.sum())}, label-check {int((keep & wrong).sum())})")
    return report


def llm_check_config(cfg, task, cid, R, log=print):
    """Secondary: fixed LLM checker classifies each synthetic item (agreement + alternate filter)."""
    S = load_synth(cfg, cid).reset_index(drop=True)
    llm = get_llm(cfg["checker_llm"], cfg)
    out_p = synth_dir(cfg) / f"{cid}.llmcheck.jsonl"
    done = {}
    if out_p.exists():
        for l in open(out_p):
            r = json.loads(l)
            done[r["i"]] = r
    with open(out_p, "a") as f:
        for i, row in S.iterrows():
            if i in done:
                continue
            ans = llm.chat("", classify_prompt(task, row["text"]), seed=stable_int("chk", cid, i),
                           temperature=0.0, num_predict=20)
            r = {"i": int(i), "pred": parse_label(task, ans), "answer": ans[:80]}
            f.write(json.dumps(r) + "\n")
            done[i] = r
    preds = np.array([done[i]["pred"] if done[i]["pred"] is not None else -1 for i in range(len(S))])
    agree_llm = preds == S["label"].values
    filt = load_synth(cfg, cid, "filtered")
    kept_text = set(filt["text"]) if filt is not None else set()
    tfidf_keep = S["text"].isin(kept_text).values
    rep = {"config_id": cid, "checker_llm": cfg["checker_llm"], "llm_agrees_with_intended": float(agree_llm.mean()),
           "unparseable": float((preds == -1).mean()),
           "agreement_llm_vs_tfidf_keep": float((agree_llm == tfidf_keep).mean())}
    _write(S[agree_llm], synth_dir(cfg) / f"{cid}.llmfiltered.jsonl")
    dump_json(rep, synth_dir(cfg) / f"{cid}.llmcheck_report.json")
    log(f"[{cid}] LLM checker agrees with intended label on {rep['llm_agrees_with_intended']:.1%}")
    return rep
