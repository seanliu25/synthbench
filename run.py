#!/usr/bin/env python
"""SynthBench command line. Run `python run.py -h`.

Typical order (see README):
  setup -> pilot -> smoke -> generate --plan mvr -> filter -> train --tier mvr -> analyze
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from sb.config import dump_json, get_k, load_config, save_k
from sb.data import TASKS, load_split, make_base_splits, make_main_splits, split_manifest

LOG = None


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def embedder_for(cfg):
    from sb.embed import Embedder
    return Embedder(cfg)


HF_FILES = {
    "distilbert-base-uncased": ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                                "model.safetensors"],
    "sentence-transformers/all-MiniLM-L6-v2": ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                                               "special_tokens_map.json", "modules.json", "sentence_bert_config.json",
                                               "config_sentence_transformers.json", "1_Pooling/config.json",
                                               "model.safetensors"],
}


def download_hf_models(cfg):
    """Plain HTTPS download of each file (avoids the hf_xet client, which returned 404 on this Mac).
    A model counts as present only if its weights file exists and is non-trivial in size."""
    import urllib.request
    for repo, name in [(cfg["distilbert"]["model"], cfg["distilbert"]["model"]),
                       (cfg["embed_model"], "all-MiniLM-L6-v2")]:
        dest = Path(cfg["models_dir"]) / name
        weights = dest / "model.safetensors"
        if weights.exists() and weights.stat().st_size > 10_000_000:
            log(f"{repo}: present")
            continue
        for f in HF_FILES[repo]:
            out = dest / f
            if out.exists() and out.stat().st_size > 0 and f != "model.safetensors":
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo}/resolve/main/{f}"
            log(f"downloading {url}")
            tmp = out.with_suffix(out.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(out)
        log(f"{repo}: weights {weights.stat().st_size / 1e6:.0f} MB")
        # load once to prove the files work
        if name == "all-MiniLM-L6-v2":
            from sentence_transformers import SentenceTransformer
            v = SentenceTransformer(str(dest)).encode(["test sentence"])
            log(f"{repo}: loads OK, dim {v.shape[1]}")
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            AutoTokenizer.from_pretrained(str(dest))
            AutoModelForSequenceClassification.from_pretrained(str(dest), num_labels=2)
            log(f"{repo}: loads OK")


# ------------------------------------------------------------------ setup
def cmd_setup(cfg, a):
    for task in cfg["tasks"]:
        make_base_splits(cfg, task)
        log(f"{task}: base splits ready {split_manifest(cfg, task)}")
    if not a.skip_models and cfg["embed_backend"] == "minilm":
        download_hf_models(cfg)
    if not cfg.get("mock"):
        try:
            import ollama
            have = {m.model for m in ollama.list().models}
            want = set(cfg["generators"].values()) | {cfg["checker_llm"]}
            for w in sorted(want):
                ok = w in have or f"{w}:latest" in have
                log(f"ollama model {w}: {'OK' if ok else 'MISSING'}")
                if not ok and a.pull:
                    log(f"pulling {w} ...")
                    ollama.pull(w)
        except Exception as e:  # noqa: BLE001
            log(f"could not reach Ollama ({e}); start the Ollama app and retry")


# ------------------------------------------------------------------ pilot (choose k)
def cmd_pilot(cfg, a):
    import pandas as pd
    from sb.students import minilm_lr
    emb = embedder_for(cfg)
    out = {}
    for task in cfg["tasks"]:
        make_base_splits(cfg, task)
        if cfg["k"].get(task) is not None and not a.force:
            log(f"{task}: k already fixed at {cfg['k'][task]}")
            make_main_splits(cfg, task, cfg["k"][task])
            continue
        val = load_split(cfg, task, "pilot_val")
        ref = load_split(cfg, task, "pilot_ref")
        yv = val["label"].values
        acc_ref = float((minilm_lr(ref, val["text"], emb).argmax(1) == yv).mean())
        res = {"acc_2000": acc_ref}
        chosen = None
        for k in sorted(cfg["k_candidates"]):
            accs = []
            for d in range(3):
                sub = pd.concat([g.sample(k, random_state=d) for _, g in ref.groupby("label")])
                accs.append(float((minilm_lr(sub, val["text"], emb).argmax(1) == yv).mean()))
            gap = (acc_ref - np.mean(accs)) * 100
            res[f"k{k}"] = {"acc_mean": float(np.mean(accs)), "acc_draws": accs, "gap_pts": gap}
            log(f"{task}: k={k}/class acc {np.mean(accs):.3f} vs {len(ref)} {acc_ref:.3f} -> gap {gap:.1f} pts")
            if gap >= cfg["pilot_gap_target"]:
                chosen = k
        chosen = chosen or min(cfg["k_candidates"])
        res["chosen_k"] = chosen
        out[task] = res
        save_k(cfg, task, chosen)
        make_main_splits(cfg, task, chosen)
        log(f"{task}: k fixed at {chosen}/class (rule: largest k with gap >= {cfg['pilot_gap_target']} pts, else min)")
    if out:
        dump_json(out, Path(cfg["results_dir"]) / "pilot.json")


# ------------------------------------------------------------------ generation
def plan_list(cfg, plan):
    q1 = cfg["q1_method"]
    lst = []
    if plan in ("mvr", "must", "should", "could"):
        lst += [(t, "G2", q1, "") for t in cfg["tasks"]]
    if plan in ("must", "should", "could"):
        lst += [(t, s, q1, "") for t in cfg["tasks"] for s in cfg["generators"] if s != "G2"]
    if plan in ("should", "could"):
        others = [m for m in cfg["methods"] if m != q1]
        lst += [("ag_news", "G2", m, "") for m in others] + [("sst2", "G2", m, "") for m in others]
    if plan == "could":
        lst += [(t, "G2", q1, "_gen2") for t in cfg["tasks"]]
    if plan == "era":  # exploratory E1 (amendment 2)
        lst += [(t, s, "fewshot_era", "") for t in cfg.get("era", {}) for s in cfg.get("era_slots", [])]
    return [x for x in lst if x[0] in cfg["tasks"]]


def cmd_generate(cfg, a):
    from sb.generate import generate
    emb = embedder_for(cfg)
    if a.plan:
        jobs = plan_list(cfg, a.plan)
    else:
        jobs = [(a.task, a.slot, a.method, a.tag or "")]
    ensure_models(cfg, sorted({cfg["generators"][s] for _, s, _, _ in jobs}))
    failed = []
    for task, slot, method, tag in jobs:
        get_k(cfg, task)
        R = load_split(cfg, task, "R")
        log(f"generate {task} {slot}={cfg['generators'][slot]} {method}{tag}")
        try:
            generate(cfg, task, slot, method, R, embedder=emb, tag=tag, log=log, seed_salt=tag)
        except Exception as e:  # noqa: BLE001  one broken config must not stop the others
            log(f"!!! generation failed for {task} {slot} {method}{tag}: {e!r}")
            failed.append((task, slot, method, tag))
    if failed:
        log(f"failed configs (rerun to retry): {failed}")


def ensure_models(cfg, models):
    """Pull any Ollama model that is not installed yet (local models are free)."""
    if cfg.get("mock"):
        return
    try:
        import ollama
        have = {m.model for m in ollama.list().models}
        for m in models:
            if m not in have and f"{m}:latest" not in have:
                log(f"pulling missing Ollama model {m} ...")
                ollama.pull(m)
                log(f"pulled {m}")
    except Exception as e:  # noqa: BLE001
        log(f"could not check/pull models: {e!r}")


def cmd_smoke(cfg, a):
    from sb.generate import generate, load_synth
    emb = embedder_for(cfg)
    slots = [a.slot] if a.slot else list(cfg["generators"])
    tasks = [a.task] if a.task else cfg["tasks"]
    for task in tasks:
        R = load_split(cfg, task, "R")
        for slot in slots:
            t0 = time.time()
            cid = generate(cfg, task, slot, "fewshot", R, embedder=emb, tag="_smoke", n_total=a.n, log=log)
            S = load_synth(cfg, cid)
            card = json.load(open(Path(cfg["cache_dir"]) / "synth" / f"{cid}.card.json"))
            mins = (time.time() - t0) / 60
            log(f"=== {cid}: {len(S)} items in {mins:.1f} min; parse stats {card['parse_stats']}; "
                f"shortfall {card['shortfall']}")
            names = TASKS[task]["labels"]
            for r in S.sample(min(10, len(S)), random_state=0).itertuples():
                print(f"   [{names[r.label]}] {r.text}")
            print("   >>> READ THESE. If they look wrong, fix the prompt BEFORE the full run.")


def cmd_q6(cfg, a):
    """Recursive-seeding drift (NOT model collapse): chain A reseeds from the previous round's output,
    control chain B reseeds from R every round."""
    import pandas as pd
    from sb.generate import generate, load_synth
    emb = embedder_for(cfg)
    task = "ag_news"
    R = load_split(cfg, task, "R")
    pool_a = R
    for r in range(1, 4):
        cid_a = generate(cfg, task, "G2", "fewshot", pool_a, embedder=emb, tag=f"_q6A_r{r}",
                         n_total=200, log=log, seed_salt=f"q6A{r}")
        generate(cfg, task, "G2", "fewshot", R, embedder=emb, tag=f"_q6B_r{r}", n_total=200, log=log,
                 seed_salt=f"q6B{r}")
        pool_a = load_synth(cfg, cid_a)[["text", "label"]]


def cmd_filter(cfg, a):
    from sb.filters import filter_config, llm_check_config
    from sb.train import all_synth_configs
    emb = embedder_for(cfg)
    for task in cfg["tasks"]:
        R = load_split(cfg, task, "R")
        for cid in all_synth_configs(cfg, task):
            if a.cid and cid != a.cid:
                continue
            rep = Path(cfg["cache_dir"]) / "synth" / f"{cid}.filter_report.json"
            if rep.exists() and not a.force:
                continue
            filter_config(cfg, task, cid, R, emb, log=log)
    if a.llm_check:
        from sb.generate import config_id
        for task in cfg["tasks"]:
            R = load_split(cfg, task, "R")
            llm_check_config(cfg, task, config_id(cfg, task, "G2", cfg["q1_method"]), R, log=log)


def cmd_train(cfg, a):
    from sb.train import grid, run_grid
    emb = embedder_for(cfg)
    tasks = [a.task] if a.task else None
    for tier in a.tier.split(","):
        jobs = grid(cfg, tier, tasks)
        if a.seeds is not None:
            jobs = [j for j in jobs if j[4] in a.seeds]
        log(f"train tier={tier}: {len(jobs)} jobs")
        run_grid(cfg, jobs, emb, log=log)


def cmd_llm_baseline(cfg, a):
    from sb.train import llm_baseline
    tasks = [a.task] if a.task else cfg["tasks"]
    modes = ["zeroshot", "fewshot"] if a.mode == "both" else [a.mode]
    slots = [a.slot] if a.slot != "all" else list(cfg["generators"])
    for slot in slots:
        for task in tasks:
            for mode in modes:
                llm_baseline(cfg, task, slot, mode, log=log)


def cmd_analyze(cfg, a):
    from sb.analyze import run
    run(cfg, embedder_for(cfg), log=log)


def cmd_status(cfg, a):
    synth = Path(cfg["cache_dir"]) / "synth"
    for p in sorted(synth.glob("*.card.json")):
        c = json.load(open(p))
        filt = (synth / f"{c['config_id']}.filtered.jsonl").exists()
        print(f"{c['config_id']:<60} items {sum(c['items_per_class'].values()):>4}  calls {c['calls']:>4}  "
              f"filtered {'yes' if filt else 'no'}")
    runs = list(Path(cfg["runs_dir"]).glob("*/metrics.json"))
    print(f"runs: {len(runs)}  (distilbert {sum('distilbert' in str(r) for r in runs)})")
    print(f"k: {cfg['k']}")



# ------------------------------------------------------------------ demo (for graders)
def cmd_demo(cfg, a):
    """Small end-to-end run that never touches the main results.
    mock: no Ollama, no model downloads (fake LLM, hashed embeddings, tiny random DistilBERT) - about 3 minutes.
    real: one local Ollama model (G2), 60 synthetic items per task, MiniLM student - about 5-10 minutes."""
    import copy
    import pandas as pd
    from sb.filters import filter_config
    from sb.generate import generate
    from sb.train import run_one
    d = copy.deepcopy(cfg)
    base = Path(cfg["_path"]).parent / f"demo_{a.mode}"
    for key in ("cache_dir", "runs_dir", "results_dir"):
        d[key] = str(base / key.replace("_dir", ""))
        Path(d[key]).mkdir(parents=True, exist_ok=True)
    d["generators"] = {"G2": cfg["generators"]["G2"]}
    d["train_seeds"] = [0]
    if a.mode == "mock":
        d.update(mock=True, embed_backend="hash", n_synth=40)
        d["distilbert"] = dict(cfg["distilbert"], model="tiny-random", steps=30)
        students = ["minilm", "distilbert"]
    else:
        d.update(mock=False, n_synth=a.n)
        students = ["minilm"] + (["distilbert"] if a.distilbert else [])
        ensure_models(d, [d["generators"]["G2"]])
    log(f"DEMO ({a.mode}): outputs go to {base}; the main results are not touched")
    emb = embedder_for(d)
    rows = []
    for task in d["tasks"]:
        make_base_splits(d, task)
        k = (d.get("k") or {}).get(task) or min(d["k_candidates"])
        make_main_splits(d, task, k)
        R = load_split(d, task, "R")
        cid = generate(d, task, "G2", d["q1_method"], R, embedder=emb, log=log)
        filter_config(d, task, cid, R, emb, log=log)
        for student in students:
            for cond, c in (("R", None), ("R+S", cid), ("R+S_filtered", cid)):
                try:
                    rid, _ = run_one(d, task, cond, c, student, 0, emb, log=log)
                except FileNotFoundError:
                    rows.append({"task": task, "student": student, "training data": cond, "n_train": 0,
                                 "test accuracy": "n/a: the filter removed every synthetic item"})
                    continue
                m = json.load(open(Path(d["runs_dir"]) / rid / "metrics.json"))
                rows.append({"task": task, "student": student, "training data": cond, "n_train": m["n_train"],
                             "test accuracy": round(m["acc"], 3)})
    table = pd.DataFrame(rows)
    table.to_csv(Path(d["results_dir"]) / "demo_results.csv", index=False)
    print()
    print(table.to_string(index=False))
    print()
    if a.mode == "mock":
        print("Mock mode: the LLM is fake, so these numbers only show that the pipeline runs end to end.")
    else:
        print(f"Real mode: {a.n} synthetic items per task from {d['generators']['G2']}. The full study used 500 per "
              "configuration, 5 generators and DistilBERT; see results/primary.md for those numbers.")
    print(f"Synthetic samples: {Path(d['cache_dir']) / 'synth'}   Table: {Path(d['results_dir']) / 'demo_results.csv'}")

def cmd_mvr(cfg, a):
    """Minimum viable result in one go (plan §9)."""
    cmd_pilot(cfg, argparse.Namespace(force=False))
    cmd_generate(cfg, argparse.Namespace(plan="mvr"))
    cmd_filter(cfg, argparse.Namespace(cid=None, force=False, llm_check=False))
    cmd_train(cfg, argparse.Namespace(tier="mvr", task=None, seeds=None))
    cmd_analyze(cfg, a)


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup"); s.add_argument("--pull", action="store_true"); s.add_argument("--skip-models", action="store_true")
    s = sub.add_parser("pilot"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("smoke"); s.add_argument("--slot"); s.add_argument("--task"); s.add_argument("--n", type=int, default=50)
    s = sub.add_parser("generate")
    s.add_argument("--plan", choices=["mvr", "must", "should", "could", "era"])
    s.add_argument("--task"); s.add_argument("--slot"); s.add_argument("--method"); s.add_argument("--tag", default="")
    sub.add_parser("q6")
    s = sub.add_parser("filter"); s.add_argument("--cid"); s.add_argument("--force", action="store_true")
    s.add_argument("--llm-check", action="store_true")
    s = sub.add_parser("train"); s.add_argument("--tier", required=True, help="mvr | minilm | distilbert | era (comma-separated ok)")
    s.add_argument("--task"); s.add_argument("--seeds", type=int, nargs="*")
    s = sub.add_parser("llm-baseline"); s.add_argument("--slot", default="G2"); s.add_argument("--task")
    s.add_argument("--mode", default="both", choices=["zeroshot", "fewshot", "fewshot8k", "both"])
    sub.add_parser("analyze")
    sub.add_parser("status")
    sub.add_parser("mvr")
    s = sub.add_parser("demo", help="small end-to-end run for graders: --mode mock (no Ollama) or real")
    s.add_argument("--mode", default="mock", choices=["mock", "real"])
    s.add_argument("--n", type=int, default=60, help="real mode: synthetic items per task")
    s.add_argument("--distilbert", action="store_true", help="real mode: also train DistilBERT (adds a few minutes)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    Path("logs").mkdir(exist_ok=True)
    LOG = f"logs/{a.cmd}_{datetime.now():%m%d_%H%M%S}.log"
    if cfg.get("mock") or getattr(a, "mode", None) == "mock":
        log("*** MOCK MODE: fake LLM output, results are NOT real ***")
    {"setup": cmd_setup, "pilot": cmd_pilot, "smoke": cmd_smoke, "generate": cmd_generate, "q6": cmd_q6,
     "filter": cmd_filter, "train": cmd_train, "llm-baseline": cmd_llm_baseline, "analyze": cmd_analyze,
     "status": cmd_status, "mvr": cmd_mvr, "demo": cmd_demo}[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
