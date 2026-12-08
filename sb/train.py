"""Training grid. Each run writes runs/<run_id>/{metrics.json,preds.npy}; existing runs are skipped."""
import json
import time
from pathlib import Path

import numpy as np

from . import students
from .conditions import build
from .config import dump_json, file_hash, stable_int
from .data import load_split
from .generate import config_id, load_synth, synth_dir
from .llm import get_llm
from .metrics import acc, macro_f1
from .prompts import classify_prompt, parse_label


def run_id(task, cid, cond, student, seed):
    rest = "real" if cid is None else cid.split("__", 1)[1]
    return f"{task}__{rest}__{cond.replace('+', 'p').replace('#', '-')}__{student}__s{seed}"


def run_one(cfg, task, cond, cid, student, seed, embedder, log=print):
    rid = run_id(task, cid, cond, student, seed)
    out = Path(cfg["runs_dir"]) / rid
    if (out / "metrics.json").exists():
        return rid, "cached"
    train = build(cfg, task, cond, cid)
    test = load_split(cfg, task, "test")
    t0 = time.time()
    extra = {}
    if student == "minilm":
        probs = students.minilm_lr(train, test["text"], embedder, seed=seed)
    elif student == "distilbert":
        probs, extra = students.distilbert(train, test["text"], cfg, task, seed=seed, log=log)
    else:
        raise ValueError(student)
    pred = probs.argmax(1)
    y = test["label"].values
    m = {"run_id": rid, "task": task, "config_id": cid, "cond": cond, "student": student, "seed": seed,
         "n_train": len(train), "acc": acc(pred, y), "macro_f1": macro_f1(pred, y),
         "per_class_acc": {int(c): acc(pred[y == c], y[y == c]) for c in np.unique(y)},
         "seconds": round(time.time() - t0, 1), "embedder": embedder.name, **extra,
         "train_hash": stable_int(*train["text"].tolist()), "test_hash": file_hash(Path(cfg["data_dir"]) / task / "test.csv")}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "preds.npy", pred)
    dump_json(m, out / "metrics.json")
    log(f"  {rid}: acc {m['acc']:.3f} ({m['seconds']}s)")
    return rid, "ran"


def _available(cfg, cid, kind="raw"):
    """Only COMPLETE synthetic sets: the data card is written when generation finishes, and the
    filtered/random-drop files must be newer than the raw data (so partial data is never trained on)."""
    d = synth_dir(cfg)
    raw, card = d / f"{cid}.jsonl", d / f"{cid}.card.json"
    if not (raw.exists() and card.exists() and card.stat().st_mtime >= raw.stat().st_mtime):
        return False
    if kind == "raw":
        return raw.stat().st_size > 0
    p = d / f"{cid}.{kind}.jsonl"
    return p.exists() and p.stat().st_size > 0 and p.stat().st_mtime >= raw.stat().st_mtime


def all_synth_configs(cfg, task):
    kinds = (".filtered", ".randomdrop", ".llmfiltered", ".llmcheck")
    return sorted(p.name[:-6] for p in synth_dir(cfg).glob(f"{task}__*.jsonl")
                  if not p.name[:-6].endswith(kinds) and "smoke" not in p.name)


def grid(cfg, tier, tasks=None):
    """Returns list of (task, cond, cid, student, seed)."""
    tasks = tasks or cfg["tasks"]
    jobs = []
    for task in tasks:
        g2 = config_id(cfg, task, "G2", cfg["q1_method"])
        if tier == "mvr":
            for cond in ("R", "R_ref", "R+aug500"):
                jobs += [(task, cond, None, "minilm", 0), (task, cond, None, "distilbert", 0)]
            for cond in ("R+S", "R+S_filtered", "R+S_randomdrop"):
                jobs += [(task, cond, g2, "minilm", 0), (task, cond, g2, "distilbert", 0)]
        elif tier == "minilm":
            for cond in ("R", "R_ref", "R_draw1", "R_draw2", "R+aug500"):
                jobs.append((task, cond, None, "minilm", 0))
            for kk in cfg["curve_k"]:
                jobs.append((task, f"curve_k{kk}", None, "minilm", 0))
            for cid in all_synth_configs(cfg, task):
                for cond in ("S", "R+S", "R+S_filtered", "R+S_randomdrop", "R+S_llmfiltered"):
                    jobs.append((task, cond, cid, "minilm", 0))
                for i in range(cfg["synth_subsamples"]):
                    jobs.append((task, f"R+S#sub{i}", cid, "minilm", 0))
            jobs.append((task, "R_up+S", g2, "minilm", 0))
        elif tier == "distilbert":  # pre-registered subset (plan §1)
            confs = []
            for cond in ("R", "R_ref", "R+aug500"):
                confs.append((cond, None))
            for slot in cfg["generators"]:
                cid = config_id(cfg, task, slot, cfg["q1_method"])
                confs += [("R+S", cid), ("R+S_filtered", cid), ("R+S_randomdrop", cid)]
            for method in cfg["methods"]:
                if method != cfg["q1_method"]:
                    cid = config_id(cfg, task, "G2", method)
                    confs += [("R+S", cid), ("R+S_filtered", cid)]
            cid2 = config_id(cfg, task, "G2", cfg["q1_method"], "_gen2")
            confs += [("R+S", cid2), ("R+S_filtered", cid2)]
            for cond, cid in confs:
                for s in cfg["train_seeds"]:
                    jobs.append((task, cond, cid, "distilbert", s))
        elif tier == "era":  # exploratory E1
            if task in cfg.get("era", {}):
                for slot in cfg.get("era_slots", []):
                    for kind in ("fewshot_era", cfg["q1_method"]):
                        cid = config_id(cfg, task, slot, kind)
                        for cond in ("R+S", "R+S_filtered"):
                            for s in cfg["train_seeds"]:
                                jobs.append((task, cond, cid, "distilbert", s))
        else:
            raise ValueError(tier)
    return jobs


def run_grid(cfg, jobs, embedder, log=print):
    kind = {"R+S_filtered": "filtered", "R+S_randomdrop": "randomdrop", "R+S_llmfiltered": "llmfiltered"}
    done = skipped = 0
    missing = []
    t0 = time.time()
    for n, (task, cond, cid, student, seed) in enumerate(jobs):
        if cid is not None and not _available(cfg, cid, kind.get(cond.split("#")[0], "raw")):
            missing.append((cond, cid))
            continue
        rid, status = run_one(cfg, task, cond, cid, student, seed, embedder, log=log)
        done += status == "ran"
        skipped += status == "cached"
        if status == "ran" and student == "distilbert":
            el = (time.time() - t0) / max(1, done)
            log(f"  [{n + 1}/{len(jobs)}] ~{el / 60:.1f} min/run")
    if missing:
        log(f"skipped {len(missing)} jobs whose synthetic data is not there yet, e.g. {sorted(set(missing))[:4]}")
    log(f"grid: {done} ran, {skipped} cached")


# ------------------------------------------------------------------ Q5 LLM baselines
def llm_baseline(cfg, task, slot, mode, log=print):
    """Generator classifies the test set: zero-shot, or few-shot with R examples in the prompt."""
    model = cfg["generators"][slot]
    llm = get_llm(model, cfg)
    test = load_split(cfg, task, "test")
    shots = None
    if mode in ("fewshot", "fewshot8k"):
        R = load_split(cfg, task, "R")
        k = int(R["label"].value_counts().min())
        per = k if k <= 10 else 5
        shots = [(t, int(y)) for y, g in R.groupby("label") for t in g["text"].tolist()[:per]]
        rng = np.random.default_rng(0)
        shots = [shots[i] for i in rng.permutation(len(shots))]
    rid = f"{task}__{slot}-{model.replace(':', '-').replace('/', '-')}__llm_{mode}__llm__s0"
    out = Path(cfg["runs_dir"]) / rid
    if (out / "metrics.json").exists():
        return rid
    cache = out / "answers.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    answers = {}
    if cache.exists():
        for l in open(cache):
            r = json.loads(l)
            answers[r["i"]] = r
    t0 = time.time()
    with open(cache, "a") as f:
        for n, (i, row) in enumerate(test.reset_index(drop=True).iterrows()):
            if i in answers:
                continue
            ans = llm.chat("", classify_prompt(task, row["text"], shots), seed=stable_int("q5", task, i),
                           temperature=0.0, num_predict=20, num_ctx=8192 if mode == "fewshot8k" else None)
            p = parse_label(task, ans)
            r = {"i": int(i), "pred": -1 if p is None else p, "answer": ans[:60]}
            f.write(json.dumps(r) + "\n")
            answers[i] = r
            if n % 200 == 0:
                log(f"  [{rid}] {n}/{len(test)}")
    pred = np.array([answers[i]["pred"] for i in range(len(test))])
    y = test["label"].values
    m = {"run_id": rid, "task": task, "config_id": None, "cond": f"llm_{mode}", "student": f"llm:{model}",
         "seed": 0, "acc": acc(pred, y), "macro_f1": macro_f1(np.where(pred < 0, (y + 1) % (y.max() + 1), pred), y),
         "unparseable": float((pred < 0).mean()), "seconds": round(time.time() - t0, 1), "slot": slot}
    np.save(out / "preds.npy", pred)
    dump_json(m, out / "metrics.json")
    log(f"  {rid}: acc {m['acc']:.3f}, unparseable {m['unparseable']:.1%}")
    return rid
