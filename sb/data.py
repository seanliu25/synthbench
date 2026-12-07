"""Datasets, frozen splits, and task descriptions.

Primary source: plain CSV/TSV copies on GitHub (verified row counts). All splits are
sampled with fixed seeds and written to data/<task>/ once; later runs reuse the files.
"""
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import file_hash

SOURCES = {
    "ag_news": {
        "train": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
        "test": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
    },
    "sst2": {
        "train": "https://raw.githubusercontent.com/YJiangcm/SST-2-sentiment-analysis/master/data/train.tsv",
        "dev": "https://raw.githubusercontent.com/YJiangcm/SST-2-sentiment-analysis/master/data/dev.tsv",
    },
}

TASKS = {
    "ag_news": {
        "labels": ["World", "Sports", "Business", "Sci/Tech"],
        "prompt_names": ["world news", "sports", "business", "science and technology"],
        "task_desc": "news topic classification (world, sports, business, science/technology)",
        "item_desc": "short news snippets (a headline-style sentence followed by one or two sentences of summary, all on one line)",
        "leak_words": ["world news", "sports news", "business news", "sci/tech", "science and technology",
                       "category", "label", "topic:"],
        "min_words": 4, "max_words": 80,
    },
    "sst2": {
        "labels": ["negative", "positive"],
        "prompt_names": ["negative", "positive"],
        "task_desc": "sentiment classification of movie review sentences (negative or positive)",
        "item_desc": "single sentences taken from movie reviews",
        "leak_words": ["negative", "positive", "sentiment", "label", "category"],
        "min_words": 3, "max_words": 60,
    },
}


def n_classes(task):
    return len(TASKS[task]["labels"])


def _download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _clean_ag(s):
    s = s.replace("\\", " ").replace("#39;", "'").replace("#36;", "$").replace("quot;", '"')
    s = re.sub(r"&lt;.*?&gt;", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def load_raw(task, data_dir):
    raw = Path(data_dir) / "raw" / task
    if task == "ag_news":
        out = {}
        for split in ("train", "test"):
            p = _download(SOURCES[task][split], raw / f"{split}.csv")
            df = pd.read_csv(p, header=None, names=["y", "title", "desc"])
            df["text"] = (df["title"].astype(str) + ". " + df["desc"].astype(str)).map(_clean_ag)
            df["label"] = df["y"].astype(int) - 1
            out[split] = df[["text", "label"]]
        return out["train"], out["test"]
    if task == "sst2":
        out = {}
        for split in ("train", "dev"):
            p = _download(SOURCES[task][split], raw / f"{split}.tsv")
            df = pd.read_csv(p, sep="\t", header=None, names=["label", "text"], quoting=3)
            df["text"] = df["text"].astype(str).str.strip()
            df["label"] = df["label"].astype(int)
            out[split] = df[["text", "label"]]
        train = out["train"]
        train = train[train["text"].str.split().str.len() >= 3]  # drop fragments
        return train.reset_index(drop=True), out["dev"]
    raise ValueError(task)


def _balanced(df, per_class, seed):
    parts = []
    for y, g in df.groupby("label"):
        if len(g) < per_class:
            raise ValueError(f"class {y} has only {len(g)} items, need {per_class}")
        parts.append(g.sample(n=per_class, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed)


def task_dir(cfg, task):
    d = Path(cfg["data_dir"]) / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(df, path):
    df.to_csv(path, index=True, index_label="src_id")


def load_split(cfg, task, name):
    p = task_dir(cfg, task) / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"missing split {p}; run the earlier pipeline step first")
    return pd.read_csv(p).set_index("src_id")


def make_base_splits(cfg, task):
    """Test set + pilot sets. Safe to call repeatedly (frozen once written)."""
    d = task_dir(cfg, task)
    if (d / "test.csv").exists():
        return
    train, test = load_raw(task, cfg["data_dir"])
    C = n_classes(task)
    if task == "ag_news":
        test = _balanced(test, cfg["ag_test_per_class"], seed=0)
    _save(test, d / "test.csv")
    pilot_val = _balanced(train, 1000 // C, seed=1000)
    rest = train.drop(pilot_val.index)
    pilot_ref = _balanced(rest, cfg["ref_size"] // C, seed=1001)
    _save(pilot_val, d / "pilot_val.csv")
    _save(pilot_ref, d / "pilot_ref.csv")
    _save(train, d / "train_pool.csv")


def make_main_splits(cfg, task, k):
    """R (k/class), R_ref, extra R draws, real-curve sets. Disjoint from test and pilot sets."""
    d = task_dir(cfg, task)
    if (d / "R.csv").exists():
        return
    pool = load_split(cfg, task, "train_pool")
    pilot = set(load_split(cfg, task, "pilot_val").index) | set(load_split(cfg, task, "pilot_ref").index)
    pool = pool.drop([i for i in pool.index if i in pilot])
    C = n_classes(task)
    R = _balanced(pool, k, seed=cfg["seed"])
    rest = pool.drop(R.index)
    R_ref = _balanced(rest, cfg["ref_size"] // C, seed=cfg["seed"] + 1)
    _save(R, d / "R.csv")
    _save(R_ref, d / "R_ref.csv")
    rest2 = pool.drop(R_ref.index)
    for i in (1, 2):  # extra R draws: variance of the R-only baseline
        _save(_balanced(rest2, k, seed=100 + i), d / f"R_draw{i}.csv")
    for kk in cfg["curve_k"]:
        _save(_balanced(rest2, kk, seed=200 + kk), d / f"curve_k{kk}.csv")


def split_manifest(cfg, task):
    d = task_dir(cfg, task)
    return {p.name: file_hash(p) for p in sorted(d.glob("*.csv"))}


def leakage_rate(task, texts):
    words = TASKS[task]["leak_words"]
    hits = [any(w in t.lower() for w in words) for t in texts]
    return float(np.mean(hits)) if hits else 0.0
