import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path or os.environ.get("SB_CONFIG", ROOT / "config.yaml"))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    base = path.parent
    for key in ("data_dir", "cache_dir", "runs_dir", "results_dir", "models_dir"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else base / p)
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    return cfg


def save_k(cfg, task, k):
    path = Path(cfg["_path"])
    with open(path) as f:
        raw = yaml.safe_load(f)
    raw.setdefault("k", {})[task] = int(k)
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    cfg["k"][task] = int(k)


def get_k(cfg, task):
    k = (cfg.get("k") or {}).get(task)
    if k is None:
        raise SystemExit(f"k for {task} is not set. Run `python run.py pilot` first.")
    return int(k)


def stable_int(*parts, mod=2**31 - 1):
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) % mod


def text_hash(text):
    return hashlib.sha1(text.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
