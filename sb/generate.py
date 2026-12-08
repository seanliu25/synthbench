"""Synthetic data generation.

One LangGraph graph handles a single LLM call: build_prompt -> call_llm -> parse, with a
conditional edge back to call_llm (new seed) when too few valid items were parsed.
The outer loop fills a class-balanced quota and appends every call to a JSONL cache,
so an interrupted run resumes where it stopped.
"""
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from .config import dump_json, stable_int
from .data import TASKS, n_classes
from .llm import get_llm
from .parse import parse_items, parse_topics
from .prompts import gen_prompt, topic_prompt


def model_tag(model):
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def config_id(cfg, task, slot, method, tag=""):
    mock = "MOCK-" if cfg.get("mock") else ""  # mock data can never be mistaken for real data
    return f"{task}__{slot}-{mock}{model_tag(cfg['generators'][slot])}__{method}{tag}"


def synth_dir(cfg):
    d = Path(cfg["cache_dir"]) / "synth"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_synth(cfg, cid, kind="raw"):
    """kind: raw | filtered | randomdrop | llmfiltered"""
    suffix = "" if kind == "raw" else f".{kind}"
    p = synth_dir(cfg) / f"{cid}{suffix}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["label"] = df["label"].astype(int)
    return df


# ------------------------------------------------------------------ LangGraph (one call)
class CallState(TypedDict):
    system: str
    user: str
    prompt_id: str
    seed: int
    attempt: int
    raw: str
    items: List[str]
    stats: dict
    latency: float


def build_call_graph(llm, task, cfg):
    def call_llm(state: CallState):
        t0 = time.time()
        seed = state["seed"] + 7919 * state["attempt"]
        raw = llm.chat(state["system"], state["user"], seed=seed, temperature=cfg["temperature"],
                       num_predict=cfg["num_predict"][task], top_p=cfg["top_p"])
        return {"raw": raw, "latency": time.time() - t0}

    def parse(state: CallState):
        items, stats = parse_items(state["raw"], task, prompt_text=state["user"])
        return {"items": items, "stats": stats}

    def bump(state: CallState):
        return {"attempt": state["attempt"] + 1}

    def route(state: CallState):
        if len(state["items"]) < cfg["min_items_per_call"] and state["attempt"] < cfg["max_retries"]:
            return "retry"
        return "done"

    g = StateGraph(CallState)
    g.add_node("call_llm", call_llm)
    g.add_node("parse", parse)
    g.add_node("bump_seed", bump)
    g.set_entry_point("call_llm")
    g.add_edge("call_llm", "parse")
    g.add_conditional_edges("parse", route, {"retry": "bump_seed", "done": END})
    g.add_edge("bump_seed", "call_llm")
    return g.compile()


# ------------------------------------------------------------------ example selection
def _round_robin(pool, j, k):
    n = len(pool)
    return [pool[(k * j + i) % n] for i in range(min(k, n))]


def _rag_neighbours(pool_texts, pool_vecs, j, k):
    """Anchor rotates round-robin; the other k-1 examples are its nearest neighbours."""
    n = len(pool_texts)
    a = j % n
    sims = pool_vecs @ pool_vecs[a]
    sims[a] = -np.inf
    nn = np.argsort(-sims)[:k - 1]
    return [pool_texts[a]] + [pool_texts[i] for i in nn]


def get_topics(cfg, llm, task, label):
    d = Path(cfg["cache_dir"]) / "topics"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{task}__{model_tag(llm.model)}__{label}.json"
    if p.exists():
        return json.load(open(p))
    system, user, pid = topic_prompt(task, label, cfg["n_topics"])
    topics = []
    for attempt in range(3):
        raw = llm.chat(system, user, seed=stable_int("topics", task, label, attempt),
                       temperature=0.7, num_predict=300, top_p=cfg["top_p"])
        topics = parse_topics(raw, cfg["n_topics"])
        if len(topics) >= 3:
            break
    if not topics:
        topics = [TASKS[task]["prompt_names"][label]]
    json.dump(topics, open(p, "w"), indent=1)
    return topics


# ------------------------------------------------------------------ main loop
def generate(cfg, task, slot, method, seed_pool: pd.DataFrame, embedder=None, tag="",
             n_total: Optional[int] = None, log=print, seed_salt=""):
    model = cfg["generators"][slot]
    llm = get_llm(model, cfg)
    cid = config_id(cfg, task, slot, method, tag)
    out_p = synth_dir(cfg) / f"{cid}.jsonl"
    raw_p = Path(cfg["cache_dir"]) / "raw" / f"{cid}.jsonl"
    raw_p.parent.mkdir(parents=True, exist_ok=True)

    C = n_classes(task)
    n_total = n_total or cfg["n_synth"]
    quotas = [n_total // C + (1 if y < n_total % C else 0) for y in range(C)]
    per_call = cfg["items_per_call"]

    have = {y: 0 for y in range(C)}
    calls_done = {y: 0 for y in range(C)}
    if out_p.exists():
        for l in open(out_p):
            if l.strip():
                have[json.loads(l)["label"]] += 1
    if raw_p.exists():
        for l in open(raw_p):
            if l.strip():
                r = json.loads(l)
                calls_done[r["label"]] = max(calls_done[r["label"]], r["call_idx"] + 1)
    if all(have[y] >= quotas[y] for y in range(C)):
        log(f"[{cid}] complete ({sum(have.values())} items), skipping")
        return cid

    graph = build_call_graph(llm, task, cfg)
    t_start, n_new = time.time(), 0
    shortfall = {}
    with open(out_p, "a") as f_out, open(raw_p, "a") as f_raw:
        for y in range(C):
            pool = seed_pool[seed_pool["label"] == y]["text"].tolist()
            rng = np.random.default_rng(stable_int("pool", task, y, cfg["seed"]))
            pool = [pool[i] for i in rng.permutation(len(pool))]
            pool_vecs = embedder.encode(pool) if (method == "fewshot_rag" and embedder) else None
            topics = get_topics(cfg, llm, task, y) if method == "topics" else None
            needed_calls = math.ceil(quotas[y] / per_call)
            max_calls = cfg["max_call_factor"] * needed_calls
            j = calls_done[y]
            while have[y] < quotas[y] and j < max_calls:
                examples, topic = None, None
                era = None
                if method in ("fewshot", "fewshot_era"):
                    examples = _round_robin(pool, j, cfg["n_fewshot"])
                    if method == "fewshot_era":
                        era = cfg["era"][task]
                elif method == "fewshot_rag":
                    examples = _rag_neighbours(pool, pool_vecs, j, cfg["n_fewshot"])
                elif method == "topics":
                    topic = topics[j % len(topics)]
                system, user, pid = gen_prompt(task, y, per_call, topic=topic, examples=examples, era=era)
                seed = stable_int(cid, seed_salt, y, j)
                st = graph.invoke({"system": system, "user": user, "prompt_id": pid, "seed": seed,
                                   "attempt": 0, "raw": "", "items": [], "stats": {}, "latency": 0.0})
                ts = datetime.now(timezone.utc).isoformat()
                f_raw.write(json.dumps({"label": y, "call_idx": j, "seed": seed, "attempts": st["attempt"] + 1,
                                        "prompt_id": pid, "user": user, "raw": st["raw"], "stats": st["stats"],
                                        "latency": round(st["latency"], 2), "timestamp": ts}) + "\n")
                for item in st["items"][: quotas[y] - have[y]]:
                    f_out.write(json.dumps({"text": item, "label": y, "gen": model, "slot": slot,
                                            "digest": llm.digest, "method": method, "prompt_id": pid,
                                            "topic": topic, "seed": seed, "call_idx": j,
                                            "raw_output_ref": f"{raw_p.name}#{y}:{j}", "timestamp": ts}) + "\n")
                    have[y] += 1
                    n_new += 1
                f_out.flush()
                f_raw.flush()
                j += 1
                if j % 10 == 0:
                    done = sum(have.values())
                    rate = n_new / max(1e-9, time.time() - t_start)
                    eta = (n_total - done) / rate / 60 if rate > 0 else float("nan")
                    log(f"[{cid}] {done}/{n_total} items, {rate * 60:.0f} items/min, ETA {eta:.1f} min")
            if have[y] < quotas[y]:
                shortfall[y] = quotas[y] - have[y]
                log(f"[{cid}] WARNING label {y}: shortfall {shortfall[y]} after {j} calls")
    write_card(cfg, cid, task, slot, method, quotas, shortfall)
    return cid


def write_card(cfg, cid, task, slot, method, quotas, shortfall):
    raw_p = Path(cfg["cache_dir"]) / "raw" / f"{cid}.jsonl"
    calls = [json.loads(l) for l in open(raw_p) if l.strip()] if raw_p.exists() else []
    agg = {}
    for c in calls:
        for k, v in c["stats"].items():
            agg[k] = agg.get(k, 0) + v
    df = load_synth(cfg, cid)
    card = {
        "config_id": cid, "task": task, "generator_slot": slot, "generator": cfg["generators"][slot],
        "digest": None if df is None or df.empty else df["digest"].iloc[0], "method": method,
        "prompt_ids": sorted({c["prompt_id"] for c in calls}), "temperature": cfg["temperature"],
        "top_p": cfg["top_p"], "items_per_call": cfg["items_per_call"], "quota_per_class": quotas,
        "items_per_class": {} if df is None else df["label"].value_counts().sort_index().to_dict(),
        "shortfall": shortfall, "calls": len(calls), "retries": sum(c["attempts"] - 1 for c in calls),
        "parse_stats": agg, "mean_latency_s": round(float(np.mean([c["latency"] for c in calls])), 2) if calls else None,
        "mock": bool(cfg.get("mock")),
        "note": "SYNTHETIC TEXT generated by an LLM. Not real news or reviews.",
    }
    dump_json(card, synth_dir(cfg) / f"{cid}.card.json")
    return card
