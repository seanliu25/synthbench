"""Turn raw small-model output into clean items. This is the most failure-prone step,
so every rule is explicit and unit-tested (tests/test_parse.py)."""
import re

from .data import TASKS

_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
_PREFIX = re.compile(r"^\s*(?:[-*•>]+|\(?\d{1,2}[.):]|\#+|(?:item|example|sentence|snippet)\s*\d*\s*[:.)-])\s*", re.I)
_LABEL_TAIL = re.compile(r"\s*[\(\[]?\s*(?:label|category|sentiment|topic)\s*[:=][^)\]]*[\)\]]?\s*$", re.I)
_LABEL_LINE = re.compile(r"^\s*(?:label|category|sentiment|topic|class)\s*[:=]", re.I)
_META = re.compile(r"(^\s*(?:sure|certainly|okay|ok|of course|i hope|note|let me|i've|i have)\b)"
                   r"|\b(?:here are|here is|here's|as requested|let me know|examples|output:)", re.I)
_QUOTES = "\"'“”‘’`"


def _ngrams(words, n=8):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def parse_items(raw, task, prompt_text=""):
    """Returns (items, stats). stats counts why lines were dropped."""
    t = TASKS[task]
    stats = {"lines": 0, "kept": 0, "meta": 0, "label_line": 0, "length": 0, "echo": 0, "dup": 0}
    text = _THINK.sub("", raw or "")
    prompt_grams = _ngrams(prompt_text.lower().split())
    seen, items = set(), []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        stats["lines"] += 1
        if _LABEL_LINE.match(line):
            stats["label_line"] += 1
            continue
        line = line.replace("**", "").replace("__", "").strip()  # markdown bold
        line = _PREFIX.sub("", line, count=1).strip()
        line = _LABEL_TAIL.sub("", line).strip()
        line = line.strip(_QUOTES).strip()
        if not line or line.endswith(":") or _META.search(line):
            stats["meta"] += 1
            continue
        n = len(line.split())
        if n < t["min_words"] or n > t["max_words"]:
            stats["length"] += 1
            continue
        if prompt_grams and (_ngrams(line.lower().split()) & prompt_grams):
            stats["echo"] += 1
            continue
        key = line.lower()
        if key in seen:
            stats["dup"] += 1
            continue
        seen.add(key)
        items.append(line)
    stats["kept"] = len(items)
    return items, stats


def parse_topics(raw, n):
    out = []
    for line in _THINK.sub("", raw or "").splitlines():
        line = _PREFIX.sub("", line.strip(), count=1).strip().strip(_QUOTES).rstrip(".")
        if line and not _META.search(line) and not line.endswith(":") and len(line.split()) <= 12:
            out.append(line)
    return list(dict.fromkeys(out))[:n]
