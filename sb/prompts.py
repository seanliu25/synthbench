"""All prompts in one place. Every prompt has an id so outputs can be traced back to it.

The four generation methods share ONE skeleton; they differ only in the optional
topic line and the optional examples block (plan §4, Q2 confound control).
"""
from .data import TASKS

PROMPT_VERSION = "v1"

GEN_SYSTEM = ("You write realistic, varied training data for a text classifier. "
              "You output only the requested lines, nothing else.")

GEN_TEMPLATE = """Task: {task_desc}.
Write {n} new, different {item_desc} that clearly belong to the category "{label_name}".{topic_line}{examples_block}
Rules: one item per line; no numbering, bullets or quotes; do not mention the category name; do not explain.
Output exactly {n} lines."""

TOPIC_TEMPLATE = """List {n} distinct sub-topics that {item_desc} in the category "{label_name}" could be about.
One short sub-topic per line, no numbering, no explanation."""

CLASSIFY_TEMPLATE = """Classify the text into exactly one of: {cats}.
Answer with the category name only.
{examples}Text: {text}
Category:"""


def gen_prompt(task, label, n, topic=None, examples=None, era=None):
    t = TASKS[task]
    name = t["prompt_names"][label]
    if task == "sst2":
        name = f"{name} movie review"
    topic_line = f"\nEach item should be about: {topic}." if topic else ""
    if era:  # exploratory E1: only this sentence differs from the few-shot prompt
        topic_line += f"\nWrite them as news from around {era}, matching the time period of the examples."
    ex_block = ""
    if examples:
        ex_block = ("\nReal examples from this category, for style only (do not copy them):\n"
                    + "\n".join(f"- {e}" for e in examples))
    user = GEN_TEMPLATE.format(task_desc=t["task_desc"], n=n, item_desc=t["item_desc"],
                               label_name=name, topic_line=topic_line, examples_block=ex_block)
    pid = f"gen_{PROMPT_VERSION}_{'topic' if topic else 'notopic'}_{'ex' if examples else 'noex'}{'_era' if era else ''}"
    return GEN_SYSTEM, user, pid


def topic_prompt(task, label, n):
    t = TASKS[task]
    name = t["prompt_names"][label] + (" movie review" if task == "sst2" else "")
    return GEN_SYSTEM, TOPIC_TEMPLATE.format(n=n, item_desc=t["item_desc"], label_name=name), f"topics_{PROMPT_VERSION}"


def classify_prompt(task, text, shots=None):
    names = TASKS[task]["prompt_names"]
    ex = ""
    if shots:
        ex = "".join(f"Text: {s}\nCategory: {names[y]}\n\n" for s, y in shots)
    return CLASSIFY_TEMPLATE.format(cats=", ".join(names), examples=ex, text=text)


def parse_label(task, answer):
    """First category name mentioned in the answer (case-insensitive); None if none."""
    a = answer.lower()
    a = a.split("</think>")[-1]
    names = TASKS[task]["prompt_names"]
    best = None
    for y, n in enumerate(names):
        i = a.find(n.lower())
        if i >= 0 and (best is None or i < best[0]):
            best = (i, y)
    if best is None and task == "ag_news":  # common short forms
        for y, alt in enumerate(["world", "sport", "business", "science"]):
            i = a.find(alt)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, y)
    return None if best is None else best[1]
