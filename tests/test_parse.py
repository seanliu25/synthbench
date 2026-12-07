"""Messy outputs of the kind 1-4B models actually produce. The parser must survive all of them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sb.parse import parse_items, parse_topics  # noqa: E402
from sb.prompts import parse_label  # noqa: E402

AG = "ag_news"
SST = "sst2"
GOOD_AG = "The central bank raised interest rates again on Tuesday as inflation stayed high."

FIXTURES = [
    # (raw, task, expected_kept_count, must_contain)
    ("Here are 5 examples:\n1. " + GOOD_AG + "\n2. Stocks fell sharply in early trading after weak retail sales data was released.",
     AG, 2, GOOD_AG),
    ("<think>Okay the user wants news. Let me think about business.</think>\n- " + GOOD_AG, AG, 1, GOOD_AG),
    ("<think>unclosed reasoning that never ends " + GOOD_AG, AG, 0, None),
    ('"' + GOOD_AG + '"\n“Shares of the chipmaker jumped after it beat quarterly profit forecasts.”', AG, 2, GOOD_AG),
    (GOOD_AG + " (Label: Business)\nCategory: Business", AG, 1, GOOD_AG),
    ("**Item 1:** " + GOOD_AG, AG, 1, GOOD_AG),
    ("Sure! Here you go.\n" + GOOD_AG + "\n" + GOOD_AG + "\nI hope these examples help!", AG, 1, GOOD_AG),
    ("Business:\n" + GOOD_AG + "\nToo short.", AG, 1, GOOD_AG),
    ("1) a tedious , lifeless mess of a movie .\n2) i could not wait for it to end .\n3) bad", SST, 2,
     "a tedious , lifeless mess of a movie ."),
    ("Sentence 1: the performances are warm and the script is genuinely funny .\nSentiment: positive", SST, 1,
     "the performances are warm and the script is genuinely funny ."),
    ("", AG, 0, None),
]


def test_fixtures():
    for raw, task, n, must in FIXTURES:
        items, stats = parse_items(raw, task)
        assert len(items) == n, (raw, items, stats)
        if must:
            assert must in items, (raw, items)


def test_prompt_echo_dropped():
    prompt = "Real examples:\n- " + GOOD_AG
    items, stats = parse_items(GOOD_AG, AG, prompt_text=prompt)
    assert items == [] and stats["echo"] == 1


def test_topics():
    raw = "Here are 3 sub-topics:\n1. Interest rates\n2. Mergers and acquisitions\n- Retail earnings."
    assert parse_topics(raw, 10) == ["Interest rates", "Mergers and acquisitions", "Retail earnings"]


def test_parse_label():
    assert parse_label(AG, "Sports") == 1
    assert parse_label(AG, "The answer is: science and technology.") == 3
    assert parse_label(AG, "world") == 0
    assert parse_label(SST, "Positive") == 1
    assert parse_label(SST, "<think>maybe positive</think> negative") == 0
    assert parse_label(SST, "I cannot tell") is None
