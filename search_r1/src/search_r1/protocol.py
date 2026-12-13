"""Protocol tags and text rendering at the environment boundary.

Structured Hits stay internal. The model-facing observation is always a
string wrapped in <information>...</information>, matching Search-R1's
Doc k(Title: ...) passage format.
"""

from __future__ import annotations

import re

from .retrieve import Hit

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
SEARCH_OPEN, SEARCH_CLOSE = "<search>", "</search>"
INFO_OPEN, INFO_CLOSE = "<information>", "</information>"
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"

_SEARCH_RE = re.compile(
    rf"{re.escape(SEARCH_OPEN)}\s*(.*?)\s*{re.escape(SEARCH_CLOSE)}",
    re.DOTALL,
)
_ANSWER_RE = re.compile(
    rf"{re.escape(ANSWER_OPEN)}\s*(.*?)\s*{re.escape(ANSWER_CLOSE)}",
    re.DOTALL,
)


def make_prompt(question: str) -> str:
    question = question.strip()
    if question and question[-1] != "?":
        question += "?"
    return (
        "Answer the given question. "
        "You must conduct reasoning inside <think> and </think> first every time you get new information. "
        "After reasoning, if you find you lack some knowledge, you can call a search engine by "
        "<search> query </search> and it will return the top searched results between "
        "<information> and </information>. "
        "You can search as many times as you want. "
        "If you find no further external knowledge needed, you can directly provide the answer inside "
        "<answer> and </answer>, without detailed illustrations. "
        f"For example, <answer> Beijing </answer>. Question: {question}\n"
    )


def extract_search_query(text: str) -> str | None:
    matches = _SEARCH_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def extract_answer(text: str) -> str | None:
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def render_hits(hits: list[Hit]) -> str:
    """Render retrieval Hits into an <information> block.

    score is intentionally omitted — the policy sees evidence text only.
    Empty hit lists still produce an environment span so the transcript
    records that a search happened and returned nothing.
    """
    if not hits:
        body = "No results."
    else:
        lines = []
        for i, hit in enumerate(hits, start=1):
            lines.append(f"Doc {i}(Title: {hit.title}) {hit.text}")
        body = "\n".join(lines)
    return f"{INFO_OPEN}\n{body}\n{INFO_CLOSE}"
