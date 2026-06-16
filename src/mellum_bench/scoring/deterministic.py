"""Deterministic scorers; PURE (no I/O, no clock, no model). Input: model output text + a task's
SuccessSpec -> a pass/fail Score. These are the CI gate (ARCHITECTURE.md §4-§6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import SuccessSpec

# Common prose/markdown tokens to ignore when extracting identifier-like names.
_STOP = {
    "the", "are", "here", "and", "or", "is", "a", "an", "of", "in", "to", "for", "with", "list",
    "exported", "function", "functions", "class", "classes", "name", "names", "file", "files",
    "identifier", "identifiers", "output", "following", "below", "these", "their", "each", "from",
    "import", "imports", "module", "symbol", "symbols", "line", "lines", "per", "nothing", "else",
}

_IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")


@dataclass
class Score:
    passed: bool
    detail: str


def normalize_answer(text: str) -> str:
    """Extract the substantive answer from raw model output: strip reasoning blocks, then return the
    last <answer>...</answer> region if present (else the cleaned text). Pure. Lets the Thinking
    variant reason freely without failing substance checks (v2).
    """
    t = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"<reasoning>.*?</reasoning>", " ", t, flags=re.IGNORECASE | re.DOTALL)
    answers = re.findall(r"<answer>(.*?)</answer>", t, flags=re.IGNORECASE | re.DOTALL)
    if answers:
        return answers[-1].strip()
    # No closing tag: drop a bracketed "[Start thinking] ... [End thinking]" segment if delimited.
    t = re.sub(
        r"\[start thinking\].*?\[(?:end|stop) thinking\]",
        " ",
        t,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return t.strip()


def _non_empty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _contains_word(haystack: str, needle: str) -> bool:
    """Whole-word, case-insensitive presence of `needle` in `haystack`."""
    esc = re.escape(needle)
    return re.search(
        rf"(^|[^A-Za-z0-9_$]){esc}([^A-Za-z0-9_$]|$)", haystack, flags=re.IGNORECASE
    ) is not None


def _score_set_equals(text: str, golden: list[str]) -> Score:
    # Identifier tokens in the output, minus stopwords/markdown noise.
    tokens = [t for t in _IDENT.findall(text) if t.lower() not in _STOP]
    found = set(tokens)
    want = set(golden)
    missing = [g for g in golden if g not in found]
    extra = [f for f in found if f not in want]
    passed = not missing and not extra
    detail = (
        f"all {len(golden)} identifiers matched exactly"
        if passed
        else f"missing=[{', '.join(missing)}] extra=[{', '.join(extra)}]"
    )
    return Score(passed, detail)


def _score_set_subset(text: str, golden: list[str]) -> Score:
    # All golden identifiers must appear; extra tokens are tolerated (Thinking model may add prose).
    found = set(_IDENT.findall(text))
    missing = [g for g in golden if g not in found]
    return Score(
        not missing,
        f"all {len(golden)} identifiers present" if not missing else f"missing=[{', '.join(missing)}]",
    )


def _score_keywords_all(text: str, required: list[str], max_lines: int | None) -> Score:
    lines = _non_empty_lines(text)
    over_limit = max_lines is not None and len(lines) > max_lines
    lower = text.lower()
    missing = [kw for kw in required if kw.lower() not in lower]
    passed = not missing and not over_limit
    parts: list[str] = []
    if missing:
        parts.append(f"missing=[{', '.join(missing)}]")
    if over_limit:
        parts.append(f"too many lines: {len(lines)} > {max_lines}")
    return Score(passed, f"all {len(required)} keywords present" if passed else "; ".join(parts))


def _score_pairs_all(text: str, required) -> Score:
    lines = _non_empty_lines(text)
    failed = [
        p for p in required
        if not any(p.file in line and _contains_word(line, p.symbol) for line in lines)
    ]
    passed = not failed
    detail = (
        f"all {len(required)} file->symbol pairs present"
        if passed
        else f"unmatched=[{', '.join(f'{p.file}:{p.symbol}' for p in failed)}]"
    )
    return Score(passed, detail)


def _score_value_and_source(text: str, value: str, source_keyword: str) -> Score:
    has_value = _contains_word(text, value)
    has_source = source_keyword.lower() in text.lower()
    passed = has_value and has_source
    miss: list[str] = []
    if not has_value:
        miss.append(f'value "{value}"')
    if not has_source:
        miss.append(f'source "{source_keyword}"')
    return Score(passed, "value + source cited" if passed else f"missing {' and '.join(miss)}")


def score_deterministic(text: str, spec: SuccessSpec) -> Score:
    """Score model output against a task's success spec. Normalises (strips reasoning, extracts the
    <answer> region) first, then applies the substance check. Pure and total.
    """
    ans = normalize_answer(text)
    if spec.type == "set_equals":
        return _score_set_equals(ans, spec.golden)
    if spec.type == "set_subset":
        return _score_set_subset(ans, spec.golden)
    if spec.type == "keywords_all":
        return _score_keywords_all(ans, spec.required, spec.max_lines)
    if spec.type == "pairs_all":
        return _score_pairs_all(ans, spec.required)
    if spec.type == "value_and_source":
        return _score_value_and_source(ans, spec.value, spec.source_keyword)
    raise ValueError(f"unknown success spec type: {spec.type}")  # pragma: no cover
