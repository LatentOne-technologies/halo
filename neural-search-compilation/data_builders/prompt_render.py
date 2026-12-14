"""Parse and re-render the project's answer-only ARC prompts."""

from __future__ import annotations

import json
import re
from typing import Any

VISIBLE_RE = re.compile(
    r"Infer the grid transformation from the examples\. Return only the output grid as a JSON array\.\n"
    r"<VISIBLE>\n(?P<visible>.*?)\n</VISIBLE>\n"
    r"<TEST_INPUT>\n(?P<test>.*?)\n</TEST_INPUT>\s*\Z",
    re.DOTALL,
)


def compact_json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _parse_pairs(visible: str) -> list[dict]:
    lines = visible.splitlines()
    demos: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("Input: "):
            raise ValueError(f"expected Input: at visible line {i}: {line[:80]!r}")
        inp = json.loads(line[len("Input: ") :])
        i += 1
        if i >= len(lines) or not lines[i].startswith("Output: "):
            raise ValueError("expected Output: after Input:")
        out = json.loads(lines[i][len("Output: ") :])
        demos.append({"input": inp, "output": out})
        i += 1
    if not demos:
        raise ValueError("no demonstration pairs in prompt")
    return demos


def parse_prompt(content: str) -> dict[str, Any]:
    match = VISIBLE_RE.match(content)
    if not match:
        raise ValueError("prompt does not match the pinned answer-only template")
    demos = _parse_pairs(match.group("visible"))
    test_input = json.loads(match.group("test"))
    return {"train": demos, "test_input": test_input}


def render_prompt(train: list[dict], test_input: list[list[int]]) -> str:
    demonstrations = "\n".join(
        f"Input: {compact_json(example['input'])}\nOutput: {compact_json(example['output'])}"
        for example in train
    )
    return (
        "Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n"
        f"<VISIBLE>\n{demonstrations}\n</VISIBLE>\n"
        f"<TEST_INPUT>\n{compact_json(test_input)}\n</TEST_INPUT>"
    )


def parse_grid(text: str) -> list[list[int]] | None:
    try:
        grid = json.loads(text)
    except (ValueError, RecursionError, TypeError):
        return None
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
        return None
    if any(not isinstance(row, list) for row in grid):
        return None
    width = len(grid[0])
    if not 1 <= width <= 30 or any(len(row) != width for row in grid):
        return None
    if any(type(cell) is not int or not 0 <= cell <= 9 for row in grid for cell in row):
        return None
    return grid
