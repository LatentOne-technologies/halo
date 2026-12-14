"""Search a small grid DSL on pinned ARC training tasks and verify its outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from nsc.arc.leakage import audit_records
from nsc.arc.provenance import ARC_COMMIT, checkout_commit
from nsc.arc.splits import SPLIT_PUBLIC_EVAL, SPLIT_TRAIN, balance

Grid = tuple[tuple[int, ...], ...]
Pair = tuple[Grid, Grid]
VERSION = "public-grid-beam-v1"


@dataclass(frozen=True)
class Op:
    name: str
    factor: int = 1
    palette: tuple[tuple[int, int], ...] = ()

    def apply(self, grid: Grid) -> Grid | None:
        match self.name:
            case "rotate90":
                return tuple(zip(*grid[::-1], strict=True))
            case "rotate180":
                return tuple(row[::-1] for row in grid[::-1])
            case "rotate270":
                return tuple(zip(*(row[::-1] for row in grid), strict=True))
            case "reflect_h":
                return grid[::-1]
            case "reflect_v":
                return tuple(row[::-1] for row in grid)
            case "transpose":
                return tuple(zip(*grid, strict=True))
            case "crop_nonzero":
                occupied = [(r, c) for r, row in enumerate(grid) for c, cell in enumerate(row) if cell]
                if not occupied:
                    return None
                rows, cols = zip(*occupied, strict=True)
                return tuple(row[min(cols):max(cols) + 1] for row in grid[min(rows):max(rows) + 1])
            case "scale" | "tile":
                if self.factor * max(len(grid), len(grid[0])) > 30:
                    return None
                if self.name == "tile":
                    return tuple(row * self.factor for row in grid) * self.factor
                return tuple(
                    tuple(cell for cell in row for _ in range(self.factor))
                    for row in grid for _ in range(self.factor)
                )
            case "recolor":
                lookup = dict(self.palette)
                return tuple(tuple(lookup.get(cell, cell) for cell in row) for row in grid)
            case _:
                raise ValueError(f"Unknown operation {self.name}")

    def record(self) -> dict:
        return {"op": self.name, "factor": self.factor, "palette": self.palette}


Program = tuple[Op, ...]
OPERATIONS = tuple(Op(name) for name in (
    "rotate90", "rotate180", "rotate270", "reflect_h", "reflect_v", "transpose", "crop_nonzero",
)) + tuple(Op(name, factor) for name in ("scale", "tile") for factor in (2, 3))


def grid(value: list) -> Grid:
    if not 1 <= len(value) <= 30 or not 1 <= len(value[0]) <= 30:
        raise ValueError("Grid dimensions are outside ARC limits")
    for row in value:
        if len(row) != len(value[0]) or any(type(cell) is not int or not 0 <= cell <= 9 for cell in row):
            raise ValueError("Expected a rectangular ARC grid")
    return tuple(tuple(row) for row in value)


def shape(value: Grid) -> tuple[int, int]:
    return len(value), len(value[0])


def fit_palette(states: tuple[Grid, ...], targets: tuple[Grid, ...]) -> Op | None:
    palette: dict[int, int] = {}
    for incoming, outgoing in zip(states, targets, strict=True):
        if shape(incoming) != shape(outgoing):
            return None
        for in_row, out_row in zip(incoming, outgoing, strict=True):
            for source, target in zip(in_row, out_row, strict=True):
                if palette.setdefault(source, target) != target:
                    return None
    edits = tuple(sorted((a, b) for a, b in palette.items() if a != b))
    return Op("recolor", palette=edits) if edits else None


def execute(program: Program, value: Grid) -> list[Grid] | None:
    states = []
    for operation in program:
        updated = operation.apply(value)
        if updated is None:
            return None
        states.append(updated)
        value = updated
    return states


def verified_traces(program: Program, pairs: list[Pair]) -> list[list[Grid]] | None:
    traces = []
    for incoming, outgoing in pairs:
        states = execute(program, incoming)
        if not states or states[-1] != outgoing:
            return None
        traces.append(states)
    return traces


def score(states: tuple[Grid, ...], targets: tuple[Grid, ...]) -> tuple[int, float]:
    matching_shapes = 0
    pixel_match = 0.0
    for incoming, outgoing in zip(states, targets, strict=True):
        if shape(incoming) == shape(outgoing):
            matching_shapes += 1
            matches = sum(a == b for x, y in zip(incoming, outgoing, strict=True)
                          for a, b in zip(x, y, strict=True))
            pixel_match += matches / (len(outgoing) * len(outgoing[0]))
    return matching_shapes, pixel_match


def search(visible: list[Pair], depth: int, width: int) -> tuple[list[Program], int]:
    inputs, targets = tuple(zip(*visible, strict=True))
    frontier: list[tuple[Program, tuple[Grid, ...]]] = [((), inputs)]
    candidates: dict[Program, None] = {}
    executions = 0
    for _ in range(depth):
        next_states = []
        for program, states in frontier:
            palette = fit_palette(states, targets)
            for operation in (*OPERATIONS, palette) if palette else OPERATIONS:
                attempts = [operation.apply(state) for state in states]
                executions += len(states)
                if any(state is None for state in attempts):
                    continue
                transformed = tuple(state for state in attempts if state is not None)
                if transformed == states:
                    continue
                next_program = (*program, operation)
                if transformed == targets:
                    candidates[next_program] = None
                else:
                    next_states.append((score(transformed, targets), next_program, transformed))
        next_states.sort(key=lambda entry: entry[0], reverse=True)
        frontier = [(program, states) for _, program, states in next_states[:width]]
        if not frontier:
            break
    return list(candidates), executions


def task_records(records: list[dict]) -> Iterator[dict]:
    audit_records(records)
    expected, _ = balance(row["task_id"] for row in records if row["split"] != SPLIT_PUBLIC_EVAL)
    for row in records:
        if row["split"] != SPLIT_PUBLIC_EVAL and expected[row["task_id"]] != row["split"]:
            raise ValueError(f"Manifest split changed for {row['task_id']}")
        if row["split"] == SPLIT_TRAIN:
            task_id = row["task_id"]
            if len(task_id) != 8 or any(c not in "0123456789abcdef" for c in task_id):
                raise ValueError(f"Invalid task ID {task_id!r}")
            yield row


def cache_task(task: dict, depth: int, width: int) -> dict:
    demos, answers = (
        [(grid(pair["input"]), grid(pair["output"])) for pair in task[key]]
        for key in ("train", "test")
    )
    visible = demos[:-1] if len(demos) >= 3 else demos
    selection = demos[len(visible):]
    candidates, executions = search(visible, depth, width)
    selected = [program for program in candidates if not selection or verified_traces(program, selection)]
    # Select by visible demonstrations and the separate selection slice.
    # Scored answers can reject nominated programs but cannot nominate new ones.
    minimum = min(map(len, selected), default=0)
    nominees = [program for program in selected if len(program) == minimum]
    verified = []
    for program in nominees:
        traces = verified_traces(program, answers)
        if traces is not None:
            verified.append({"program": [op.record() for op in program], "answer_traces": traces})
    return {
        "visible_demos": len(visible),
        "selection_demos": len(selection),
        "executions": executions,
        "visible_exact_candidates": len(candidates),
        "selection_exact_candidates": len(selected),
        "nominated_shortest": len(nominees),
        "verified": verified[:4],
        "verified_count": len(verified),
        "unique_nominee_verified": len(nominees) == len(verified) == 1,
    }


def build_cache(arc_root: Path, manifest: Path, out: Path, depth: int, width: int) -> dict:
    if checkout_commit(arc_root) != ARC_COMMIT:
        raise ValueError(f"Expected ARC checkpoint {ARC_COMMIT}")
    raw_manifest = manifest.read_bytes()
    records = list(task_records([json.loads(line) for line in raw_manifest.splitlines()]))
    counts: Counter = Counter()
    out.mkdir(parents=True, exist_ok=False)
    source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (out / "coverage.jsonl").open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda entry: entry["task_id"]):
            task_id = record["task_id"]
            raw = (arc_root / "data" / "training" / f"{task_id}.json").read_bytes()
            if record["source_commit"] != ARC_COMMIT or hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"Training task {task_id} differs from pinned provenance")
            result = cache_task(json.loads(raw), depth, width)
            counts["tasks"] += 1
            counts["visible_exact"] += bool(result["visible_exact_candidates"])
            counts["selection_exact"] += bool(result["selection_exact_candidates"])
            counts["test_verified"] += bool(result["verified_count"])
            counts["unique_nominee_verified"] += result["unique_nominee_verified"]
            counts["executions"] += result["executions"]
            handle.write(json.dumps({
                "task_id": task_id, "split": SPLIT_TRAIN, "source_sha256": record["sha256"], **result,
            }, separators=(",", ":")) + "\n")
    summary = {
        "teacher": VERSION, "source_sha256": source_digest,
        "provenance_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "arc_commit": ARC_COMMIT, "split": SPLIT_TRAIN, "max_depth": depth, "beam_width": width,
        **counts,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--width", type=int, default=16)
    args = parser.parse_args()
    if not (1 <= args.depth <= 6 and 1 <= args.width <= 32):
        parser.error("Expected 1–6 operations and a beam of 1–32 programs")
    print(json.dumps(build_cache(args.arc_root, args.manifest, args.out, args.depth, args.width), indent=2))


if __name__ == "__main__":
    main()
