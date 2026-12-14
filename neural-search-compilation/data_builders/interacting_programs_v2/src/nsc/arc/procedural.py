"""Generate and verify a small procedural curriculum of transformations on grid panels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from nsc.arc.answer_only import compact_json
from nsc.arc.teacher import Grid, Op

VERSION = "panel-programs-v1"
TRANSFORMS = ("rotate90", "rotate180", "rotate270", "reflect_h", "reflect_v", "transpose")
ANCHORS = ("TASK", *(f"PROGRAM_{i}" for i in range(12)), *(f"STATE_{i}" for i in range(3)))
WIDTH = 4
BLOCK = 4
HELD_OUT_ADJACENCY = ("rotate90", "transpose")


@dataclass(frozen=True)
class Instruction:
    panel: int
    transform: str
    skip_color: int = 0


Program = tuple[Instruction, ...]


def origin(panel: int) -> tuple[int, int]:
    row, column = divmod(panel, WIDTH)
    return row * BLOCK, column * BLOCK


def cells(grid: Grid, panel: int) -> Grid:
    row, column = origin(panel)
    return tuple(line[column:column + 3] for line in grid[row:row + 3])


def run_instruction(grid: Grid, instruction: Instruction) -> Grid:
    row, column = origin(instruction.panel)
    if instruction.skip_color and grid[row + 3][column] == instruction.skip_color:
        return grid
    updated = Op(instruction.transform).apply(cells(grid, instruction.panel))
    assert updated is not None
    rows = list(grid)
    for index, panel_row in enumerate(updated, row):
        rows[index] = rows[index][:column] + panel_row + rows[index][column + 3:]
    return tuple(rows)


def trace(program: Program, grid: Grid) -> list[Grid]:
    states = []
    for instruction in program:
        grid = run_instruction(grid, instruction)
        states.append(grid)
    return states


def sample_grid(rng: random.Random, length: int, marker: int) -> Grid:
    rows = [[0] * (WIDTH * BLOCK) for _ in range((length + WIDTH - 1) // WIDTH * BLOCK)]
    for panel in range(length):
        row, column = origin(panel)
        while True:
            patch = tuple(tuple(rng.randrange(1, 6) for _ in range(3)) for _ in range(3))
            outcomes = {patch, *(Op(name).apply(patch) for name in TRANSFORMS)}
            if len(outcomes) == 1 + len(TRANSFORMS):
                break
        for index, values in enumerate(patch, row):
            rows[index][column:column + 3] = values
    rows[3][0] = marker
    return tuple(map(tuple, rows))


def family_split(sequence: tuple[str, ...]) -> tuple[str, str]:
    family = hashlib.sha256(compact_json(sequence).encode()).hexdigest()
    if len(sequence) > 12:
        return family, "depth_ood"
    if HELD_OUT_ADJACENCY in zip(sequence, sequence[1:]):
        return family, "composition_ood"
    return family, "synthetic_dev" if int(family[:8], 16) % 5 == 0 else "synthetic_train"


def search_visible(visible: list[tuple[Grid, Grid]], length: int, allow_guards: bool) -> list[Program]:
    choices = []
    for panel in range(length):
        candidates = [
            Instruction(panel, name, skip)
            for name in TRANSFORMS
            for skip in ((0, 6, 7) if panel == 0 and allow_guards else (0,))
        ]
        choices.append([
            op for op in candidates if all(
                cells(run_instruction(grid, op), panel) == cells(answer, panel) for grid, answer in visible
            )
        ])
    # Each statement touches a different panel. Exactness factors by panel.
    return list(itertools.product(*choices))


def exact(program: Program, pairs: list[tuple[Grid, Grid]]) -> int:
    return sum(trace(program, grid)[-1] == target for grid, target in pairs)


def program_fields(program: Program) -> list[dict]:
    return [asdict(instruction) for instruction in program]


def make_example(rng: random.Random, split: str, rung: str, length: int) -> tuple[dict | None, str]:
    sequence = tuple(rng.choice(TRANSFORMS) for _ in range(length))
    family, assigned = family_split(sequence)
    if split != assigned:
        return None, "other_family_split"
    markers = [0, 0, 0, 6 if rung == "C" else 0]
    visible_inputs = [sample_grid(rng, length, marker) for marker in markers]
    selection_inputs = [sample_grid(rng, length, marker) for marker in (6, 7)] if rung != "A" else []
    test_input = sample_grid(rng, length, 7 if rung != "A" else 0)
    if len({*visible_inputs, *selection_inputs, test_input}) != len(visible_inputs) + len(selection_inputs) + 1:
        return None, "duplicate_input"

    draw_program = tuple(Instruction(index, name) for index, name in enumerate(sequence))
    visible = [(grid, trace(draw_program, grid)[-1]) for grid in visible_inputs]
    selection = [(grid, trace(draw_program, grid)[-1]) for grid in selection_inputs]
    candidates = search_visible(visible, length, allow_guards=rung != "A")
    if not candidates:
        return None, "no_visible_candidate"
    scores = sorted(((exact(program, selection), program) for program in candidates), key=lambda row: row[0], reverse=True)
    winner_score, winner = scores[0]
    if winner_score != len(selection) or (len(scores) > 1 and scores[1][0] == winner_score):
        return None, "no_unique_selection_winner"
    winner_trace = trace(winner, test_input)
    if rung != "A":
        negatives = [program for _, program in scores[1:] if program[0].skip_color]
        if not any(trace(program, test_input)[-1] != winner_trace[-1] for program in negatives):
            return None, "no_answer_changing_distractor"
    if any(cells(grid, panel) == cells(answer, panel) for panel in range(length) for grid, answer in visible):
        return None, "removable_instruction"
    if any(sum(cell == 0 for row in answer for cell in row) > 0.9 * len(answer) * len(answer[0])
           for _, answer in visible):
        return None, "background_dominated"
    positions = [(len(winner_trace) * portion + 2) // 3 - 1 for portion in (1, 2, 3)]
    supervision: list[dict] = [
        {"state": winner_trace[position], "program": None, "diagnosis_color": None} for position in positions
    ]
    supervision[-1]["program"] = program_fields(winner)
    near_miss = None
    diagnosis = None
    if rung == "C":
        near_miss = (Instruction(0, winner[0].transform, 6), *winner[1:])
        failed = [index for index, pair in enumerate(visible) if exact(near_miss, [pair]) == 0]
        if len(failed) != 1 or exact(near_miss, selection) >= winner_score:
            return None, "no_one_argument_repair"
        diagnosis = {"feature": "color", "failed_demos": failed, "opcode": winner[0].transform,
                     "wrong_skip_color": 6, "repaired_skip_color": 0}
        supervision[0] = {"state": trace(near_miss, visible[failed[0]][0])[-1],
                          "program": program_fields(near_miss), "diagnosis_color": None}
        supervision[1] = {"state": None, "program": None, "diagnosis_color": diagnosis["wrong_skip_color"]}

    examples = "\n".join(f"Input: {compact_json(a)}\nOutput: {compact_json(b)}" for a, b in visible)
    anchor_text = " ".join(f"<{name}_ANCHOR>" for name in ANCHORS)
    prompt = (
        "Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n"
        f"<VISIBLE>\n{examples}\n</VISIBLE>\n<TEST_INPUT>\n{compact_json(test_input)}\n</TEST_INPUT>\n{anchor_text}"
    )
    return {
        "task_id": "panel:" + hashlib.sha256(prompt.encode()).hexdigest(),
        "family": family, "split": split, "rung": rung, "program_length": length,
        "messages": [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": compact_json(winner_trace[-1])}],
        "verified_program": program_fields(winner), "trace": winner_trace,
        "selection": selection, "visible_exact_candidates": [
            {"program": program_fields(program), "selection_exact": score} for score, program in scores
        ],
        "near_miss": program_fields(near_miss) if near_miss is not None else None,
        "diagnosis": diagnosis, "supervision": supervision,
    }, "accepted"


def build(output: Path, seed: int, train_rows: int, held_out_rows: int) -> dict:
    if train_rows % 10 or held_out_rows % 10 or min(train_rows, held_out_rows) <= 0:
        raise ValueError("Both row counts must be positive multiples of ten")
    rng = random.Random(seed)
    output.mkdir(parents=True, exist_ok=False)
    family_assignments: dict[str, str] = {}
    ids: set[str] = set()
    summary = {"version": VERSION, "seed": seed, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "splits": {}}
    for split, size in (("synthetic_train", train_rows), ("synthetic_dev", held_out_rows),
                        ("composition_ood", held_out_rows), ("depth_ood", held_out_rows)):
        quotas = (("A", "short", size // 5), ("B", "short", size // 5), ("B", "long", size // 5),
                  ("C", "short", size // 5), ("C", "long", size // 5))
        if split == "depth_ood":
            quotas = (("B", "depth", size // 2), ("C", "depth", size // 2))
        counts: Counter = Counter()
        rejected: Counter = Counter()
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for rung, band, target in quotas:
                limits = {"short": (2, 6), "long": (7, 12), "depth": (13, 14)}[band]
                for _ in range(target * 100):
                    if counts[f"{rung}:{band}"] == target:
                        break
                    row, reason = make_example(rng, split, rung, rng.randint(*limits))
                    if row is None:
                        rejected[reason] += 1
                        continue
                    if row["task_id"] in ids:
                        rejected["duplicate_task"] += 1
                        continue
                    if family_assignments.setdefault(row["family"], split) != split:
                        raise RuntimeError("Program family crossed splits")
                    ids.add(row["task_id"])
                    handle.write(compact_json(row) + "\n")
                    counts[f"{rung}:{band}"] += 1
                if counts[f"{rung}:{band}"] != target:
                    raise RuntimeError(f"Quota not met for {split} {rung} {band}")
        target_file = output / f"{split}.jsonl"
        summary["splits"][split] = {"accepted": dict(counts), "rejected": dict(rejected),
                                     "sha256": hashlib.sha256(target_file.read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--train-rows", type=int, default=2000)
    parser.add_argument("--held-out-rows", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.seed, args.train_rows, args.held_out_rows), indent=2))


if __name__ == "__main__":
    main()
