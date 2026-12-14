"""Generate ARC-style tasks whose operations update a shared grid state."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from nsc.arc.procedural import ANCHORS, compact_json

VERSION = "interacting-programs-v2"
SPLIT_LENGTHS = {"synthetic_train": (2, 3, 4), "synthetic_dev": (2, 3, 4),
                 "composition_ood": (2, 3, 4), "depth_ood": (5, 6)}
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
HOLDOUT_PAIR = (0, 1)
CUE = 7
CURSOR = 9


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def grid_of(state: bytes, width: int) -> list[list[int]]:
    return [list(state[i:i + width]) for i in range(0, len(state), width)]


@lru_cache
def destinations(height: int, width: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple((1 + (row + dr) % (height - 1)) * width + (col + dc) % width
              for row in range(height - 1) for col in range(width))
        for dr, dc in MOVES
    )


def execute(sequence: tuple[int, ...], guard: bool, initial: bytes, width: int) -> tuple[bytes, ...]:
    board = bytearray(initial)
    location = board.index(CURSOR)
    steps = destinations(len(board) // width, width)
    states = []
    for index, move in enumerate(sequence):
        if index or not guard or board[0] != CUE:
            target = steps[move][location - width]
            board[location] = (board[target] + move) % 5 + 1
            board[target] = CURSOR
            location = target
        states.append(bytes(board))
    return tuple(states)


@lru_cache
def by_displacement(length: int) -> dict[tuple[int, int], tuple[tuple[int, ...], ...]]:
    groups = defaultdict(list)
    for seq in itertools.product(range(len(MOVES)), repeat=length):
        groups[tuple(sum(MOVES[move][axis] for move in seq) for axis in range(2))].append(seq)
    return {key: tuple(sequences) for key, sequences in groups.items()}


def infer_candidates(demos: list[tuple[bytes, bytes]], width: int, length: int):
    # The generator guarantees a non-cue demonstration. Every hypothesis acts on it.
    first, expected = next(pair for pair in demos if pair[0][0] != CUE)
    height = len(first) // width
    start, end = first.index(CURSOR), expected.index(CURSOR)
    dr, dc = end // width - start // width, end % width - start % width
    for (row, col), sequences in by_displacement(length).items():
        if (row - dr) % (height - 1) or (col - dc) % width:
            continue
        for seq in sequences:
            if execute(seq, False, first, width)[-1] != expected:
                continue
            for guard in (False, True):
                if all(execute(seq, guard, board, width)[-1] == output for board, output in demos):
                    yield seq, guard


def family_split(sequence: tuple[int, ...]) -> str:
    if len(sequence) >= 5:
        return "depth_ood"
    if HOLDOUT_PAIR in zip(sequence, sequence[1:]):
        return "composition_ood"
    return "synthetic_dev" if int(digest(bytes(sequence))[:8], 16) % 5 == 0 else "synthetic_train"


def sample_input(rng: random.Random, height: int, width: int, cue: int) -> bytes:
    board = bytearray([cue, *([0] * (width - 1)),
                       *(rng.randint(1, 5) for _ in range((height - 1) * width))])
    board[rng.randrange(width, len(board))] = CURSOR
    return bytes(board)


def build_example(rng: random.Random, split: str, sequence: tuple[int, ...], guard: bool):
    height, width = rng.randint(5, 8), rng.randint(5, 8)
    inputs = [sample_input(rng, height, width, cue) for cue in (0, 0, CUE, CUE, CUE, 0, CUE)]
    if len(set(inputs)) != len(inputs):
        return None
    visible = [(board, execute(sequence, guard, board, width)[-1]) for board in inputs[:4]]
    if list(infer_candidates(visible, width, len(sequence))) != [(sequence, guard)]:
        return None
    # A shorter program or an adjacent reordering must have observable consequences.
    if any(next(infer_candidates(visible, width, length), None) is not None
           for length in range(1, len(sequence))):
        return None
    for index, (left, right) in enumerate(zip(sequence, sequence[1:])):
        if left == right:
            continue
        swapped = (*sequence[:index], right, left, *sequence[index + 2:])
        if all(execute(swapped, guard, board, width)[-1] == output for board, output in visible):
            return None

    test_input = inputs[4]
    trace = execute(sequence, guard, test_input, width)
    alternate = execute(sequence, not guard, test_input, width)[-1]
    if alternate == trace[-1] or trace[-1] == test_input:
        return None
    selection = [(grid_of(board, width), grid_of(execute(sequence, guard, board, width)[-1], width))
                 for board in inputs[5:]]
    milestones = [(len(trace) * part + 2) // 3 - 1 for part in (1, 2, 3)]
    demos = "\n".join(f"Input: {compact_json(grid_of(board, width))}\nOutput: {compact_json(grid_of(output, width))}"
                      for board, output in visible)
    anchors = " ".join(f"<{name}_ANCHOR>" for name in ANCHORS)
    test_text = compact_json(grid_of(test_input, width))
    prompt = ("Infer the transformation from the examples. Return only the output grid as a JSON array.\n"
              f"<VISIBLE>\n{demos}\n</VISIBLE>\n<TEST_INPUT>\n{test_text}\n</TEST_INPUT>\n{anchors}")
    # Use one support for both progressive and terminal objectives.
    edited = bytes(any(state[i] != cell for state in trace) for i, cell in enumerate(test_input))
    candidates = [False, True]
    rng.shuffle(candidates)
    return {
        "task_id": "interacting:" + digest(prompt.encode()),
        "family": "".join(map(str, sequence)),
        "split": split, "rung": "guarded" if guard else "unguarded",
        "program_length": len(sequence), "board_shape": [height, width],
        "messages": [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": compact_json(grid_of(trace[-1], width))}],
        "moves": sequence, "guard": guard, "input_fingerprints": [digest(board) for board in inputs],
        "trace": [grid_of(state, width) for state in trace],
        "supervision": [{"state": grid_of(trace[i], width)} for i in milestones],
        "milestone_steps": [i + 1 for i in milestones], "edit_support": grid_of(edited, width),
        "selection": selection, "candidate_guards": candidates, "positive_index": candidates.index(guard),
        "alternate_output": grid_of(alternate, width),
    }


def build(output: Path, seed: int, train_rows: int, held_out_rows: int) -> dict:
    if min(train_rows, held_out_rows) < 2 or train_rows % 2 or held_out_rows % 2:
        raise ValueError("Both split sizes must be positive multiples of two")
    rng = random.Random(seed)
    output.mkdir(parents=True)
    inputs_seen = set()
    manifest = {"version": VERSION, "seed": seed, "source_sha256": digest(Path(__file__).read_bytes()),
                "splits": {}}
    for split, lengths in SPLIT_LENGTHS.items():
        families = {length: [seq for seq in itertools.product(range(len(MOVES)), repeat=length)
                             if family_split(seq) == split and len(set(seq)) > 1] for length in lengths}
        lengths = tuple(length for length in lengths if families[length])
        size = train_rows if split == "synthetic_train" else held_out_rows
        counts, by_length = Counter(), Counter()
        split_families = set()
        attempts = 0
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as out:
            for index in range(size):
                length = lengths[index // 2 % len(lengths)]
                guard = bool(index % 2)
                for _ in range(300):
                    attempts += 1
                    seq = rng.choice(families[length])
                    row = build_example(rng, split, seq, guard)
                    if row is not None and not inputs_seen.intersection(row["input_fingerprints"]):
                        break
                else:
                    raise RuntimeError(f"Could not verify {split} row {index}")
                inputs_seen.update(row["input_fingerprints"])
                split_families.add(row["family"])
                counts[row["rung"]] += 1
                by_length[length] += 1
                out.write(compact_json(row) + "\n")
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest["splits"][split] = {"accepted": dict(counts), "by_length": dict(by_length),
                                     "families": len(split_families), "attempts": attempts, "sha256": checksum}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--train-rows", type=int, default=12000)
    parser.add_argument("--held-out-rows", type=int, default=600)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.seed, args.train_rows, args.held_out_rows), indent=2))


if __name__ == "__main__":
    main()
