"""Render the pinned ARC training and development splits for a Halo smoke run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from nsc.arc.leakage import audit_records
from nsc.arc.provenance import ARC_COMMIT, checkout_commit
from nsc.arc.splits import SPLIT_DEV, SPLIT_TRAIN


def compact_json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def render_rows(task_id: str, task: dict):
    demonstrations = "\n".join(
        f"Input: {compact_json(example['input'])}\nOutput: {compact_json(example['output'])}"
        for example in task["train"]
    )
    for index, example in enumerate(task["test"]):
        prompt = (
            "Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n"
            f"<VISIBLE>\n{demonstrations}\n</VISIBLE>\n"
            f"<TEST_INPUT>\n{compact_json(example['input'])}\n</TEST_INPUT>"
        )
        yield {
            "task_id": task_id,
            "test_index": index,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": compact_json(example["output"])},
            ],
        }


def prepare_dataset(arc_root: Path, provenance: Path, output_dir: Path) -> dict[str, int]:
    if checkout_commit(arc_root) != ARC_COMMIT:
        raise ValueError(f"ARC checkout must be pinned to {ARC_COMMIT}")
    records = [json.loads(line) for line in provenance.read_text(encoding="utf-8").splitlines()]
    audit_records(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for source_split, output_split in ((SPLIT_TRAIN, "train"), (SPLIT_DEV, "validation")):
        rows = []
        for record in records:
            if record["split"] != source_split:
                continue
            task_id = record["task_id"]
            if not task_id.isascii() or len(task_id) != 8 or any(c not in "0123456789abcdef" for c in task_id):
                raise ValueError(f"Invalid ARC task ID: {task_id!r}")
            path = arc_root / "data" / "training" / f"{task_id}.json"
            raw = path.read_bytes()
            if record["source_commit"] != ARC_COMMIT or hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"ARC task differs from pinned provenance: {task_id}")
            rows.extend(render_rows(task_id, json.loads(raw)))
        if not rows:
            raise ValueError(f"No rendered rows for {source_split}")
        target = output_dir / f"{output_split}.jsonl"
        temporary = target.with_suffix(".tmp")
        temporary.write_text("".join(f"{compact_json(row)}\n" for row in rows), encoding="utf-8")
        temporary.replace(target)
        counts[output_split] = len(rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc-root", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    counts = prepare_dataset(args.arc_root, args.provenance, args.output_dir)
    sys.stdout.write(json.dumps(counts, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
