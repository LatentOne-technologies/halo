"""Refuse a training manifest that contains an ARC-AGI-2 public-evaluation task."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from nsc.arc.splits import SPLIT_DEV, SPLIT_LOCKBOX, SPLIT_PUBLIC_EVAL, SPLIT_TRAIN, TARGETS


class LeakageError(ValueError):
    """A public-evaluation task, or a non-train split, reached the training list."""


def _ids(records: Iterable[Mapping[str, str]], split: str) -> set[str]:
    return {row["task_id"] for row in records if row["split"] == split}


def _hashes(records: Iterable[Mapping[str, str]], split: str) -> set[str]:
    return {row["sha256"] for row in records if row["split"] == split}


def audit_records(records: list[dict[str, str]]) -> dict[str, object]:
    """Return an audit object, or raise LeakageError before any training use."""
    by_id: dict[str, dict[str, str]] = {}
    for row in records:
        task_id = row["task_id"]
        previous = by_id.get(task_id)
        if previous is not None and previous["sha256"] != row["sha256"]:
            raise LeakageError(f"task {task_id} has two checksums")
        if previous is not None and previous["split"] != row["split"]:
            raise LeakageError(f"task {task_id} is in both {previous['split']} and {row['split']}")
        by_id[task_id] = row

    train_ids = _ids(records, SPLIT_TRAIN)
    dev_ids = _ids(records, SPLIT_DEV)
    lock_ids = _ids(records, SPLIT_LOCKBOX)
    eval_ids = _ids(records, SPLIT_PUBLIC_EVAL)
    sizes = {
        SPLIT_TRAIN: len(train_ids),
        SPLIT_DEV: len(dev_ids),
        SPLIT_LOCKBOX: len(lock_ids),
        SPLIT_PUBLIC_EVAL: len(eval_ids),
    }
    for name, size in TARGETS.items():
        if sizes[name] != size:
            raise LeakageError(f"{name} has {sizes[name]} tasks, target {size}")
    if sizes[SPLIT_PUBLIC_EVAL] != 120:
        raise LeakageError(f"{SPLIT_PUBLIC_EVAL} has {sizes[SPLIT_PUBLIC_EVAL]} tasks, target 120")

    held_out = dev_ids | lock_ids | eval_ids
    id_overlap = sorted(train_ids & held_out)
    if id_overlap:
        raise LeakageError(f"training ids overlap a held-out split: {id_overlap[:5]}")
    if dev_ids & lock_ids or dev_ids & eval_ids or lock_ids & eval_ids:
        raise LeakageError("dev, lockbox, and public evaluation ids overlap")

    eval_hashes = _hashes(records, SPLIT_PUBLIC_EVAL)
    train_hashes = _hashes(records, SPLIT_TRAIN) | _hashes(records, SPLIT_DEV) | _hashes(records, SPLIT_LOCKBOX)
    hash_overlap = sorted(eval_hashes & train_hashes)
    if hash_overlap:
        raise LeakageError("a public-evaluation file checksum appears in a development split")

    return {
        "ok": True,
        "public_eval_grids_opened": False,
        "sizes": sizes,
        "id_overlap": [],
        "sha256_overlap": [],
        "training_ids_are_only": SPLIT_TRAIN,
    }


def audit_file(path: str) -> dict[str, object]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return audit_records(records)
