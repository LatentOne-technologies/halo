"""Deterministic ARC-AGI-2 public-training split.

Initial bucket is int(sha256(task_id).hexdigest()[:8], 16) % 10.
Residues 0 through 7 are arc_train, 8 is arc_dev, and 9 is arc_lockbox.
If the buckets miss 800/100/100, tasks move from the largest surplus to the
largest deficit. The task moved is the one with the smallest sha256(task_id).
Public evaluation ids never enter this function.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping

SPLIT_TRAIN = "arc_train"
SPLIT_DEV = "arc_dev"
SPLIT_LOCKBOX = "arc_lockbox"
SPLIT_PUBLIC_EVAL = "arc_public_eval"

TARGETS: dict[str, int] = {
    SPLIT_TRAIN: 800,
    SPLIT_DEV: 100,
    SPLIT_LOCKBOX: 100,
}


def task_digest(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()


def residue(task_id: str) -> int:
    return int(task_digest(task_id)[:8], 16) % 10


def initial_split(task_id: str) -> str:
    slot = residue(task_id)
    if slot <= 7:
        return SPLIT_TRAIN
    if slot == 8:
        return SPLIT_DEV
    return SPLIT_LOCKBOX


def balance(
    task_ids: Iterable[str],
    targets: Mapping[str, int] | None = None,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Return assignment and the recorded moves that hit the target sizes."""
    goal = dict(targets or TARGETS)
    ids = list(task_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("task ids are not unique")
    if len(ids) != sum(goal.values()):
        raise ValueError(f"{len(ids)} task ids cannot fill targets that sum to {sum(goal.values())}")
    assignment = {task_id: initial_split(task_id) for task_id in ids}
    moves: list[dict[str, str]] = []
    limit = len(ids) + 1
    for _ in range(limit):
        counts = Counter(assignment.values())
        donors = [name for name, size in goal.items() if counts[name] > size]
        receivers = [name for name, size in goal.items() if counts[name] < size]
        if not donors and not receivers:
            return assignment, moves
        if not donors or not receivers:
            raise RuntimeError(f"split counts {dict(counts)} cannot reach {goal}")
        donors.sort(key=lambda name: (-(counts[name] - goal[name]), name))
        receivers.sort(key=lambda name: (-(goal[name] - counts[name]), name))
        donor = donors[0]
        receiver = receivers[0]
        candidates = [task_id for task_id, split in assignment.items() if split == donor]
        chosen = min(candidates, key=lambda task_id: (task_digest(task_id), task_id))
        assignment[chosen] = receiver
        moves.append({
            "task_id": chosen,
            "from": donor,
            "to": receiver,
            "rule": "smallest_sha256_from_largest_surplus",
        })
    raise RuntimeError("balancing did not finish")


def counts(assignment: Mapping[str, str]) -> dict[str, int]:
    found = Counter(assignment.values())
    return {name: found[name] for name in TARGETS}
