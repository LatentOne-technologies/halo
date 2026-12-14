"""Build checksums and split manifests from the pinned ARC-AGI-2 checkout.

Evaluation files are hashed as bytes. Their JSON is not parsed and their grids
are not printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from nsc.arc.leakage import audit_records
from nsc.arc.splits import (
    SPLIT_PUBLIC_EVAL,
    balance,
)

ARC_URL = "https://github.com/arcprize/ARC-AGI-2"
ARC_COMMIT = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
LICENSE = "Apache-2.0"
HALO_UPSTREAM = "https://github.com/whitecircle/halo"
HALO_COMMIT = "59e9ccb1a720e57f3ce2b840cc2a2fb7f3d95d90"
HALO_RECIPE = "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
HALO_RECIPE_SHA256 = "f94b6d87b2c6172742ab1c3084283467d37c778835b8c466348159fc7c34f38c"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tasks(directory: Path) -> list[Path]:
    files = sorted(path for path in directory.glob("*.json") if path.is_file())
    stems = [path.stem for path in files]
    if len(stems) != len(set(stems)):
        raise ValueError(f"duplicate task ids in {directory}")
    return files


def build_records(arc_root: Path) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    training = _tasks(arc_root / "data" / "training")
    evaluation = _tasks(arc_root / "data" / "evaluation")
    if len(training) != 1000:
        raise ValueError(f"training directory has {len(training)} json files, expected 1000")
    if len(evaluation) != 120:
        raise ValueError(f"evaluation directory has {len(evaluation)} json files, expected 120")
    assignment, moves = balance(path.stem for path in training)
    records: list[dict[str, object]] = []
    for path in training:
        task_id = path.stem
        split = assignment[task_id]
        records.append(_record(task_id, split, path, f"data/training/{path.name}"))
    for path in evaluation:
        records.append(_record(path.stem, SPLIT_PUBLIC_EVAL, path, f"data/evaluation/{path.name}"))
    records.sort(key=lambda row: str(row["artifact_id"]))
    return records, moves


def _record(task_id: str, split: str, path: Path, relative: str) -> dict[str, object]:
    kind = "evaluation" if split == SPLIT_PUBLIC_EVAL else "training"
    return {
        "artifact_id": f"arc2:{kind}:{task_id}",
        "task_id": task_id,
        "source_url": ARC_URL,
        "source_commit": ARC_COMMIT,
        "license": LICENSE,
        "sha256": file_sha256(path),
        "split": split,
        "relative_path": relative,
        "generator_commit": None,
        "seed": None,
        "parents": [],
    }


def checkout_commit(arc_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(arc_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def write_manifests(arc_root: Path, project_root: Path) -> dict[str, object]:
    head = checkout_commit(arc_root)
    if head != ARC_COMMIT:
        raise ValueError(f"ARC checkout is {head}, pinned commit is {ARC_COMMIT}")
    records, moves = build_records(arc_root)
    audit = audit_records(records)
    manifest_dir = project_root / "data" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    provenance = manifest_dir / "provenance.jsonl"
    with provenance.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    ids: dict[str, list[str]] = {}
    for row in records:
        ids.setdefault(str(row["split"]), []).append(str(row["task_id"]))
    for name in ids:
        ids[name].sort()
    split_doc = {
        "source_url": ARC_URL,
        "source_commit": ARC_COMMIT,
        "license": LICENSE,
        "rule": "int(sha256(task_id).hexdigest()[:8], 16) % 10; 0-7 arc_train, 8 arc_dev, 9 arc_lockbox; then smallest-sha256 balance",
        "targets": {"arc_train": 800, "arc_dev": 100, "arc_lockbox": 100},
        "balance_moves": moves,
        "ids": ids,
    }
    (manifest_dir / "split_ids.json").write_text(json.dumps(split_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checksum_lines = [f"{row['sha256']}  {row['relative_path']}" for row in records]
    (manifest_dir / "checksums.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    report_dir = project_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_doc = {
        **audit,
        "source_commit": ARC_COMMIT,
        "balance_moves": len(moves),
        "provenance": "data/manifests/provenance.jsonl",
    }
    (report_dir / "leakage_audit.json").write_text(json.dumps(audit_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return audit_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    audit = write_manifests(args.arc_root, args.project_root)
    print(json.dumps({"ok": audit["ok"], "sizes": audit["sizes"], "balance_moves": audit["balance_moves"]}))


if __name__ == "__main__":
    main()
