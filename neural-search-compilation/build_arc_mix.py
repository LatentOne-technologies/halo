"""Build a small, deduplicated ARC-family + program-puzzle answer-only corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def signature(task: dict) -> str:
    # Ignore JSON object ordering and the order of demonstrations/test pairs.
    pairs = lambda key: sorted((compact(x["input"]), compact(x["output"])) for x in task[key])
    return hashlib.sha256(compact({"train": pairs("train"), "test": pairs("test")}).encode()).hexdigest()


def grid_prompt(demos: list[dict], query: dict) -> dict:
    text = "Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n<VISIBLE>\n"
    text += "\n".join(f"Input: {compact(x['input'])}\nOutput: {compact(x['output'])}" for x in demos)
    text += f"\n</VISIBLE>\n<TEST_INPUT>\n{compact(query['input'])}\n</TEST_INPUT>"
    return {"role": "user", "content": text}


def row(task_id: str, demos: list[dict], query: dict, source: str) -> dict:
    return {"task_id": f"{source}:{task_id}", "messages": [grid_prompt(demos, query),
            {"role": "assistant", "content": compact(query["output"])}]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--rearc-zip", type=Path, required=True)
    p.add_argument("--rearc-commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--program-rows", type=int, default=1200)
    p.add_argument("--rearc-rows", type=int, default=400)
    p.add_argument("--seed", type=int, default=20261209)
    args = p.parse_args()
    project = args.project
    split = json.loads((project / "data/manifests/split_ids.json").read_text())
    train_ids = set(split["ids"]["arc_train"])
    held_ids = set(split["ids"]["arc_dev"]) | set(split["ids"]["arc_lockbox"])
    arc1_root = project / "data/raw/ARC-AGI-1/data/training"

    arc1 = {}
    for path in sorted(arc1_root.glob("*.json")):
        raw = json.loads(path.read_text())
        arc1[path.stem] = (raw, signature(raw))
    # Reuse the already audited ARC-1 additions and held-out lists. That audit
    # excludes exact tasks, shared demonstration families, and ARC-1 eval files.
    family_dir = project / "data/processed/arc_family_v1"
    family_sources = [json.loads(line) for line in (family_dir / "train-sources.jsonl").read_text().splitlines()]
    audited_held_ids = {line.strip() for line in (family_dir / "heldout-ids.txt").read_text().splitlines() if line.strip()}
    novel_ids = {x["task_id"] for x in family_sources if x["origin"] == "arc-agi-1-training"}
    permitted_family_ids = ({x["task_id"] for x in family_sources} & set(arc1)) - audited_held_ids
    train_rows = [json.loads(line) for line in (project / "data/processed/arc_answer_only/train.jsonl").read_text().splitlines()]
    validation_bytes = (project / "data/processed/arc_answer_only/validation.jsonl").read_bytes()
    if len({x["task_id"] for x in train_rows}) != 800 or len(train_rows) != 862:
        raise RuntimeError(f"Unexpected ARC-2 training rows/tasks: {len(train_rows)} rows")
    for item in train_rows:
        item["task_id"] = f"arc2:{item['task_id']}:{item.get('test_index', 0)}"
        item.pop("test_index", None)

    rng = random.Random(args.seed)
    # Keep only ARC-1 additions accepted by the audited family-mix builder.
    novel_arc1 = [(tid, arc1[tid][0]) for tid in sorted(novel_ids) if tid in arc1]
    arc1_rows = []
    for tid, task in novel_arc1:
        for index, query in enumerate(task["test"]):
            arc1_rows.append({"task_id": f"arc1:{tid}:{index}", "messages": [
                grid_prompt(task["train"], query), {"role": "assistant", "content": compact(query["output"])}]})

    # Re-ARC gives new, verified examples for known ARC-1 training transformations.
    eligible = permitted_family_ids
    rearc_tasks = {}
    with zipfile.ZipFile(args.rearc_zip) as archive:
        for tid in sorted(eligible):
            name = f"re_arc/tasks/{tid}.json"
            try:
                examples = json.loads(archive.read(name))
            except KeyError:
                continue
            if len(examples) >= 4:
                rearc_tasks[tid] = examples
    if not rearc_tasks:
        raise RuntimeError("No Re-ARC tasks matched permitted ARC-2 training families")
    # Give each permitted task family equal probability, then deterministic distinct examples.
    task_ids = sorted(rearc_tasks)
    rearc_rows = []
    for i in range(args.rearc_rows):
        tid = task_ids[i % len(task_ids)]
        examples = rearc_tasks[tid]
        inds = rng.sample(range(len(examples)), 4)
        chosen = [examples[j] for j in inds]
        rearc_rows.append(row(f"{tid}:{i}", chosen[:3], chosen[3], "rearc"))

    # Sample only the predeclared training file; balance programs by family, length and guard.
    program_path = project / "data/teacher_cache/interacting-programs-v2/synthetic_train.jsonl"
    buckets = defaultdict(list)
    for line in program_path.read_text().splitlines():
        item = json.loads(line)
        content = item["messages"][0]["content"].split("\n<TASK_ANCHOR>", 1)[0]
        lines = content.splitlines()
        lines[0] = "Infer the grid transformation from the examples. Return only the output grid as a JSON array."
        user = {"role": "user", "content": "\n".join(lines)}
        assistant = item["messages"][1]
        bucket = (item["family"], item["program_length"], bool(item["guard"]))
        buckets[bucket].append({"task_id": f"program:{item['task_id']}",
                                "messages": [user, {"role": "assistant", "content": assistant["content"]}]})
    keys = sorted(buckets, key=lambda x: (x[0], x[1], x[2]))
    for values in buckets.values():
        rng.shuffle(values)
    program_rows = []
    selected_program_families = set()
    while len(program_rows) < args.program_rows:
        added = False
        for key in keys:
            if buckets[key]:
                program_rows.append(buckets[key].pop())
                selected_program_families.add(key[0])
                added = True
                if len(program_rows) == args.program_rows:
                    break
        if not added:
            break
    if len(program_rows) != args.program_rows:
        raise RuntimeError(f"Requested {args.program_rows} program rows, got {len(program_rows)}")

    combined = train_rows + arc1_rows + rearc_rows + program_rows
    # Normalize ARC-2 messages already share our canonical answer-only template.
    ids = [x["task_id"] for x in combined]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate row IDs in mixed corpus")
    for item in combined:
        if len(item["messages"]) != 2 or item["messages"][0]["role"] != "user" or item["messages"][1]["role"] != "assistant":
            raise RuntimeError("Unexpected training row schema")
        answer = json.loads(item["messages"][1]["content"])
        if not isinstance(answer, list) or not answer or any(not isinstance(r, list) for r in answer):
            raise RuntimeError(f"Malformed grid target in {item['task_id']}")
    rng.shuffle(combined)
    args.output.mkdir(parents=True, exist_ok=True)
    train_path = args.output / "train.jsonl"
    train_path.write_text("".join(compact(x) + "\n" for x in combined))
    validation_path = args.output / "validation.jsonl"
    validation_path.write_bytes(validation_bytes)
    counts = Counter(x["task_id"].split(":", 1)[0] for x in combined)
    manifest = {
        "name": "arc-family-program-mix-v1", "seed": args.seed,
        "sources": dict(counts), "train_rows": len(combined), "validation_rows": 107,
        "arc2_train_tasks": 800, "arc2_train_rows": len(train_rows),
        "arc2_train_ids": sorted(train_ids),
        "arc1_novel_tasks": len(novel_arc1), "arc1_novel_rows": len(arc1_rows),
        "rearc_rows": len(rearc_rows), "rearc_eligible_families": len(rearc_tasks),
        "program_rows": len(program_rows), "program_families": len(selected_program_families),
        "program_task_ids": sorted(x["task_id"] for x in program_rows),
        "excluded_arc1_heldout_ids": len(audited_held_ids),
        "arc1_train_families_used_by_rearc": len(rearc_tasks),
        "arc2_public_eval_ids": sorted(split["ids"]["arc_public_eval"]),
        "arc2_dev_ids": sorted(split["ids"]["arc_dev"]),
        "arc2_lockbox_ids": sorted(split["ids"]["arc_lockbox"]),
        "rearc_family_ids": sorted(rearc_tasks),
        "arc1_novel_ids": sorted(tid for tid, _ in novel_arc1),
        "sources_detail": {
            "arc2": {"url": "https://github.com/arcprize/ARC-AGI-2", "commit": split["source_commit"], "license": "Apache-2.0"},
            "arc1": {"url": "https://github.com/fchollet/ARC", "license": "Apache-2.0"},
            "rearc": {"url": "https://github.com/michaelhodel/re-arc", "commit": args.rearc_commit, "license": "MIT", "verified_generated_examples": True},
            "programs": {"name": "interacting-programs-v2", "manifest_sha256": hashlib.sha256((project / "data/teacher_cache/interacting-programs-v2/manifest.json").read_bytes()).hexdigest(), "ood_files_excluded": True},
        },
        "validation_sha256": hashlib.sha256(validation_bytes).hexdigest(),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "leakage_policy": "ARC1 additions and Re-ARC families use the existing family-mix audit, which excludes exact ARC2 tasks, shared demonstration families, and ARC1 evaluation files; ARC2 public evaluation grids are not read; synthetic dev/OOD files are excluded.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
