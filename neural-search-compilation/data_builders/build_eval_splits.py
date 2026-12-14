"""Render the ARC-AGI-2 dev and lockbox splits (100 tasks each, from the training directory) as eval files in one chat format.

Same renderer as the training rows and as the dev file the reported numbers were scored on (nsc/arc/answer_only.py):
one row per test input, {"task_id", "test_index", "messages": [user prompt, assistant answer]}, compact JSON grids.

  python data_builders/build_eval_splits.py --nsc-root <neural-search-compilation folder> --out <folder>
Writes <folder>/eval/dev_100/validation.jsonl      (107 rows, sha256 c2adb9fd...)
       <folder>/eval/lockbox_100/validation.jsonl  (107 rows, sha256 below)
The ARC-AGI-2 public evaluation folder is never opened.
"""
import argparse, hashlib, json
from pathlib import Path

DEV_SHA256 = "c2adb9fd4839ec503995e78623fef4e8fc4734fff0df763d67ce3289bdab231f"
LOCKBOX_SHA256 = "2e1f57c8af1c734ff1b300612aebf9b02b54820e6193b4c7a89fe0e4194f7557"


def compact_json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def render_rows(task_id: str, task: dict):
    demonstrations = "\n".join(
        f"Input: {compact_json(example['input'])}\nOutput: {compact_json(example['output'])}" for example in task["train"])
    for index, example in enumerate(task["test"]):
        prompt = ("Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n"
                  f"<VISIBLE>\n{demonstrations}\n</VISIBLE>\n"
                  f"<TEST_INPUT>\n{compact_json(example['input'])}\n</TEST_INPUT>")
        yield {"task_id": task_id, "test_index": index,
               "messages": [{"role": "user", "content": prompt},
                            {"role": "assistant", "content": compact_json(example["output"])}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nsc-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ids = json.loads((a.nsc_root / "data/manifests/split_ids.json").read_text())["ids"]
    raw = a.nsc_root / "data/raw/ARC-AGI-2/data/training"
    train, dev, lock = set(ids["arc_train"]), set(ids["arc_dev"]), set(ids["arc_lockbox"])
    assert len(dev) == len(lock) == 100 and not (dev & lock) and not (train & (dev | lock)), "splits must be disjoint"
    manifest = {}
    for name, split, expect in (("dev_100", dev, DEV_SHA256), ("lockbox_100", lock, LOCKBOX_SHA256)):
        rows = []
        for tid in sorted(split):
            rows.extend(render_rows(tid, json.loads((raw / f"{tid}.json").read_text())))
        data = "".join(compact_json(r) + "\n" for r in rows).encode()
        target = a.out / "eval" / name / "validation.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        manifest[name] = {"tasks": len(split), "rows": len(rows), "bytes": len(data), "sha256": sha}
        print(name, len(split), "tasks", len(rows), "rows", sha)
        if sha != expect:
            raise SystemExit(f"{name}: sha256 {sha} differs from the pinned {expect}")
    (a.out / "eval" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
