"""Independent overlap check of the published files: each training stage against eval/dev_100 and eval/lockbox_100.

Reads only the dataset folder (stage1_mix800/, stage2_armg/, stage3_C/, eval/). Strict checks that must all be 0:
  shared_task_id        a training row carries a dev or lockbox task id
  identical_prompt      a training prompt equals an eval prompt, character for character
  identical_pair        any (input, output) pair shown in a training prompt, or its answer, equals a pair in an eval prompt
  nontrivial_exact_grid a grid with more than 9 cells and more than one colour appears in both (any role)
Also reports row counts and sha256 of every file. Exit code 1 if a strict check is not 0 or a hash differs.

  python data_builders/release_leak_check.py --dataset-dir <folder> [--out report.json]
"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import parse_prompt

EXPECT = {
    "stage1_mix800/train.jsonl": (2470, "af78e7e45b94781a6e2590c8aae7984f2fb7f38117945ebb6292f03f766b862c"),
    "stage2_armg/train.jsonl": (2749, "6978b0bf13c5d54360f333ea7966bc8a87ed27c579e2669460361a48fad73126"),
    "stage3_C/train.jsonl": (2247, "ed3a13536cc50d7bda16d1e953baaaf549c780fe7c9b6aefe3dd2be6b2018c10"),
    "eval/dev_100/validation.jsonl": (107, "c2adb9fd4839ec503995e78623fef4e8fc4734fff0df763d67ce3289bdab231f"),
    "eval/lockbox_100/validation.jsonl": (107, "2e1f57c8af1c734ff1b300612aebf9b02b54820e6193b4c7a89fe0e4194f7557"),
}
key = lambda g: json.dumps(g, separators=(",", ":"))
def nontrivial(g): return len(g) * len(g[0]) > 9 and len({c for r in g for c in r}) > 1
def tid_of(row): return row["task_id"].split(":")[1] if ":" in row["task_id"] else row["task_id"]


def pairs_of(row):
    p = parse_prompt(row["messages"][0]["content"])
    out = json.loads(row["messages"][1]["content"])
    return [(d["input"], d["output"]) for d in p["train"]] + [(p["test_input"], out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    files, bad = {}, []
    for rel, (n, sha) in EXPECT.items():
        data = (a.dataset_dir / rel).read_bytes()
        rows = [json.loads(l) for l in data.decode().splitlines() if l.strip()]
        got = hashlib.sha256(data).hexdigest()
        files[rel] = {"rows": len(rows), "sha256": got, "rows_ok": len(rows) == n, "sha256_ok": got == sha}
        if len(rows) != n or got != sha: bad.append(rel)
    load = lambda rel: [json.loads(l) for l in (a.dataset_dir / rel).read_text().splitlines() if l.strip()]
    refs = {}
    for name in ("dev_100", "lockbox_100"):
        rows = load(f"eval/{name}/validation.jsonl")
        pr = [pairs_of(r) for r in rows]
        refs[name] = {"ids": {r["task_id"] for r in rows}, "prompts": {r["messages"][0]["content"] for r in rows},
                      "pairs": {key(i) + "|" + key(o) for ps in pr for i, o in ps},
                      "grids": {key(g) for ps in pr for i, o in ps for g in (i, o) if nontrivial(g)}}
    report = {"files": files, "checks": {}}
    for stage in ("stage1_mix800", "stage2_armg", "stage3_C"):
        rows = load(f"{stage}/train.jsonl")
        res = {n: {"shared_task_id": 0, "identical_prompt": 0, "identical_pair": 0, "nontrivial_exact_grid": 0} for n in refs}
        ex = {n: [] for n in refs}
        for r in rows:
            ps = pairs_of(r)
            for n, ref in refs.items():
                hit = False
                if tid_of(r) in ref["ids"]: res[n]["shared_task_id"] += 1; hit = True
                if r["messages"][0]["content"] in ref["prompts"]: res[n]["identical_prompt"] += 1; hit = True
                if any(key(i) + "|" + key(o) in ref["pairs"] for i, o in ps): res[n]["identical_pair"] += 1; hit = True
                if any(nontrivial(g) and key(g) in ref["grids"] for i, o in ps for g in (i, o)): res[n]["nontrivial_exact_grid"] += 1; hit = True
                if hit: ex[n].append(r["task_id"])
        report["checks"][stage] = {"rows": len(rows), "hits_by_eval_split": res, "example_rows": {n: v[:10] for n, v in ex.items()}}
    strict = sum(v for s in report["checks"].values() for h in s["hits_by_eval_split"].values() for v in h.values())
    report["strict_hits_total"] = strict
    report["pass"] = strict == 0 and not bad
    text = json.dumps(report, indent=1)
    if a.out: a.out.write_text(text + "\n")
    print(text)
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
