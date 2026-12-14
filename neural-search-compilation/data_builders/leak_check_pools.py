"""Zero-leakage audit of the overnight pools vs ARC-2 dev, lockbox and public-eval (CPU, $0).
Checks per pool: shared task ids; exact non-trivial grids; exact (input, output) pairs; D4 x colour-canonical
(0 fixed and free) pairs; near-duplicate pairs (same shapes, >=95% cells equal on input AND output)."""
import argparse, json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import parse_prompt
_ap = argparse.ArgumentParser(description="Usage: python leak_check_pools.py --nsc-root <neural-search-compilation folder> pool.jsonl [pool2.jsonl ...] > report.json")
_ap.add_argument("--nsc-root", type=Path, required=True, help="folder holding data/raw/ARC-AGI-2 and data/manifests/split_ids.json")
_ap.add_argument("pools", nargs="+")
_args = _ap.parse_args()
NSC = _args.nsc_root
RAW2 = NSC / "data/raw/ARC-AGI-2/data"
split = json.loads((NSC / "data/manifests/split_ids.json").read_text())["ids"]
ORI = ["id", "rot90", "rot180", "rot270", "fliph", "flipv", "transpose", "antitranspose"]
def T(g): return [list(r) for r in zip(*g)]
def orient(g, o):
    return {"id": lambda: [list(r) for r in g], "rot90": lambda: [list(r) for r in zip(*g[::-1])],
            "rot180": lambda: [list(r[::-1]) for r in g[::-1]], "rot270": lambda: [list(r) for r in zip(*g)][::-1],
            "fliph": lambda: [list(r[::-1]) for r in g], "flipv": lambda: [list(r) for r in g[::-1]],
            "transpose": lambda: T(g), "antitranspose": lambda: T([list(r[::-1]) for r in g[::-1]])}[o]()
def key(g): return json.dumps(g, separators=(",", ":"))
def nontrivial(g): return len(g) * len(g[0]) > 9 and len({c for r in g for c in r}) > 1
def canon(a, b, fix0):
    best = None
    for o in ORI:
        x, y = orient(a, o), orient(b, o); m = {0: 0} if fix0 else {}; nxt = 1 if fix0 else 0
        def mp(g):
            nonlocal nxt
            out = []
            for r in g:
                rr = []
                for c in r:
                    if c not in m: m[c] = nxt; nxt += 1
                    rr.append(m[c])
                out.append(rr)
            return out
        k = key(mp(x)) + "|" + key(mp(y))
        best = k if best is None or k < best else best
    return best
def task_pairs(tid, d):
    t = json.loads((RAW2 / d / f"{tid}.json").read_text())
    out = [(p["input"], p["output"]) for p in t["train"]]
    out += [(p["input"], p.get("output")) for p in t["test"]]
    return out
refs = {}
for name, ids, d in (("dev", split["arc_dev"], "training"), ("lockbox", split["arc_lockbox"], "training"), ("public_eval", split["arc_public_eval"], "evaluation")):
    pairs = [p for t in ids for p in task_pairs(t, d)]
    grids = {key(g) for a, b in pairs for g in (a, b) if g is not None and nontrivial(g)}
    full = [(a, b) for a, b in pairs if b is not None]   # public-eval test outputs are sealed: inputs only there
    refs[name] = dict(ids=set(ids), grids=grids, pairs={key(a) + "|" + key(b) for a, b in full},
                      c0={canon(a, b, True) for a, b in full if nontrivial(a) or nontrivial(b)},
                      cf={canon(a, b, False) for a, b in full if nontrivial(a) or nontrivial(b)},
                      byshape=collections.defaultdict(list))
    for a, b in full:
        refs[name]["byshape"][(len(a), len(a[0]), len(b), len(b[0]))].append((sum(a, []), sum(b, [])))
def near(a, b, ref):
    fa, fb = sum(a, []), sum(b, [])
    for ra, rb in ref["byshape"].get((len(a), len(a[0]), len(b), len(b[0])), []):
        if sum(x == y for x, y in zip(fa, ra)) >= 0.95 * len(fa) and sum(x == y for x, y in zip(fb, rb)) >= 0.95 * len(fb):
            return True
    return False
report = {}
for pool in _args.pools:
    rows = [json.loads(l) for l in open(pool)]
    res = {n: collections.Counter() for n in refs}; ex = collections.defaultdict(list)
    for r in rows:
        tid = r["task_id"].split(":")[1] if ":" in r["task_id"] else r["task_id"]
        p = parse_prompt(r["messages"][0]["content"]); out = json.loads(r["messages"][1]["content"])
        prs = [(d["input"], d["output"]) for d in p["train"]] + [(p["test_input"], out)]
        for n, ref in refs.items():
            if tid in ref["ids"]: res[n]["shared_task_id"] += 1; ex[n].append(r["task_id"])
            for a, b in prs:
                for g in (a, b):
                    if nontrivial(g) and key(g) in ref["grids"]: res[n]["nontrivial_exact_grid"] += 1; ex[n].append(r["task_id"])
                if key(a) + "|" + key(b) in ref["pairs"]: res[n]["exact_pair"] += 1; ex[n].append(r["task_id"])
                if nontrivial(a) or nontrivial(b):
                    if canon(a, b, True) in ref["c0"]: res[n]["canon_pair_0fixed"] += 1; ex[n].append(r["task_id"])
                    if canon(a, b, False) in ref["cf"]: res[n]["canon_pair_free"] += 1; ex[n].append(r["task_id"])
                    if near(a, b, ref): res[n]["near95_pair"] += 1; ex[n].append(r["task_id"])
    report[pool] = {"rows": len(rows), "hits": {n: dict(c) for n, c in res.items()},
                    "example_rows": {n: sorted(set(v))[:10] for n, v in ex.items()},
                    "flagged_row_ids": sorted({x for v in ex.values() for x in v})}
print(json.dumps(report, indent=1))
