"""Overnight r32 data pools (CPU only, $0).
pool_warm  (arms A, C; warm start from frozen armg): ONLY rows armg never saw.
           fresh rule-preserving views (D4 cycle x colour perm 1..9 x demo shuffle x LOO target) of the 800 real
           ARC-AGI-2 train puzzles, new seed, every prompt new vs armg AND realviews; plus ARC-GEN candidate rows
           whose prompt armg never used.
pool_fresh (arm B; fresh r32 from base): armg's real arc2/arc1 rows + armg's ARC-GEN rows + everything in pool_warm.
Real pairs: arm A/C add 0 exact repeats on top of armg's history; arm B sees each real row <= ~1.3x (cap 2x, CHARM/NVARC).

Version C trained on pool_warm after the leak check dropped 3 rows (stage3_filter_flagged.py): that file is pool_warm_clean.
"""
import argparse, collections, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import render_prompt, parse_prompt, compact_json
from bfd import pack_batched
from token_lengths import add_tokenizer_args, load_tokenizer

# Paths come from the command line (see main). Nothing here reads outside the folders you pass in.
ARMG_SHA = "6978b0bf13c5d54360f333ea7966bc8a87ed27c579e2669460361a48fad73126"   # stage 2 train file
RV_SHA = "5e3434aeae85378bcb0cede5b2675be59340ecc76cd6dd128cecb9e7ca90fb99"     # optional round-2 views file, only used to skip repeated prompts
MAX_LEN, SEED, VIEW_BUDGET = 8192, 20261212, 4_600_000
ORIENTS = ["id", "rot90", "rot180", "rot270", "fliph", "flipv", "transpose", "antitranspose"]
tok = None
OUT = NSC = RAW = ARMG = RV = ARCGEN = VAL = EXCLUDE = None
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def row_len(r): return len(tok(tok.apply_chat_template(r["messages"], tokenize=False), add_special_tokens=False)["input_ids"])
def src(t): return t.split(":", 1)[0]
def T(g): return [list(r) for r in zip(*g)]
def orient(g, o):
    if o == "id": return [list(r) for r in g]
    if o == "rot90": return [list(r) for r in zip(*g[::-1])]
    if o == "rot180": return [list(r[::-1]) for r in g[::-1]]
    if o == "rot270": return [list(r) for r in zip(*g)][::-1]
    if o == "fliph": return [list(r[::-1]) for r in g]
    if o == "flipv": return [list(r) for r in g[::-1]]
    if o == "transpose": return T(g)
    if o == "antitranspose": return T([list(r[::-1]) for r in g[::-1]])
    raise ValueError(o)
def recolour(g, perm): return [[perm[c] for c in r] for r in g]
def valid(g):
    return (isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) for r in g) and 1 <= len(g[0]) <= 30
            and all(len(r) == len(g[0]) for r in g) and all(type(c) is int and 0 <= c <= 9 for r in g for c in r))
_g = [[1, 2, 3], [4, 5, 6]]
assert len({json.dumps(orient(_g, o)) for o in ORIENTS}) == 8 and orient(orient(_g, "rot90"), "rot270") == _g

def write(rows, d):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "train.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({"task_id": r["task_id"], "messages": r["messages"]}, sort_keys=True) + "\n")
    (d / "validation.jsonl").write_bytes(VAL.read_bytes())

def stats(rows, lens):
    kept = [r for r in rows if lens[r["task_id"]] <= MAX_LEN]
    kl = [lens[r["task_id"]] for r in kept]; bins = pack_batched(kl, MAX_LEN, 1000)
    by = collections.Counter(src(r["task_id"]) for r in kept); tb = collections.Counter()
    for r in kept: tb[src(r["task_id"])] += lens[r["task_id"]]
    return {"rows_in_file": len(rows), "rows_kept_by_halo": len(kept), "rows_dropped_over_8192": len(rows) - len(kept),
            "kept_tokens": sum(kl), "packed_rows_est": len(bins), "rows_by_source": dict(by), "tokens_by_source": dict(tb),
            "max_kept_row_tokens": max(kl)}

def main():
    global tok, OUT, NSC, RAW, ARMG, RV, ARCGEN, VAL, EXCLUDE
    ap = argparse.ArgumentParser(description="Stage 3 (version C) training pool: new views of the 800 ARC-AGI-2 training tasks plus unused ARC-GEN rows.")
    ap.add_argument("--nsc-root", type=Path, required=True, help="neural-search-compilation folder that holds data/raw/ARC-AGI-2 and data/manifests/split_ids.json")
    ap.add_argument("--armg-train", type=Path, required=True, help="stage 2 train.jsonl (sha256 " + ARMG_SHA[:8] + "...)")
    ap.add_argument("--validation", type=Path, required=True, help="validation.jsonl copied next to the pool (stage 2 validation file)")
    ap.add_argument("--arcgen-candidates", type=Path, required=True, help="output of arcgen_make_candidates.py")
    ap.add_argument("--exclude-rows", type=Path, default=Path(__file__).resolve().parent / "exclude_rows.json")
    ap.add_argument("--realviews-train", type=Path, default=None, help="optional round-2 views file; its prompts are never repeated (skipped_dup was 0 with and without it)")
    ap.add_argument("--out", type=Path, required=True, help="output folder; writes pool_warm/ and pool_fresh/ and manifest.json")
    add_tokenizer_args(ap)
    a = ap.parse_args()
    tok = load_tokenizer(a)
    OUT, NSC, ARMG, RV, ARCGEN, VAL, EXCLUDE = a.out, a.nsc_root, a.armg_train, a.realviews_train, a.arcgen_candidates, a.validation, a.exclude_rows
    RAW = NSC / "data/raw/ARC-AGI-2/data/training"
    assert digest(ARMG) == ARMG_SHA, "stage 2 train file is not the one version C was trained after"
    if RV is not None: assert digest(RV) == RV_SHA
    armg = [json.loads(l) for l in open(ARMG)]; rv = [json.loads(l) for l in open(RV)] if RV is not None else []
    split = json.loads((NSC / "data/manifests/split_ids.json").read_text())["ids"]
    train_ids = sorted(split["arc_train"]); held = set(split["arc_dev"]) | set(split["arc_lockbox"]) | set(split["arc_public_eval"])
    assert len(train_ids) == 800 and not (set(train_ids) & held)
    seen = {r["messages"][0]["content"] for r in armg} | {r["messages"][0]["content"] for r in rv}
    lens = {}
    rng = random.Random(SEED)
    tasks = {t: json.loads((RAW / f"{t}.json").read_text()) for t in train_ids}
    order = list(train_ids); rng.shuffle(order)
    pairs = {t: [{"input": p["input"], "output": p["output"]} for s in ("train", "test") for p in tasks[t][s]] for t in order}
    cyc = {}
    for t in order:
        c = list(range(len(pairs[t]))); rng.shuffle(c); cyc[t] = c
    visits = collections.Counter(); views = []; used = acc = skip_long = skip_dup = 0
    eligible = [t for t in order if len(pairs[t]) >= 3]; stall = 0
    while used < VIEW_BUDGET - 200 and stall < len(eligible):
        prog = False
        for t in eligible:
            if used >= VIEW_BUDGET - 200: break
            P = pairs[t]; v = visits[t]; visits[t] += 1
            ti = cyc[t][v % len(P)]; o = ORIENTS[(acc + 3) % 8]          # +3: a different orientation phase from round 2
            pv = list(range(1, 10)); rng.shuffle(pv); perm = [0] + pv
            demos = [P[i] for i in range(len(P)) if i != ti]; rng.shuffle(demos)
            def mk(ds):
                tr = [{"input": recolour(orient(d["input"], o), perm), "output": recolour(orient(d["output"], o), perm)} for d in ds]
                a = recolour(orient(P[ti]["input"], o), perm); b = recolour(orient(P[ti]["output"], o), perm)
                return {"task_id": f"r32view:{t}:{v}", "messages": [{"role": "user", "content": render_prompt(tr, a)},
                        {"role": "assistant", "content": compact_json(b)}]}, tr, a, b
            row, tr, a, b = mk(demos); L = row_len(row)
            while L > MAX_LEN and len(demos) > 2:
                demos = demos[:-1]; row, tr, a, b = mk(demos); L = row_len(row)
            if L > MAX_LEN: skip_long += 1; continue
            if row["messages"][0]["content"] in seen: skip_dup += 1; continue
            assert all(valid(g) for d in tr for g in (d["input"], d["output"])) and valid(a) and valid(b) and len(tr) >= 2
            assert parse_prompt(row["messages"][0]["content"]) == {"train": tr, "test_input": a}
            seen.add(row["messages"][0]["content"]); lens[row["task_id"]] = L
            views.append(row); used += L; acc += 1; prog = True
        stall = 0 if prog else stall + len(eligible)
    # ARC-GEN rows armg never used (by exact prompt)
    ag = [json.loads(l) for l in open(ARCGEN)]
    excl = set(json.loads(EXCLUDE.read_text()))   # round-1 canonical / near-dup drops
    ag_new = []; ag_excl = 0
    for i, r in enumerate(ag):
        if r.get("task_id") in excl or r["task_id"].split(":")[1] in held: ag_excl += 1; continue
        if r["messages"][0]["content"] in seen: continue
        r = {"task_id": f"arcgen_new:{r.get('task_id', i)}:{i}", "messages": r["messages"]}
        L = row_len(r)
        if L > MAX_LEN: continue
        seen.add(r["messages"][0]["content"]); lens[r["task_id"]] = L; ag_new.append(r)
    for r in armg: lens[r["task_id"]] = row_len(r)
    warm = views + ag_new
    fresh = [r for r in armg if src(r["task_id"]) in ("arc2", "arc1", "arcgen")] + warm
    random.Random(SEED).shuffle(warm); random.Random(SEED + 1).shuffle(fresh)
    write(warm, OUT / "pool_warm"); write(fresh, OUT / "pool_fresh")
    cells = [len(json.loads(r["messages"][1]["content"])) * len(json.loads(r["messages"][1]["content"])[0]) for r in views]
    man = {"seed": SEED, "view_budget": VIEW_BUDGET, "views": len(views), "view_tokens": used, "view_tasks": len({r['task_id'].split(':')[1] for r in views}),
           "views_skipped_long": skip_long, "views_skipped_dup": skip_dup, "views_answer_gt100_cells_pct": round(100 * sum(c > 100 for c in cells) / len(cells), 1),
           "arcgen_new_rows": len(ag_new), "arcgen_excluded_by_round1_audit_or_held": ag_excl, "arcgen_candidates": len(ag),
           "pools": {"pool_warm": stats(warm, lens) | {"train_sha256": digest(OUT / "pool_warm/train.jsonl")},
                     "pool_fresh": stats(fresh, lens) | {"train_sha256": digest(OUT / "pool_fresh/train.jsonl")}},
           "validation_sha256": digest(VAL), "armg_train_sha256": ARMG_SHA, "realviews_train_sha256": RV_SHA if RV is not None else None}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))

if __name__ == "__main__":
    main()
