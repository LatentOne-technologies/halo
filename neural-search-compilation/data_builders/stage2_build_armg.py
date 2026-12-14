"""Stage 2 data (armg): the stage 1 mix without its 400 Re-ARC rows, plus ARC-GEN rows token-matched to the Re-ARC rows.

Same selection code as the run that trained armg (seed 42, one shorter candidate per task first, then second rows, until
the token budget of the dropped Re-ARC rows). Row lengths now come from the Inkling tokenizer instead of cached files;
the lengths are the same numbers (the first build checked all 2,470 stored lengths against a fresh count).

  python data_builders/stage2_build_armg.py --mix-train <stage 1 train.jsonl> --mix-validation <dev validation.jsonl> \
      --arcgen-candidates <arcgen_candidates.jsonl> --out <folder>
Writes <folder>/train.jsonl (2,749 rows, sha256 6978b0bf...) and <folder>/validation.jsonl (107 rows, sha256 dceeac93...).
"""
import argparse, collections, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bfd import pack_batched
from token_lengths import add_tokenizer_args, load_tokenizer, row_len

MAX_LEN, SEED, REPLAY_ATTENDED = 8192, 42, 6498765
MIX_SHA = "af78e7e45b94781a6e2590c8aae7984f2fb7f38117945ebb6292f03f766b862c"
ARMG_SHA = "6978b0bf13c5d54360f333ea7966bc8a87ed27c579e2669460361a48fad73126"
REARC_KEPT_TOKENS = 1697204   # tokens of the Re-ARC rows (<= 8192 tokens) that armg replaces


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows_of(p): return [json.loads(l) for l in open(p) if l.strip()]
def src(t): return t.split(":", 1)[0]
def uniform(r): return {"task_id": r["task_id"], "messages": r["messages"]}
def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(uniform(r), sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix-train", type=Path, required=True, help="stage 1 train.jsonl (from build_arc_mix.py), sha256 af78e7e4...")
    ap.add_argument("--mix-validation", type=Path, required=True, help="dev validation.jsonl (sha256 c2adb9fd...)")
    ap.add_argument("--arcgen-candidates", type=Path, required=True)
    ap.add_argument("--exclude-rows", type=Path, default=Path(__file__).resolve().parent / "exclude_rows.json")
    ap.add_argument("--out", type=Path, required=True)
    add_tokenizer_args(ap)
    a = ap.parse_args()
    tok = load_tokenizer(a)
    assert digest(a.mix_train) == MIX_SHA, "stage 1 train file is not the pinned one"
    mix = rows_of(a.mix_train); val = rows_of(a.mix_validation)
    LEN = {r["task_id"]: row_len(tok, r) for r in mix}
    cands = rows_of(a.arcgen_candidates)
    LEN.update({r["task_id"]: row_len(tok, r) for r in cands})
    base = [r for r in mix if src(r["task_id"]) != "rearc"]
    rearc_kept = sum(LEN[r["task_id"]] for r in mix if src(r["task_id"]) == "rearc" and LEN[r["task_id"]] <= MAX_LEN)
    assert rearc_kept == REARC_KEPT_TOKENS, f"Re-ARC kept tokens {rearc_kept} != {REARC_KEPT_TOKENS}: tokenizer differs from the original count"
    EXCL = set(json.load(open(a.exclude_rows)))
    arcgen = [r for r in cands if LEN[r["task_id"]] <= MAX_LEN and r["task_id"] not in EXCL]

    def pick_arcgen(budget, exclude_tasks=()):
        """One row per task (the shorter candidate), tasks in seed-42 order, until the token budget; then 2nd rows."""
        by = collections.defaultdict(list)
        for r in arcgen:
            by[r["task_id"].split(":")[1]].append(r)
        tasks = sorted(t for t in by if t not in exclude_tasks); random.Random(SEED).shuffle(tasks)
        first = {t: min(by[t], key=lambda r: LEN[r["task_id"]]) for t in tasks}
        chosen, tot = [], 0
        for t in tasks:
            l = LEN[first[t]["task_id"]]
            if tot + l <= budget: chosen.append(first[t]); tot += l
        for t in tasks:
            for r in by[t]:
                if r is not first[t] and tot + LEN[r["task_id"]] <= budget and first[t] in chosen:
                    chosen.append(r); tot += LEN[r["task_id"]]
        return chosen, tot

    def stats(rows, steps=None):
        kept = [r for r in rows if LEN[r["task_id"]] <= MAX_LEN]
        lens = [LEN[r["task_id"]] for r in kept]
        bins = pack_batched(lens, MAX_LEN, 1000)
        mean = sum(bins) / len(bins)
        steps = steps or round(REPLAY_ATTENDED / mean)
        rs, ts = collections.Counter(), collections.Counter()
        for r in kept: rs[src(r["task_id"])] += 1; ts[src(r["task_id"])] += LEN[r["task_id"]]
        return {"rows_in_file": len(rows), "rows_kept_by_halo": len(kept), "rows_dropped_over_8192": len(rows) - len(kept),
                "kept_tokens": sum(lens), "packed_rows_est": len(bins), "mean_packed_row_tokens_est": round(mean, 1),
                "max_steps": steps, "est_attended_tokens": round(steps * mean),
                "rows_by_source": dict(sorted(rs.items())), "tokens_by_source": dict(sorted(ts.items())),
                "token_share_pct": {k: round(100 * v / sum(lens), 2) for k, v in sorted(ts.items())}}

    g_rows, g_tok = pick_arcgen(REARC_KEPT_TOKENS)
    armg = base + g_rows
    random.Random(SEED).shuffle(armg)
    write(a.out / "train.jsonl", armg); write(a.out / "validation.jsonl", val)
    s = stats(armg, steps=800)
    s.update(train_sha256=digest(a.out / "train.jsonl"), validation_sha256=digest(a.out / "validation.jsonl"),
             description="mix rows minus 400 Re-ARC rows, plus ARC-GEN rows token-matched to the Re-ARC kept tokens (1,697,204)",
             seed=SEED, mix_train_sha256=MIX_SHA, excluded_rows_canonical_overlap=sorted(EXCL))
    (a.out / "manifest.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "excluded_rows_canonical_overlap"}, indent=1))
    if s["train_sha256"] != ARMG_SHA:
        print("WARNING: train.jsonl sha256 differs from the stage 2 file version C was trained after (" + ARMG_SHA + ")", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
