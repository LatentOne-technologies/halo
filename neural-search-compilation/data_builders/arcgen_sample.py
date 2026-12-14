"""Sample verified ARC-GEN instances for the ARC-AGI-2 training tasks that ARC-GEN covers (never a held-out id). CPU only.

ARC-GEN (google/ARC-GEN, Apache-2.0) ships a generator for many ARC tasks. For each covered task id that is in the 800-task
training split, this draws up to 16 inputs with deterministic seeds and keeps a sample only if it passes every gate:
  gate 0  the generator's validate() reproduces the official ARC-AGI-2 pairs of that task (recorded, not enforced per sample)
  gates   same seed twice gives the same pair, grid is 1..30 x 1..30 with cells 0..9, input != output, input not seen
          before and not an official input of that task, generation under 10 s
Run it from a clone of ARC-GEN pinned at commit a15cbdb44c776610aeeb9f487a06af875d3d0878:

  python data_builders/arcgen_sample.py --arc-gen <ARC-GEN clone> --nsc-root <neural-search-compilation folder> --out <folder>
Writes <folder>/arcgen_samples.json and <folder>/arcgen_sample_report.json, then run arcgen_make_candidates.py.
"""
import argparse, hashlib, json, os, random, signal, sys
from multiprocessing import Pool
from pathlib import Path

N = 16  # samples per task
ARC_GEN_COMMIT = "a15cbdb44c776610aeeb9f487a06af875d3d0878"
AG = REF = None


class TO(Exception): pass
def _h(*a): raise TO()


def ok_grid(g):
    return (isinstance(g, list) and 1 <= len(g) <= 30 and 1 <= len(g[0]) <= 30 and all(len(r) == len(g[0]) for r in g)
            and all(isinstance(c, int) and 0 <= c <= 9 for r in g for c in r))


def work(tid):
    sys.path.insert(0, AG); os.chdir(AG)
    import task_list
    gen, val = task_list.task_list()[tid]
    signal.signal(signal.SIGALRM, _h)
    rep = {"task_id": tid, "errors": 0, "timeouts": 0, "nondeterministic": 0, "bad_grid": 0, "identity": 0, "duplicate": 0}
    exp = json.load(open(f"{REF}/{tid}.json"))
    try:
        signal.alarm(20); v = val(); signal.alarm(0)
        k = lambda ps: sorted(json.dumps(p, sort_keys=True) for p in ps)
        rep["validate_matches_official"] = k(v["train"] + v["test"]) == k(exp["train"] + exp["test"])
    except BaseException:
        signal.alarm(0); rep["validate_matches_official"] = False
    official = {json.dumps(p["input"]) for p in exp["train"] + exp["test"]}
    samples, seen = [], set()
    for i in range(N + 8):
        if len(samples) >= N: break
        seed = int(hashlib.sha256(f"round1:{tid}:{i}".encode()).hexdigest()[:8], 16)
        try:
            outs = []
            for _ in range(2):  # determinism gate: same seed twice
                random.seed(seed)
                signal.alarm(10); ex = gen(); signal.alarm(0)
                outs.append((ex["input"], ex["output"]))
        except TO:
            rep["timeouts"] += 1; continue
        except BaseException:
            signal.alarm(0); rep["errors"] += 1; continue
        (I, O), (I2, O2) = outs
        if I != I2 or O != O2: rep["nondeterministic"] += 1; continue
        if not ok_grid(I) or not ok_grid(O): rep["bad_grid"] += 1; continue
        if I == O: rep["identity"] += 1; continue
        kk = json.dumps(I)
        if kk in seen or kk in official: rep["duplicate"] += 1; continue
        seen.add(kk); samples.append({"input": I, "output": O, "seed": seed})
    rep["accepted"] = len(samples)
    return rep, samples


def main():
    global AG, REF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arc-gen", type=Path, required=True, help="clone of google/ARC-GEN")
    ap.add_argument("--nsc-root", type=Path, required=True, help="folder with data/raw/ARC-AGI-2 and data/manifests/split_ids.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    AG = str(a.arc_gen.resolve()); REF = str(a.nsc_root / "data/raw/ARC-AGI-2/data/training")
    a.out.mkdir(parents=True, exist_ok=True)
    sp = json.loads((a.nsc_root / "data/manifests/split_ids.json").read_text())["ids"]
    held = set(sp["arc_dev"]) | set(sp["arc_lockbox"]) | set(sp["arc_public_eval"])
    sys.path.insert(0, AG)
    import task_list
    covered = sorted(set(task_list.task_list()) & set(sp["arc_train"]))   # the generators are only ever called for training ids
    assert not set(covered) & held and set(covered) <= set(sp["arc_train"])
    print(len(covered), "covered training tasks")
    with Pool(a.workers) as p:
        res = p.map(work, covered, chunksize=4)
    (a.out / "arcgen_samples.json").write_text(json.dumps({r["task_id"]: s for (r, s) in res}))
    (a.out / "arcgen_sample_report.json").write_text(json.dumps([r for r, _ in res], indent=0))
    import collections
    tot = collections.Counter()
    for r, _ in res:
        for k, v in r.items():
            if isinstance(v, (int, bool)) and k != "task_id": tot[k] += int(v)
    print(dict(tot), "tasks with >=4 samples:", sum(r["accepted"] >= 4 for r, _ in res))


if __name__ == "__main__":
    main()
