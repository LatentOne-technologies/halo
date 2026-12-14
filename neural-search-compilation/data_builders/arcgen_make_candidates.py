"""Turn ARC-GEN samples into training rows: up to 2 rows per task, 3 demonstrations + 1 test pair each, seed 42.

  python data_builders/arcgen_make_candidates.py --samples <arcgen_samples.json> --out <arcgen_candidates.jsonl>
Output sha256 fcef9986935db38aa42fa0cacbf58f2c76b8faaec7e2f39749e11c4e3e54130e (1,378 rows).
"""
import argparse, json, random
from pathlib import Path


def g(x): return json.dumps(x, separators=(",", ":"))


def colors_ok(demos, test_in, test_out):
    """Every colour of the test input appears in the demo inputs, and every colour of the test output appears in the demo
    outputs or the test input (a test must not need a colour the demos never show)."""
    din = {c for p in demos for r in p["input"] for c in r}
    dout = {c for p in demos for r in p["output"] for c in r}
    tin = {c for r in test_in for c in r}; tout = {c for r in test_out for c in r}
    return tin <= din and tout <= (dout | tin)


def render(train, test_in):
    s = "Infer the grid transformation from the examples. Return only the output grid as a JSON array.\n<VISIBLE>\n"
    s += "".join(f"Input: {g(p['input'])}\nOutput: {g(p['output'])}\n" for p in train)
    return s + f"</VISIBLE>\n<TEST_INPUT>\n{g(test_in)}\n</TEST_INPUT>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    S = json.loads(a.samples.read_text())
    rng = random.Random(42)
    out, rej = [], {"test_only_colour": 0, "too_few_samples": 0}
    for tid in sorted(S):
        ss = list(S[tid]); rng.shuffle(ss)
        k = 0; used = 0
        while k < 2 and used + 4 <= len(ss):
            chunk = ss[used:used + 4]
            ok = None
            for t in range(4):  # pick a test that passes the test-only-colour gate
                demos = [c for j, c in enumerate(chunk) if j != t]
                if colors_ok(demos, chunk[t]["input"], chunk[t]["output"]): ok = (demos, chunk[t]); break
            used += 4
            if not ok: rej["test_only_colour"] += 1; continue
            demos, test = ok
            out.append({"task_id": f"arcgen:{tid}:{k}", "messages": [
                {"role": "user", "content": render(demos, test["input"])},
                {"role": "assistant", "content": g(test["output"])}]})
            k += 1
        if k == 0: rej["too_few_samples"] += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out: f.write(json.dumps(r, sort_keys=True) + "\n")
    print(len(out), len({r["task_id"].split(":")[1] for r in out}), rej)


if __name__ == "__main__":
    main()
