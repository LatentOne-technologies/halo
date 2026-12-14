"""CPU checks for eval_arc_batched.py (run by tests/test_eval_arc_batched.py, or directly: python3 tests/eval_arc_batched_checks.py)."""
import importlib.util, json, subprocess, sys, random
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent   # the neural-search-compilation folder
spec = importlib.util.spec_from_file_location("eab", HERE / "eval_arc_batched.py")
eab = importlib.util.module_from_spec(spec); spec.loader.exec_module(eab)
ROOT = HERE
passed = 0
def ok(cond, name):
    global passed
    if not cond:
        print("FAIL", name); sys.exit(1)
    passed += 1; print("ok", name)

# grid_stream identical to project copy
gs = ROOT / "src/nsc/arc/grid_stream.py"
if gs.is_file():
    s2 = importlib.util.spec_from_file_location("gs", gs); g = importlib.util.module_from_spec(s2); s2.loader.exec_module(g)
    samples = ["", "[", "[[", "[[1", "[[1]", "[[1]]", "[[1,2],[3,4]]", "[[1,2],[3]]", "[[1,2", "x", "[[]]", "[[1]]x",
               "[[1, 2],\n [3, 4]]", "[[10]]", "[[1,2],[3,4]", "[" * 3, "[[1,2],[3,4]]]"]
    ok(all(eab.grid_stream_status(s) == g.grid_stream_status(s) and eab.closed_grid_text(s) == g.closed_grid_text(s) for s in samples),
       "inlined grid_stream matches nsc/arc/grid_stream.py")

# left padding
batch = [{"prompt_ids": [5, 6, 7]}, {"prompt_ids": [1]}, {"prompt_ids": [8, 9]}]
ids, mask, width = eab.left_pad(batch, pad_id=0)
ok(width == 3, "left_pad width")
ok(ids == [[0, 5, 6][:0] + [0] * 0 + [5, 6, 7], [0, 0, 1], [0, 8, 9]], "left_pad ids are left padded")
ok(mask == [[1, 1, 1], [0, 0, 1], [0, 1, 1]], "left_pad mask")
ok(all(len(x) == width for x in ids + mask), "left_pad rectangular")
ok(all(i[-1] == p["prompt_ids"][-1] for i, p in zip(ids, batch)), "left_pad keeps last real token at the right edge")

# sorting and index restoration
random.seed(0)
items = [{"order": k, "task_id": f"t{k:02d}", "test_index": 0, "prompt_ids": [0] * random.randint(1, 50)} for k in range(40)]
for bs, budget in ((1, 23000), (4, 23000), (12, 60), (12, 0), (16, 0)):
    plan = eab.plan_batches(items, bs, budget)
    flat = [it for b in plan for it in b]
    ok(sorted(it["order"] for it in flat) == list(range(40)), f"plan covers every input once bs={bs} budget={budget}")
    ok(all(len(b) <= bs for b in plan), f"batch size limit bs={bs}")
    ok(budget == 0 or all(len(b) * max(len(i["prompt_ids"]) for i in b) <= budget or len(b) == 1 for b in plan), f"budget respected bs={bs}")
    lens = [len(it["prompt_ids"]) for it in flat]
    ok(lens == sorted(lens), f"length sorted bs={bs}")
    records = [{"order": it["order"]} for b in plan for it in b]
    random.shuffle(records)
    ok([r["order"] for r in eab.restore_order(records)] == list(range(40)), f"index restoration bs={bs}")
# defaults reproduce eval_arc.py batching on the dev file if tokenizer available
ok(len(eab.plan_batches(items, 1, 0)) == 40, "batch size 1 gives one batch per input")

# grid parsing
ok(eab.parse_grid("[[1,2],[3,4]]") == [[1, 2], [3, 4]], "parse valid grid")
ok(eab.parse_grid("[[1,2],[3]]") is None, "parse rejects ragged grid")
ok(eab.parse_grid("[[1,2],[3,x]]") is None, "parse rejects non-int")
ok(eab.parse_grid("[[1.0]]") is None, "parse rejects float")
ok(eab.parse_grid("[[true]]") is None, "parse rejects bool")
ok(eab.parse_grid("[]") is None, "parse rejects empty")
ok(eab.parse_grid("[[1,2]") is None, "parse rejects truncated")
ok(eab.parse_grid(json.dumps([[0] * 31])) is None, "parse rejects >30 cols")
ok(eab.parse_grid("[[10]]") is None, "parse rejects colour 10")

# copy detection
prompt = "x\n<TEST_INPUT>\n[[1,2],[3,4]]\n</TEST_INPUT>"
ti = eab.test_input_grid(prompt)
ok(ti == [[1, 2], [3, 4]], "test input extracted from prompt")
ok(eab.is_copy_of_input([[1, 2], [3, 4]], ti), "copy detected")
ok(not eab.is_copy_of_input([[1, 2], [3, 5]], ti), "non-copy not flagged")
ok(not eab.is_copy_of_input(None, ti), "invalid prediction is not a copy")
dev = ROOT / "data/validation.jsonl"
if dev.is_file():
    rows = [json.loads(l) for l in dev.read_text().splitlines() if l.strip()]
    ok(all(eab.test_input_grid(r["messages"][0]["content"]) is not None for r in rows), "test input parsed for all 107 dev prompts")

# exact-match scoring, task level
recs = [
    {"task_id": "a", "exact": True, "valid": True, "copy_of_input": False, "generated_tokens": 5},
    {"task_id": "b", "exact": True, "valid": True, "copy_of_input": False, "generated_tokens": 5},
    {"task_id": "b", "exact": False, "valid": True, "copy_of_input": True, "generated_tokens": 5},
    {"task_id": "c", "exact": False, "valid": False, "copy_of_input": False, "generated_tokens": 5},
]
s = eab.score(recs)
ok(s["tasks"] == 3 and s["tasks_solved"] == 1 and s["inputs_solved"] == 2 and s["invalid"] == 1 and s["copies_of_input"] == 1,
   "task solved only when all its inputs are exact")

# CLI flags
ap = eab.build_parser()
a = ap.parse_args(["--data", "d", "--out", "/tmp/x", "--seed", "7", "--batch-size", "16"])
ok(eab.resolve_seeds_and_arms(ap, a) == ([7], ["base"]), "--seed and base-only without adapter")
a = ap.parse_args(["--data", "d", "--out", "/tmp/x", "--adapter", "ad"])
ok(eab.resolve_seeds_and_arms(ap, a) == ([1, 2, 3], ["base", "adapter"]), "default 3 seeds, both arms with adapter")
a = ap.parse_args(["--data", "d", "--out", "/tmp/x", "--adapter", "ad", "--seeds", "4", "5", "--arms", "adapter", "--padded-prompt-budget", "0"])
ok(eab.resolve_seeds_and_arms(ap, a) == ([4, 5], ["adapter"]) and a.padded_prompt_budget == 0, "--seeds, --arms adapter, budget 0")
for bad in (["--data", "d", "--out", "/tmp/x", "--seed", "1", "--seeds", "2"],
            ["--data", "d", "--out", "/tmp/x", "--arms", "adapter"],
            ["--data", "d", "--out", "/tmp/x", "--batch-size", "0"]):
    p = subprocess.run([sys.executable, str(HERE / "eval_arc_batched.py"), *bad, "--dry-run"], capture_output=True, text=True)
    ok(p.returncode != 0, f"CLI rejects {bad[4:]}")
p = subprocess.run([sys.executable, str(HERE / "eval_arc_batched.py"), "--help"], capture_output=True, text=True)
ok(p.returncode == 0 and "--batch-size" in p.stdout and "--seed " in p.stdout, "--help")

# ---- phase 1: full-file batch planning, then subset selection (must reproduce compare_arc.py's batches)
import ast, os
ap = eab.build_parser()
a = ap.parse_args(["--data", "d", "--out", "/tmp/x"])
ok(a.padded_prompt_budget == 24576 and a.batch_size == 12, "defaults are 12 / 24576 (compare_arc.py)")

def compare_arc_batch_items():
    """Load MAX_BATCH_SIZE, PADDED_PROMPT_BUDGET and batch_items verbatim from compare_arc.py without importing torch."""
    src = (ROOT / "compare_arc.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("MAX_BATCH_SIZE", "PADDED_PROMPT_BUDGET") for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "batch_items")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "compare_arc_extract", "exec"), ns)
    return ns["batch_items"], ns["MAX_BATCH_SIZE"], ns["PADDED_PROMPT_BUDGET"]

ref_path = ROOT / "compare_arc.py"
if ref_path.is_file():
    batch_items, MB, PB = compare_arc_batch_items()
    ok((MB, PB) == (12, 24576), "compare_arc.py constants are 12 / 24576")
    random.seed(1)
    # synthetic items with many equal prompt lengths: tie-breaking must follow the eval-file order, as compare_arc.py does
    syn = [{"order": k, "task_id": f"z{random.randint(0, 99):02d}", "test_index": k % 2, "prompt_ids": [0] * random.choice([300, 300, 900, 900, 1500, 4000, 5000, 9000])} for k in range(120)]
    keys = lambda plan: [[(i["task_id"], i["test_index"], i["order"]) for i in b] for b in plan]
    ok(keys(eab.plan_batches(syn, 12, 24576)) == keys(list(batch_items(syn))), "synthetic ties: plan_batches == compare_arc.batch_items (same rows, same order)")

# subset selection keeps the full-file batches
syn = [{"order": k, "task_id": f"t{k // 2:02d}", "test_index": k % 2, "prompt_ids": [0] * (100 + 400 * k)} for k in range(30)]
full = eab.plan_batches(syn, 12, 24576)
ok(len(full) > 3, "synthetic plan has several batches")
for target in ("t00", "t07", "t14"):
    idx = eab.choose_batches(full, 0, 0, 1, [target], None)
    ok(len(idx) >= 1 and all(any(i["task_id"] == target for i in full[k]) for k in idx), f"--task-ids {target} selects only batches that hold it")
    ok(all(full[k] is eab.plan_batches(syn, 12, 24576)[k] or full[k] == eab.plan_batches(syn, 12, 24576)[k] for k in idx), f"batch {target} identical to the full-file plan")
ok(eab.choose_batches(full, 0, 0, 1, None, [2, 0]) == [0, 2], "--batches 2,0 -> [0, 2]")
ok(eab.choose_batches(full, 0, 0, 1, None, None) == list(range(len(full))), "no filter -> every batch")
ok(sorted(k for s_ in range(3) for k in eab.choose_batches(full, 0, s_, 3, None, None)) == list(range(len(full))), "shards cover every batch once")
ok(eab.choose_batches(full, 1, 0, 1, None, None) == [k for k, b in enumerate(full) if any(i["task_id"] == "t00" for i in b)], "--max-tasks 1 picks the batches of the first task id")
for bad in (dict(max_tasks=0, shard_index=0, shard_count=1, task_ids=["nope"], batch_indices=None),
            dict(max_tasks=0, shard_index=0, shard_count=1, task_ids=None, batch_indices=[99]),
            dict(max_tasks=0, shard_index=0, shard_count=1, task_ids=["t00"], batch_indices=[0])):
    try:
        eab.choose_batches(full, **bad); ok(False, f"choose_batches rejects {bad}")
    except SystemExit:
        ok(True, f"choose_batches rejects {list(bad.values())}")

# real dev file: 107 prompts -> compare_arc.py's 16 overnight batches; e048c9ed / 973e499e keep batches 2 / 4 when requested alone
dev_file = ROOT / "data/validation.jsonl"
if dev_file.is_file() and ref_path.is_file():
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(eab.MODEL, revision=eab.REVISION)
    except Exception as exc:  # tokenizer not cached here: the Modal parity job runs this check instead
        tok = None; print("skip dev-file batch check (no tokenizer):", type(exc).__name__)
    if tok is not None:
        drows = eab.read_rows(dev_file, eab.DEV_SHA256)
        ditems = eab.prepare(tok, drows)
        dplan = eab.plan_batches(ditems, 12, 24576)
        ok([len(b) for b in dplan] == [12, 12, 12, 12, 12, 9, 7, 7, 6, 5, 3, 3, 2, 2, 2, 1], "dev file: 16 overnight batches, sizes match")
        ok(keys(dplan) == keys(list(batch_items(ditems))), "dev file: batch composition and row order identical to compare_arc.batch_items")
        ok(eab.choose_batches(dplan, 0, 0, 1, ["e048c9ed"], None) == [2], "dev file: --task-ids e048c9ed runs full-file batch 2")
        ok(eab.choose_batches(dplan, 0, 0, 1, ["973e499e"], None) == [4], "dev file: --task-ids 973e499e runs full-file batch 4")
        ok(max(len(i["prompt_ids"]) for i in dplan[4]) == 2005, "dev file: batch 4 pads to 2005 tokens as overnight")
        ok(eab.choose_batches(dplan, 0, 0, 1, ["9565186b","17cae0c1","e048c9ed","973e499e","5b526a93","2e65ae53","981add89","1d0a4b61","7df24a62","484b58aa"], None) != [], "dev file: the 10 smoke tasks map to full-file batches")
print(f"ALL {passed} CHECKS PASSED")
