"""Batched, token-free ARC-AGI-2 eval for the Halo Competition (ft-inkling): Inkling-2-Mini base vs a PEFT LoRA adapter.

Standalone: the grid-stream checker is inlined (same logic as nsc/arc/grid_stream.py, sha256 0d828418...), so the
file has no dependency on the project package. Pure HF transformers + PEFT, bf16, greedy decoding.

Protocol (same as the reported numbers): 1 greedy guess per test input, reasoning_effort 0, max_new_tokens 2048,
generation stops per row when the JSON grid closes or can never become a grid; a task is solved only if all of its
test inputs are exact matches.

Batching: inputs are sorted by prompt length, left-padded with the pad token, and grouped so a batch holds at most
--batch-size rows and at most --padded-prompt-budget padded prompt tokens (rows x longest prompt in the batch).
Defaults (12, 24576) reproduce the batches of compare_arc.py (the overnight dev run) and of the lockbox runs: rows are
sorted by prompt length only (stable, eval-file order breaks ties) and the batches are ALWAYS planned over the full eval
file. --task-ids, --max-tasks, --batches and --shard-index/--shard-count only choose WHICH of those batches run, so a
subset run keeps the exact padding widths of the full run (bf16 greedy decoding can flip a token when the padding width
changes). A batch that holds a requested task runs whole, including the other tasks that share it.
use_cache=True. On CUDA OOM a batch is split in half.

Arms: with --adapter the base (adapter disabled) and the adapter are scored in one process with identical batching.
Without --adapter only the base model is scored. --arms selects a subset.

Seeds: decoding is greedy, so a seed only calls torch.manual_seed(seed) before each full repeat. --seed N runs one
repeat; --seeds 1 2 3 runs three.

No token: HF_TOKEN and friends are removed, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, token=False on every download.

Examples
  python eval_arc_batched.py --adapter LatentOne/inkling2-mini-arc-C-step800 --data ./validation.jsonl --out /tmp/arc-eval --seed 1
  python eval_arc_batched.py --data ./validation.jsonl --out /tmp/arc-eval --arms base --dry-run
  python eval_arc_batched.py --adapter ./frozen/version-C --data ./validation.jsonl --out /tmp/smoke --arms adapter \
      --task-ids 9565186b,17cae0c1,... --batch-size 8 --padded-prompt-budget 0
  python eval_arc_batched.py --adapter ./frozen/version-C --data ./validation.jsonl --out /tmp/parity --arms adapter \
      --seed 1 --batches 2,4          # run only full-file batches 2 and 4
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

for _var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    os.environ.pop(_var, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEV_SHA256 = "c2adb9fd4839ec503995e78623fef4e8fc4734fff0df763d67ce3289bdab231f"
MAX_NEW_TOKENS = 2048
ANSWER_PREFIX = "<|message_model|><|content_text|>"
EOS_IDS = [200006, 200010]
PAD_ID = 199999


# ---------------------------------------------------------------- grid helpers (inlined from nsc/arc/grid_stream.py)
def grid_stream_status(text: str) -> str:
    """Return ``open``, ``done``, or ``dead`` for a grid prefix."""
    characters = [character for character in text if not character.isspace()]
    count = len(characters)
    if count == 0:
        return "open"
    if characters[0] != "[":
        return "dead"
    index = 1
    rows = 0
    width = None
    if index == count:
        return "open"
    if characters[index] == "]":
        return "dead"
    while True:
        if index >= count:
            return "open"
        if characters[index] != "[":
            return "dead"
        index += 1
        columns = 0
        while True:
            if index >= count:
                return "open"
            if not characters[index].isdigit():
                return "dead"
            if index + 1 < count and characters[index + 1].isdigit():
                return "dead"
            index += 1
            columns += 1
            if columns > 30:
                return "dead"
            if index >= count:
                return "open"
            if characters[index] == ",":
                index += 1
                continue
            if characters[index] == "]":
                index += 1
                break
            return "dead"
        if columns == 0:
            return "dead"
        rows += 1
        if rows > 30:
            return "dead"
        if width is None:
            width = columns
        elif columns != width:
            return "dead"
        if index >= count:
            return "open"
        if characters[index] == ",":
            index += 1
            continue
        if characters[index] == "]":
            index += 1
            if index != count:
                return "dead"
            return "done"
        return "dead"


def closed_grid_text(text: str) -> str:
    """Return the shortest prefix that is one grid, or the original text."""
    kept: list[str] = []
    for character in text:
        kept.append(character)
        status = grid_stream_status("".join(kept))
        if status == "done":
            return "".join(kept)
        if status == "dead":
            return text
    return text


def parse_grid(text: str):
    try:
        grid = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30 or any(not isinstance(r, list) for r in grid):
        return None
    width = len(grid[0])
    if not 1 <= width <= 30 or any(len(r) != width for r in grid):
        return None
    if any(type(c) is not int or not 0 <= c <= 9 for r in grid for c in r):
        return None
    return grid


def test_input_grid(user_content: str):
    """The test input grid from a rendered prompt (<TEST_INPUT> ... </TEST_INPUT>), or None."""
    if "<TEST_INPUT>" not in user_content or "</TEST_INPUT>" not in user_content:
        return None
    return parse_grid(user_content.split("<TEST_INPUT>")[1].split("</TEST_INPUT>")[0].strip())


def is_copy_of_input(pred, test_input) -> bool:
    return pred is not None and test_input is not None and pred == test_input


# ---------------------------------------------------------------- data
def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve_data(spec: str, filename: str) -> Path:
    path = Path(spec)
    if path.is_file():
        return path
    if path.is_dir():
        return path / filename
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(spec, filename, repo_type="dataset", token=False))


def resolve_adapter(spec: str, revision: str | None) -> Path:
    path = Path(spec)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(spec, revision=revision, token=False,
                                  allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))


def read_rows(path: Path, expected_sha: str) -> list[dict]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha:
        raise SystemExit(f"eval data sha256 {digest} != expected {expected_sha} (pass --data-sha256 '' to skip)")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for row in rows:
        if parse_grid(row["messages"][1]["content"]) is None:
            raise SystemExit(f"bad truth grid in {row['task_id']}")
    return rows


def choose_batches(plan: list[list[dict]], max_tasks: int, shard_index: int, shard_count: int,
                   task_ids: list[str] | None, batch_indices: list[int] | None) -> list[int]:
    """Indices of the full-file batches to run. The plan is made over every input first; this only filters it."""
    ids = sorted({i["task_id"] for b in plan for i in b})
    if batch_indices is not None and (task_ids or max_tasks):
        raise SystemExit("--batches cannot be combined with --task-ids or --max-tasks")
    if batch_indices is not None:
        bad = sorted(set(batch_indices) - set(range(len(plan))))
        if bad:
            raise SystemExit(f"--batches {bad} outside 0..{len(plan) - 1}")
        chosen = sorted(set(batch_indices))
    else:
        if task_ids:
            missing = sorted(set(task_ids) - set(ids))
            if missing:
                raise SystemExit(f"--task-ids not in the eval file: {missing}")
            ids = [t for t in ids if t in set(task_ids)]
        if max_tasks:
            ids = ids[:max_tasks]
        wanted = set(ids)
        chosen = [k for k, b in enumerate(plan) if any(i["task_id"] in wanted for i in b)]
    return chosen[shard_index::shard_count]


def prepare(tokenizer, rows: list[dict]) -> list[dict]:
    items = []
    for order, row in enumerate(rows):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["messages"][0]["content"]}], tokenize=False, reasoning_effort=0.0
        ) + ANSWER_PREFIX
        items.append({
            "order": order, "task_id": row["task_id"], "test_index": row.get("test_index", 0),
            "truth": parse_grid(row["messages"][1]["content"]),
            "test_input": test_input_grid(row["messages"][0]["content"]),
            "prompt_ids": tokenizer.encode(prompt, add_special_tokens=False),
        })
    return items


# ---------------------------------------------------------------- batching
def plan_batches(items: list[dict], batch_size: int, padded_prompt_budget: int) -> list[list[dict]]:
    """Length-sorted (stable) batches: at most batch_size rows, and rows x longest prompt <= budget (0 = no budget)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    out: list[list[dict]] = []
    batch: list[dict] = []
    for item in sorted(items, key=lambda r: len(r["prompt_ids"])):  # stable: eval-file order breaks ties, as compare_arc.py
        too_many = len(batch) >= batch_size
        too_wide = bool(batch) and padded_prompt_budget > 0 and (len(batch) + 1) * len(item["prompt_ids"]) > padded_prompt_budget
        if batch and (too_many or too_wide):
            out.append(batch)
            batch = []
        batch.append(item)
    if batch:
        out.append(batch)
    return out


def left_pad(batch: list[dict], pad_id: int = PAD_ID) -> tuple[list[list[int]], list[list[int]], int]:
    """Left-pad every prompt in the batch to the longest prompt. Returns (ids, attention_mask, width)."""
    width = max(len(i["prompt_ids"]) for i in batch)
    ids = [[pad_id] * (width - len(i["prompt_ids"])) + list(i["prompt_ids"]) for i in batch]
    mask = [[0] * (width - len(i["prompt_ids"])) + [1] * len(i["prompt_ids"]) for i in batch]
    return ids, mask, width


def restore_order(records: list[dict]) -> list[dict]:
    """Put per-input records back into the eval file's order."""
    return sorted(records, key=lambda r: r["order"])


# ---------------------------------------------------------------- generation
def generate(model, tokenizer, items, gen, torch):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class GridStop(StoppingCriteria):
        def __init__(self, width: int):
            self.width, self.buffers, self.closed = width, None, None

        def __call__(self, input_ids, scores, **kwargs):
            batch, length = input_ids.shape
            if self.buffers is None:
                self.buffers, self.closed = [""] * batch, [False] * batch
            if length > self.width:
                for row, token in enumerate(input_ids[:, -1].tolist()):
                    if not self.closed[row]:
                        self.buffers[row] += tokenizer.decode([token], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        self.closed[row] = grid_stream_status(self.buffers[row]) != "open"
            return torch.tensor(self.closed, dtype=torch.bool, device=input_ids.device)

    try:
        device = model.get_input_embeddings().weight.device
        ids, mask, width = left_pad(items, gen.pad_token_id)
        ids_t = torch.tensor(ids, device=device)
        mask_t = torch.tensor(mask, device=device)
        with torch.inference_mode():
            out = model.generate(ids_t, attention_mask=mask_t, generation_config=gen, tokenizer=tokenizer,
                                 stopping_criteria=StoppingCriteriaList([GridStop(width)]))
        new = out[:, width:].cpu()
        texts = [closed_grid_text(tokenizer.decode(t, skip_special_tokens=True, clean_up_tokenization_spaces=False)) for t in new]
        counts = [int(t.ne(gen.pad_token_id).sum()) for t in new]
        return texts, counts
    except RuntimeError as exc:  # CUDA OOM: split the batch in half, down to 1
        if "out of memory" not in str(exc).lower() or len(items) <= 1:
            raise
    print(f"oom_fallback batch={len(items)}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(items) // 2
    a_texts, a_counts = generate(model, tokenizer, items[:mid], gen, torch)
    b_texts, b_counts = generate(model, tokenizer, items[mid:], gen, torch)
    return a_texts + b_texts, a_counts + b_counts


def score(rows: list[dict]) -> dict:
    by_task: dict[str, list[bool]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r["exact"])
    return {"tasks": len(by_task), "inputs": len(rows), "tasks_solved": sum(all(v) for v in by_task.values()),
            "inputs_solved": sum(r["exact"] for r in rows), "invalid": sum(not r["valid"] for r in rows),
            "copies_of_input": sum(r["copy_of_input"] and not r["exact"] for r in rows),
            "generated_tokens": sum(r["generated_tokens"] for r in rows)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None, help="public HF model repo id of the LoRA adapter, or a local adapter dir; omit to score the base only")
    ap.add_argument("--adapter-revision", default=None)
    ap.add_argument("--adapter-sha256", default="", help="optional expected sha256 of adapter_model.safetensors")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--data", required=True, help="public HF dataset repo id, a local dir, or a local .jsonl")
    ap.add_argument("--data-file", default="validation.jsonl")
    ap.add_argument("--data-sha256", default=DEV_SHA256, help="expected sha256 of the eval file ('' skips the check)")
    ap.add_argument("--out", required=True, type=Path, help="output dir, outside the repository tree")
    ap.add_argument("--seed", type=int, default=None, help="one repeat with this seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="repeats (default 1 2 3 when --seed is not given)")
    ap.add_argument("--arms", choices=["both", "base", "adapter"], default=None, help="default: both with --adapter, base without")
    ap.add_argument("--batch-size", type=int, default=12, help="max rows per batch (default 12, as compare_arc.py)")
    ap.add_argument("--padded-prompt-budget", type=int, default=24576,
                    help="max rows x longest prompt per batch, 0 = no limit (default 24576, as compare_arc.py)")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--attn-implementation", default=None,
                    help="optional transformers attn_implementation; default lets the Halo image pick its backend")
    ap.add_argument("--task-ids", default="", help="comma-separated task ids: run the full-file batches that hold them (smoke tests)")
    ap.add_argument("--max-tasks", type=int, default=0, help="run the batches that hold the first N tasks by sorted id (0 = all)")
    ap.add_argument("--batches", default="", help="comma-separated indices of full-file batches to run (e.g. 2,4); not with --task-ids/--max-tasks")
    ap.add_argument("--shard-index", type=int, default=0, help="run batches [shard-index::shard-count] of the chosen batches")
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="CPU only: resolve inputs, check hashes, tokenize, plan batches")
    return ap


def resolve_seeds_and_arms(ap, args) -> tuple[list[int], list[str]]:
    if args.seed is not None and args.seeds is not None:
        ap.error("pass --seed or --seeds, not both")
    seeds = [args.seed] if args.seed is not None else (args.seeds if args.seeds is not None else [1, 2, 3])
    arms_choice = args.arms or ("both" if args.adapter else "base")
    if arms_choice in ("both", "adapter") and not args.adapter:
        ap.error(f"--arms {arms_choice} needs --adapter")
    arms = ["base", "adapter"] if arms_choice == "both" else [arms_choice]
    if args.batch_size < 1 or args.padded_prompt_budget < 0:
        ap.error("--batch-size must be >= 1 and --padded-prompt-budget >= 0")
    if not 0 <= args.shard_index < args.shard_count:
        ap.error("shard index outside shard count")
    return seeds, arms


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    seeds, arms = resolve_seeds_and_arms(ap, args)
    here = Path(__file__).resolve().parent
    out = args.out.resolve()
    if out == here or here in out.parents or (here.parent / ".git").exists() and here.parent in out.parents:
        ap.error("--out must be outside the repository tree")

    started = time.time()
    data_path = resolve_data(args.data, args.data_file)
    task_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()] or None
    batch_indices = [int(b) for b in args.batches.split(",") if b.strip()] if args.batches.strip() else None
    rows = read_rows(data_path, args.data_sha256)
    if not rows:
        raise SystemExit("empty eval file")
    adapter_dir, adapter_sha = None, None
    if args.adapter:
        adapter_dir = resolve_adapter(args.adapter, args.adapter_revision)
        adapter_file = adapter_dir / "adapter_model.safetensors"
        if not adapter_file.is_file() or not (adapter_dir / "adapter_config.json").is_file():
            raise SystemExit(f"{args.adapter}: needs adapter_config.json and adapter_model.safetensors")
        adapter_sha = sha256_file(adapter_file)
        if args.adapter_sha256 and adapter_sha != args.adapter_sha256:
            raise SystemExit(f"adapter sha256 {adapter_sha} != expected {args.adapter_sha256}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, token=False)
    items = prepare(tokenizer, rows)
    full_plan = plan_batches(items, args.batch_size, args.padded_prompt_budget)  # always over the whole file
    run_indices = choose_batches(full_plan, args.max_tasks, args.shard_index, args.shard_count, task_ids, batch_indices)
    if not run_indices:
        raise SystemExit("no batches selected")
    plan = [full_plan[k] for k in run_indices]
    run_items = [i for b in plan for i in b]
    meta = {
        "script": "eval_arc_batched.py", "model": args.model, "revision": args.revision,
        "adapter": args.adapter, "adapter_sha256": adapter_sha,
        "data": args.data, "data_sha256": sha256_file(data_path), "tasks": len({i["task_id"] for i in run_items}),
        "inputs": len(run_items), "arms": arms, "seeds": seeds,
        "full_file_tasks": len({r["task_id"] for r in rows}), "full_file_inputs": len(rows),
        "full_file_batches": len(full_plan), "full_file_batch_sizes": [len(b) for b in full_plan],
        "batches": len(plan), "batch_indices_run": run_indices, "batch_sizes": [len(b) for b in plan],
        "max_prompt_tokens": max(len(i["prompt_ids"]) for i in run_items),
        "batch_size": args.batch_size, "padded_prompt_budget": args.padded_prompt_budget,
        "max_new_tokens": args.max_new_tokens, "attn_implementation": args.attn_implementation or "image default",
        "decoding": "greedy", "token_used": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps({"dry_run": True, **meta, "elapsed_s": round(time.time() - started, 1)}))
        return

    import torch
    from transformers import AutoModelForImageTextToText, GenerationConfig

    load_kwargs = {"revision": args.revision, "token": False, "dtype": torch.bfloat16,
                   "device_map": {"": "cuda:0"}, "experts_implementation": "grouped_mm"}
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    t0 = time.time()
    base = AutoModelForImageTextToText.from_pretrained(args.model, **load_kwargs)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(adapter_dir), adapter_name="adapter").eval()
    else:
        model = base.eval()
    meta["load_s"] = round(time.time() - t0, 1)
    meta["attn_implementation_loaded"] = getattr(model.config, "_attn_implementation", None)
    gen = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True,
                           eos_token_id=EOS_IDS, pad_token_id=PAD_ID)
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        preds = []
        timing = {}
        for arm in arms:
            t_arm = time.time()
            ctx = model.disable_adapter() if (arm == "base" and adapter_dir is not None) else nullcontext()
            arm_records = []
            with ctx:
                for index, batch in zip(run_indices, plan, strict=True):
                    t_b = time.time()
                    texts, counts = generate(model, tokenizer, batch, gen, torch)
                    secs = time.time() - t_b
                    for item, text, count in zip(batch, texts, counts, strict=True):
                        grid = parse_grid(text)
                        arm_records.append({
                            "order": item["order"], "seed": seed, "arm": arm, "task_id": item["task_id"],
                            "test_index": item["test_index"], "batch": index, "prompt_tokens": len(item["prompt_ids"]),
                            "generated_tokens": count, "valid": grid is not None, "exact": grid == item["truth"],
                            "copy_of_input": is_copy_of_input(grid, item["test_input"]), "text": text,
                        })
                    print(f"seed {seed} {arm}: batch {index} (of {len(full_plan)} in the full file), {len(batch)} inputs, {secs:.1f}s", flush=True)
            timing[arm] = round(time.time() - t_arm, 1)
            preds.extend(restore_order(arm_records))
        (out / f"predictions-seed{seed}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
        result = {"seed": seed, **{arm: score([p for p in preds if p["arm"] == arm]) for arm in arms},
                  "generation_s": timing}
        per_seed.append(result)
        print(json.dumps(result), flush=True)
    summary = {"metric": "ARC-AGI-2 task-level exact match, 1 greedy guess", **meta}
    for arm in arms:
        summary[f"{arm}_tasks_solved"] = [r[arm]["tasks_solved"] for r in per_seed]
    summary.update({"per_seed": per_seed, "elapsed_s": round(time.time() - started, 1)})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
