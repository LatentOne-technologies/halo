# Play 2: stage-4 refinement of Version C (Version D). Result: did not beat C. C stays the champion.

Written Dec 12, 2026 (IST evening). Approved by Harsh in t105u (run Play 1 then Play 2; polish C if neither clears its bar).

## What ran
- **Path A: stage 4 warm-started from frozen C** (r32 -> r32, attention-only pure PEFT, same 6 targets, alpha 64, scaling 2.0). The existing trainer (overnight-r32 continue_sft_r32.py hook) handled it. Our copy of restore_r32.py needed one guard: skip the "dead new rank" check when no rank is added, plus a check that a same-rank restore covers every live LoRA tensor. Unit-tested on CPU. Real run: 288/288 C tensors restored, max abs diff 0.0, Adam eps 1e-12, 19,562,496 trainable params, 0 non-LoRA.
- Recipe = C's recipe except: lr 3.33e-5 (1/3 of C's 1e-4), cosine, warmup 20, 400 steps, the new pool. Seed 42, packing BFD 8192.
- Files: `play2_finetune/` (scripts, data, logs, summaries).

## Data: pool_stage4_clean (sha256 21edc47a...)
- 1,000 rows, 3.30M tokens, about 405 packed rows (0.99 epoch at 400 steps), 587 tasks. All rows are new D4 x colour x demo-shuffle x leave-one-out views of **ARC-AGI-2 train-split puzzles only** (split_ids arc_train). Seed 20261213, new orientation phase. Every prompt is new compared with armg, realviews, pool_warm and pool_fresh. No ARC-GEN rows.
- Strictly non-identity: tasks with any identity pair are excluded (6), and 0 rows contain one.
- Hard proxy: every target answer has more than 100 cells or changes size. 64.9% of answers have more than 100 cells (C's pool: 42.3%). 418 rows change size. Answer cells: 351 at 100 or fewer, 363 at 101-225, 199 at 226-400, 87 at 401-900.
- Leakage (leak_check_pools.py against dev, lockbox and public eval: task ids, exact grids, exact pairs, D4 x colour-canonical pairs, near-duplicates): **0 hits on every check**. Integrity check: 0 dev, 0 lockbox and 0 public-eval task ids, 0 held-id substrings, prompt format byte-identical to C's renderer (0 mismatches). Under the Halo image tokenizer: max 8,182 tokens per row, 0 rows over 8,192.

## Training (Modal app ap-T1aoHFj6dGJWErinVcgILj, 1 H200)
- 400/400 steps in 21:39 (3.25 s/it). Loss went from 0.0412 at the start to a last-50 mean of 0.0318 (overall mean 0.0398). Max grad norm 5.58. All values finite. Adapter sha256 4e0d22789303bd51d32dedc8293da342944f12b9d5d9b48cd8caaec38f3c682f, volume path eggbot-play2/D_stage4_from_C-20261212T130341Z-608b58c8/checkpoints/checkpoint-400.
- The logger shows entropy 12.21 and mean_token_accuracy 0 at every step. C's own training log shows the same values, so this is a Halo logging quirk and not a collapse.

## Dev eval (Modal app ap-gegOXd1RzA8uwa35oiPPU4, 4 H200 shards, eval_arc_batched.py 12 / 24576, full-file batches)
**Incomplete.** Shards 0-2 finished: 84 of 107 inputs, covering 79 of 100 tasks completely. While shard 3 was running, Modal returned `ConflictError: workspace ... is disabled` and stopped the app. Shard 3 never wrote predictions.

On the 79 fully scored tasks:
| | tasks | inputs (of 84) | invalid | wrong size | copies | >100-cell solved | miss cell acc | should-change right | near miss 1-5 |
|---|---|---|---|---|---|---|---|---|---|
| base | 6 | 7 | 1 | 15 | 8 | 1/36 | 0.7511 | 34.6% | 11 |
| C | 14 | 15 | 1 | 9 | 6 | 3/36 | 0.8090 | 44.6% | 15 |
| **D** | **11** | 12 | 2 | 8 | 5 | 2/36 | 0.7861 | 48.1% | 17 |

- D vs C (exact McNemar, tasks): D-only 0, C-only 3 (9565186b, e048c9ed, f8b3ba0a), p = 0.25.
- D vs base: D-only 5, base-only 0, p = 0.0625.
- On the 21 unscored tasks, C solves 5 and base solves 0. D could reach the 21/100 gate only by solving at least 10 of those 21, twice C's count. If D matched C there, D would score 16/100. **Gate (21/100) failed, and lockbox was skipped.**
- Read: the low-lr hard-example refinement moved D toward editing more cells (should-change right 48.1% vs 44.6%, fewer copies). It lost exact solves and cell accuracy. This fits the overnight pattern: every post-armg continuation stays within about 2 tasks of 16 to 19.

## Cost
About 0.4 H200-h for training plus about 0.69 H200-h for the dev shards, plus a CPU smoke: roughly $5 to $6 at $4.5 to $5.8 per H200-hour.
