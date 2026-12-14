# Submission

<!-- Version C. One page at most. Every number here is also in submission.yaml. Timed 3-seed run done: run minutes 281.05, repeats 3. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @LatentOne-technologies
- Public fork: https://github.com/LatentOne-technologies/halo, branch of the public fork that holds the final code: ft-inkling
- Writeup: https://huggingface.co/spaces/LatentOne/inkling2-mini-arc

## What changed and why

We post-train Inkling-2-Mini with Halo SFT so it solves more ARC-AGI-2 puzzles with one greedy guess. The adapter is a LoRA on attention only (q, k, v, relative_position_bias, o_proj, o_proj gate). It is trained in three warm-started stages: mix-800 (rank 16, 2,470 rows), armg (rank 16, 2,749 rows), then version C (rank 32, alpha 64, armg zero-padded to rank 32, 2,247 rows of new rule-preserving views plus ARC-GEN rows, 800 steps). Padding is exact, so C starts as armg. The loss is on the answer only. Dev and lockbox are 100 ARC-AGI-2 training-directory tasks each, held out by a task-id hash; the public evaluation set was never opened. Code, recipes, data builders and eval are in neural-search-compilation/ (configs/halo/, data_builders/, train_hooks/, train_C_3stage.sh, eval_arc_batched.py). The adapter and the full training data are public on Hugging Face: model https://huggingface.co/LatentOne/inkling2-mini-arc-C-step800, dataset https://huggingface.co/datasets/LatentOne/arc-agi-2-halo-inkling.

## Result

ARC-AGI-2 dev, 100 tasks / 107 test inputs, one greedy guess, task-level exact match, H200, one timed job with base and C in the same process, 3 seeds: base 7, version C 19 (inputs: 8 and 20) in every seed. An earlier separate base job scored 6 tasks (7 inputs). Lockbox (100 tasks, never trained on): C 13 tasks / 14 inputs; the base model solves 5 tasks / 7 inputs there (C wins 8 tasks, base wins none, exact p = 0.0078). Pooled over dev and lockbox: C 32 of 200, base 11 of 200, paired 21-0 (p about 1e-6). Training seed 42; decoding is greedy. Repeats: 3 (seeds 1, 2, 3 of the final command, Modal app ap-YcLYUAswCmiB9rphmEAg5o). Decoding is greedy, so the three seeds gave identical outputs.

After C we tried two more things and kept neither: 4-view voting with frozen C reached 21 of 100 on dev (gate 22, single view 19, oracle of the four views 26), and a fourth training stage from C ("Version D") scored 11 against C's 14 on the 79 dev tasks that finished before the Modal budget cap.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
python neural-search-compilation/eval_arc_batched.py --adapter LatentOne/inkling2-mini-arc-C-step800 --adapter-sha256 928eedcc2a7fabff6d67ee076949b61fe3de43fd41535c871ea217b13efa446c --data LatentOne/arc-agi-2-halo-inkling --data-file eval/dev_100/validation.jsonl --out /tmp/nsc-arc-eval --batch-size 12 --padded-prompt-budget 24576 --seeds 1 2 3
```

1 GPU, H200, 281.05 minutes for the whole command (3 seeds, base and C in each seed; about 94 minutes per seed). Training: `NSC_DATASET_REPO=LatentOne/arc-agi-2-halo-inkling bash neural-search-compilation/train_C_3stage.sh` runs the three stages inside the Halo image (the frozen adapter itself was trained by Hugging Face Jobs for stage 1 and Modal for stages 2 and 3, with the same recipes and restore hooks). All three data files rebuild byte for byte from `build_arc_mix.py` and `data_builders/`.

## What it builds on

ARC-AGI-2 and ARC-AGI-1 (Apache-2.0), Re-ARC (MIT), ARC-GEN (Apache-2.0), Inkling-2-Mini (Apache-2.0), Halo. The same entries, with commits, as builds_on.

## Limits

The dev result is repeated over 3 seeds, but greedy decoding makes the seeds identical, so they are not independent samples. The earlier dev base score of 6 came from a different job; measured in the same job as C, the base scores 7. C beats armg by 2 tasks on dev and 2 on lockbox, which is inside noise (lockbox: 4 gained, 2 lost, p=0.69). The lockbox also scored three other adapters, so it is exposed. Some training rows share trivial grids with dev and lockbox tasks, and three real training rows of stages 1 and 2 are near-duplicates of one dev or lockbox pair each; no task id or input/output pair is shared. No general-regression eval. Evaluation needs HF transformers and is slow (about 94 minutes per seed, 281.05 minutes for 3 seeds).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @LatentOne-technologies, 2026-12-05
