# data_builders

Builders for the three training stages of version C (mix-800 -> armg -> C) and for the dev and lockbox eval files.
Every script takes its paths on the command line; nothing reads a home folder. All were re-run for this release and rebuild the trained files byte for byte.

| step | script | output | sha256 of the output |
|---|---|---|---|
| stage 1 | `../build_arc_mix.py --project <nsc> --rearc-zip re_arc.zip --rearc-commit e5b7f1d06362a76f9d3b8c25154ff1fafca897ce --output <dir>` | `train.jsonl` (2,470 rows) | `af78e7e4...` |
| ARC-GEN samples | `arcgen_sample.py --arc-gen <ARC-GEN clone at a15cbdb4> --nsc-root <nsc> --out <dir>` | `arcgen_samples.json` | not byte-stable (10 s wall-clock gate) |
| ARC-GEN rows | `arcgen_make_candidates.py --samples arcgen_samples.json --out arcgen_candidates.jsonl` | 1,378 rows | `fcef9986...` (pinned copy: dataset repo `builder_inputs/`) |
| stage 2 | `stage2_build_armg.py --mix-train <stage 1 train.jsonl> --mix-validation <dev validation.jsonl> --arcgen-candidates arcgen_candidates.jsonl --out <dir>` | `train.jsonl` (2,749 rows), `validation.jsonl` | `6978b0bf...`, `dceeac93...` |
| stage 3 | `stage3_build_pools.py --nsc-root <nsc> --armg-train <stage 2 train.jsonl> --validation <stage 2 validation.jsonl> --arcgen-candidates arcgen_candidates.jsonl --out <dir>` | `pool_warm/`, `pool_fresh/` | warm `3aa4a9c5...` |
| stage 3 audit | `leak_check_pools.py --nsc-root <nsc> <dir>/pool_warm/train.jsonl <dir>/pool_fresh/train.jsonl > <dir>/leakage_check.json` | report | |
| stage 3 filter | `stage3_filter_flagged.py <dir>` | `pool_warm_clean/train.jsonl` (2,247 rows) | `ed3a1353...` (version C trained on this) |
| eval files | `build_eval_splits.py --nsc-root <nsc> --out <dir>` | `eval/dev_100`, `eval/lockbox_100` (107 rows each) | `c2adb9fd...`, `2e1f57c8...` |
| release check | `release_leak_check.py --dataset-dir <dataset repo folder>` | 0 overlap, hashes and row counts | |

`<nsc>` is the neural-search-compilation folder: it must hold `data/manifests/split_ids.json` and `data/raw/ARC-AGI-2/data/training/` (ARC-AGI-2 at commit f3283f727488ad98fe575ea6a5ac981e4a188e49). Stage 1 also reads the project's audited ARC-1 family files and the interacting-programs-v2 teacher cache under `<nsc>/data`.
The tokenizer for row lengths is the public Inkling-2-Mini one (pass `--tokenizer <local model folder>` to use a local copy). `exclude_rows.json` is the list of 23 candidate rows dropped for overlap in the stage 2 audit. `prompt_render.py` and `bfd.py` are shared helpers (prompt template, and a length-only replica of the best-fit-decreasing packer Halo uses).

Stage 3 builder note: `--realviews-train` is optional. An earlier round-2 views file was used only to avoid repeating prompts; the build without it is byte-identical (no prompt repeated).

The stage 1 interacting-programs-v2 rows come from our own generator in `interacting_programs_v2/` (standard library only; it regenerates the four split files byte for byte from seed 1729). See its README.
