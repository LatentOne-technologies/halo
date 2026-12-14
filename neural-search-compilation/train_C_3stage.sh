#!/usr/bin/env bash
# Train version C (adapter sha256 928eedcc...) in the three warm-started stages that produced it:
#   stage 1  mix-800  from the base model          rank 16, 800 steps, data: stage1_mix800/train.jsonl (2,470 rows)
#   stage 2  armg     from the stage 1 adapter     rank 16, 800 steps, data: stage2_armg/train.jsonl   (2,749 rows)
#   stage 3  version C from the stage 2 adapter    rank 32, 800 steps, data: stage3_C/train.jsonl      (2,247 rows)
# Every stage is Halo SFT (scripts/training/sft.py) on 1 H200. Stage 2 restores the stage 1 LoRA before the first step;
# stage 3 restores the rank-16 stage 2 LoRA into a rank-32 LoRA (alpha 32 -> 64, the scale stays 2.0, the new rank columns
# start at zero, so step 0 equals stage 2). The restore code is in train_hooks/. Seed 42 everywhere.
#
# Needs: the public Halo image (or a Halo checkout), python with datasets + pyyaml, one H200, no tokens.
# Data: a local copy of the dataset repo (NSC_DATA=<folder with stage1_mix800/ stage2_armg/ stage3_C/ eval/>), or
#       NSC_DATASET_REPO=<namespace>/arc-agi-2-halo-inkling to download it without a token.
#
#   bash neural-search-compilation/train_C_3stage.sh                  # all three stages
#   STAGES="3" STAGE2_ADAPTER=<dir> bash neural-search-compilation/train_C_3stage.sh   # only stage 3 (needs the stage 2 adapter dir)
#   DRY_RUN=1 bash neural-search-compilation/train_C_3stage.sh        # check inputs, write the three recipes, train nothing
#
# Environment (all optional): HALO_SFT_ENTRY (default /workspace/scripts/training/sft.py), NSC_WORK (default /tmp/nsc-arc),
# STAGES (default "1 2 3"), STAGE1_ADAPTER / STAGE2_ADAPTER (adapter dirs when you skip the stage before).
# Training on GPUs is not bit-for-bit repeatable: the printed adapter hashes will differ from the published ones; the
# published adapter is the frozen file in the model repo.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${NSC_WORK:-/tmp/nsc-arc}"
HALO_ENTRY="${HALO_SFT_ENTRY:-/workspace/scripts/training/sft.py}"
STAGES="${STAGES:-1 2 3}"
DRY_RUN="${DRY_RUN:-0}"
PUBLISHED_SHA1=bba6f2b1d5c3c540bc43c2c0b837e764e33e75b8417774508e4a4eab57c58a96
PUBLISHED_SHA2=1190b4e85a4b57b4b5636d08e14067829c9f9fb0885c604655d731b442f04bc8
PUBLISHED_SHA3=928eedcc2a7fabff6d67ee076949b61fe3de43fd41535c871ea217b13efa446c

if [ -z "${NSC_DATA:-}" ]; then
  : "${NSC_DATASET_REPO:?set NSC_DATA=<local dataset folder> or NSC_DATASET_REPO=<namespace>/arc-agi-2-halo-inkling}"
  NSC_DATA="$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$NSC_DATASET_REPO', repo_type='dataset', token=False))")"
fi
if [ "$DRY_RUN" != "1" ] && [ ! -f "$HALO_ENTRY" ]; then echo "Halo entrypoint not found: $HALO_ENTRY (set HALO_SFT_ENTRY)"; exit 1; fi
HALO_ROOT="$(dirname "$(dirname "$(dirname "$HALO_ENTRY")")")"
mkdir -p "$WORK"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$WORK/hf-datasets-cache}"   # the runs used a private cache under /tmp

sha() { sha256sum "$1" | cut -d' ' -f1; }
want() { [ "$(sha "$1")" = "$2" ] || { echo "sha256 mismatch for $1 (want $2)"; exit 1; }; }
want "$NSC_DATA/stage1_mix800/train.jsonl" af78e7e45b94781a6e2590c8aae7984f2fb7f38117945ebb6292f03f766b862c
want "$NSC_DATA/stage2_armg/train.jsonl"   6978b0bf13c5d54360f333ea7966bc8a87ed27c579e2669460361a48fad73126
want "$NSC_DATA/stage3_C/train.jsonl"      ed3a13536cc50d7bda16d1e953baaaf549c780fe7c9b6aefe3dd2be6b2018c10
want "$NSC_DATA/eval/dev_100/validation.jsonl" c2adb9fd4839ec503995e78623fef4e8fc4734fff0df763d67ce3289bdab231f

# prepare <stage-dir> <config> <name> : writes $WORK/<name>/{dataset,recipe.yaml}; validation split is dev, never used by the optimiser
prepare() {
  python3 - "$1" "$2" "$3" "$WORK" "$NSC_DATA" "$DRY_RUN" <<'PY'
import json, sys
from pathlib import Path
import yaml
stage, cfg, name, work, data, dry = sys.argv[1:7]
work, data = Path(work), Path(data)
run = work / name; run.mkdir(parents=True, exist_ok=True)
dev = [json.loads(l) for l in (data / "eval/dev_100/validation.jsonl").read_text().splitlines() if l.strip()]
train_file = data / stage / "train.jsonl"
# the runs used a validation.jsonl next to the train file: dev rows (stage 1: with test_index; stages 2 and 3: task_id + messages only)
val_rows = dev if name == "stage1_mix800" else [{"task_id": r["task_id"], "messages": r["messages"]} for r in dev]
val_file = run / "validation.jsonl"
val_file.write_text("".join(json.dumps(r, sort_keys=name != "stage1_mix800", separators=(", ", ": ") if name != "stage1_mix800" else (",", ":")) + "\n" for r in val_rows))
recipe = yaml.safe_load(Path(cfg).read_text())
recipe["dataset"] = str(run / "dataset"); recipe["output_dir"] = str(run / "checkpoints")
(run / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
if dry != "1":
    from datasets import load_dataset
    ds = load_dataset("json", data_files={"train": str(train_file), "validation": str(val_file)})
    ds.save_to_disk(str(run / "dataset"))
print(f"{name}: recipe at {run / 'recipe.yaml'}")
PY
}

ckpt() { ls -d "$WORK/$1/checkpoints/checkpoint-800" 2>/dev/null || true; }
report() { echo "$1 adapter sha256: $(sha "$2/adapter_model.safetensors")  (published: $3; GPU runs are not bit-identical)"; }

for s in $STAGES; do
  case "$s" in
  1)
    prepare stage1_mix800 "$HERE/configs/halo/arc_stage1_mix800.yaml" stage1_mix800
    echo "== stage 1: mix-800, from the base model"
    [ "$DRY_RUN" = "1" ] || (cd "$HALO_ROOT" && python3 -u "$HALO_ENTRY" "$WORK/stage1_mix800/recipe.yaml")
    [ "$DRY_RUN" = "1" ] || { STAGE1_ADAPTER="${STAGE1_ADAPTER:-$(ckpt stage1_mix800)}"; report stage1 "$STAGE1_ADAPTER" $PUBLISHED_SHA1; }
    ;;
  2)
    prepare stage2_armg "$HERE/configs/halo/arc_stage2_armg.yaml" stage2_armg
    echo "== stage 2: armg, from the stage 1 adapter"
    if [ "$DRY_RUN" != "1" ]; then
      STAGE1_ADAPTER="${STAGE1_ADAPTER:-$(ckpt stage1_mix800)}"; [ -n "$STAGE1_ADAPTER" ] || { echo "no stage 1 adapter: set STAGE1_ADAPTER"; exit 1; }
      (cd "$HALO_ROOT" && HALO_SFT_ENTRY="$HALO_ENTRY" NSC_INITIAL_ADAPTER="$STAGE1_ADAPTER" NSC_RESTORE_REPORT="$WORK/stage2_armg/restore-report.json" \
        python3 -u "$HERE/train_hooks/continue_sft.py" "$WORK/stage2_armg/recipe.yaml")
      STAGE2_ADAPTER="${STAGE2_ADAPTER:-$(ckpt stage2_armg)}"; report stage2 "$STAGE2_ADAPTER" $PUBLISHED_SHA2
    fi
    ;;
  3)
    prepare stage3_C "$HERE/configs/halo/arc_C_warm_r32_attn.yaml" stage3_C
    echo "== stage 3: version C, from the stage 2 adapter (rank 16 -> 32, alpha 32 -> 64)"
    if [ "$DRY_RUN" != "1" ]; then
      STAGE2_ADAPTER="${STAGE2_ADAPTER:-$(ckpt stage2_armg)}"; [ -n "$STAGE2_ADAPTER" ] || { echo "no stage 2 adapter: set STAGE2_ADAPTER"; exit 1; }
      # 19,562,496 = 24 layers x rank 32 x (the A and B sizes of the 6 target modules); no expert LoRA, Adam eps 1e-12, scale 2.0
      (cd "$HALO_ROOT" && HALO_SFT_ENTRY="$HALO_ENTRY" NSC_INITIAL_ADAPTER="$STAGE2_ADAPTER" NSC_OLD_R=16 NSC_NEW_R=32 \
        NSC_EXPECT_ATTN_PARAMS=19562496 NSC_EXPECT_EXPERT_PARAMS=0 NSC_EXPECT_ADAM_EPS=1e-12 \
        NSC_RESTORE_REPORT="$WORK/stage3_C/restore-report.json" \
        python3 -u "$HERE/train_hooks/continue_sft_r32.py" "$WORK/stage3_C/recipe.yaml")
      report stage3 "$(ckpt stage3_C)" $PUBLISHED_SHA3
    fi
    ;;
  *) echo "unknown stage $s"; exit 1 ;;
  esac
done
echo "done. Adapters are under $WORK/<stage>/checkpoints/checkpoint-800"
