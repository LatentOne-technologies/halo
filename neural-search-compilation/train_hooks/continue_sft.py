"""Run the pinned Halo SFT entrypoint, starting from an existing LoRA adapter (weights only, fresh optimizer).

NSC_INITIAL_ADAPTER: directory holding adapter_model.safetensors to restore into the freshly wrapped LoRA
before the first optimizer step. NSC_RESTORE_REPORT: where to write the restore check.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

from halo.checkpoint.parallel.adapters import restore_adapters

# Halo's SFT entrypoint: the path inside the public Halo image, or HALO_SFT_ENTRY=<checkout>/scripts/training/sft.py
HALO_ENTRY = Path(os.environ.get("HALO_SFT_ENTRY", "/workspace/scripts/training/sft.py"))


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _lora_state(model) -> dict:
    return {name: p.detach().float().cpu().clone() for name, p in model.named_parameters() if "lora_" in name}


def _norm(key: str) -> str:
    key = key.replace(".default.weight", ".weight")
    if not key.startswith("base_model.model."):
        key = "base_model.model." + key
    return key


def _compare_to_saved(model, adapter_dir: Path) -> dict:
    from safetensors import safe_open

    live = {_norm(name): p for name, p in model.named_parameters() if "lora_" in name}
    matched = 0
    mismatched = []
    max_abs = 0.0
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as weights:
        saved_keys = list(weights.keys())
        for key in saved_keys:
            saved = weights.get_tensor(key).float()
            nk = _norm(key)
            if nk not in live:
                mismatched.append({"key": key, "reason": "no live tensor"})
                continue
            tensor = live[nk]
            if tuple(tensor.shape) != tuple(saved.shape):
                mismatched.append({"key": key, "reason": f"shape {tuple(tensor.shape)} vs {tuple(saved.shape)}"})
                continue
            diff = (tensor.detach().float().cpu() - saved).abs().max().item()
            max_abs = max(max_abs, diff)
            if diff == 0.0:
                matched += 1
            else:
                mismatched.append({"key": key, "max_abs_diff": diff})
    trainable = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)
    frozen_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and not p.requires_grad)
    return {
        "saved_tensors": len(saved_keys),
        "live_lora_tensors": len(live),
        "exactly_matched": matched,
        "mismatched": mismatched[:5],
        "max_abs_diff": max_abs,
        "trainable_lora_params": trainable,
        "frozen_lora_params": frozen_lora,
    }


def _packed_stats(trainer) -> dict:
    ds = trainer.train_dataset
    out = {"packed_examples": len(ds)}
    try:
        lengths = [len(x) for x in ds["input_ids"]]
        out["packed_tokens"] = int(sum(lengths))
        if "labels" in ds.column_names:
            out["supervised_tokens"] = int(sum(sum(1 for v in row if v != -100) for row in ds["labels"]))
    except Exception as error:  # noqa: BLE001
        out["error"] = f"{type(error).__name__}: {error}"
    return out


def install(entrypoint) -> None:
    run_trainer = entrypoint.run_trainer
    adapter = os.environ.get("NSC_INITIAL_ADAPTER")
    report_path = Path(os.environ.get("NSC_RESTORE_REPORT", "/tmp/restore-report.json"))

    def run_with_restore(trainer, context, **kw):
        report = {"initial_adapter": adapter}
        if adapter:
            adapter_dir = Path(adapter)
            report["initial_adapter_sha256"] = _sha(adapter_dir / "adapter_model.safetensors")
            before = _compare_to_saved(trainer.model, adapter_dir)
            loaded = restore_adapters(str(adapter_dir), trainer.model, is_cp_mode=False)
            if not loaded:
                raise RuntimeError("The requested starting adapter could not be restored")
            after = _compare_to_saved(trainer.model, adapter_dir)
            report.update(restored_from=str(loaded), before_restore=before, after_restore=after)
            if after["exactly_matched"] != after["saved_tensors"] or after["mismatched"]:
                raise RuntimeError(f"Restored LoRA does not equal the starting adapter: {json.dumps(after)[:800]}")
            if after["trainable_lora_params"] == 0:
                raise RuntimeError("No trainable LoRA parameters after restore")
        report["packed"] = _packed_stats(trainer)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"NSC restore check: {json.dumps(report)}", flush=True)
        run_trainer(trainer, context, **kw)

    entrypoint.run_trainer = run_with_restore


def main() -> None:
    spec = importlib.util.spec_from_file_location("halo_continue_sft", HALO_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Missing pinned Halo training entrypoint {HALO_ENTRY}")
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    install(entrypoint)
    entrypoint.with_distributed_teardown(entrypoint.main)()


if __name__ == "__main__":
    main()
