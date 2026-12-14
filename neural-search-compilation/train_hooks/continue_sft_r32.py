"""Halo SFT entrypoint with the r16 -> r32 function-preserving warm start (or a fresh start) and hard guards.

Env: NSC_INITIAL_ADAPTER (dir with adapter_model.safetensors; unset = fresh), NSC_OLD_R, NSC_NEW_R,
NSC_EXPECT_ATTN_PARAMS, NSC_EXPECT_EXPERT_PARAMS, NSC_EXPECT_ADAM_EPS, NSC_RESTORE_REPORT,
NSC_MEMORY_REPORT (optional, per-step peak memory for the VRAM smoke)."""
from __future__ import annotations
import hashlib, importlib.util, json, math, os
from pathlib import Path
import torch
from restore_r32 import slice_restore, peft_scalings

# Halo's SFT entrypoint: the path inside the public Halo image, or HALO_SFT_ENTRY=<checkout>/scripts/training/sft.py
HALO_ENTRY = Path(os.environ.get("HALO_SFT_ENTRY", "/workspace/scripts/training/sft.py"))

def _sha(p: Path) -> str:
    with p.open("rb") as h: return hashlib.file_digest(h, "sha256").hexdigest()

def _counts(model) -> dict:
    attn = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and (".lora_A." in n or ".lora_B." in n))
    expert = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ("_lora_A" in n or "_lora_B" in n))
    other = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora" not in n)
    return {"attention_lora_trainable": attn, "expert_lora_trainable": expert, "non_lora_trainable": other}

def install(entrypoint) -> None:
    run_trainer = entrypoint.run_trainer
    adapter = os.environ.get("NSC_INITIAL_ADAPTER") or None
    old_r, new_r = int(os.environ["NSC_OLD_R"]), int(os.environ["NSC_NEW_R"])
    exp_attn, exp_expert = int(os.environ["NSC_EXPECT_ATTN_PARAMS"]), int(os.environ["NSC_EXPECT_EXPERT_PARAMS"])
    exp_eps = float(os.environ["NSC_EXPECT_ADAM_EPS"])
    report_path = Path(os.environ.get("NSC_RESTORE_REPORT", "/tmp/restore-report.json"))
    mem_path = os.environ.get("NSC_MEMORY_REPORT")

    parity_dir = os.environ.get("NSC_PARITY_DIR")
    parity_text = os.environ.get("NSC_PARITY_TEXT")

    @torch.no_grad()
    def _capture_parity(m, pc) -> None:
        """Smoke only: live Halo-model logits (unmerged expert LoRA) on 2 fixed prompts, with every expert lora_B scaled
        by K in {1, 10, 100}, and the live update evidence (nonzero expert B, nonzero new attention B columns)."""
        out = Path(parity_dir); out.mkdir(parents=True, exist_ok=True)
        tok = getattr(pc, "tokenizer", pc)
        rows = [json.loads(l) for l in open(parity_text)][:2]
        ids = []
        for r in rows:
            text = "\n".join(str(x.get("content")) for x in r["messages"])
            ids.append(tok.encode(text, add_special_tokens=False)[:640])
        was_training = m.training; m.eval()
        exp_b = [(n, p) for n, p in m.named_parameters() if n.endswith("_lora_B")]
        att_b = [(n, p) for n, p in m.named_parameters() if ".lora_B." in n]
        def _full(p): return p.full_tensor() if hasattr(p, "full_tensor") else p
        ev = {"expert_B_total": len(exp_b), "expert_B_nonzero": sum(int(_full(p).abs().sum().item() > 0) for _, p in exp_b),
              "attention_B_total": len(att_b),
              "attention_B_new_cols_nonzero": sum(int(_full(p)[:, old_r:].abs().sum().item() > 0) for _, p in att_b)}
        orig = [p.detach().clone() for _, p in exp_b]
        dev = next(m.parameters()).device
        res = {"ids": ids, "evidence": ev, "logits": {}}
        try:
            for K in (1, 10, 100):
                for (_, p), o in zip(exp_b, orig): p.copy_(o * K)
                res["logits"][K] = []
                for x in ids:
                    t = torch.tensor([x], device=dev)
                    lg = m(input_ids=t, position_ids=torch.arange(t.shape[1], device=dev)[None]).logits
                    res["logits"][K].append(lg[0, -64:].float().cpu())
        finally:
            for (_, p), o in zip(exp_b, orig): p.copy_(o)
        if was_training: m.train()
        torch.save(res, out / "live_logits.pt")
        (out / "evidence.json").write_text(json.dumps(ev, indent=2) + "\n")
        print(f"NSC parity capture: {json.dumps(ev)}", flush=True)

    def run_with_restore(trainer, context, **kw):
        from transformers import TrainerCallback
        model = trainer.model
        report = {"initial_adapter": adapter, "counts": _counts(model)}
        problems = []
        if report["counts"]["attention_lora_trainable"] != exp_attn: problems.append(f"attention LoRA params {report['counts']['attention_lora_trainable']} != {exp_attn}")
        if report["counts"]["expert_lora_trainable"] != exp_expert: problems.append(f"expert LoRA params {report['counts']['expert_lora_trainable']} != {exp_expert}")
        if report["counts"]["non_lora_trainable"] != 0: problems.append("non-LoRA parameters are trainable")
        scal = peft_scalings(model); report["peft_scaling_values"] = sorted(set(scal.values()))
        if set(scal.values()) != {2.0}: problems.append(f"PEFT scaling {sorted(set(scal.values()))} != [2.0]")
        n_expert_layers = 0
        for name, mod in model.named_modules():
            # Only layers that actually carry grouped expert adapters: an attention-only run leaves Halo's default
            # expert_lora_scaling (1.0) on every MoE layer with no adapter attached.
            if not any(n.endswith(("_lora_A", "_lora_B")) for n, _ in mod.named_parameters(recurse=False)): continue
            n_expert_layers += 1
            s = getattr(mod, "expert_lora_scaling", None)
            if s is None or abs(float(s) - 2.0) > 1e-12: problems.append(f"expert scaling {s} at {name}")
        report["expert_lora_layers"] = n_expert_layers
        if n_expert_layers != (24 if exp_expert else 0): problems.append(f"{n_expert_layers} layers carry expert LoRA, expected {24 if exp_expert else 0}")
        if adapter:
            from safetensors.torch import load_file
            f = Path(adapter) / "adapter_model.safetensors"
            report["initial_adapter_sha256"] = _sha(f)
            report["restore"] = slice_restore(model.named_parameters(), load_file(str(f)), old_r=old_r, new_r=new_r)
            problems += report["restore"]["problems"]
            if report["restore"]["restored"] != report["restore"]["saved_tensors"]: problems.append("not every saved tensor restored")
        else:
            nz = [n for n, p in model.named_parameters() if "lora_B" in n and p.detach().abs().sum().item() != 0]
            if nz: problems.append(f"fresh start but {len(nz)} lora_B tensors are nonzero")
        report["problems"] = problems
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"NSC r32 restore check: {json.dumps(report)[:4000]}", flush=True)
        if problems: raise RuntimeError(f"r32 pre-train guard failed: {problems[:5]}")

        class Guard(TrainerCallback):
            def on_train_begin(self, args, state, control, optimizer=None, **k):
                if optimizer is None: raise RuntimeError("no optimizer visible at train begin")
                eps = sorted({float(g.get("eps", -1)) for g in optimizer.param_groups})
                n_opt = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
                info = {"optimizer": type(optimizer).__name__, "eps": eps, "optimizer_params": n_opt,
                        "lr": sorted({float(g.get("lr", -1)) for g in optimizer.param_groups})}
                print(f"NSC optimizer check: {json.dumps(info)}", flush=True)
                if eps != [exp_eps]: raise RuntimeError(f"Adam eps {eps} != {exp_eps}")
                if n_opt != exp_attn + exp_expert: raise RuntimeError(f"optimizer holds {n_opt} params, expected {exp_attn + exp_expert}")
            def on_pre_optimizer_step(self, args, state, control, **k):
                if not mem_path or state.global_step >= 3: return
                m = k.get("model") or model
                g = {"attention": 0.0, "expert": 0.0, "attention_nonzero": 0, "expert_nonzero": 0, "nonfinite": 0}
                for n, p in m.named_parameters():
                    if not p.requires_grad or p.grad is None: continue
                    gr = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
                    v = float(gr.detach().float().pow(2).sum())
                    if not math.isfinite(v): g["nonfinite"] += 1; continue
                    kind = "expert" if ("_lora_A" in n or "_lora_B" in n) else "attention"
                    g[kind] += v; g[kind + "_nonzero"] += int(v > 0)
                g = {**g, "attention": g["attention"] ** 0.5, "expert": g["expert"] ** 0.5, "step": state.global_step + 1}
                with open(Path(mem_path).with_name("grads.jsonl"), "a") as fh: fh.write(json.dumps(g) + "\n")
            def on_train_end(self, args, state, control, **k):
                if not parity_dir: return
                try: _capture_parity(k.get("model") or model, k.get("processing_class") or getattr(trainer, "processing_class", None))
                except Exception as e:
                    Path(parity_dir).mkdir(parents=True, exist_ok=True)
                    (Path(parity_dir) / "error.txt").write_text(f"{type(e).__name__}: {e}\n"); print(f"NSC parity capture failed: {e}", flush=True)
            def on_step_end(self, args, state, control, **k):
                if mem_path and torch.cuda.is_available():
                    with open(mem_path, "a") as fh:
                        fh.write(json.dumps({"step": state.global_step, "max_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                                             "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}) + "\n")
        trainer.add_callback(Guard())
        run_trainer(trainer, context, **kw)

    entrypoint.run_trainer = run_with_restore

def main() -> None:
    spec = importlib.util.spec_from_file_location("halo_sft_r32", HALO_ENTRY)
    if spec is None or spec.loader is None: raise RuntimeError(f"Missing Halo entrypoint {HALO_ENTRY}")
    entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
    install(entry)
    entry.with_distributed_teardown(entry.main)()

if __name__ == "__main__":
    main()
