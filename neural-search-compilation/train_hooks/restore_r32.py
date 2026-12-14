"""Function-preserving warm start of a rank-r_old PEFT LoRA into a live rank-r_new LoRA (pure torch, no Halo import).

For every saved module:  A_new[:r_old] = A_old, A_new[r_old:] = the live init (PEFT kaiming, nonzero);
                          B_new[:, :r_old] = B_old, B_new[:, r_old:] = 0.
With alpha/r kept equal (r16/a32 -> r32/a64, scaling 2.0 both), s*B_new@A_new == s*B_old@A_old exactly, so the model at
step 0 is the old adapter; the zero B columns get gradient (x through the nonzero new A rows), the new A rows get none
until B moves (standard LoRA init). Live LoRA tensors with no saved counterpart (new modules, expert adapters) must be
B == 0 at step 0, which keeps the whole model's function identical to the old adapter.
"""
from __future__ import annotations
import torch

def norm_key(key: str) -> str:
    key = key.replace(".default.weight", ".weight")
    return key if key.startswith("base_model.model.") else "base_model.model." + key

@torch.no_grad()
def slice_restore(named_params, saved: dict, *, old_r: int, new_r: int, expected_scaling: float | None = None,
                  scalings: dict | None = None) -> dict:
    live = {norm_key(n): p for n, p in named_params if "lora_" in n}
    used, problems, max_abs = set(), [], 0.0
    for key, t in saved.items():
        nk = norm_key(key)
        if nk not in live: problems.append(f"saved {key} has no live tensor"); continue
        p = live[nk]; t = t.to(device=p.device)
        if ".lora_A." in nk:
            if tuple(p.shape) != (new_r, t.shape[1]) or t.shape[0] != old_r: problems.append(f"A shape {nk} {tuple(p.shape)} vs {tuple(t.shape)}"); continue
            p[:old_r].copy_(t.to(p.dtype))
            if p[old_r:].abs().sum().item() == 0: problems.append(f"new A rows are zero for {nk}: dead rank")
            max_abs = max(max_abs, (p[:old_r].float() - t.float()).abs().max().item())
        elif ".lora_B." in nk:
            if tuple(p.shape) != (t.shape[0], new_r) or t.shape[1] != old_r: problems.append(f"B shape {nk} {tuple(p.shape)} vs {tuple(t.shape)}"); continue
            p[:, :old_r].copy_(t.to(p.dtype)); p[:, old_r:].zero_()
            max_abs = max(max_abs, (p[:, :old_r].float() - t.float()).abs().max().item())
        else:
            problems.append(f"unexpected saved key {key}"); continue
        used.add(nk)
    unrestored_B_nonzero = [n for n, p in live.items() if n not in used and "lora_B" in n and p.abs().sum().item() != 0]
    if unrestored_B_nonzero: problems.append(f"{len(unrestored_B_nonzero)} unrestored lora_B tensors nonzero at step 0, e.g. {unrestored_B_nonzero[:2]}")
    if scalings is not None and expected_scaling is not None:
        bad = {k: v for k, v in scalings.items() if abs(v - expected_scaling) > 1e-12}
        if bad: problems.append(f"scaling != {expected_scaling}: {list(bad.items())[:3]}")
    return {"saved_tensors": len(saved), "restored": len(used), "live_lora_tensors": len(live),
            "new_lora_tensors_left_at_init": len(live) - len(used), "max_abs_diff_restored_slices": max_abs,
            "problems": problems}

def peft_scalings(model) -> dict:
    out = {}
    for name, mod in model.named_modules():
        sc = getattr(mod, "scaling", None)
        if isinstance(sc, dict) and "default" in sc: out[name] = float(sc["default"])
    return out
