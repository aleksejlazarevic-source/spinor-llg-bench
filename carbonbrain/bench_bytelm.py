"""
Benchmark 1: Raw Byte-Level War & Peace (V=256) Head-to-Head Suite.

Compares:
  1. StandardGPT         (~853K params, 4-layer RoPE + RMSNorm + SwiGLU)
  2. LoopedGPT           (~440K params, 1-layer K=6 RoPE + RMSNorm + SwiGLU)
  3. PairwiseLLGGlial    (~448K params, K=6 SU(2) Cayley LLG + Glial + Pairwise Loxo-Rel, ZERO Norm/RoPE)
  4. AssocHouseholderLLG (~450K params, K=6 SU(2) Cayley LLG + Glial + O(T) Householder-WY, ZERO Norm/RoPE)

Measures:
  - Val BPB @ 1x (128), 2x (256), 4x (512), 8x (1024) + Context Drift (4x - 1x)
  - Held-Out Test BPB @ 1x and 4x
  - K-Extrapolation (K = 6 -> 8 -> 12 -> 16)
  - Fixed-Point Residual (fp_loss), Antipode Residual, Empirical Lyapunov lambda_L & Kick Recovery %
  - Activation Outlier Ratio S_act = max|x| / RMS(x) & Per-Tensor W8A8 INT8 delta-BPB
  - Glial Tension (mean) & Unsupervised Glial Uncertainty Sensor (Pearson r & Error-Detection AUROC)
  - Training step latency (ms/step) & Peak VRAM @ T=128 vs T=512
  - Sample byte-level generations from "Prince Andrew looked at "
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import (
    LoopedGPT,
    SpinorGlialLM,
    StandardGPT,
    count_params,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "war_and_peace.txt")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bytelm_results.json")


def load_byte_corpus(path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with open(path, "rb") as f:
        raw = f.read()
    # Strip Gutenberg header/footer cleanly so corpus is pure War & Peace prose
    start_marker = b"CHAPTER I"
    end_marker = b"*** END OF THE PROJECT GUTENBERG EBOOK"
    s_idx = raw.find(start_marker)
    e_idx = raw.find(end_marker)
    if s_idx != -1 and e_idx != -1:
        raw = raw[s_idx:e_idx]
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    data = torch.from_numpy(arr).to(torch.long)
    n = len(data)
    n_train = int(0.90 * n)
    n_val = int(0.05 * n)
    return data[:n_train], data[n_train : n_train + n_val], data[n_train + n_val :]


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    hi = len(data) - seq_len - 1
    ix = torch.randint(0, hi, (batch_size,), generator=gen)
    offsets = torch.arange(seq_len + 1)
    chunk = data[ix[:, None] + offsets[None, :]].to(DEVICE, non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def eval_bpb(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int,
    n_batches: int = 16,
    batch_size: int = 16,
    n_ticks: int | None = None,
    seed: int = 1234,
) -> Dict[str, float]:
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total_nll = 0.0
    total_tok = 0
    fp_vals = []
    anti_vals = []
    gt_all = []
    loss_all = []
    err_all = []
    s_act_vals = []

    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, seq_len, gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, diag = model(x, n_ticks=n_ticks, return_diagnostics=True)
        logits_f = logits.float()
        per_tok_loss = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), y.reshape(-1), reduction="none")
        total_nll += per_tok_loss.sum().item()
        total_tok += y.numel()
        fp_vals.append(diag.get("fp_step_delta", diag["fp_loss"]).item())
        anti_vals.append(diag["antipode_res"].item())

        act = diag["final_act"].float()
        rms = act.pow(2).mean().sqrt().item() + 1e-8
        s_act_vals.append(act.abs().max().item() / rms)

        if "glial_tension_tok" in diag:
            gt_all.append(diag["glial_tension_tok"].float().reshape(-1).cpu().numpy())
            loss_all.append(per_tok_loss.cpu().numpy())
            err_all.append((logits_f.argmax(dim=-1).reshape(-1) != y.reshape(-1)).float().cpu().numpy())

    bpb = (total_nll / total_tok) / math.log(2.0)
    res = {
        "bpb": bpb,
        "fp_loss": float(np.mean(fp_vals)),
        "antipode_res": float(np.mean(anti_vals)),
        "s_act": float(np.mean(s_act_vals)),
    }
    if gt_all:
        gt_vec = np.concatenate(gt_all)
        loss_vec = np.concatenate(loss_all)
        err_vec = np.concatenate(err_all)
        res["glial_tension_mean"] = float(gt_vec.mean())
        if gt_vec.std() > 1e-8 and loss_vec.std() > 1e-8:
            res["glial_r"] = float(np.corrcoef(gt_vec, loss_vec)[0, 1])
        else:
            res["glial_r"] = 0.0
        # Fast rank-based AUROC for error detection (mispredicted byte = positive)
        pos = err_vec > 0.5
        n_pos = int(pos.sum())
        n_neg = len(err_vec) - n_pos
        if n_pos > 0 and n_neg > 0:
            order = np.argsort(gt_vec)
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(1, len(gt_vec) + 1)
            auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            res["glial_auroc"] = float(auc)
        else:
            res["glial_auroc"] = 0.5
    return res


@torch.no_grad()
def measure_lyapunov_and_kick(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int = 128,
    k_base: int = 6,
    k_extra: int = 10,
    eps: float = 0.05,
) -> Tuple[float, float]:
    """
    Perturb initial state by a geodesic/scaled kick of size eps and track separation
    from tick K_base -> K_extra to measure Lyapunov exponent lambda_L and recovery %.
    """
    model.eval()
    gen = torch.Generator().manual_seed(777)
    x, _ = get_batch(data, 8, seq_len, gen)

    torch.manual_seed(777)
    if isinstance(model, SpinorGlialLM):
        kick = eps * torch.randn(x.size(0), x.size(1), model.n_spins, 3, device=DEVICE)
    else:
        kick = eps * torch.randn(x.size(0), x.size(1), model.d_model, device=DEVICE)

    if isinstance(model, StandardGPT):
        # No recurrence ticks: measure input-to-output sensitivity normalized by 4 layers
        _, d0 = model(x, return_diagnostics=True)
        _, d1 = model(x, return_diagnostics=True, init_kick=kick)
        sep_in = kick.pow(2).mean().sqrt().item() + 1e-12
        sep_out = (d1["final_act"] - d0["final_act"]).float().pow(2).mean().sqrt().item() + 1e-12
        lam = math.log(sep_out / sep_in) / 4.0
        rec = max(0.0, (1.0 - sep_out / sep_in) * 100.0)
        return lam, rec

    # Compare separation at tick 0, k_base, and k_extra
    _, da_0 = model(x, n_ticks=0, return_diagnostics=True)
    _, db_0 = model(x, n_ticks=0, return_diagnostics=True, init_kick=kick)
    sep_0 = (db_0["final_act"] - da_0["final_act"]).float().pow(2).mean().sqrt().item() + 1e-12

    _, da_k = model(x, n_ticks=k_base, return_diagnostics=True)
    _, db_k = model(x, n_ticks=k_base, return_diagnostics=True, init_kick=kick)
    sep_k = (db_k["final_act"] - da_k["final_act"]).float().pow(2).mean().sqrt().item() + 1e-12

    _, da_e = model(x, n_ticks=k_extra, return_diagnostics=True)
    _, db_e = model(x, n_ticks=k_extra, return_diagnostics=True, init_kick=kick)
    sep_e = (db_e["final_act"] - da_e["final_act"]).float().pow(2).mean().sqrt().item() + 1e-12

    lam = math.log((sep_e + 1e-12) / (sep_k + 1e-12)) / (k_extra - k_base)
    rec = (1.0 - sep_k / sep_0) * 100.0
    return lam, rec


def fake_quant_sym_int8(x: torch.Tensor) -> torch.Tensor:
    """Strict symmetric per-tensor INT8 quantization (127 levels)."""
    scale = x.detach().abs().max().clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale


@torch.no_grad()
def eval_w8a8_int8_bpb(model: nn.Module, data: torch.Tensor, seq_len: int = 128) -> float:
    """Evaluate post-training symmetric per-tensor W8A8 INT8 quantization across all Linear layers."""
    qmodel = copy.deepcopy(model).eval()
    hooks = []
    for mod in qmodel.modules():
        if isinstance(mod, nn.Linear):
            mod.weight.copy_(fake_quant_sym_int8(mod.weight))
            def _pre_hook(_m, inp):
                return (fake_quant_sym_int8(inp[0]),)
            hooks.append(mod.register_forward_pre_hook(_pre_hook))
    try:
        res = eval_bpb(qmodel, data, seq_len=seq_len, n_batches=12, batch_size=16, seed=1234)
    finally:
        for h in hooks:
            h.remove()
    return res["bpb"]


def profile_speed_and_vram(model: nn.Module, seq_len: int, batch_size: int = 8) -> Tuple[float, float]:
    """Measure fwd+bwd step latency (ms) and peak VRAM (MB)."""
    model.train()
    torch.cuda.empty_cache()
    x = torch.randint(0, 256, (batch_size, seq_len), device=DEVICE)
    y = torch.randint(0, 256, (batch_size, seq_len), device=DEVICE)

    try:
        # Warmup
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits, diag = model(x)
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.15 * diag["fp_loss"]
            loss.backward()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        iters = 6
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits, diag = model(x)
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.15 * diag["fp_loss"]
            loss.backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        return ms, vram_mb
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return -1.0, -1.0


@torch.no_grad()
def generate_sample(model: nn.Module, prompt: str = "Prince Andrew looked at ", max_new: int = 180, temp: float = 0.75) -> str:
    model.eval()
    ids = list(prompt.encode("utf-8"))
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    for _ in range(max_new):
        x_cond = x[:, -256:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, _ = model(x_cond)
        probs = F.softmax(logits[:, -1, :].float() / temp, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        x = torch.cat([x, nxt], dim=1)
    return bytes(x[0].tolist()).decode("utf-8", errors="replace")


def train_model(
    name: str,
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    steps: int = 2000,
    batch_size: int = 32,
    seq_len: int = 128,
    lr: float = 2.5e-3,
    fp_weight: float = 0.05,
) -> Dict:
    model = model.to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 100

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator().manual_seed(2026)

    print(f"\n>>> Training {name} ({n_params:,} params) for {steps} steps (L={seq_len}, B={batch_size})...")
    t0 = time.perf_counter()
    model.train()
    curve = []
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, batch_size, seq_len, gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, diag = model(x)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            loss = ce + fp_weight * diag["fp_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (250, 500, 1000, 1500, steps):
            v = eval_bpb(model, val_data, seq_len=seq_len, n_batches=8, batch_size=16)
            curve.append({"step": step, "val_bpb": round(v["bpb"], 4)})
            print(f"    step {step:4d}/{steps} | train_bpb={ce.item()/math.log(2):.4f} | val_bpb={v['bpb']:.4f} | fp={v['fp_loss']:.4f}")
            model.train()

    train_s = time.perf_counter() - t0
    return {"model": model, "params": n_params, "train_s": train_s, "curve": curve}


def main():
    train_data, val_data, test_data = load_byte_corpus(DATA_PATH)
    print(f"War & Peace bytes: train={len(train_data):,}, val={len(val_data):,}, test={len(test_data):,}")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})")

    torch.manual_seed(42)
    configs = [
        ("StandardGPT", lambda: StandardGPT(256, d_model=128, n_heads=4, n_layers=4), 0.0),
        ("LoopedGPT", lambda: LoopedGPT(256, d_model=168, n_heads=6, n_ticks=6), 0.15),
        ("PairwiseLLGGlial", lambda: SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="pairwise_loxo"), 0.20),
        ("AssocHouseholderLLG", lambda: SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="assoc_wy", chunk_size=32), 0.20),
    ]

    all_results = {}
    for name, ctor, fp_w in configs:
        torch.manual_seed(42)
        gc.collect()
        torch.cuda.empty_cache()
        model = ctor()
        info = train_model(name, model, train_data, val_data, steps=1600, batch_size=32, seq_len=128, lr=2.5e-3, fp_weight=fp_w)
        m = info["model"]

        # Context extrapolation: 1x, 2x, 4x, 8x
        ctx = {}
        for mult, L in [("1x", 128), ("2x", 256), ("4x", 512), ("8x", 1024)]:
            nb = 16 if L <= 256 else (8 if L == 512 else 4)
            bs = 16 if L <= 256 else (8 if L == 512 else 4)
            ctx[mult] = eval_bpb(m, val_data, seq_len=L, n_batches=nb, batch_size=bs)

        # Held-out test @ 1x and 4x
        test_1x = eval_bpb(m, test_data, seq_len=128, n_batches=16, batch_size=16)
        test_4x = eval_bpb(m, test_data, seq_len=512, n_batches=8, batch_size=8)

        # K-extrapolation
        k_extrap = {}
        if not isinstance(m, StandardGPT):
            for k_val in [6, 8, 12, 16]:
                k_extrap[str(k_val)] = round(eval_bpb(m, val_data, seq_len=128, n_batches=12, batch_size=16, n_ticks=k_val)["bpb"], 4)

        # Lyapunov + kick recovery
        lam_l, kick_rec = measure_lyapunov_and_kick(m, val_data)

        # Post-training per-tensor W8A8 INT8 quantization
        w8a8_bpb = eval_w8a8_int8_bpb(m, val_data, seq_len=128)
        delta_w8a8 = w8a8_bpb - ctx["1x"]["bpb"]

        # Speed & VRAM @ T=128 and T=512 (B=8 so pairwise doesn't OOM on shared 10GB GPU)
        ms_128, vram_128 = profile_speed_and_vram(m, seq_len=128, batch_size=8)
        ms_512, vram_512 = profile_speed_and_vram(m, seq_len=512, batch_size=8)

        sample = generate_sample(m, prompt="Prince Andrew looked at ", max_new=180, temp=0.72)

        entry = {
            "params": info["params"],
            "train_s": round(info["train_s"], 1),
            "curve": info["curve"],
            "val_1x": round(ctx["1x"]["bpb"], 4),
            "val_2x": round(ctx["2x"]["bpb"], 4),
            "val_4x": round(ctx["4x"]["bpb"], 4),
            "val_8x": round(ctx["8x"]["bpb"], 4),
            "drift_4x": round(ctx["4x"]["bpb"] - ctx["1x"]["bpb"], 4),
            "drift_8x": round(ctx["8x"]["bpb"] - ctx["1x"]["bpb"], 4),
            "test_1x": round(test_1x["bpb"], 4),
            "test_4x": round(test_4x["bpb"], 4),
            "k_extrap": k_extrap,
            "fp_loss": round(ctx["1x"]["fp_loss"], 5),
            "antipode_res": round(ctx["1x"]["antipode_res"], 5),
            "lyap_lambda": round(lam_l, 4),
            "kick_recovery_pct": round(kick_rec, 1),
            "s_act_outlier": round(ctx["1x"]["s_act"], 2),
            "w8a8_bpb": round(w8a8_bpb, 4),
            "delta_w8a8": round(delta_w8a8, 4),
            "glial_tension": round(ctx["1x"].get("glial_tension_mean", 0.0), 3),
            "glial_r": round(ctx["1x"].get("glial_r", 0.0), 4),
            "glial_auroc": round(ctx["1x"].get("glial_auroc", 0.5), 4),
            "ms_128": round(ms_128, 2),
            "vram_128_mb": round(vram_128, 1),
            "ms_512": round(ms_512, 2),
            "vram_512_mb": round(vram_512, 1),
            "sample": sample,
        }
        all_results[name] = entry
        with open(OUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)
        del m, model, info
        gc.collect()
        torch.cuda.empty_cache()
        print(f"--- {name} SUMMARY ---")
        print(
            f"  Val 1x/2x/4x/8x: {entry['val_1x']:.4f} / {entry['val_2x']:.4f} / {entry['val_4x']:.4f} / {entry['val_8x']:.4f} "
            f"(drift 4x={entry['drift_4x']:+.4f}, 8x={entry['drift_8x']:+.4f})"
        )
        print(
            f"  Test 1x/4x: {entry['test_1x']:.4f} / {entry['test_4x']:.4f} | "
            f"K-extrap: {entry['k_extrap']} | fp={entry['fp_loss']:.5f} | Lyap={entry['lyap_lambda']:+.4f} (rec {entry['kick_recovery_pct']:.1f}%)"
        )
        print(
            f"  Outliers S_act={entry['s_act_outlier']:.2f} | W8A8 delta={entry['delta_w8a8']:+.4f} | "
            f"Glia T={entry['glial_tension']:.3f} r={entry['glial_r']:+.4f} AUROC={entry['glial_auroc']:.4f}"
        )
        print(
            f"  Speed/VRAM @128: {entry['ms_128']:.1f}ms / {entry['vram_128_mb']:.0f}MB | "
            f"@512: {entry['ms_512']:.1f}ms / {entry['vram_512_mb']:.0f}MB"
        )
        print(f"  Sample: {sample!r}")

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()
