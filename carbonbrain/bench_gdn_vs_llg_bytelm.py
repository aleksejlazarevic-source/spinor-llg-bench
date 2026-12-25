"""
Controlled Head-to-Head Benchmark A: War & Peace Byte-LM (1x -> 16x Context, V=256)
  LoopedGDN_RMSNorm     (448K params, Canonical Gated-DeltaNet + Pre-RMSNorm + ShortConv4 + SwiGLU)
  LoopedGDN_Precess     (448K params, Same + relative complex spinor precession R(omega * t))
  AssocHouseholderLLGv2 (450K params, SU(2) Strang-Split Cayley LLG + Spin-Glass Glia, ZERO Norm)

Identical d_model=192, n_heads=6, head_dim=32 (identical 6x32x32 Householder-WY state matrix),
identical fused Triton Householder-WY kernel, identical stochastic depth K~U[4..8],
identical tangent/Euclidean contraction hinge (rho=0.78), and exact same-batch quantization.
"""

from __future__ import annotations

import os

import copy
import gc
import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import count_params
from models_deltanet import LoopedGatedDeltaNet
from models_v2 import AssocHouseholderLLGv2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "war_and_peace.txt")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gdn_vs_llg_bytelm.json")


def load_byte_corpus(path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with open(path, "rb") as f:
        raw = f.read()
    s_idx = raw.find(b"CHAPTER I")
    e_idx = raw.find(b"*** END OF THE PROJECT GUTENBERG EBOOK")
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
    fp_vals, s_act_raw_vals, s_act_readout_vals = [], [], []

    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, seq_len, gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, diag = model(x, n_ticks=n_ticks, return_diagnostics=True)
        logits_f = logits.float()
        per_tok_loss = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), y.reshape(-1), reduction="none")
        total_nll += per_tok_loss.sum().item()
        total_tok += y.numel()
        fp_vals.append(diag.get("fp_step_delta", diag["fp_loss"]).item())

        act = diag["final_act"].float()
        rms = act.pow(2).mean().sqrt().item() + 1e-8
        s_act_raw_vals.append(act.abs().max().item() / rms)

        # Also measure post-ln_f readout activation outlier ratio for fair comparison
        if isinstance(model, LoopedGatedDeltaNet):
            r_act = model.ln_f(diag["final_act"]).float()
        else:
            r_act = act
        r_rms = r_act.pow(2).mean().sqrt().item() + 1e-8
        s_act_readout_vals.append(r_act.abs().max().item() / r_rms)

    return {
        "bpb": (total_nll / total_tok) / math.log(2.0),
        "fp_loss": float(np.mean(fp_vals)),
        "s_act_raw": float(np.mean(s_act_raw_vals)),
        "s_act_readout": float(np.mean(s_act_readout_vals)),
    }


@torch.no_grad()
def measure_lyapunov_both(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int = 128,
    k_base: int = 6,
    k_extra: int = 12,
    rel_eps: float = 0.08,
) -> Dict[str, float]:
    """
    Scale-fair Lyapunov & kick recovery measured BOTH on raw state `final_act` AND
    on readout-normalized state (`ln_f(x)` for Euclidean RMSNorm vs `s` for S^2).
    """
    model.eval()
    gen = torch.Generator().manual_seed(777)
    x, _ = get_batch(data, 8, seq_len, gen)

    # Measure initial embedding RMS so kick is an identical 8% relative perturbation for every model
    _, d_ref0 = model(x, n_ticks=0, return_diagnostics=True)
    x0_rms = d_ref0["final_act"].float().pow(2).mean().sqrt().item() + 1e-8

    torch.manual_seed(777)
    if isinstance(model, AssocHouseholderLLGv2):
        kick = (rel_eps * x0_rms) * torch.randn(x.size(0), x.size(1), model.n_spins, 3, device=DEVICE)
    else:
        kick = (rel_eps * x0_rms) * torch.randn(x.size(0), x.size(1), model.d_model, device=DEVICE)

    def get_states(nt: int, k_pert=None):
        _, d = model(x, n_ticks=nt, return_diagnostics=True, init_kick=k_pert)
        raw = d["final_act"].float()
        rd = model.ln_f(d["final_act"]).float() if isinstance(model, LoopedGatedDeltaNet) else raw
        return raw, rd

    raw_a0, rd_a0 = get_states(0, None)
    raw_b0, rd_b0 = get_states(0, kick)
    raw_ak, rd_ak = get_states(k_base, None)
    raw_bk, rd_bk = get_states(k_base, kick)
    raw_ae, rd_ae = get_states(k_extra, None)
    raw_be, rd_be = get_states(k_extra, kick)

    def stats(a0, b0, ak, bk, ae, be):
        s0 = (b0 - a0).pow(2).mean().sqrt().item() + 1e-12
        sk = (bk - ak).pow(2).mean().sqrt().item() + 1e-12
        se = (be - ae).pow(2).mean().sqrt().item() + 1e-12
        lam = math.log((se + 1e-12) / (sk + 1e-12)) / (k_extra - k_base)
        return round(lam, 4), round((1.0 - sk / s0) * 100.0, 1), round((1.0 - se / s0) * 100.0, 1)

    lam_raw, rk6_raw, rk12_raw = stats(raw_a0, raw_b0, raw_ak, raw_bk, raw_ae, raw_be)
    lam_rd, rk6_rd, rk12_rd = stats(rd_a0, rd_b0, rd_ak, rd_bk, rd_ae, rd_be)
    return {
        "lyap_raw": lam_raw,
        "kick_rec_k6_raw": rk6_raw,
        "kick_rec_k12_raw": rk12_raw,
        "lyap_readout": lam_rd,
        "kick_rec_k6_readout": rk6_rd,
        "kick_rec_k12_readout": rk12_rd,
    }


def fake_quant_sym(x: torch.Tensor, levels: float) -> torch.Tensor:
    scale = x.detach().abs().max().clamp(min=1e-8) / levels
    return torch.clamp(torch.round(x / scale), -levels, levels) * scale


@torch.no_grad()
def eval_same_batch_quant(model: nn.Module, data: torch.Tensor, seq_len: int = 128) -> Dict[str, float]:
    """Exact same-batch post-training quantization deltas for W8A8, W4A8, and Q1.15."""
    base_bpb = eval_bpb(model, data, seq_len=seq_len, n_batches=16, batch_size=16, seed=1234)["bpb"]

    out = {}
    for label, w_lvl, a_lvl in [("w8a8", 127.0, 127.0), ("w4a8", 7.0, 127.0), ("q15", 32767.0, None)]:
        qmodel = copy.deepcopy(model).eval()
        hooks = []
        if a_lvl is not None:
            for mod in qmodel.modules():
                if isinstance(mod, nn.Linear):
                    mod.weight.copy_(fake_quant_sym(mod.weight, w_lvl))
                    hooks.append(mod.register_forward_pre_hook(lambda _m, inp, al=a_lvl: (fake_quant_sym(inp[0], al),)))
        else:
            for p in qmodel.parameters():
                p.copy_(fake_quant_sym(p, w_lvl))
        try:
            qb = eval_bpb(qmodel, data, seq_len=seq_len, n_batches=16, batch_size=16, seed=1234)["bpb"]
        finally:
            for h in hooks:
                h.remove()
        out[f"delta_{label}"] = round(qb - base_bpb, 5)
    return out


def train_model(
    name: str,
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    steps: int = 2400,
    batch_size: int = 32,
    seq_len: int = 128,
    lr: float = 2.5e-3,
    fp_weight: float = 0.25,
) -> Dict:
    model = model.to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 120

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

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
            logits, diag = model(x, compute_contraction=True)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            loss = ce + fp_weight * diag["fp_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (400, 800, 1200, 1800, steps):
            v = eval_bpb(model, val_data, seq_len=seq_len, n_batches=8, batch_size=16)
            curve.append({"step": step, "val_bpb": round(v["bpb"], 4)})
            print(
                f"    step {step:4d}/{steps} | train_bpb={ce.item()/math.log(2):.4f} | "
                f"val_bpb={v['bpb']:.4f} | fp={v['fp_loss']:.4f} | S_raw={v['s_act_raw']:.2f}"
            )
            model.train()

    train_s = time.perf_counter() - t0
    return {"model": model, "params": n_params, "train_s": train_s, "curve": curve}


def main():
    train_data, val_data, test_data = load_byte_corpus(DATA_PATH)
    print(f"War & Peace Byte-LM Controlled Ablation | Device: {DEVICE} ({torch.cuda.get_device_name(0)})")

    configs = [
        (
            "LoopedGDN_RMSNorm",
            lambda: LoopedGatedDeltaNet(
                256, d_model=192, n_heads=6, d_ff=276, n_ticks=6, k_train_range=(4, 8),
                use_precession=False, rho_target=0.78, use_triton=True, dot_prec="tf32",
            ),
        ),
        (
            "LoopedGDN_Precess",
            lambda: LoopedGatedDeltaNet(
                256, d_model=192, n_heads=6, d_ff=276, n_ticks=6, k_train_range=(4, 8),
                use_precession=True, rho_target=0.78, use_triton=True, dot_prec="tf32",
            ),
        ),
        (
            "AssocHouseholderLLGv2",
            lambda: AssocHouseholderLLGv2(
                256, n_spins=64, n_heads=6, n_ticks=6, k_train_range=(4, 8),
                rho_target=0.78, use_triton=True, dot_prec="tf32",
            ),
        ),
    ]

    results = {}
    for name, ctor in configs:
        torch.manual_seed(42)
        gc.collect()
        torch.cuda.empty_cache()
        info = train_model(name, ctor(), train_data, val_data, steps=2400, batch_size=32, seq_len=128, lr=2.5e-3, fp_weight=0.25)
        m = info["model"]

        # Val context extrapolation: 1x -> 16x
        ctx = {}
        for mult, L in [("1x", 128), ("2x", 256), ("4x", 512), ("8x", 1024), ("16x", 2048)]:
            nb = 16 if L <= 256 else (8 if L == 512 else (4 if L == 1024 else 2))
            bs = 16 if L <= 256 else (8 if L == 512 else (4 if L == 1024 else 2))
            ctx[mult] = eval_bpb(m, val_data, seq_len=L, n_batches=nb, batch_size=bs)

        # Held-out test: 1x, 4x, 16x
        test_1x = eval_bpb(m, test_data, seq_len=128, n_batches=16, batch_size=16)
        test_4x = eval_bpb(m, test_data, seq_len=512, n_batches=8, batch_size=8)
        test_16x = eval_bpb(m, test_data, seq_len=2048, n_batches=2, batch_size=2)

        # K-extrapolation: K = 4 -> 24
        k_extrap = {}
        for kv in [4, 6, 8, 12, 16, 24]:
            k_extrap[str(kv)] = round(eval_bpb(m, val_data, seq_len=128, n_batches=12, batch_size=16, n_ticks=kv)["bpb"], 4)

        lyap = measure_lyapunov_both(m, val_data)
        quant = eval_same_batch_quant(m, val_data, seq_len=128)

        entry = {
            "params": info["params"],
            "train_s": round(info["train_s"], 1),
            "curve": info["curve"],
            "val_1x": round(ctx["1x"]["bpb"], 4),
            "val_2x": round(ctx["2x"]["bpb"], 4),
            "val_4x": round(ctx["4x"]["bpb"], 4),
            "val_8x": round(ctx["8x"]["bpb"], 4),
            "val_16x": round(ctx["16x"]["bpb"], 4),
            "drift_4x": round(ctx["4x"]["bpb"] - ctx["1x"]["bpb"], 4),
            "drift_16x": round(ctx["16x"]["bpb"] - ctx["1x"]["bpb"], 4),
            "test_1x": round(test_1x["bpb"], 4),
            "test_4x": round(test_4x["bpb"], 4),
            "test_16x": round(test_16x["bpb"], 4),
            "k_extrap": k_extrap,
            "fp_loss": round(ctx["1x"]["fp_loss"], 5),
            "s_act_raw": round(ctx["1x"]["s_act_raw"], 2),
            "s_act_readout": round(ctx["1x"]["s_act_readout"], 2),
            **lyap,
            **quant,
        }
        results[name] = entry
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)

        print(f"--- {name} SUMMARY ({entry['train_s']:.1f}s) ---")
        print(
            f"  Val  1x/2x/4x/8x/16x: {entry['val_1x']:.4f} / {entry['val_2x']:.4f} / {entry['val_4x']:.4f} / "
            f"{entry['val_8x']:.4f} / {entry['val_16x']:.4f} (drift 4x={entry['drift_4x']:+.4f}, 16x={entry['drift_16x']:+.4f})"
        )
        print(f"  Test 1x/4x/16x      : {entry['test_1x']:.4f} / {entry['test_4x']:.4f} / {entry['test_16x']:.4f}")
        print(f"  K-extrap (4..24)    : {entry['k_extrap']}")
        print(
            f"  Lyap raw={entry['lyap_raw']:+.4f} (rec6={entry['kick_rec_k6_raw']:.1f}%, rec12={entry['kick_rec_k12_raw']:.1f}%) | "
            f"readout={entry['lyap_readout']:+.4f} (rec6={entry['kick_rec_k6_readout']:.1f}%, rec12={entry['kick_rec_k12_readout']:.1f}%)"
        )
        print(
            f"  Outliers S_raw={entry['s_act_raw']:.2f}x S_rd={entry['s_act_readout']:.2f}x | "
            f"dW8A8={entry['delta_w8a8']:+.5f} dW4A8={entry['delta_w4a8']:+.5f} dQ15={entry['delta_q15']:+.5f}"
        )

        del m, info
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved War & Peace controlled ablation results to {OUT_JSON}")


if __name__ == "__main__":
    main()
