"""
Benchmark 1 (v2): Raw Byte-Level War & Peace (V=256) — Pure Neural + Tier-3 Ablation.

Compares:
  1. StandardGPT           (~853K params, 4-layer RoPE + RMSNorm + SwiGLU)
  2. LoopedGPT (Stoch-K)   (~425K params, 1-layer K~[4..8] RoPE + RMSNorm + SwiGLU)
  3. AssocHouseholderLLGv2 (~450K params, Fused Triton K~[4..8] SU(2) Cayley LLG +
                            Contractive Attractor + Spin-Glass Glia, ZERO Norm/RoPE)
  4. CarbonBrain v2 Tier-3 (Frozen neural core + 4-way ablation of Cold N-Gram Hash
                            built strictly on train split + In-Context Episodic Copy Radar
                            + Glial-conditioned fusion gates g_hash / g_copy)

Measures:
  - Val BPB @ 1x (128), 2x (256), 4x (512), 8x (1024), 16x (2048) + Drifts
  - Held-Out Test BPB @ 1x and 4x
  - K-Extrapolation (K = 4, 6, 8, 12, 16, 24)
  - Fixed-Point Residual, Antipode Residual, Lyapunov lambda_L, Geodesic Kick Recovery %
  - Revived Unsupervised Glial Uncertainty Sensor (Pearson r & Error-Detection AUROC)
  - Outliers S_act, Post-Training W8A8 INT8 delta-BPB & Q1.15 delta-BPB
  - Long-Context Passkey / Entity Recall @ T=512 & T=1024
  - Exact O(1) Streaming Generation Sample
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

from models import LoopedGPT, StandardGPT, count_params
from models_v2 import (
    AssocHouseholderLLGv2,
    CarbonBrainTier3,
    ColdNgramHashTable,
    EpisodicCopyRadar,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "war_and_peace.txt")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bytelm_v2_results.json")


def load_byte_corpus(path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with open(path, "rb") as f:
        raw = f.read()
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


def _pearson_and_auroc(score: np.ndarray, loss: np.ndarray, err: np.ndarray) -> Tuple[float, float]:
    r = float(np.corrcoef(score, loss)[0, 1]) if (score.std() > 1e-8 and loss.std() > 1e-8) else 0.0
    pos = err > 0.5
    n_pos = int(pos.sum())
    n_neg = len(err) - n_pos
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(score)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(score) + 1)
        auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auc = 0.5
    return r, auc


@torch.no_grad()
def eval_bpb(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int,
    n_batches: int = 16,
    batch_size: int = 16,
    n_ticks: int | None = None,
    seed: int = 1234,
    tier3_kwargs: Dict | None = None,
) -> Dict[str, float]:
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total_nll = 0.0
    total_tok = 0
    fp_vals, anti_vals, s_act_vals = [], [], []
    gt_all, gc_all, gs_all, loss_all, err_all = [], [], [], [], []
    gh_vals, gcp_vals = [], []

    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, seq_len, gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            if tier3_kwargs is not None:
                logits, diag = model(x, n_ticks=n_ticks, return_diagnostics=True, **tier3_kwargs)
            else:
                logits, diag = model(x, n_ticks=n_ticks, return_diagnostics=True)
        logits_f = logits.float()
        per_tok_loss = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), y.reshape(-1), reduction="none")
        total_nll += per_tok_loss.sum().item()
        total_tok += y.numel()
        fp_vals.append(diag.get("fp_step_delta", diag["fp_loss"]).item())
        anti_vals.append(diag["antipode_res"].item())

        if "final_act" in diag:
            act = diag["final_act"].float()
            rms = act.pow(2).mean().sqrt().item() + 1e-8
            s_act_vals.append(act.abs().max().item() / rms)

        if "g_hash_mean" in diag:
            gh_vals.append(diag["g_hash_mean"].item())
            gcp_vals.append(diag["g_copy_mean"].item())

        if "glial_tension_tok" in diag:
            gt_all.append(diag["glial_tension_tok"].float().reshape(-1).cpu().numpy())
            if "glial_conflict_tok" in diag:
                gc_all.append(diag["glial_conflict_tok"].float().reshape(-1).cpu().numpy())
            if "glial_slow_tok" in diag:
                gs_all.append(diag["glial_slow_tok"].float().reshape(-1).cpu().numpy())
            loss_all.append(per_tok_loss.cpu().numpy())
            err_all.append((logits_f.argmax(dim=-1).reshape(-1) != y.reshape(-1)).float().cpu().numpy())

    res = {
        "bpb": (total_nll / total_tok) / math.log(2.0),
        "fp_loss": float(np.mean(fp_vals)),
        "antipode_res": float(np.mean(anti_vals)),
        "s_act": float(np.mean(s_act_vals)) if s_act_vals else 0.0,
    }
    if gh_vals:
        res["g_hash_mean"] = float(np.mean(gh_vals))
        res["g_copy_mean"] = float(np.mean(gcp_vals))
    if gt_all:
        gt_vec = np.concatenate(gt_all)
        loss_vec = np.concatenate(loss_all)
        err_vec = np.concatenate(err_all)
        res["glial_tension_mean"] = float(gt_vec.mean())
        r_t, auc_t = _pearson_and_auroc(gt_vec, loss_vec, err_vec)
        res["glial_r"] = r_t
        res["glial_auroc"] = auc_t
        if gc_all:
            r_c, auc_c = _pearson_and_auroc(np.concatenate(gc_all), loss_vec, err_vec)
            res["glial_conflict_r"] = r_c
            res["glial_conflict_auroc"] = auc_c
        if gs_all:
            r_s, auc_s = _pearson_and_auroc(np.concatenate(gs_all), loss_vec, err_vec)
            res["glial_slow_r"] = r_s
            res["glial_slow_auroc"] = auc_s
    return res


@torch.no_grad()
def measure_lyapunov_and_kick(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int = 128,
    k_base: int = 6,
    k_extra: int = 12,
    eps: float = 0.05,
) -> Tuple[float, float, float]:
    """
    Measure:
      - Asymptotic Lyapunov exponent lambda_L from tick K_base -> K_extra
      - Geodesic kick recovery % from tick 0 -> K_base
      - Geodesic kick recovery % from tick 0 -> K_extra
    """
    model.eval()
    gen = torch.Generator().manual_seed(777)
    x, _ = get_batch(data, 8, seq_len, gen)

    torch.manual_seed(777)
    if isinstance(model, AssocHouseholderLLGv2):
        kick = eps * torch.randn(x.size(0), x.size(1), model.n_spins, 3, device=DEVICE)
    else:
        kick = eps * torch.randn(x.size(0), x.size(1), model.d_model, device=DEVICE)

    if isinstance(model, StandardGPT):
        _, d0 = model(x, return_diagnostics=True)
        _, d1 = model(x, return_diagnostics=True, init_kick=kick)
        sep_in = kick.pow(2).mean().sqrt().item() + 1e-12
        sep_out = (d1["final_act"] - d0["final_act"]).float().pow(2).mean().sqrt().item() + 1e-12
        lam = math.log(sep_out / sep_in) / 4.0
        rec = max(0.0, (1.0 - sep_out / sep_in) * 100.0)
        return lam, rec, rec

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
    rec_k = (1.0 - sep_k / sep_0) * 100.0
    rec_e = (1.0 - sep_e / sep_0) * 100.0
    return lam, rec_k, rec_e


def fake_quant_sym_int8(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().abs().max().clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale


def fake_quant_q15(x: torch.Tensor) -> torch.Tensor:
    """Symmetric Q1.15 fixed-point weight quantization (32767 levels)."""
    scale = x.detach().abs().max().clamp(min=1e-8) / 32767.0
    return torch.clamp(torch.round(x / scale), -32767.0, 32767.0) * scale


@torch.no_grad()
def eval_quantized_bpb(model: nn.Module, data: torch.Tensor, mode: str = "w8a8", seq_len: int = 128) -> float:
    qmodel = copy.deepcopy(model).eval()
    hooks = []
    if mode == "w8a8":
        for mod in qmodel.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.copy_(fake_quant_sym_int8(mod.weight))
                hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (fake_quant_sym_int8(inp[0]),)))
    elif mode == "q15":
        for p in qmodel.parameters():
            p.copy_(fake_quant_q15(p))
    try:
        res = eval_bpb(qmodel, data, seq_len=seq_len, n_batches=12, batch_size=16, seed=1234)
    finally:
        for h in hooks:
            h.remove()
    return res["bpb"]


@torch.no_grad()
def eval_passkey_recall(
    model: nn.Module,
    val_data: torch.Tensor,
    filler_len: int = 450,
    n_trials: int = 24,
    tier3_kwargs: Dict | None = None,
) -> Dict[str, float]:
    """
    Zero-shot In-Context Passkey / Entity Recall inside real War & Peace prose:
    Embeds an unseen code early in the context, inserts `filler_len` real bytes of
    War & Peace, then prompts for the exact code bytes!
    Measures exact byte accuracy & passkey BPB on the code suffix.
    """
    model.eval()
    rng = np.random.default_rng(2026)
    val_bytes = val_data.numpy().astype(np.uint8)
    alphabet = list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
    total_correct = 0
    total_chars = 0
    total_nll = 0.0

    for i in range(n_trials):
        code = "".join(rng.choice(alphabet, size=6))
        entity = f"Voronov-{10 + i}"
        intro = f"Dispatch for {entity}: code={code}. ".encode("utf-8")
        start = int(rng.integers(0, len(val_bytes) - filler_len - 1))
        filler = bytes(val_bytes[start : start + filler_len])
        query = f" Repeat dispatch for {entity}: code=".encode("utf-8")
        target = code.encode("utf-8")

        seq = list(intro + filler + query + target)
        x = torch.tensor([seq[:-1]], dtype=torch.long, device=DEVICE)
        y = torch.tensor([seq[1:]], dtype=torch.long, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            if tier3_kwargs is not None:
                logits, _ = model(x, **tier3_kwargs)
            else:
                logits, _ = model(x)
        # Evaluate strictly on the last `len(target)` positions (predicting the 6 passkey chars)
        L_code = len(target)
        pred_logits = logits[0, -L_code:, :].float()
        tgt_ids = y[0, -L_code:]
        total_correct += (pred_logits.argmax(dim=-1) == tgt_ids).sum().item()
        total_nll += F.cross_entropy(pred_logits, tgt_ids, reduction="sum").item()
        total_chars += L_code

    return {
        "char_acc_pct": round(total_correct / total_chars * 100.0, 1),
        "passkey_bpb": round((total_nll / total_chars) / math.log(2.0), 3),
    }


@torch.no_grad()
def generate_streaming_v2(
    model: AssocHouseholderLLGv2,
    prompt: str = "Prince Andrew looked at ",
    max_new: int = 200,
    temp: float = 0.72,
) -> str:
    """Exact O(1)-VRAM token-by-token streaming generation!"""
    model.eval()
    ids = list(prompt.encode("utf-8"))
    state = model.init_stream_state(batch_size=1, n_ticks=model.n_ticks, device=DEVICE, dtype=torch.float32)
    gen = torch.Generator(device=DEVICE).manual_seed(42)

    logits = None
    for b in ids:
        tok = torch.tensor([b], dtype=torch.long, device=DEVICE)
        logits, state, _ = model.step_token(tok, state)

    out_ids = list(ids)
    for _ in range(max_new):
        probs = F.softmax(logits[0].float() / temp, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        out_ids.append(nxt)
        tok = torch.tensor([nxt], dtype=torch.long, device=DEVICE)
        logits, state, _ = model.step_token(tok, state)
    return bytes(out_ids).decode("utf-8", errors="replace")


@torch.no_grad()
def generate_gpt(model: nn.Module, prompt: str = "Prince Andrew looked at ", max_new: int = 200, temp: float = 0.72) -> str:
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


def train_pure_model(
    name: str,
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    steps: int = 2400,
    batch_size: int = 32,
    seq_len: int = 128,
    lr: float = 2.5e-3,
    fp_weight: float = 0.20,
    stoch_k: bool = False,
    use_contraction: bool = False,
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
            if isinstance(model, AssocHouseholderLLGv2):
                logits, diag = model(x, compute_contraction=use_contraction)
            elif stoch_k and isinstance(model, LoopedGPT):
                k_rand = int(torch.randint(4, 9, (1,)).item())
                logits, diag = model(x, n_ticks=k_rand)
            else:
                logits, diag = model(x)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            loss = ce + fp_weight * diag["fp_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (400, 800, 1200, 1800, steps):
            v = eval_bpb(model, val_data, seq_len=seq_len, n_batches=8, batch_size=16)
            curve.append({"step": step, "val_bpb": round(v["bpb"], 4)})
            extra = f" | r_glia={v.get('glial_r', 0.0):+.3f} auc={v.get('glial_auroc', 0.5):.3f}" if "glial_r" in v else ""
            print(f"    step {step:4d}/{steps} | train_bpb={ce.item()/math.log(2):.4f} | val_bpb={v['bpb']:.4f} | fp={v['fp_loss']:.4f}{extra}")
            model.train()

    train_s = time.perf_counter() - t0
    return {"model": model, "params": n_params, "train_s": train_s, "curve": curve}


def main():
    train_data, val_data, test_data = load_byte_corpus(DATA_PATH)
    print(f"War & Peace bytes: train={len(train_data):,}, val={len(val_data):,}, test={len(test_data):,}")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0)})")

    configs = [
        ("StandardGPT", lambda: StandardGPT(256, d_model=128, n_heads=4, n_layers=4), 0.0, False, False),
        ("LoopedGPT_StochK", lambda: LoopedGPT(256, d_model=168, n_heads=6, n_ticks=6), 0.15, True, False),
        (
            "AssocHouseholderLLGv2",
            lambda: AssocHouseholderLLGv2(
                256, n_spins=64, n_heads=6, n_ticks=6, k_train_range=(4, 8), rho_target=0.78, use_triton=True, dot_prec="tf32"
            ),
            0.25,
            True,
            True,
        ),
    ]

    all_results = {}
    trained_v2 = None

    for name, ctor, fp_w, stoch_k, use_c in configs:
        torch.manual_seed(42)
        gc.collect()
        torch.cuda.empty_cache()
        model = ctor()
        info = train_pure_model(
            name, model, train_data, val_data,
            steps=2400, batch_size=32, seq_len=128, lr=2.5e-3,
            fp_weight=fp_w, stoch_k=stoch_k, use_contraction=use_c,
        )
        m = info["model"]

        # Context extrapolation: 1x, 2x, 4x, 8x, 16x (2048!)
        ctx = {}
        for mult, L in [("1x", 128), ("2x", 256), ("4x", 512), ("8x", 1024), ("16x", 2048)]:
            nb = 16 if L <= 256 else (8 if L == 512 else (4 if L == 1024 else 2))
            bs = 16 if L <= 256 else (8 if L == 512 else (4 if L == 1024 else 2))
            ctx[mult] = eval_bpb(m, val_data, seq_len=L, n_batches=nb, batch_size=bs)

        test_1x = eval_bpb(m, test_data, seq_len=128, n_batches=16, batch_size=16)
        test_4x = eval_bpb(m, test_data, seq_len=512, n_batches=8, batch_size=8)

        # K-extrapolation all the way to K=24!
        k_extrap = {}
        if not isinstance(m, StandardGPT):
            for k_val in [4, 6, 8, 12, 16, 24]:
                k_extrap[str(k_val)] = round(
                    eval_bpb(m, val_data, seq_len=128, n_batches=12, batch_size=16, n_ticks=k_val)["bpb"], 4
                )

        lam_l, rec_k6, rec_k12 = measure_lyapunov_and_kick(m, val_data)
        w8a8_bpb = eval_quantized_bpb(m, val_data, mode="w8a8", seq_len=128)
        q15_bpb = eval_quantized_bpb(m, val_data, mode="q15", seq_len=128)
        pk_512 = eval_passkey_recall(m, val_data, filler_len=420, n_trials=24)

        sample = generate_streaming_v2(m) if isinstance(m, AssocHouseholderLLGv2) else generate_gpt(m)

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
            "k_extrap": k_extrap,
            "fp_loss": round(ctx["1x"]["fp_loss"], 5),
            "antipode_res": round(ctx["1x"]["antipode_res"], 5),
            "lyap_lambda": round(lam_l, 4),
            "kick_rec_k6_pct": round(rec_k6, 1),
            "kick_rec_k12_pct": round(rec_k12, 1),
            "s_act_outlier": round(ctx["1x"]["s_act"], 2),
            "delta_w8a8": round(w8a8_bpb - ctx["1x"]["bpb"], 4),
            "delta_q15": round(q15_bpb - ctx["1x"]["bpb"], 5),
            "glial_tension": round(ctx["1x"].get("glial_tension_mean", 0.0), 3),
            "glial_r": round(ctx["1x"].get("glial_r", 0.0), 4),
            "glial_auroc": round(ctx["1x"].get("glial_auroc", 0.5), 4),
            "glial_conflict_r": round(ctx["1x"].get("glial_conflict_r", 0.0), 4),
            "glial_conflict_auroc": round(ctx["1x"].get("glial_conflict_auroc", 0.5), 4),
            "glial_slow_r": round(ctx["1x"].get("glial_slow_r", 0.0), 4),
            "glial_slow_auroc": round(ctx["1x"].get("glial_slow_auroc", 0.5), 4),
            "passkey_512": pk_512,
            "sample": sample,
        }
        all_results[name] = entry
        print(f"--- {name} SUMMARY ({entry['train_s']:.1f}s) ---")
        print(
            f"  Val 1x/2x/4x/8x/16x: {entry['val_1x']:.4f} / {entry['val_2x']:.4f} / {entry['val_4x']:.4f} / "
            f"{entry['val_8x']:.4f} / {entry['val_16x']:.4f} (drift 4x={entry['drift_4x']:+.4f}, 16x={entry['drift_16x']:+.4f})"
        )
        print(
            f"  Test 1x/4x: {entry['test_1x']:.4f} / {entry['test_4x']:.4f} | "
            f"K-extrap: {entry['k_extrap']}"
        )
        print(
            f"  fp={entry['fp_loss']:.5f} | Lyap={entry['lyap_lambda']:+.4f} | "
            f"KickRec K6={entry['kick_rec_k6_pct']:.1f}% K12={entry['kick_rec_k12_pct']:.1f}% | "
            f"S_act={entry['s_act_outlier']:.2f} | dW8A8={entry['delta_w8a8']:+.4f} dQ15={entry['delta_q15']:+.5f}"
        )
        print(
            f"  Glia: T={entry['glial_tension']:.3f} | total r={entry['glial_r']:+.4f} AUC={entry['glial_auroc']:.4f} | "
            f"conflict r={entry['glial_conflict_r']:+.4f} AUC={entry['glial_conflict_auroc']:.4f} | "
            f"slow r={entry['glial_slow_r']:+.4f} AUC={entry['glial_slow_auroc']:.4f}"
        )
        print(f"  Passkey@512: {pk_512}")
        print(f"  Sample: {sample!r}")

        if isinstance(m, AssocHouseholderLLGv2):
            trained_v2 = m
        else:
            del m, model, info
            gc.collect()
            torch.cuda.empty_cache()

    # =========================================================================
    # Tier-3 Cold Episodic Memory Ablation (Frozen Pure Neural Core + Learned Gate)
    # =========================================================================
    assert trained_v2 is not None
    print("\n>>> Building Tier-3 Cold N-Gram Hash Table (strictly on train_data, zero val/test leakage)...")
    t_h0 = time.perf_counter()
    hash_table = ColdNgramHashTable(n_slots=262144, orders=(3, 4, 5, 6), device=DEVICE)
    hash_mib = hash_table.fit(train_data.numpy().astype(np.uint8))
    print(f"    Built ColdNgramHashTable in {time.perf_counter() - t_h0:.1f}s ({hash_mib:.2f} MiB GPU table)")

    copy_radar = EpisodicCopyRadar(orders=(3, 4, 5, 6))
    tier3 = CarbonBrainTier3(trained_v2, hash_table=hash_table, copy_radar=copy_radar).to(DEVICE)

    # Freeze neural core; train ONLY the tiny 8.3K-param Glial-conditioned fusion gate head!
    for p in tier3.neural_core.parameters():
        p.requires_grad_(False)
    gate_params = count_params(tier3.gate_head)
    opt_g = torch.optim.AdamW(tier3.gate_head.parameters(), lr=5e-3, weight_decay=0.01)
    gen_g = torch.Generator().manual_seed(999)
    print(f">>> Fitting Tier-3 Glial-conditioned fusion gate ({gate_params:,} params) for 350 steps on held-out train tail...")
    # Fit gate on the final 10% of train_data (which still has realistic in-context copy matches, using L=256)
    gate_train_slice = train_data[-280000:]
    tier3.neural_core.eval()
    tier3.gate_head.train()
    for step in range(1, 351):
        xb, yb = get_batch(gate_train_slice, 16, 256, gen_g)
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, diag = tier3(xb, use_hash=True, use_copy=True)
            loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        opt_g.step()

    # 4-way Tier-3 ablation on Val (1x, 4x) & Held-Out Test (1x, 4x) & Passkey@512 / @1024!
    ablation = {}
    for label, uh, uc in [
        ("pure_neural", False, False),
        ("plus_cold_hash", True, False),
        ("plus_copy_radar", False, True),
        ("full_tier3", True, True),
    ]:
        kw = {"use_hash": uh, "use_copy": uc}
        v1 = eval_bpb(tier3, val_data, seq_len=128, n_batches=16, batch_size=16, tier3_kwargs=kw)
        v4 = eval_bpb(tier3, val_data, seq_len=512, n_batches=8, batch_size=8, tier3_kwargs=kw)
        t1 = eval_bpb(tier3, test_data, seq_len=128, n_batches=16, batch_size=16, tier3_kwargs=kw)
        t4 = eval_bpb(tier3, test_data, seq_len=512, n_batches=8, batch_size=8, tier3_kwargs=kw)
        pk512 = eval_passkey_recall(tier3, val_data, filler_len=420, n_trials=24, tier3_kwargs=kw)
        pk1024 = eval_passkey_recall(tier3, val_data, filler_len=920, n_trials=24, tier3_kwargs=kw)
        ablation[label] = {
            "val_1x": round(v1["bpb"], 4),
            "val_4x": round(v4["bpb"], 4),
            "test_1x": round(t1["bpb"], 4),
            "test_4x": round(t4["bpb"], 4),
            "g_hash": round(v4.get("g_hash_mean", 0.0), 3),
            "g_copy": round(v4.get("g_copy_mean", 0.0), 3),
            "passkey_512": pk512,
            "passkey_1024": pk1024,
        }
        print(
            f"  [Tier-3 {label:16s}] Val 1x/4x={v1['bpb']:.4f}/{v4['bpb']:.4f} | "
            f"Test 1x/4x={t1['bpb']:.4f}/{t4['bpb']:.4f} | g_hash={v4.get('g_hash_mean',0):.2f} g_copy={v4.get('g_copy_mean',0):.2f} | "
            f"PK@512={pk512['char_acc_pct']:.1f}% PK@1024={pk1024['char_acc_pct']:.1f}%"
        )

    all_results["Tier3_Ablation"] = {
        "hash_table_mib": round(hash_mib, 2),
        "gate_params": gate_params,
        "variants": ablation,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full v2 Byte-LM & Tier-3 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
