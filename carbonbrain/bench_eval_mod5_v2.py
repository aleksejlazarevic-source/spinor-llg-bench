"""
Benchmark 2 (v2): Full-Convergence Hierarchical Arithmetic EVAL mod 5
(Matching @doutorjoaovitor Exp 01c: ~115K params / ~225 KB Q1.15 parity).

Compares strictly parameter-matched ~115K models trained past the saddle point:
  1. StandardGPT           (~128K params, 4-layer RoPE + RMSNorm + SwiGLU)
  2. LoopedGPT (Stoch-K)   (~113K params, 1-layer K~[5..8] RoPE + RMSNorm + SwiGLU)
  3. AssocHouseholderLLGv2 (~115K params, Fused Triton K~[5..8] SU(2) Cayley LLG +
                            Contractive Attractor + Spin-Glass Glia, ZERO Norm/RoPE)

Supervision is 100% single-pass at the final '=' token (ZERO CoT, ZERO intermediate labels).
Evaluates:
  - ID (2..5 ops)
  - OOD (7..10 ops)
  - Deep OOD (Depth-10 = exactly 10 ops)
  - K-Extrapolation (K = 6 -> 10 -> 14 -> 20)
  - Post-training Q1.15 fixed-point weight quantization accuracy!
"""

from __future__ import annotations

import os

import copy
import gc
import json
import random
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LoopedGPT, StandardGPT, count_params
from models_v2 import AssocHouseholderLLGv2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "eval_mod5_v2_results.json")

VOCAB = ["<pad>", "0", "1", "2", "3", "4", "+", "-", "*", "(", ")", "="]
STOI = {c: i for i, c in enumerate(VOCAB)}
PAD_ID = 0
EQ_ID = STOI["="]


def gen_expr(n_ops: int, rng: random.Random) -> Tuple[str, int]:
    if n_ops == 0:
        d = rng.randint(0, 4)
        return str(d), d
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = n_ops - 1 - left_ops
    l_str, l_val = gen_expr(left_ops, rng)
    r_str, r_val = gen_expr(right_ops, rng)
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        val = (l_val + r_val) % 5
    elif op == "-":
        val = (l_val - r_val) % 5
    else:
        val = (l_val * r_val) % 5
    return f"({l_str}{op}{r_str})", val


def make_dataset(n_samples: int, min_ops: int, max_ops: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    seqs, targets = [], []
    for _ in range(n_samples):
        n_ops = rng.randint(min_ops, max_ops)
        expr, val = gen_expr(n_ops, rng)
        seqs.append([STOI[c] for c in expr] + [EQ_ID])
        targets.append(STOI[str(val)])
    max_len = max(len(s) for s in seqs)
    x = torch.full((n_samples, max_len), PAD_ID, dtype=torch.long)
    eq_pos = torch.zeros(n_samples, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        eq_pos[i] = len(s) - 1
    y = torch.tensor(targets, dtype=torch.long)
    return x, eq_pos, y


def fake_quant_q15(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().abs().max().clamp(min=1e-8) / 32767.0
    return torch.clamp(torch.round(x / scale), -32767.0, 32767.0) * scale


@torch.no_grad()
def eval_split(
    model: nn.Module,
    x: torch.Tensor,
    eq_pos: torch.Tensor,
    y: torch.Tensor,
    n_ticks: int | None = None,
    batch_size: int = 128,
) -> float:
    model.eval()
    correct = 0
    total = len(y)
    for i in range(0, total, batch_size):
        xb = x[i : i + batch_size].to(DEVICE)
        pb = eq_pos[i : i + batch_size].to(DEVICE)
        yb = y[i : i + batch_size].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            logits, _ = model(xb, n_ticks=n_ticks)
        pred_logits = logits[torch.arange(len(xb), device=DEVICE), pb]
        correct += (pred_logits.argmax(dim=-1) == yb).sum().item()
    return correct / total * 100.0


def main():
    print(f"Full-Convergence Hierarchical EVAL mod 5 (v2) on {DEVICE} ({torch.cuda.get_device_name(0)})")
    val_id = make_dataset(1000, 2, 5, seed=101)
    val_ood = make_dataset(1000, 7, 10, seed=202)
    val_d10 = make_dataset(500, 10, 10, seed=303)

    configs = [
        ("StandardGPT", lambda: StandardGPT(len(VOCAB), d_model=56, n_heads=4, n_layers=4), 0.0, False),
        ("LoopedGPT_StochK", lambda: LoopedGPT(len(VOCAB), d_model=96, n_heads=4, n_ticks=6), 0.12, True),
        (
            "AssocHouseholderLLGv2",
            lambda: AssocHouseholderLLGv2(
                len(VOCAB), n_spins=36, n_heads=6, n_ticks=6, k_train_range=(5, 8), rho_target=0.82, use_triton=True, dot_prec="tf32"
            ),
            0.12,
            True,
        ),
    ]

    steps = 6000
    batch_size = 128
    results = {}

    for name, ctor, fp_w, stoch_k in configs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        rng = random.Random(42)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        q15_kb = round(n_params * 2 / 1024.0, 1)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        warmup = 200

        def lr_lambda(s: int) -> float:
            if s < warmup:
                return (s + 1) / warmup
            prog = (s - warmup) / max(1, steps - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        import math
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        print(f"\n>>> Training {name} ({n_params:,} params / {q15_kb} KB Q1.15) for {steps} steps (B={batch_size})...")
        t0 = time.perf_counter()
        curve = []
        model.train()

        for step in range(1, steps + 1):
            # Mild 500-step warmup including 1-op expressions identically for all 3 models, then strictly 2..5 ops
            min_o = 1 if step <= 500 else 2
            seqs, tgts = [], []
            for _ in range(batch_size):
                n_ops = rng.randint(min_o, 5)
                expr, val = gen_expr(n_ops, rng)
                seqs.append([STOI[c] for c in expr] + [EQ_ID])
                tgts.append(STOI[str(val)])
            ml = max(len(s) for s in seqs)
            xb = torch.full((batch_size, ml), PAD_ID, dtype=torch.long)
            pb = torch.zeros(batch_size, dtype=torch.long)
            for i, s in enumerate(seqs):
                xb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                pb[i] = len(s) - 1
            xb, pb = xb.to(DEVICE), pb.to(DEVICE)
            yb = torch.tensor(tgts, dtype=torch.long, device=DEVICE)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                if isinstance(model, AssocHouseholderLLGv2):
                    logits, diag = model(xb, compute_contraction=(step % 2 == 0))
                elif stoch_k and isinstance(model, LoopedGPT):
                    k_r = int(torch.randint(5, 9, (1,)).item())
                    logits, diag = model(xb, n_ticks=k_r)
                else:
                    logits, diag = model(xb)
                pred_logits = logits[torch.arange(batch_size, device=DEVICE), pb]
                ce = F.cross_entropy(pred_logits, yb)
                loss = ce + fp_w * diag["fp_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step in (1000, 2000, 3000, 4500, steps):
                acc_id = eval_split(model, *val_id, n_ticks=6 if not isinstance(model, StandardGPT) else None)
                acc_ood = eval_split(model, *val_ood, n_ticks=6 if not isinstance(model, StandardGPT) else None)
                acc_d10 = eval_split(model, *val_d10, n_ticks=6 if not isinstance(model, StandardGPT) else None)
                curve.append({"step": step, "id": round(acc_id, 2), "ood": round(acc_ood, 2), "d10": round(acc_d10, 2)})
                print(
                    f"    step {step:4d}/{steps} | loss={ce.item():.4f} | "
                    f"ID(2-5)={acc_id:5.1f}% | OOD(7-10)={acc_ood:5.1f}% | D10={acc_d10:5.1f}%"
                )
                model.train()

        dt = time.perf_counter() - t0
        base_k = None if isinstance(model, StandardGPT) else 6
        id_k6 = eval_split(model, *val_id, n_ticks=base_k)
        ood_k6 = eval_split(model, *val_ood, n_ticks=base_k)
        d10_k6 = eval_split(model, *val_d10, n_ticks=base_k)

        k_sweep = {}
        best_ood_k = ood_k6
        best_d10_k = d10_k6
        if not isinstance(model, StandardGPT):
            for kv in [6, 10, 14, 20]:
                v_i = eval_split(model, *val_id, n_ticks=kv)
                v_o = eval_split(model, *val_ood, n_ticks=kv)
                v_d = eval_split(model, *val_d10, n_ticks=kv)
                k_sweep[f"K={kv}"] = {"id": round(v_i, 2), "ood": round(v_o, 2), "d10": round(v_d, 2)}
                best_ood_k = max(best_ood_k, v_o)
                best_d10_k = max(best_d10_k, v_d)

        # Post-training Q1.15 fixed-point evaluation
        qmodel = copy.deepcopy(model).eval()
        with torch.no_grad():
            for p in qmodel.parameters():
                p.copy_(fake_quant_q15(p))
        q15_id = eval_split(qmodel, *val_id, n_ticks=base_k)
        q15_ood = eval_split(qmodel, *val_ood, n_ticks=base_k)
        del qmodel

        results[name] = {
            "params": n_params,
            "q15_kb": q15_kb,
            "train_s": round(dt, 1),
            "curve": curve,
            "id_acc": round(id_k6, 2),
            "ood_7_10_acc": round(ood_k6, 2),
            "depth10_acc": round(d10_k6, 2),
            "best_ood_k_acc": round(best_ood_k, 2),
            "best_d10_k_acc": round(best_d10_k, 2),
            "q15_id_acc": round(q15_id, 2),
            "q15_ood_acc": round(q15_ood, 2),
            "k_sweep": k_sweep,
        }
        print(
            f"--- {name}: params={n_params:,} ({q15_kb} KB) | {dt:.1f}s | "
            f"ID={id_k6:.1f}% | OOD(7-10)={ood_k6:.1f}% (best-K {best_ood_k:.1f}%) | "
            f"D10={d10_k6:.1f}% (best-K {best_d10_k:.1f}%) | Q1.15 ID/OOD={q15_id:.1f}%/{q15_ood:.1f}%"
        )
        print(f"    K-sweep: {k_sweep}")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full EVAL mod 5 v2 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
