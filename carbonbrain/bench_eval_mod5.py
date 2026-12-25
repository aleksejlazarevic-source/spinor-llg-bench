"""
Benchmark 2: Hierarchical Arithmetic EVAL mod 5 (OOD Depth & K-Extrapolation).

Matches Exp 01c from @cirnosad / @doutorjoaovitor's tweets:
  - Nested arithmetic expressions over Z_5 with +, -, * and parentheses, e.g.:
      ((3+4)*(2-1)+3)=1
  - Trained strictly on 2..5 operators (ID)
  - Tested zero-shot on:
      - ID (2..5 ops)
      - OOD (7..10 ops)
      - Deep OOD (10 ops)
      - Extra recurrence ticks K = 6 -> 10 -> 14
  - All 4 models strictly parameter-matched around ~120K-180K params!
"""

from __future__ import annotations

import os

import json
import math
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LoopedGPT, SpinorGlialLM, StandardGPT, count_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "eval_mod5_results.json")

# Tiny clean vocabulary (12 tokens)
VOCAB = ["<pad>", "0", "1", "2", "3", "4", "+", "-", "*", "(", ")", "="]
STOI = {c: i for i, c in enumerate(VOCAB)}
PAD_ID = 0
EQ_ID = STOI["="]


def gen_expr(n_ops: int, rng: random.Random) -> Tuple[str, int]:
    """Generate a random parenthesized binary expression tree with exactly n_ops operators."""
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
    seqs = []
    targets = []
    for _ in range(n_samples):
        n_ops = rng.randint(min_ops, max_ops)
        expr, val = gen_expr(n_ops, rng)
        toks = [STOI[c] for c in expr] + [EQ_ID]
        seqs.append(toks)
        targets.append(STOI[str(val)])
    max_len = max(len(s) for s in seqs)
    # Left-pad or right-pad? Right-pad and read prediction at the '=' position!
    x = torch.full((n_samples, max_len), PAD_ID, dtype=torch.long)
    eq_pos = torch.zeros(n_samples, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        eq_pos[i] = len(s) - 1
    y = torch.tensor(targets, dtype=torch.long)
    return x, eq_pos, y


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
        preds = pred_logits.argmax(dim=-1)
        correct += (preds == yb).sum().item()
    return correct / total * 100.0


def main():
    print(f"Hierarchical EVAL mod 5 on {DEVICE}")
    # Pre-generate fixed evaluation sets
    val_id = make_dataset(1000, 2, 5, seed=101)
    val_ood = make_dataset(1000, 7, 10, seed=202)
    val_d10 = make_dataset(500, 10, 10, seed=303)

    # Compact ~120K-170K param models matching @doutorjoaovitor Exp 01c
    configs = [
        ("StandardGPT", lambda: StandardGPT(len(VOCAB), d_model=64, n_heads=4, n_layers=4), 0.0),
        ("LoopedGPT", lambda: LoopedGPT(len(VOCAB), d_model=96, n_heads=4, n_ticks=6), 0.15),
        ("PairwiseLLGGlial", lambda: SpinorGlialLM(len(VOCAB), n_spins=36, n_heads=6, n_ticks=6, nonlocal_mode="pairwise_loxo"), 0.20),
        ("AssocHouseholderLLG", lambda: SpinorGlialLM(len(VOCAB), n_spins=36, n_heads=6, n_ticks=6, nonlocal_mode="assoc_wy", chunk_size=32), 0.20),
    ]

    steps = 1800
    batch_size = 64
    results = {}

    for name, ctor, fp_w in configs:
        torch.manual_seed(42)
        rng = random.Random(42)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

        print(f"\n>>> Training {name} ({n_params:,} params) on EVAL mod 5 (2..5 ops)...")
        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            # Fresh random batch every step (no memorization!)
            seqs = []
            tgts = []
            for _ in range(batch_size):
                n_ops = rng.randint(2, 5)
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
                logits, diag = model(xb)
                pred_logits = logits[torch.arange(batch_size, device=DEVICE), pb]
                ce = F.cross_entropy(pred_logits, yb)
                loss = ce + fp_w * diag["fp_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step in (600, 1200, steps):
                acc_id = eval_split(model, *val_id)
                acc_ood = eval_split(model, *val_ood)
                print(f"    step {step:4d}/{steps} | loss={ce.item():.4f} | ID(2-5)={acc_id:5.1f}% | OOD(7-10)={acc_ood:5.1f}%")
                model.train()

        dt = time.perf_counter() - t0
        id_k6 = eval_split(model, *val_id, n_ticks=6 if not isinstance(model, StandardGPT) else None)
        ood_k6 = eval_split(model, *val_ood, n_ticks=6 if not isinstance(model, StandardGPT) else None)
        d10_k6 = eval_split(model, *val_d10, n_ticks=6 if not isinstance(model, StandardGPT) else None)

        k_sweep = {}
        if not isinstance(model, StandardGPT):
            for kv in [6, 10, 14]:
                k_sweep[f"K={kv}"] = {
                    "id": round(eval_split(model, *val_id, n_ticks=kv), 2),
                    "ood": round(eval_split(model, *val_ood, n_ticks=kv), 2),
                    "d10": round(eval_split(model, *val_d10, n_ticks=kv), 2),
                }

        results[name] = {
            "params": n_params,
            "train_s": round(dt, 1),
            "id_acc": round(id_k6, 2),
            "ood_7_10_acc": round(ood_k6, 2),
            "depth10_acc": round(d10_k6, 2),
            "k_sweep": k_sweep,
        }
        print(
            f"--- {name}: params={n_params:,} | {dt:.1f}s | ID={id_k6:.1f}% | OOD(7-10)={ood_k6:.1f}% | D10={d10_k6:.1f}% | K-sweep={k_sweep}"
        )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {OUT_JSON}")


if __name__ == "__main__":
    main()
