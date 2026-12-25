"""
Loxo-Rel: A Minimal Spinor-Inspired Loxodromic Relative Positional Attention
===========================================================================
Reconstruction of the unpublished "Loxo-Rel" concept from public hints by @cirnosad,
compared directly against a standard RoPE baseline (plus ablations) on three tiny
synthetic sequence benchmarks.

Every design choice here is an explicit reconstruction assumption (not @cirnosad's
unpublished equations):
  1. Complex 2-spinor representation per head: K = head_dim // 4 Weyl/Dirac spinors
     psi = (psi_+, psi_-)^T in C^2 (same total real width as standard attention).
  2. Projective loxodromic SL(2, C) propagator U_loxo(Delta; omega_j, gamma_h)
     derived from a 0+1D complex spinor Lagrangian and normalized onto the compact
     spinor 3-sphere S^3 (Hopf bundle over the Bloch sphere S^2):
         a_+(Delta) = sqrt(2 * sigmoid(-2 * gamma_h * Delta))  [local / damped]
         a_-(Delta) = sqrt(2 * sigmoid(+2 * gamma_h * Delta))  [global / persistent]
         phase factors exp(+/- i * omega_j * Delta / 2)        [4*pi spinor loop]
  3. Phase-coherent (non-Copenhagen) U(1)-covariant complex attention:
         p_mn = softmax_{n <= m}(|Z_mn|)
         u_mn = Z_mn / sqrt(|Z_mn|^2 + tau^2)
         w_mn = p_mn * u_mn  in C
     Values are aggregated coherently in C^2 so constructive/destructive phase
     interference survives attention instead of collapsing to real scalars.
  4. Standard real MLP / RMSNorm / residual stream so the comparison strictly
     isolates the positional & attention mechanism at matched parameter count.

Usage:
    python loxo_rel_benchmark.py                 # full 3-seed comparison (~4 min on GPU)
    python loxo_rel_benchmark.py --fast          # quick 1-seed run (~40s GPU / ~3 min CPU)
    python loxo_rel_benchmark.py --include-ablations
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Standard RoPE Baseline Attention
# ---------------------------------------------------------------------------

def _rope_freqs(head_dim: int, length: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(length, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (L, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, Dh)
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1).flatten(-2)


class RoPEAttention(nn.Module):
    """Standard causal multi-head self-attention with Rotary Positional Embeddings."""

    def __init__(self, d_model: int, n_heads: int, max_len: int = 256, rope_base: float = 10000.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)
        self.register_buffer("_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self._ensure_cache(max_len, torch.device("cpu"))

    def _ensure_cache(self, length: int, device: torch.device) -> None:
        if self._cos.size(0) < length or self._cos.device != device:
            cap = max(length, self._cos.size(0))
            cos, sin = _rope_freqs(self.head_dim, cap, self.rope_base, device)
            mask = torch.triu(torch.ones(cap, cap, device=device, dtype=torch.bool), diagonal=1)
            self._cos = cos
            self._sin = sin
            self._mask = mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        self._ensure_cache(L, x.device)

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, self._cos[:L], self._sin[:L])
        k = _apply_rope(k, self._cos[:L], self._sin[:L])

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self._mask[:L, :L], float("-inf"))
        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


# ---------------------------------------------------------------------------
# 2. Proposed Loxo-Rel Complex Spinor Attention
# ---------------------------------------------------------------------------

class LoxoRelAttention(nn.Module):
    """
    Proposed Loxo-Rel Causal Self-Attention:
      - Groups each head (head_dim = 4*K) into K complex 2-spinors (psi_+, psi_-) in C^2.
      - Applies the projective SL(2, C) loxodromic relative propagator U_loxo(Delta; omega_j, gamma_h):
            U_loxo(Delta) = diag( sqrt(2*sigmoid(-2*gamma_h*Delta)) * exp(+i*omega_j*Delta/2),
                                  sqrt(2*sigmoid(+2*gamma_h*Delta)) * exp(-i*omega_j*Delta/2) )
        Phase factors exp(+/- i*omega_j*(m-n)/2) factorize in O(L) just like RoPE;
        chiral envelopes a_+/- (Delta) depend only on per-head gamma_h and Delta = m - n.
      - Keeps complex phase coherence (no Copenhagen collapse) via U(1)-covariant polar weights:
            w_mn = softmax_{n<=m}(|Z_mn|) * Z_mn / sqrt(|Z_mn|^2 + tau^2)  in C.

    Ablation flags:
      - learn_gamma=False     -> freezes gamma_h = 0 (flat equatorial complex spinor control)
      - phase_coherent=False  -> collapses Z_mn to real softmax(Re(Z_mn)) (Copenhagen control)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_len: int = 256,
        omega_base: float = 10000.0,
        tau: float = 0.25,
        learn_gamma: bool = True,
        phase_coherent: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 (K complex 2-spinors)"
        self.n_spinors = self.head_dim // 4
        self.omega_base = omega_base
        self.tau = tau
        self.learn_gamma = learn_gamma
        self.phase_coherent = phase_coherent

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        # Log-spaced spinor angular frequencies omega_j.
        # Because spinors rotate with half-angle (omega_j * Delta / 2), scaling by 2
        # aligns the effective phase spectrum with RoPE's [1, 1/base].
        k_idx = torch.arange(0, self.n_spinors, dtype=torch.float32)
        omega = 2.0 / (omega_base ** (k_idx / max(self.n_spinors, 1)))
        self.register_buffer("omega", omega, persistent=False)

        # Per-head loxodromic pitch / rapidity gamma_h (only n_heads extra scalars per layer).
        if learn_gamma:
            self.gamma = nn.Parameter(torch.logspace(-2.0, -0.6, n_heads))
        else:
            self.register_buffer("gamma", torch.zeros(n_heads), persistent=False)

        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)
        self.register_buffer("_delta", torch.empty(0), persistent=False)
        self.register_buffer("_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self._ensure_cache(max_len, torch.device("cpu"))

    def _ensure_cache(self, length: int, device: torch.device) -> None:
        if self._cos.size(0) < length or self._cos.device != device:
            cap = max(length, self._cos.size(0))
            pos = torch.arange(cap, device=device, dtype=torch.float32)
            half_angles = 0.5 * torch.outer(pos, self.omega.to(device))  # (cap, K)
            self._cos = torch.cos(half_angles)
            self._sin = torch.sin(half_angles)
            self._delta = pos[:, None] - pos[None, :]  # Delta = m - n
            self._mask = torch.triu(torch.ones(cap, cap, device=device, dtype=torch.bool), diagonal=1)

    @staticmethod
    def _rotate_complex(
        re: torch.Tensor, im: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Multiply (re + i*im) by exp(i * sign * theta)
        c = cos[None, None, :, :].to(re.dtype)
        s = (sign * sin)[None, None, :, :].to(re.dtype)
        return re * c - im * s, re * s + im * c

    @staticmethod
    def _hermitian_inner(
        q_re: torch.Tensor, q_im: torch.Tensor, k_re: torch.Tensor, k_im: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Computes sum_j conj(q_m,j) * k_n,j -> (re, im) of shape (B, H, L, L)
        kt_re = k_re.transpose(-2, -1)
        kt_im = k_im.transpose(-2, -1)
        z_re = torch.matmul(q_re, kt_re) + torch.matmul(q_im, kt_im)
        z_im = torch.matmul(q_re, kt_im) - torch.matmul(q_im, kt_re)
        return z_re, z_im

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        self._ensure_cache(L, x.device)

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # Reshape into K complex 2-spinors per head: (B, H, L, K, 2 [chiral +/-], 2 [re/im])
        K = self.n_spinors
        q_sp = q.view(B, L, self.n_heads, K, 2, 2).transpose(1, 2)
        k_sp = k.view(B, L, self.n_heads, K, 2, 2).transpose(1, 2)
        v_sp = v.view(B, L, self.n_heads, K, 2, 2).transpose(1, 2)

        cos, sin = self._cos[:L], self._sin[:L]

        # Factorize spinor half-angle phases:
        #   conj(e^{-i*w*m/2} q_+) * (e^{-i*w*n/2} k_+) = e^{+i*w*(m-n)/2} q_+^* k_+
        #   conj(e^{+i*w*m/2} q_-) * (e^{+i*w*n/2} k_-) = e^{-i*w*(m-n)/2} q_-^* k_-
        qp_r, qp_i = self._rotate_complex(q_sp[..., 0, 0], q_sp[..., 0, 1], cos, sin, sign=-1.0)
        kp_r, kp_i = self._rotate_complex(k_sp[..., 0, 0], k_sp[..., 0, 1], cos, sin, sign=-1.0)
        qm_r, qm_i = self._rotate_complex(q_sp[..., 1, 0], q_sp[..., 1, 1], cos, sin, sign=+1.0)
        km_r, km_i = self._rotate_complex(k_sp[..., 1, 0], k_sp[..., 1, 1], cos, sin, sign=+1.0)

        zp_re, zp_im = self._hermitian_inner(qp_r, qp_i, kp_r, kp_i)
        zm_re, zm_im = self._hermitian_inner(qm_r, qm_i, km_r, km_i)

        # Projective loxodromic envelopes on the compact spinor 3-sphere S^3:
        #   a_+(Delta)^2 + a_-(Delta)^2 = 2  (exact norm / logit-variance preservation for all Delta)
        g = self.gamma.view(1, self.n_heads, 1, 1)
        arg = (2.0 * g * self._delta[:L, :L][None, None, :, :].to(x.dtype)).clamp(-30.0, 30.0)
        a_plus = torch.sqrt(2.0 * torch.sigmoid(-arg))
        a_minus = torch.sqrt(2.0 * torch.sigmoid(arg))

        scale = 1.0 / math.sqrt(self.head_dim)
        z_re = (a_plus * zp_re + a_minus * zm_re) * scale
        z_im = (a_plus * zp_im + a_minus * zm_im) * scale

        mask = self._mask[:L, :L]
        vp_re, vp_im = v_sp[..., 0, 0], v_sp[..., 0, 1]
        vm_re, vm_im = v_sp[..., 1, 0], v_sp[..., 1, 1]

        if self.phase_coherent:
            # U(1)-covariant polar decomposition:
            #   magnitude |Z_mn| controls causal attention envelope;
            #   smooth unit phasor u_mn = Z_mn / sqrt(|Z_mn|^2 + tau^2) preserves phase interference.
            mag = torch.sqrt(z_re * z_re + z_im * z_im + 1e-6)
            p = F.softmax(mag.masked_fill(mask, float("-inf")), dim=-1)
            denom = torch.sqrt(z_re * z_re + z_im * z_im + self.tau * self.tau)
            w_re = p * (z_re / denom)
            w_im = p * (z_im / denom)

            # Complex value aggregation: (w_re + i*w_im) @ (v_re + i*v_im)
            op_re = torch.matmul(w_re, vp_re) - torch.matmul(w_im, vp_im)
            op_im = torch.matmul(w_re, vp_im) + torch.matmul(w_im, vp_re)
            om_re = torch.matmul(w_re, vm_re) - torch.matmul(w_im, vm_im)
            om_im = torch.matmul(w_re, vm_im) + torch.matmul(w_im, vm_re)
        else:
            # Copenhagen-collapsed ablation: discard Im(Z_mn) and phase
            p = F.softmax(z_re.masked_fill(mask, float("-inf")), dim=-1)
            op_re, op_im = torch.matmul(p, vp_re), torch.matmul(p, vp_im)
            om_re, om_im = torch.matmul(p, vm_re), torch.matmul(p, vm_im)

        out_sp = torch.stack(
            (torch.stack((op_re, op_im), dim=-1), torch.stack((om_re, om_im), dim=-1)),
            dim=-2,
        )  # (B, H, L, K, 2, 2)
        out = out_sp.view(B, self.n_heads, L, self.head_dim)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


# ---------------------------------------------------------------------------
# 3. Tiny Transformer (identical skeleton for RoPE & Loxo-Rel)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, variant: str, max_len: int):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        if variant == "rope":
            self.attn: nn.Module = RoPEAttention(d_model, n_heads, max_len=max_len)
        elif variant == "loxo_rel":
            self.attn = LoxoRelAttention(d_model, n_heads, max_len=max_len, learn_gamma=True, phase_coherent=True)
        elif variant == "loxo_gamma0":
            self.attn = LoxoRelAttention(d_model, n_heads, max_len=max_len, learn_gamma=False, phase_coherent=True)
        elif variant == "loxo_collapsed":
            self.attn = LoxoRelAttention(d_model, n_heads, max_len=max_len, learn_gamma=True, phase_coherent=False)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.ln2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        variant: str = "loxo_rel",
        max_len: int = 256,
    ):
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, variant=variant, max_len=max_len) for _ in range(n_layers)]
        )
        self.ln_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# 4. Self-Contained Synthetic Diagnostic Tasks (ID + 2x Length Extrapolation)
# ---------------------------------------------------------------------------

def batch_rel_offset(
    B: int, L: int, device: torch.device, gen: torch.Generator, max_lag: int = 24, n_syms: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Relative-Offset Retrieval:
    Prefix of random symbols followed by (LAG_k, target_symbol) pairs where
    target_symbol is the token exactly `k` positions before LAG_k (k in 1..max_lag).
    Tests sharp relative-distance selectivity and OOD length extrapolation.
    """
    prefix = max_lag + 2
    n_q = (L - prefix) // 2
    x = torch.zeros(B, L, dtype=torch.long, device=device)
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    x[:, :prefix] = torch.randint(0, n_syms, (B, prefix), generator=gen, device=device)
    ar = torch.arange(B, device=device)
    for j in range(n_q):
        pos = prefix + 2 * j
        lags = torch.randint(1, max_lag + 1, (B,), generator=gen, device=device)
        x[:, pos] = n_syms + lags - 1
        x[:, pos + 1] = x[ar, pos - lags]
        mask[:, pos] = True
    return x[:, :-1], x[:, 1:], mask[:, :-1]


def batch_assoc_recall(
    B: int, L: int, device: torch.device, gen: torch.Generator, n_keys: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    In-Context Associative Recall (Induction Head Formation):
    Unique (key, value) pairs followed by queries asking for values of earlier keys.
    Train L=24 (8 pairs + 4 queries), OOD eval L=48 (8 pairs + 16 queries).
    """
    n_pairs = min(n_keys, (L // 2) - max(4, L // 6))
    n_queries = (L - 2 * n_pairs) // 2
    perm = torch.rand(B, n_keys, generator=gen, device=device).argsort(dim=-1)
    keys = perm[:, :n_pairs]
    vals = torch.randint(n_keys, 2 * n_keys, (B, n_pairs), generator=gen, device=device)

    x = torch.zeros(B, L, dtype=torch.long, device=device)
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    x[:, 0 : 2 * n_pairs : 2] = keys
    x[:, 1 : 2 * n_pairs : 2] = vals

    q_slot = torch.randint(0, n_pairs, (B, n_queries), generator=gen, device=device)
    q_start = 2 * n_pairs
    x[:, q_start : q_start + 2 * n_queries : 2] = torch.gather(keys, 1, q_slot)
    x[:, q_start + 1 : q_start + 2 * n_queries : 2] = torch.gather(vals, 1, q_slot)
    mask[:, q_start : q_start + 2 * n_queries : 2] = True
    return x[:, :-1], x[:, 1:], mask[:, :-1]


def batch_cyclic_z4(
    B: int, L: int, device: torch.device, gen: torch.Generator, modulus: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Cyclic Group Z_4 State Tracking:
    Input tokens in {0, 1, 2, 3}; predict running sum mod 4 at every position.
    Probes cyclic / phase-like state accumulation over sequence length.
    """
    inp = torch.randint(0, modulus, (B, L), generator=gen, device=device)
    tgt = torch.cumsum(inp, dim=-1) % modulus
    return inp, tgt, torch.ones_like(inp, dtype=torch.bool)


@dataclass
class TaskSpec:
    name: str
    vocab_size: int
    train_len: int
    ood_len: int
    make_batch: Callable[[int, int, torch.device, torch.Generator], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


TASKS = [
    TaskSpec("rel_offset", vocab_size=40, train_len=64, ood_len=128, make_batch=batch_rel_offset),
    TaskSpec("assoc_recall", vocab_size=16, train_len=24, ood_len=48, make_batch=batch_assoc_recall),
    TaskSpec("cyclic_z4", vocab_size=4, train_len=32, ood_len=64, make_batch=batch_cyclic_z4),
]


# ---------------------------------------------------------------------------
# 5. Training & Evaluation Harness (Matched Hyperparameters + Same Data Stream)
# ---------------------------------------------------------------------------

def train_and_eval(
    task: TaskSpec,
    variant: str,
    seed: int,
    steps: int,
    batch_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    lr: float,
    device: torch.device,
    log_every: int = 50,
) -> dict:
    torch.manual_seed(seed)
    model = TinyTransformer(
        vocab_size=task.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        variant=variant,
        max_len=max(task.ood_len, 256),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    # Identical data stream for every variant under the same seed
    data_gen = torch.Generator(device=device).manual_seed(1000 + seed)
    curve_steps: list[int] = []
    curve_loss: list[float] = []

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        inp, tgt, mask = task.make_batch(batch_size, task.train_len, device, data_gen)
        logits = model(inp)
        loss = F.cross_entropy(logits[mask], tgt[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % log_every == 0 or step == steps:
            curve_steps.append(step)
            curve_loss.append(round(loss.item(), 4))
    elapsed = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        g_id = torch.Generator(device=device).manual_seed(9000 + seed)
        inp, tgt, mask = task.make_batch(256, task.train_len, device, g_id)
        lo = model(inp)[mask]
        id_loss = F.cross_entropy(lo, tgt[mask]).item()
        id_acc = (lo.argmax(-1) == tgt[mask]).float().mean().item() * 100.0

        g_ood = torch.Generator(device=device).manual_seed(8000 + seed)
        inp, tgt, mask = task.make_batch(256, task.ood_len, device, g_ood)
        lo = model(inp)[mask]
        ood_loss = F.cross_entropy(lo, tgt[mask]).item()
        ood_acc = (lo.argmax(-1) == tgt[mask]).float().mean().item() * 100.0

    learned_gammas = []
    if variant != "rope":
        learned_gammas = [
            [round(v, 4) for v in blk.attn.gamma.detach().cpu().tolist()]
            for blk in model.blocks
        ]

    return {
        "variant": variant,
        "seed": seed,
        "params": n_params,
        "seconds": round(elapsed, 2),
        "id_acc": round(id_acc, 2),
        "id_loss": round(id_loss, 4),
        "ood_acc": round(ood_acc, 2),
        "ood_loss": round(ood_loss, 4),
        "curve_steps": curve_steps,
        "curve_loss": curve_loss,
        "learned_gammas": learned_gammas,
    }


def _fmt_mean_std(vals: list[float], fmt: str = ".1f") -> str:
    if len(vals) == 1:
        return f"{vals[0]:{fmt}}"
    return f"{statistics.mean(vals):{fmt}} ± {statistics.stdev(vals):{fmt}}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Loxo-Rel vs RoPE tiny transformer benchmark")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--include-ablations", action="store_true", help="Also run gamma=0 and Copenhagen-collapsed controls")
    parser.add_argument("--fast", action="store_true", help="Quick 1-seed / 500-step sanity run")
    parser.add_argument("--save-json", type=str, default="results.json")
    args = parser.parse_args()

    if args.fast:
        args.seeds = [0]
        args.steps = 500

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = ["rope", "loxo_rel"]
    if args.include_ablations:
        variants = ["rope", "loxo_gamma0", "loxo_collapsed", "loxo_rel"]

    print(
        f"Device: {device} | Arch: {args.n_layers}L / d={args.d_model} / {args.n_heads}H | "
        f"Steps: {args.steps} | Seeds: {args.seeds} | Variants: {variants}"
    )

    all_results: dict[str, dict[str, list[dict]]] = {}
    for task in TASKS:
        print(f"\n=== {task.name} (train L={task.train_len}, OOD eval L={task.ood_len}) ===")
        all_results[task.name] = {}
        for variant in variants:
            runs = [
                train_and_eval(
                    task=task,
                    variant=variant,
                    seed=s,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    n_layers=args.n_layers,
                    lr=args.lr,
                    device=device,
                )
                for s in args.seeds
            ]
            all_results[task.name][variant] = runs
            id_a = [r["id_acc"] for r in runs]
            id_l = [r["id_loss"] for r in runs]
            ood_a = [r["ood_acc"] for r in runs]
            ood_l = [r["ood_loss"] for r in runs]
            secs = [r["seconds"] for r in runs]
            params = runs[0]["params"]
            extra = f" | L0 gamma(seed0)={runs[0]['learned_gammas'][0]}" if runs[0]["learned_gammas"] else ""
            print(
                f"  {variant:15s} | params={params:6d} | {statistics.mean(secs):4.1f}s | "
                f"ID: {_fmt_mean_std(id_a):>11s}% (loss {_fmt_mean_std(id_l, '.4f')}) | "
                f"OOD 2x: {_fmt_mean_std(ood_a):>11s}% (loss {_fmt_mean_std(ood_l, '.4f')}){extra}"
            )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.write_text(json.dumps({
            "config": {
                "device": str(device),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_layers": args.n_layers,
                "lr": args.lr,
                "seeds": args.seeds,
            },
            "results": all_results,
        }, indent=2))
        print(f"\nSaved full metrics and learning curves to {out_path.resolve()}")


if __name__ == "__main__":
    main()
