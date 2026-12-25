"""
Matched Canonical Looped Gated-DeltaNet + RMSNorm Baseline (Yang et al., ICLR 2025).

Designed as a strictly controlled ablation against `AssocHouseholderLLGv2`:
  - IDENTICAL d_model, n_heads, head_dim (identical H x Dv x Dk associative memory state!)
  - IDENTICAL fused Triton Chunkwise Householder-WY kernel (`triton_chunkwise_householder_wy`)
  - IDENTICAL local causal receptive field (depthwise ShortConv1d, kernel_size=4)
  - IDENTICAL parameter count (~450K on Byte-LM, ~115K on EVAL mod 5)
  - IDENTICAL stochastic tick depth K ~ Uniform[K_min, K_max], input injection,
    fixed-point residual loss, and optional 1-tick contraction hinge!
  - Standard Euclidean residual stream + Pre-RMSNorm + SiLU Output Gate + SwiGLU FFN
    (replacing SU(2)/S^2 Strang-Split Cayley LLG + Slow Glial Field + zero-norm).

Toggle `use_precession=True` to additionally isolate the effect of relative complex
spinor precession R(omega * t) on q/k vs. canonical Gated DeltaNet (no precession).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm, apply_complex_precession, chunkwise_householder_wy
from triton_kernels import triton_chunkwise_householder_wy


class CausalShortConv1d(nn.Module):
    """Canonical Gated DeltaNet / Mamba2 causal depthwise short convolution + SiLU."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, groups=channels, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        y = x.transpose(1, 2)
        y = F.pad(y, (self.kernel_size - 1, 0))
        y = self.conv(y).transpose(1, 2)
        return F.silu(y)


class GatedDeltaNetMixer(nn.Module):
    """
    Canonical Gated DeltaNet token mixer (Yang et al., 2025):
      - QKV projection + causal ShortConv1d(k=4) + SiLU
      - L2-normalized Q & K (exact stability for beta in (0, 2))
      - Optional complex precession R(omega * t) for controlled ablation
      - Data-dependent Householder write strength beta_t in (0, 2) & decay g_t = exp(-softplus)
      - Fused Triton O(T) Chunkwise Householder-WY recurrence
      - Per-head RMSNorm + SiLU output gate + out_proj
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kernel_size: int = 4,
        use_precession: bool = False,
        rope_base: float = 10000.0,
        use_triton: bool = True,
        dot_prec: str = "tf32",
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_precession = use_precession
        self.use_triton = use_triton
        self.dot_prec = dot_prec

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.short_conv = CausalShortConv1d(3 * d_model, kernel_size=kernel_size)
        self.bg_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        with torch.no_grad():
            self.bg_proj.bias[:n_heads].zero_()
            init_gamma = torch.logspace(-2.5, -0.5, n_heads)
            self.bg_proj.bias[n_heads:].copy_(torch.log(torch.expm1(init_gamma)))

        if use_precession:
            assert self.head_dim % 2 == 0
            n_complex = self.head_dim // 2
            idx = torch.arange(0, n_complex, dtype=torch.float32)
            omega = 1.0 / (rope_base ** (idx / max(n_complex, 1)))
            self.register_buffer("omega", omega, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        qkv = self.short_conv(self.qkv(h))
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        if self.use_precession:
            q = apply_complex_precession(q, self.omega)
            k = apply_complex_precession(k, self.omega)

        bg = self.bg_proj(h).transpose(1, 2)  # (B, 2H, T)
        beta = 2.0 * torch.sigmoid(bg[:, : self.n_heads, :])
        log_g = -F.softplus(bg[:, self.n_heads :, :])

        if self.use_triton and h.is_cuda:
            out = triton_chunkwise_householder_wy(q, k, v, beta, log_g, dot_prec=self.dot_prec)
        else:
            out = chunkwise_householder_wy(q, k, v, beta, log_g, chunk_size=32)

        # Canonical Gated DeltaNet per-head RMSNorm + SiLU output gate
        out = self.o_norm(out)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = out * F.silu(self.g_proj(h))
        return self.out_proj(out)


class GatedDeltaNetBlock(nn.Module):
    """Pre-RMSNorm Gated-DeltaNet + Pre-RMSNorm SwiGLU FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        kernel_size: int = 4,
        use_precession: bool = False,
        use_triton: bool = True,
        dot_prec: str = "tf32",
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.mixer = GatedDeltaNetMixer(
            d_model=d_model,
            n_heads=n_heads,
            kernel_size=kernel_size,
            use_precession=use_precession,
            use_triton=use_triton,
            dot_prec=dot_prec,
        )
        self.ln2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.ln1(x))
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class LoopedGatedDeltaNet(nn.Module):
    """
    Weight-tied Looped Gated-DeltaNet + RMSNorm + SwiGLU baseline.

    Matches AssocHouseholderLLGv2 on:
      - d_model, n_heads, head_dim, total params
      - stochastic depth training K ~ Uniform[K_min, K_max]
      - per-tick input injection (anchor)
      - multi-tick fixed-point residual loss + optional 1-tick contraction hinge
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 276,
        n_ticks: int = 6,
        k_train_range: Tuple[int, int] = (4, 8),
        kernel_size: int = 4,
        use_precession: bool = False,
        rho_target: float = 0.78,
        use_triton: bool = True,
        dot_prec: str = "tf32",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_ticks = n_ticks
        self.k_train_range = k_train_range
        self.use_precession = use_precession
        self.rho_target = rho_target

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.block = GatedDeltaNetBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            kernel_size=kernel_size,
            use_precession=use_precession,
            use_triton=use_triton,
            dot_prec=dot_prec,
        )
        # Learnable per-channel input injection anchor (mirrors j_ext * s_ext)
        self.in_scale = nn.Parameter(torch.full((1, 1, d_model), 0.25))
        self.ln_f = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size, bias=True)

        nn.init.normal_(self.tok_emb.weight, std=0.5)
        nn.init.normal_(self.readout.weight, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.readout.bias)

    def _step(self, x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return self.block(x + self.in_scale * x0)

    def forward(
        self,
        idx: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_diagnostics: bool = False,
        init_kick: Optional[torch.Tensor] = None,
        compute_contraction: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        if n_ticks is not None:
            K = n_ticks
        elif self.training and self.k_train_range is not None:
            lo, hi = self.k_train_range
            K = int(torch.randint(lo, hi + 1, (1,)).item())
        else:
            K = self.n_ticks

        x0 = self.tok_emb(idx)
        x = x0 if init_kick is None else (x0 + init_kick)
        x_prev = x
        x_prev2 = x

        for _ in range(K):
            x_prev2 = x_prev
            x_prev = x
            x = self._step(x, x0)

        h_final = self.ln_f(x)
        logits = self.readout(h_final)

        # Normalize fixed-point delta by current state RMS so Euclidean residual is scale-fair
        scale_sq = x.detach().pow(2).mean().clamp(min=1e-4)
        fp_step = (x - x_prev).pow(2).mean() / scale_sq
        fp_prev = ((x_prev - x_prev2).pow(2).mean() / scale_sq) if K >= 2 else fp_step
        fp_loss = fp_step + 0.35 * fp_prev

        contract_loss = torch.zeros((), device=idx.device, dtype=torch.float32)
        if compute_contraction and self.training and K >= 2:
            bc = max(2, min(4, B))
            x_eq = x[:bc].detach()
            x0_c = x0[:bc].detach()
            x_rms = x_eq.float().pow(2).mean().sqrt().clamp(min=1e-3)
            eps = F.normalize(torch.randn_like(x_eq), dim=-1, eps=1e-6) * (0.08 * x_rms * math.sqrt(self.d_model))
            true_eps_norm = eps.float().pow(2).mean().sqrt().clamp(min=1e-6)

            x0_next = self._step(x_eq, x0_c)
            x1_next = self._step(x_eq + eps, x0_c)
            sep_next = (x1_next - x0_next).float().pow(2).mean().sqrt()
            rho = sep_next / true_eps_norm
            contract_loss = F.relu(rho - self.rho_target).pow(2)

        diag: Dict[str, torch.Tensor] = {
            "fp_loss": fp_loss + 1.5 * contract_loss,
            "fp_step_delta": fp_step,
            "antipode_res": torch.zeros((), device=idx.device, dtype=x.dtype),
            "contract_loss": contract_loss,
        }
        if return_diagnostics:
            diag["final_act"] = x
        return logits, diag
