"""
Loxo-CarbonBrain: Faithful PyTorch/CUDA implementation of @cirnosad's
Non-Local SU(2) Landau-Lifshitz-Gilbert (LLG) + Slow Glial Field Architecture.

Implements four comparable sequence models in a unified interface:
  1. StandardGPT          : Vanilla RoPE + RMSNorm + SwiGLU Transformer baseline
  2. LoopedGPT            : Weight-tied RoPE + RMSNorm + SwiGLU Transformer (K ticks)
  3. PairwiseLLGGlial     : Looped SU(2) Strang-Split Cayley LLG + Slow Glial Field
                            + Pairwise Loxo-Rel (omega, gamma) + Ewald local exchange
                            (ZERO LayerNorm/RMSNorm/RoPE, unburied linear readout)
  4. AssocHouseholderLLG  : Looped SU(2) Strang-Split Cayley LLG + Slow Glial Field
                            + O(T) Chunkwise Associative Householder-WY with Loxo-Rel
                            (omega, gamma) + Ewald local exchange
                            (ZERO LayerNorm/RMSNorm/RoPE, unburied linear readout)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Geometry & Physics Primitives: SU(2)/S^2 Cayley LLG + Loxo-Rel + Householder-WY
# =============================================================================

def cayley_rotate_s2(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Exact norm-preserving SO(3) / SU(2) adjoint Cayley rotation of unit spins s in S^2.

        s' = s + (2 / (1 + ||v||^2)) * (v x s + v x (v x s))

    Equivalent to Rodrigues rotation by angle theta = 2 * atan(||v||) < pi around v/||v||.
    Zero trig calls, exact ||s'|| == ||s|| == 1.

    Args:
        s: (..., 3) unit spin vectors
        v: (..., 3) half-tangent angular velocity vectors
    """
    v_cross_s = torch.cross(v, s, dim=-1)
    v_cross_vs = torch.cross(v, v_cross_s, dim=-1)
    denom = 1.0 + (v * v).sum(dim=-1, keepdim=True)
    return s + (2.0 / denom) * (v_cross_s + v_cross_vs)


def bound_field(h: torch.Tensor, h_max: float = 4.0) -> torch.Tensor:
    """
    Smooth direction-preserving field saturation (BoundedLLG).
    Prevents step-size overshoot without LayerNorm/RMSNorm:
        H_tilde = H / sqrt(1 + (||H|| / h_max)^2)
    """
    norm_sq = (h * h).sum(dim=-1, keepdim=True)
    return h * torch.rsqrt(1.0 + norm_sq / (h_max * h_max))


def strang_cayley_llg_step(
    s: torch.Tensor,
    h_eff: torch.Tensor,
    gamma_prec: torch.Tensor,
    alpha_damp: torch.Tensor,
    dt: float = 1.0,
    h_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strang-split Cayley integrator for the Landau-Lifshitz-Gilbert (LLG) equation:

        ds/dtau = -gamma (s x H_eff) - alpha s x (s x H_eff)
                = Omega x s,   Omega = gamma H_eff + alpha (s x H_eff)

    Splitting:
      1) Half-step symplectic Larmor precession around (dt/4) * gamma * H_tilde
      2) Full-step Gilbert damping along (dt/2) * alpha * (s_half x H_tilde)
      3) Half-step symplectic Larmor precession around (dt/4) * gamma * H_tilde

    Returns:
        s_next   : (..., 3) updated unit spin strictly on S^2
        torque   : (..., 3) pre-step torque (s x H_tilde)
        antipode_res : (...,) antipode-safe equilibrium residual
                       ||s x H_hat||^2 + max(0, -s . H_hat)^2
    """
    h_tilde = bound_field(h_eff, h_max=h_max)
    torque = torch.cross(s, h_tilde, dim=-1)

    # Half-step symplectic Larmor precession
    v_prec = (0.25 * dt) * gamma_prec * h_tilde
    s_half = cayley_rotate_s2(s, v_prec)

    # Full-step Gilbert damping toward +H_tilde
    torque_half = torch.cross(s_half, h_tilde, dim=-1)
    v_damp = (0.5 * dt) * alpha_damp * torque_half
    s_damp = cayley_rotate_s2(s_half, v_damp)

    # Second half-step symplectic Larmor precession
    s_next = cayley_rotate_s2(s_damp, v_prec)

    # Antipode-safe equilibrium residual (measures alignment of s_next with H_hat)
    h_hat = F.normalize(h_tilde, dim=-1, eps=1e-6)
    cross_end = torch.cross(s_next, h_hat, dim=-1)
    dot_end = (s_next * h_hat).sum(dim=-1)
    antipode_res = (cross_end * cross_end).sum(dim=-1) + F.relu(-dot_end).pow(2)

    return s_next, torque, antipode_res


def apply_complex_precession(
    x: torch.Tensor, omega: torch.Tensor
) -> torch.Tensor:
    """
    Apply relative complex spinor precession R(omega * t) to pairs of channels.
    Preserves exact Euclidean norm ||R(omega * t) x|| == ||x||!

    Args:
        x     : (B, H, T, D) with even D
        omega : (D // 2,) angular frequencies
    """
    T = x.size(2)
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, omega.to(dtype=torch.float32))  # (T, D//2)
    cos = torch.cos(angles).to(dtype=x.dtype)[None, None, :, :]
    sin = torch.sin(angles).to(dtype=x.dtype)[None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def causal_exp_ema(x: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """
    Exact parallel causal exponential moving average along time axis T:
        y_t = decay * y_{t-1} + (1 - decay) * x_t

    Uses log-space chunked / associative scan (or direct conv for short T)
    with zero overflow.

    Args:
        x     : (B, T, C)
        decay : (C,) in (0, 1)
    """
    B, T, C = x.shape
    # Fast chunked exact EMA: O(T) memory and GPU-friendly matmul inside chunks
    chunk = 32
    pad = (chunk - (T % chunk)) % chunk
    if pad > 0:
        x_pad = F.pad(x, (0, 0, 0, pad))
    else:
        x_pad = x
    T_pad = x_pad.size(1)
    n_chunks = T_pad // chunk

    # (B, n_chunks, chunk, C) -> (B, C, n_chunks, chunk)
    xc = x_pad.view(B, n_chunks, chunk, C).permute(0, 3, 1, 2)
    d = decay.to(dtype=torch.float32)  # (C,)
    one_minus_d = (1.0 - d).view(1, C, 1, 1)

    idx = torch.arange(chunk, device=x.device, dtype=torch.float32)
    diff = idx[:, None] - idx[None, :]  # (chunk, chunk)
    mask = (diff >= 0).to(dtype=torch.float32)
    # log_d: (C, 1, 1)
    log_d = torch.log(d.clamp(min=1e-6)).view(C, 1, 1)
    # K_mat[c, r, j] = (1 - d_c) * d_c^(r - j) for r >= j else 0
    K_mat = torch.exp((diff[None, :, :].clamp(min=0.0)) * log_d) * mask[None, :, :]
    K_mat = (K_mat * (1.0 - d).view(C, 1, 1)).to(dtype=x.dtype)  # (C, chunk, chunk)

    # Local intra-chunk EMA assuming zero initial state:
    # xc: (B, C, n_chunks, chunk) -> matmul with K_mat.transpose(-1, -2): (C, chunk, chunk)
    y_local = torch.einsum("bcnj,crj->bcnr", xc, K_mat)  # (B, C, n_chunks, chunk)

    # Propagate chunk boundary states across n_chunks (only T//32 steps!)
    d_chunk = torch.exp(log_d.squeeze(-1).squeeze(-1) * chunk).to(dtype=x.dtype)  # (C,)
    d_pow = torch.exp(log_d.squeeze(-1) * (idx[None, :] + 1.0)).to(dtype=x.dtype)  # (C, chunk)

    state = torch.zeros(B, C, device=x.device, dtype=x.dtype)
    outs = []
    for c_idx in range(n_chunks):
        y_c = y_local[:, :, c_idx, :] + state.unsqueeze(-1) * d_pow.unsqueeze(0)
        outs.append(y_c)
        state = y_c[:, :, -1]

    y = torch.stack(outs, dim=2).reshape(B, C, T_pad).permute(0, 2, 1)
    return y[:, :T, :]


def chunkwise_householder_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """
    Exact O(T) Chunkwise Associative Householder-WY Gated Delta-Rule operator.

    Implements the exact ket-bra associative recurrence:
        S_t = g_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        o_t = S_t @ q_t
    where g_t = exp(log_g_t) in (0, 1], ||k_t||_2 = 1, beta_t in (0, 2).

    Algebraically exact (matches step-by-step recurrence to float32 precision),
    flat O(T) time and O(T) VRAM (O(1) inference state), strictly non-overflowing
    because all intra-chunk decay exponents (Gamma_r - Gamma_j) <= 0 for r >= j.

    Args:
        q     : (B, H, T, Dk)
        k     : (B, H, T, Dk) unit-normalized keys
        v     : (B, H, T, Dv) values
        beta  : (B, H, T) Householder/delta write strength in (0, 2)
        log_g : (B, H, T) <= 0 log-decay per step
    Returns:
        out   : (B, H, T, Dv)
    """
    B, H, T, Dk = q.shape
    Dv = v.size(-1)
    orig_dtype = q.dtype

    # Work in float32 for exact WY triangular solve stability
    q32 = q.float()
    k32 = k.float()
    v32 = v.float()
    b32 = beta.float()
    lg32 = log_g.float()

    C = min(chunk_size, T)
    pad = (C - (T % C)) % C
    if pad > 0:
        q32 = F.pad(q32, (0, 0, 0, pad))
        k32 = F.pad(k32, (0, 0, 0, pad))
        v32 = F.pad(v32, (0, 0, 0, pad))
        b32 = F.pad(b32, (0, pad), value=0.0)
        lg32 = F.pad(lg32, (0, pad), value=0.0)

    T_pad = q32.size(2)
    N = T_pad // C  # number of chunks

    # Reshape into chunks: (B, H, N, C, ...)
    qc = q32.view(B, H, N, C, Dk)
    kc = k32.view(B, H, N, C, Dk)
    vc = v32.view(B, H, N, C, Dv)
    bc = b32.view(B, H, N, C)
    lgc = lg32.view(B, H, N, C)

    # Cumulative log-decay inside each chunk: Gamma_r = sum_{j=0}^r log_g_j <= 0
    Gamma = torch.cumsum(lgc, dim=-1)  # (B, H, N, C)
    # Pairwise log-decay diff: Gamma_r - Gamma_j <= 0 for r >= j
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    g_diff = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)  # (B, H, N, C, C)
    decay_strict = torch.where(tril_strict, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))
    decay_incl = torch.where(tril_incl, torch.exp(g_diff.clamp(max=0.0)), torch.zeros_like(g_diff))

    # Build lower-triangular WY system matrix: L = I + A
    # A_{r,j} = beta_r * exp(Gamma_r - Gamma_j) * (k_r . k_j)  for r > j
    kk = torch.matmul(kc, kc.transpose(-2, -1))  # (B, H, N, C, C)
    A = bc.unsqueeze(-1) * decay_strict * kk
    eye_C = torch.eye(C, device=q.device, dtype=torch.float32)
    L_mat = eye_C + A  # unit lower-triangular!

    # Right-hand sides for all chunks in parallel:
    #   rhs_v = diag(beta) V
    #   rhs_k = diag(beta * exp(Gamma)) K
    exp_Gamma = torch.exp(Gamma)  # (B, H, N, C)
    rhs_v = bc.unsqueeze(-1) * vc  # (B, H, N, C, Dv)
    rhs_k = (bc * exp_Gamma).unsqueeze(-1) * kc  # (B, H, N, C, Dk)

    # Parallel triangular solve across all (B, H, N) chunks at once!
    rhs_cat = torch.cat([rhs_v, rhs_k], dim=-1)  # (B, H, N, C, Dv + Dk)
    sol_cat = torch.linalg.solve_triangular(L_mat, rhs_cat, upper=False, unitriangular=True)
    U = sol_cat[..., :Dv]   # (B, H, N, C, Dv)
    W = sol_cat[..., Dv:]   # (B, H, N, C, Dk)

    # Precompute intra-chunk causal attention kernel: (M_causal * (Q K^T))
    qk_causal = decay_incl * torch.matmul(qc, kc.transpose(-2, -1))  # (B, H, N, C, C)
    # Precompute end-of-chunk decay weights for state update:
    #   K_end_j = exp(Gamma_{C-1} - Gamma_j) * k_j
    Gamma_end = Gamma[..., -1:]  # (B, H, N, 1)
    exp_Gamma_end = torch.exp(Gamma_end)  # (B, H, N, 1)
    k_end = torch.exp((Gamma_end - Gamma).clamp(max=0.0)).unsqueeze(-1) * kc  # (B, H, N, C, Dk)
    q_decayed = exp_Gamma.unsqueeze(-1) * qc  # (B, H, N, C, Dk)

    # Inter-chunk recurrence (only N = T // chunk_size iterations!)
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32)
    out_chunks = []
    for n in range(N):
        # delta = U_n - W_n @ S^T   -> (B, H, C, Dv)
        delta_n = U[:, :, n] - torch.matmul(W[:, :, n], S.transpose(-2, -1))
        # o_n = (diag(e^Gamma) Q_n) @ S^T + qk_causal_n @ delta_n
        o_n = torch.matmul(q_decayed[:, :, n], S.transpose(-2, -1)) + torch.matmul(
            qk_causal[:, :, n], delta_n
        )
        out_chunks.append(o_n)
        # S_{next} = exp(Gamma_{C-1}) * S + delta_n^T @ k_end_n
        S = exp_Gamma_end[:, :, n].unsqueeze(-1) * S + torch.matmul(
            delta_n.transpose(-2, -1), k_end[:, :, n]
        )

    out = torch.cat(out_chunks, dim=2)[:, :, :T, :]
    return out.to(dtype=orig_dtype)


def sequential_householder_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
) -> torch.Tensor:
    """Reference O(T) step-by-step implementation for exactness unit testing."""
    B, H, T, Dk = q.shape
    Dv = v.size(-1)
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        bt = beta[:, :, t].float()[:, :, None]  # (B, H, 1)
        gt = torch.exp(log_g[:, :, t].float())[:, :, None, None]  # (B, H, 1, 1)
        # S_t = g_t S_{t-1} + beta_t (v_t - g_t S_{t-1} k_t) k_t^T
        S_dec = gt * S
        sk = torch.einsum("bhvk,bhk->bhv", S_dec, kt)
        delta = bt * (vt - sk)
        S = S_dec + torch.einsum("bhv,bhk->bhvk", delta, kt)
        ot = torch.einsum("bhvk,bhk->bhv", S, qt)
        outs.append(ot)
    return torch.stack(outs, dim=2).to(dtype=q.dtype)


# =============================================================================
# 2. Non-Local Spinor Operators + Ewald Local Spin Exchange + Glial Field
# =============================================================================

class EwaldLocalSpinExchange(nn.Module):
    """Short-range causal local spin exchange stencil (Ewald real-space term)."""

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False
        )
        self.mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.dw_conv.weight, std=0.02)
        nn.init.normal_(self.mix.weight, std=1.0 / math.sqrt(d_model))

    def forward(self, s_flat: torch.Tensor) -> torch.Tensor:
        # s_flat: (B, T, D)
        x = s_flat.transpose(1, 2)  # (B, D, T)
        x = F.pad(x, (self.kernel_size - 1, 0))
        x = self.dw_conv(x).transpose(1, 2)  # (B, T, D)
        return self.mix(x)


class PairwiseLoxoRelOperator(nn.Module):
    """
    Pairwise O(T^2) Non-Local Loxo-Rel Complex Spinor Coupling:
      - Unit-normalized complex spinor queries & keys (ZERO Norm)
      - Relative complex precession exp(i * omega * Delta) + learnable per-head
        loxodromic causal decay exp(-gamma_h * Delta)
      - Collapse-free phase-coherent complex interference weighting
    """

    def __init__(self, d_model: int, n_heads: int, rope_base: float = 10000.0, tau: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0
        self.n_complex = self.head_dim // 2
        self.tau = tau

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Log-spaced precession frequencies omega
        idx = torch.arange(0, self.n_complex, dtype=torch.float32)
        omega = 1.0 / (rope_base ** (idx / max(self.n_complex, 1)))
        self.register_buffer("omega", omega, persistent=False)

        # Per-head learnable loxodromic damping rate gamma_h > 0 (geometric spread)
        init_gamma = torch.logspace(-2.3, -0.4, n_heads)
        self.gamma_raw = nn.Parameter(torch.log(torch.expm1(init_gamma)))
        # Learnable temperature per head (unit spinor dots live in [-1, 1])
        self.logit_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), math.log(math.sqrt(self.head_dim))))

    def forward(self, s_flat: torch.Tensor) -> torch.Tensor:
        B, T, D = s_flat.shape
        q, k, v = self.qkv(s_flat).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Sphere-projected Q/K (intrinsic unit norm, zero LayerNorm!)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        # Complex precession R(omega * t) on Q and K
        q = apply_complex_precession(q, self.omega)
        k = apply_complex_precession(k, self.omega)

        # Complex Hermitian inner product Z = Re(Z) + i Im(Z)
        q_re, q_im = q[..., 0::2], q[..., 1::2]
        k_re, k_im = k[..., 0::2], k[..., 1::2]
        v_re, v_im = v[..., 0::2], v[..., 1::2]

        scale = self.logit_scale.exp().clamp(max=32.0)
        z_re = (torch.matmul(q_re, k_re.transpose(-2, -1)) + torch.matmul(q_im, k_im.transpose(-2, -1))) * scale
        z_im = (torch.matmul(q_re, k_im.transpose(-2, -1)) - torch.matmul(q_im, k_re.transpose(-2, -1))) * scale

        # Causal mask + loxodromic exponential decay -gamma_h * (t - t')
        pos = torch.arange(T, device=s_flat.device, dtype=s_flat.dtype)
        delta = pos[:, None] - pos[None, :]  # (T, T)
        causal_mask = delta < 0
        gamma = F.softplus(self.gamma_raw).view(1, self.n_heads, 1, 1)

        logits = z_re - gamma * delta.clamp(min=0.0)[None, None, :, :]
        logits = logits.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        p = F.softmax(logits, dim=-1)

        # Collapse-free smooth complex phase factor u = Z / sqrt(|Z|^2 + tau^2)
        denom = torch.sqrt(z_re * z_re + z_im * z_im + self.tau * self.tau)
        w_re = p * (z_re / denom)
        w_im = p * (z_im / denom)

        out_re = torch.matmul(w_re, v_re) - torch.matmul(w_im, v_im)
        out_im = torch.matmul(w_re, v_im) + torch.matmul(w_im, v_re)
        out = torch.stack((out_re, out_im), dim=-1).flatten(-2)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class AssocHouseholderWYOperator(nn.Module):
    """
    O(T) Associative Householder-WY Non-Local Spinor Operator:
      - Ket-bra outer-product associative memory:
            S_t = g_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
            o_t = S_t q_t
      - Loxodromic (omega, gamma): exact complex precession R(omega * t) on unit
        spinor keys/queries + data-dependent exponential damping g_t = exp(-gamma_t)
      - Chunkwise WY parallel solver (chunk_size=32) for tensor-core speed & O(T) VRAM
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope_base: float = 10000.0,
        chunk_size: int = 32,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0
        self.chunk_size = chunk_size

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # Data-dependent Householder strength beta_t in (0, 2) and loxodromic decay gamma_t > 0
        self.bg_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Initialize decay bias across heads (from slow long-range memory to fast local memory)
        with torch.no_grad():
            self.bg_proj.bias[:n_heads].zero_()  # beta starts near 1.0 (delta rule)
            init_gamma = torch.logspace(-2.5, -0.5, n_heads)
            self.bg_proj.bias[n_heads:].copy_(torch.log(torch.expm1(init_gamma)))

        # Spinor precession frequencies omega
        n_complex = self.head_dim // 2
        idx = torch.arange(0, n_complex, dtype=torch.float32)
        omega = 1.0 / (rope_base ** (idx / max(n_complex, 1)))
        self.register_buffer("omega", omega, persistent=False)

    def forward(self, s_flat: torch.Tensor) -> torch.Tensor:
        B, T, D = s_flat.shape
        q, k, v = self.qkv(s_flat).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Unit-sphere keys & queries (guarantees spectral norm <= 1 of Householder matrix!)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        # Apply exact relative spinor precession R(omega * t) (preserves ||k|| == 1!)
        q = apply_complex_precession(q, self.omega)
        k = apply_complex_precession(k, self.omega)

        # Data-dependent beta_t in (0, 2) and log_g_t = -softplus(...) <= 0
        bg = self.bg_proj(s_flat).transpose(1, 2)  # (B, 2H, T)
        beta = 2.0 * torch.sigmoid(bg[:, : self.n_heads, :])
        log_g = -F.softplus(bg[:, self.n_heads :, :])

        out = chunkwise_householder_wy(q, k, v, beta, log_g, chunk_size=self.chunk_size)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class SpinorGlialLLGCore(nn.Module):
    """
    Single weight-tied Spinor-Glial LLG physics core iterated K times to equilibrium.

    Components:
      - Ewald short-range local spin exchange (causal conv, w=4)
      - Non-local spinor coupling (Pairwise Loxo-Rel OR O(T) Assoc Householder-WY)
      - Bilinear spin-anisotropy channel interaction (zero LayerNorm!)
      - Slow Glial compartment integrating neural torque across ticks & sequence time,
        feeding back homeostatic Gilbert damping + slow astrocyte field
      - Strang-Split Cayley BoundedLLG integrator strictly preserving ||s_m|| == 1 on S^2
    """

    def __init__(
        self,
        n_spins: int,
        n_heads: int,
        nonlocal_mode: str = "assoc_wy",
        ewald_kernel: int = 4,
        chunk_size: int = 32,
        h_max: float = 4.0,
    ):
        super().__init__()
        self.n_spins = n_spins
        self.d_model = 3 * n_spins
        self.nonlocal_mode = nonlocal_mode
        self.h_max = h_max

        # Ewald short-range local exchange
        self.ewald_local = EwaldLocalSpinExchange(self.d_model, kernel_size=ewald_kernel)

        # Non-local spinor field operator
        if nonlocal_mode == "assoc_wy":
            self.nonlocal_op = AssocHouseholderWYOperator(
                self.d_model, n_heads=n_heads, chunk_size=chunk_size
            )
        elif nonlocal_mode == "pairwise_loxo":
            self.nonlocal_op = PairwiseLoxoRelOperator(self.d_model, n_heads=n_heads)
        else:
            raise ValueError(f"Unknown nonlocal_mode: {nonlocal_mode}")

        # Intra-site bilinear spin-spin anisotropy / channel coupling (bounded, zero Norm)
        d_aniso = (4 * self.d_model) // 3
        self.aniso_u = nn.Linear(self.d_model, d_aniso, bias=False)
        self.aniso_v = nn.Linear(self.d_model, d_aniso, bias=False)
        self.aniso_out = nn.Linear(d_aniso, self.d_model, bias=False)

        # Input Zeeman pinning strength per spinor
        self.j_ext = nn.Parameter(torch.full((1, 1, n_spins, 1), 0.75))

        # Slow Glial compartment (1 slow astrocyte channel per spinor)
        # Learnable slow temporal decay in ~[0.85, 0.99]
        init_glial_logit = torch.linspace(1.5, 4.0, n_spins)
        self.glial_decay_logit = nn.Parameter(init_glial_logit)
        # Tick integration rate eta_g in (0, 0.5)
        self.glial_eta_logit = nn.Parameter(torch.full((n_spins,), -1.0))
        # Glia -> slow modulatory field H_glial & homeostatic damping modulation
        self.glial_to_h = nn.Linear(n_spins, self.d_model, bias=False)
        self.glial_to_alpha = nn.Linear(n_spins, n_spins, bias=True)
        nn.init.normal_(self.glial_to_h.weight, std=0.02)
        nn.init.zeros_(self.glial_to_alpha.weight)
        nn.init.zeros_(self.glial_to_alpha.bias)

        # Per-spinor LLG physics parameters:
        #   gamma_prec: symplectic Larmor precession frequency
        #   alpha_base: positive Gilbert damping rate (critically-to-strongly damped for contraction)
        self.gamma_prec = nn.Parameter(torch.linspace(-0.35, 0.35, n_spins).view(1, 1, n_spins, 1))
        self.alpha_base_raw = nn.Parameter(torch.full((1, 1, n_spins, 1), 1.0))

    def step(
        self,
        s: torch.Tensor,
        s_ext: torch.Tensor,
        g_state: torch.Tensor,
        dt: float = 0.65,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One recurrence tick of the Spinor-Glial LLG PDE."""
        B, T, M, _ = s.shape
        s_flat = s.reshape(B, T, 3 * M)

        # 1) Neural effective field components
        h_local = self.ewald_local(s_flat)
        h_nonlocal = self.nonlocal_op(s_flat)
        # Bilinear spin-anisotropy coupling (bounded tanh gate -> zero outlier blowup!)
        h_aniso = self.aniso_out(torch.tanh(self.aniso_u(s_flat)) * self.aniso_v(s_flat))

        h_neural = (
            self.j_ext * s_ext
            + (h_local + h_nonlocal + h_aniso).view(B, T, M, 3)
        )

        # 2) Compute instantaneous neural frustration (torque magnitude) for Glia
        h_neural_b = bound_field(h_neural, h_max=self.h_max)
        inst_torque = torch.cross(s, h_neural_b, dim=-1)
        # Smooth unsaturated frustration drive: log(1 + ||s x H||)
        torque_mag = torch.log1p(torch.linalg.vector_norm(inst_torque, dim=-1) + 1e-6)  # (B, T, M)

        # Slow causal temporal glial field + slow tick integration
        g_decay = torch.sigmoid(self.glial_decay_logit).clamp(0.5, 0.995)
        g_temporal = causal_exp_ema(torque_mag, g_decay)  # (B, T, M)
        eta_g = 0.5 * torch.sigmoid(self.glial_eta_logit).view(1, 1, M)
        g_next = (1.0 - eta_g) * g_state + eta_g * g_temporal

        # 3) Glial feedback into effective field & homeostatic Gilbert damping
        h_glial = self.glial_to_h(g_next).view(B, T, M, 3)
        h_eff = h_neural + h_glial

        alpha_base = F.softplus(self.alpha_base_raw)
        # Homeostatic damping modulation in [0.5x, 1.5x]
        alpha_mod = 0.5 + torch.sigmoid(self.glial_to_alpha(g_next)).unsqueeze(-1)
        alpha_eff = alpha_base * alpha_mod

        # 4) Strang-Split Cayley BoundedLLG step strictly on (S^2)^M
        s_next, _, antipode_res = strang_cayley_llg_step(
            s, h_eff, self.gamma_prec, alpha_eff, dt=dt, h_max=self.h_max
        )
        return s_next, g_next, antipode_res, torque_mag


class SpinorGlialLM(nn.Module):
    """
    Full Sequence Language / Reasoning Model powered by the looped Spinor-Glial LLG Core.
    - ZERO LayerNorm / RMSNorm anywhere
    - ZERO RoPE (positions arise strictly from causal Ewald + Loxo-Rel precession/damping)
    - 0% buried readout MLP (unburied linear readout directly from equilibrium spins s^(K))
    """

    def __init__(
        self,
        vocab_size: int,
        n_spins: int = 48,
        n_heads: int = 6,
        n_ticks: int = 6,
        nonlocal_mode: str = "assoc_wy",
        ewald_kernel: int = 4,
        chunk_size: int = 32,
        h_max: float = 4.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_spins = n_spins
        self.d_model = 3 * n_spins
        self.n_ticks = n_ticks
        self.nonlocal_mode = nonlocal_mode

        self.tok_emb = nn.Embedding(vocab_size, self.d_model)
        self.core = SpinorGlialLLGCore(
            n_spins=n_spins,
            n_heads=n_heads,
            nonlocal_mode=nonlocal_mode,
            ewald_kernel=ewald_kernel,
            chunk_size=chunk_size,
            h_max=h_max,
        )
        # Unburied linear readout (zero hidden MLP, zero LayerNorm!)
        self.readout = nn.Linear(self.d_model, vocab_size, bias=True)

        nn.init.normal_(self.tok_emb.weight, std=0.5)
        nn.init.normal_(self.readout.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.readout.bias)

    def forward(
        self,
        idx: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_diagnostics: bool = False,
        init_kick: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        K = self.n_ticks if n_ticks is None else n_ticks

        # Map input tokens directly onto unit spin manifold (S^2)^M
        raw_emb = self.tok_emb(idx).view(B, T, self.n_spins, 3)
        s_ext = F.normalize(raw_emb, dim=-1, eps=1e-6)
        s = s_ext
        if init_kick is not None:
            s = F.normalize(s + init_kick, dim=-1, eps=1e-6)

        g_state = torch.zeros(B, T, self.n_spins, device=idx.device, dtype=s.dtype)

        s_prev = s
        antipode_res = torch.zeros(B, T, self.n_spins, device=idx.device, dtype=s.dtype)
        for _ in range(K):
            s_prev = s
            s, g_state, antipode_res, _ = self.core.step(s, s_ext, g_state)

        s_flat = s.reshape(B, T, self.d_model)
        logits = self.readout(s_flat)

        # Fixed-point contraction residual ||s^(K) - s^(K-1)||^2 + antipode torque alignment
        fp_residual = (s - s_prev).pow(2).sum(dim=-1).mean()
        anti_mean = antipode_res.mean()
        diag: Dict[str, torch.Tensor] = {
            "fp_loss": fp_residual + 0.25 * anti_mean,
            "fp_step_delta": fp_residual,
            "antipode_res": anti_mean,
            "glial_tension_tok": g_state.mean(dim=-1),  # (B, T) per-token glial tension
            "glial_tension_mean": g_state.mean(),
        }
        if return_diagnostics:
            diag["final_spins"] = s
            diag["final_act"] = s_flat
        return logits, diag


# =============================================================================
# 3. Baselines: Standard RoPE GPT & Looped RoPE GPT (Apples-to-Apples)
# =============================================================================

def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T][None, None, :, :].to(dtype=x.dtype)
    s = sin[:T][None, None, :, :].to(dtype=x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class GPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 8.0 / 3.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = RMSNorm(d_model)
        d_ff = int(d_model * mlp_ratio)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.ln2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class StandardGPT(nn.Module):
    """Standard multi-layer RoPE + RMSNorm + SwiGLU Transformer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([GPTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        idx: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_diagnostics: bool = False,
        init_kick: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        cos, sin = precompute_rope(self.head_dim, T, base=self.rope_base, device=idx.device)
        x = self.tok_emb(idx)
        if init_kick is not None:
            x = x + init_kick
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h_final = self.ln_f(x)
        logits = self.readout(h_final)
        zero = torch.zeros((), device=idx.device, dtype=x.dtype)
        diag: Dict[str, torch.Tensor] = {"fp_loss": zero, "antipode_res": zero}
        if return_diagnostics:
            diag["final_act"] = x  # pre-final-norm residual stream (true activation scale!)
        return logits, diag


class LoopedGPT(nn.Module):
    """Weight-tied Looped RoPE + RMSNorm + SwiGLU Transformer (K ticks with input injection)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 144,
        n_heads: int = 6,
        n_ticks: int = 6,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.n_ticks = n_ticks
        self.rope_base = rope_base
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.block = GPTBlock(d_model, n_heads)
        self.in_scale = nn.Parameter(torch.tensor(0.25))
        self.ln_f = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        idx: torch.Tensor,
        n_ticks: Optional[int] = None,
        return_diagnostics: bool = False,
        init_kick: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        K = self.n_ticks if n_ticks is None else n_ticks
        cos, sin = precompute_rope(self.head_dim, T, base=self.rope_base, device=idx.device)
        x0 = self.tok_emb(idx)
        x = x0 if init_kick is None else (x0 + init_kick)
        x_prev = x
        for _ in range(K):
            x_prev = x
            x = self.block(x + self.in_scale * x0, cos, sin)
        h_final = self.ln_f(x)
        logits = self.readout(h_final)
        fp_res = (x - x_prev).pow(2).mean()
        diag: Dict[str, torch.Tensor] = {"fp_loss": fp_res, "antipode_res": fp_res}
        if return_diagnostics:
            diag["final_act"] = x
        return logits, diag


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
