"""
Fused Triton CUDA Kernels (Forward + Analytical Backward) for CarbonBrain v2:
  1. triton_strang_cayley_llg  : Fused BoundedLLG Strang-Split Cayley integrator on S^2
                                 + antipode-safe equilibrium residual (1 kernel fwd, 1 bwd)
  2. triton_causal_exp_ema     : Fused register-resident causal exponential moving average
                                 for the slow Glial compartment (1 kernel fwd, 1 bwd)
  3. triton_chunkwise_householder_wy :
                                 Fused O(T) Chunkwise Associative Householder-WY operator:
                                 - Exact 2x16 block triangular inversion T = (I + A)^{-1} in registers
                                 - Register-resident inter-chunk state matrix S (Dv x Dk)
                                 - On-the-fly intra-chunk causal attention in SRAM (zero T^2 HBM)
                                 - Exact analytical reverse-mode backward with state checkpointing
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# =============================================================================
# 1. Fused Strang-Split Cayley BoundedLLG Kernel (Forward + Analytical Backward)
# =============================================================================

@triton.jit
def _cayley_rot_fwd(sx, sy, sz, vx, vy, vz):
    # c1 = v x s
    c1x = vy * sz - vz * sy
    c1y = vz * sx - vx * sz
    c1z = vx * sy - vy * sx
    # c2 = v x c1
    c2x = vy * c1z - vz * c1y
    c2y = vz * c1x - vx * c1z
    c2z = vx * c1y - vy * c1x
    kappa = 2.0 / (1.0 + vx * vx + vy * vy + vz * vz)
    ox = sx + kappa * (c1x + c2x)
    oy = sy + kappa * (c1y + c2y)
    oz = sz + kappa * (c1z + c2z)
    return ox, oy, oz


@triton.jit
def _cayley_rot_bwd(sx, sy, sz, vx, vy, vz, gox, goy, goz):
    # Recompute forward intermediates in registers
    c1x = vy * sz - vz * sy
    c1y = vz * sx - vx * sz
    c1z = vx * sy - vy * sx
    c2x = vy * c1z - vz * c1y
    c2y = vz * c1x - vx * c1z
    c2z = vx * c1y - vy * c1x
    denom = 1.0 + vx * vx + vy * vy + vz * vz
    kappa = 2.0 / denom

    wx = kappa * gox
    wy = kappa * goy
    wz = kappa * goz

    # d_denom contribution to gv
    dot_sum = wx * (c1x + c2x) + wy * (c1y + c2y) + wz * (c1z + c2z)
    g_denom = -dot_sum / denom
    gvx = 2.0 * g_denom * vx
    gvy = 2.0 * g_denom * vy
    gvz = 2.0 * g_denom * vz

    # From c2 = v x c1, gc2 = w
    # gv += c1 x w
    gvx += c1y * wz - c1z * wy
    gvy += c1z * wx - c1x * wz
    gvz += c1x * wy - c1y * wx
    # gc1 = w + (w x v)
    gc1x = wx + (wy * vz - wz * vy)
    gc1y = wy + (wz * vx - wx * vz)
    gc1z = wz + (wx * vy - wy * vx)

    # From c1 = v x s
    # gv += s x gc1
    gvx += sy * gc1z - sz * gc1y
    gvy += sz * gc1x - sx * gc1z
    gvz += sx * gc1y - sy * gc1x
    # gs = go + (gc1 x v)
    gsx = gox + (gc1y * vz - gc1z * vy)
    gsy = goy + (gc1z * vx - gc1x * vz)
    gsz = goz + (gc1x * vy - gc1y * vx)

    return gsx, gsy, gsz, gvx, gvy, gvz


@triton.jit
def _llg_fwd_kernel(
    s_ptr, h_ptr, gamma_ptr, alpha_ptr,
    s_out_ptr, anti_out_ptr,
    N_total, M_spins,
    dt: tl.constexpr,
    inv_hmax2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_total

    base3 = offs * 3
    sx = tl.load(s_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
    sy = tl.load(s_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
    sz = tl.load(s_ptr + base3 + 2, mask=mask, other=1.0).to(tl.float32)

    hx = tl.load(h_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
    hy = tl.load(h_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
    hz = tl.load(h_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)

    m_idx = offs % M_spins
    gam = tl.load(gamma_ptr + m_idx, mask=mask, other=0.0).to(tl.float32)
    alp = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Smooth direction-preserving field saturation
    h_sq = hx * hx + hy * hy + hz * hz
    phi = tl.rsqrt(1.0 + h_sq * inv_hmax2)
    htx = hx * phi
    hty = hy * phi
    htz = hz * phi

    # Stage 1: half-step symplectic Larmor precession
    c_prec = (0.25 * dt) * gam
    vpx = c_prec * htx
    vpy = c_prec * hty
    vpz = c_prec * htz
    s1x, s1y, s1z = _cayley_rot_fwd(sx, sy, sz, vpx, vpy, vpz)

    # Stage 2: full-step Gilbert damping along s1 x h_tilde
    t1x = s1y * htz - s1z * hty
    t1y = s1z * htx - s1x * htz
    t1z = s1x * hty - s1y * htx
    c_damp = (0.5 * dt) * alp
    vdx = c_damp * t1x
    vdy = c_damp * t1y
    vdz = c_damp * t1z
    s2x, s2y, s2z = _cayley_rot_fwd(s1x, s1y, s1z, vdx, vdy, vdz)

    # Stage 3: second half-step symplectic Larmor precession
    snx, sny, snz = _cayley_rot_fwd(s2x, s2y, s2z, vpx, vpy, vpz)

    # Antipode-safe equilibrium residual ||s_next x h_hat||^2 + max(0, -s_next . h_hat)^2
    ht_sq = htx * htx + hty * hty + htz * htz
    inv_nh = tl.rsqrt(ht_sq + 1e-12)
    hhx = htx * inv_nh
    hhy = hty * inv_nh
    hhz = htz * inv_nh

    cex = sny * hhz - snz * hhy
    cey = snz * hhx - snx * hhz
    cez = snx * hhy - sny * hhx
    dot_e = snx * hhx + sny * hhy + snz * hhz
    neg_dot = tl.maximum(0.0, -dot_e)
    anti = cex * cex + cey * cey + cez * cez + neg_dot * neg_dot

    tl.store(s_out_ptr + base3 + 0, snx, mask=mask)
    tl.store(s_out_ptr + base3 + 1, sny, mask=mask)
    tl.store(s_out_ptr + base3 + 2, snz, mask=mask)
    tl.store(anti_out_ptr + offs, anti, mask=mask)


@triton.jit
def _llg_bwd_kernel(
    s_ptr, h_ptr, gamma_ptr, alpha_ptr,
    gs_out_ptr, ganti_ptr,
    gs_ptr, gh_ptr, ggamma_elem_ptr, galpha_ptr,
    N_total, M_spins,
    dt: tl.constexpr,
    inv_hmax2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_total

    base3 = offs * 3
    sx = tl.load(s_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
    sy = tl.load(s_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
    sz = tl.load(s_ptr + base3 + 2, mask=mask, other=1.0).to(tl.float32)

    hx = tl.load(h_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
    hy = tl.load(h_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
    hz = tl.load(h_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)

    m_idx = offs % M_spins
    gam = tl.load(gamma_ptr + m_idx, mask=mask, other=0.0).to(tl.float32)
    alp = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    gsnx = tl.load(gs_out_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
    gsny = tl.load(gs_out_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
    gsnz = tl.load(gs_out_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)
    ganti = tl.load(ganti_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Recompute forward states in registers
    h_sq = hx * hx + hy * hy + hz * hz
    phi = tl.rsqrt(1.0 + h_sq * inv_hmax2)
    htx = hx * phi
    hty = hy * phi
    htz = hz * phi

    c_prec = (0.25 * dt) * gam
    vpx = c_prec * htx
    vpy = c_prec * hty
    vpz = c_prec * htz
    s1x, s1y, s1z = _cayley_rot_fwd(sx, sy, sz, vpx, vpy, vpz)

    t1x = s1y * htz - s1z * hty
    t1y = s1z * htx - s1x * htz
    t1z = s1x * hty - s1y * htx
    c_damp = (0.5 * dt) * alp
    vdx = c_damp * t1x
    vdy = c_damp * t1y
    vdz = c_damp * t1z
    s2x, s2y, s2z = _cayley_rot_fwd(s1x, s1y, s1z, vdx, vdy, vdz)
    snx, sny, snz = _cayley_rot_fwd(s2x, s2y, s2z, vpx, vpy, vpz)

    # Backward through antipode residual
    ht_sq = htx * htx + hty * hty + htz * htz
    inv_nh = tl.rsqrt(ht_sq + 1e-12)
    hhx = htx * inv_nh
    hhy = hty * inv_nh
    hhz = htz * inv_nh

    cex = sny * hhz - snz * hhy
    cey = snz * hhx - snx * hhz
    cez = snx * hhy - sny * hhx
    dot_e = snx * hhx + sny * hhy + snz * hhz
    neg_dot = tl.maximum(0.0, -dot_e)

    gcex = 2.0 * ganti * cex
    gcey = 2.0 * ganti * cey
    gcez = 2.0 * ganti * cez
    gdot = -2.0 * ganti * neg_dot

    # g_s_next += (h_hat x gce) + gdot * h_hat
    gsnx += (hhy * gcez - hhz * gcey) + gdot * hhx
    gsny += (hhz * gcex - hhx * gcez) + gdot * hhy
    gsnz += (hhx * gcey - hhy * gcex) + gdot * hhz

    # g_h_hat = (gce x s_next) + gdot * s_next
    ghhx = (gcey * snz - gcez * sny) + gdot * snx
    ghhy = (gcez * snx - gcex * snz) + gdot * sny
    ghhz = (gcex * sny - gcey * snx) + gdot * snz

    # g_h_tilde from h_hat = h_tilde / sqrt(||h_tilde||^2 + 1e-12)
    ghh_dot_hh = ghhx * hhx + ghhy * hhy + ghhz * hhz
    ghtx = inv_nh * (ghhx - ghh_dot_hh * hhx)
    ghty = inv_nh * (ghhy - ghh_dot_hh * hhy)
    ghtz = inv_nh * (ghhz - ghh_dot_hh * hhz)

    # Backward through Stage 3
    gs2x, gs2y, gs2z, gvpx3, gvpy3, gvpz3 = _cayley_rot_bwd(
        s2x, s2y, s2z, vpx, vpy, vpz, gsnx, gsny, gsnz
    )

    # Backward through Stage 2
    gs1x, gs1y, gs1z, gvdx, gvdy, gvdz = _cayley_rot_bwd(
        s1x, s1y, s1z, vdx, vdy, vdz, gs2x, gs2y, gs2z
    )
    galp = (0.5 * dt) * (gvdx * t1x + gvdy * t1y + gvdz * t1z)
    gt1x = c_damp * gvdx
    gt1y = c_damp * gvdy
    gt1z = c_damp * gvdz

    # From t1 = s1 x h_tilde
    gs1x += hty * gt1z - htz * gt1y
    gs1y += htz * gt1x - htx * gt1z
    gs1z += htx * gt1y - hty * gt1x
    ghtx += gt1y * s1z - gt1z * s1y
    ghty += gt1z * s1x - gt1x * s1z
    ghtz += gt1x * s1y - gt1y * s1x

    # Backward through Stage 1
    gsx, gsy, gsz, gvpx1, gvpy1, gvpz1 = _cayley_rot_bwd(
        sx, sy, sz, vpx, vpy, vpz, gs1x, gs1y, gs1z
    )

    gvpx = gvpx1 + gvpx3
    gvpy = gvpy1 + gvpy3
    gvpz = gvpz1 + gvpz3
    ggam = (0.25 * dt) * (gvpx * htx + gvpy * hty + gvpz * htz)
    ghtx += c_prec * gvpx
    ghty += c_prec * gvpy
    ghtz += c_prec * gvpz

    # Backward through bound_field: h_tilde = phi * h
    ght_dot_h = ghtx * hx + ghty * hy + ghtz * hz
    coeff = phi * phi * inv_hmax2 * ght_dot_h
    ghx = phi * (ghtx - coeff * hx)
    ghy = phi * (ghty - coeff * hy)
    ghz = phi * (ghtz - coeff * hz)

    tl.store(gs_ptr + base3 + 0, gsx, mask=mask)
    tl.store(gs_ptr + base3 + 1, gsy, mask=mask)
    tl.store(gs_ptr + base3 + 2, gsz, mask=mask)
    tl.store(gh_ptr + base3 + 0, ghx, mask=mask)
    tl.store(gh_ptr + base3 + 1, ghy, mask=mask)
    tl.store(gh_ptr + base3 + 2, ghz, mask=mask)
    tl.store(ggamma_elem_ptr + offs, ggam, mask=mask)
    tl.store(galpha_ptr + offs, galp, mask=mask)


class _TritonStrangCayleyLLGFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s: torch.Tensor, h_eff: torch.Tensor, gamma_prec: torch.Tensor, alpha_eff: torch.Tensor, dt: float, h_max: float):
        # s, h_eff: (B, T, M, 3); gamma_prec: (1, 1, M, 1) or (M,); alpha_eff: (B, T, M, 1) or (B, T, M)
        orig_dtype = s.dtype
        B, T, M, _ = s.shape
        s_c = s.contiguous()
        h_c = h_eff.contiguous()
        g_flat = gamma_prec.reshape(M).contiguous()
        a_flat = alpha_eff.reshape(B, T, M).contiguous()

        N_total = B * T * M
        s_out = torch.empty((B, T, M, 3), device=s.device, dtype=orig_dtype)
        anti_out = torch.empty((B, T, M), device=s.device, dtype=orig_dtype)

        BLOCK = 256
        grid = (triton.cdiv(N_total, BLOCK),)
        _llg_fwd_kernel[grid](
            s_c, h_c, g_flat, a_flat,
            s_out, anti_out,
            N_total, M,
            dt=float(dt),
            inv_hmax2=1.0 / (float(h_max) * float(h_max)),
            BLOCK=BLOCK,
        )

        ctx.save_for_backward(s_c, h_c, g_flat, a_flat)
        ctx.gamma_shape = gamma_prec.shape
        ctx.alpha_shape = alpha_eff.shape
        ctx.dt = float(dt)
        ctx.h_max = float(h_max)
        return s_out, anti_out

    @staticmethod
    def backward(ctx, gs_out: torch.Tensor, ganti: torch.Tensor):
        s_c, h_c, g_flat, a_flat = ctx.saved_tensors
        B, T, M, _ = s_c.shape
        N_total = B * T * M

        gs_out_c = gs_out.contiguous()
        ganti_c = ganti.contiguous()
        gs = torch.empty_like(s_c)
        gh = torch.empty_like(h_c)
        ggam_elem = torch.empty((B * T, M), device=s_c.device, dtype=torch.float32)
        galp = torch.empty((B, T, M), device=s_c.device, dtype=a_flat.dtype)

        BLOCK = 256
        grid = (triton.cdiv(N_total, BLOCK),)
        _llg_bwd_kernel[grid](
            s_c, h_c, g_flat, a_flat,
            gs_out_c, ganti_c,
            gs, gh, ggam_elem, galp,
            N_total, M,
            dt=ctx.dt,
            inv_hmax2=1.0 / (ctx.h_max * ctx.h_max),
            BLOCK=BLOCK,
        )

        ggam = ggam_elem.sum(dim=0).to(dtype=g_flat.dtype).view(ctx.gamma_shape)
        galp = galp.view(ctx.alpha_shape)
        return gs, gh, ggam, galp, None, None


def triton_strang_cayley_llg(
    s: torch.Tensor,
    h_eff: torch.Tensor,
    gamma_prec: torch.Tensor,
    alpha_eff: torch.Tensor,
    dt: float = 0.65,
    h_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton Strang-Split Cayley BoundedLLG step returning (s_next, antipode_res)."""
    return _TritonStrangCayleyLLGFn.apply(s, h_eff, gamma_prec, alpha_eff, dt, h_max)


# =============================================================================
# 2. Fused Causal Exponential Moving Average Kernel (Forward + Analytical Backward)
# =============================================================================

@triton.jit
def _causal_ema_fwd_kernel(
    x_ptr, d_ptr, y_ptr,
    T, C,
    stride_xb, stride_xt,
    stride_yb, stride_yt,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c_offs < C

    d = tl.load(d_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
    one_m_d = 1.0 - d
    state = tl.zeros((BLOCK_C,), dtype=tl.float32)

    x_base = x_ptr + pid_b * stride_xb + c_offs
    y_base = y_ptr + pid_b * stride_yb + c_offs
    for t in range(T):
        xt = tl.load(x_base + t * stride_xt, mask=mask, other=0.0).to(tl.float32)
        state = d * state + one_m_d * xt
        tl.store(y_base + t * stride_yt, state, mask=mask)


@triton.jit
def _causal_ema_bwd_kernel(
    x_ptr, y_ptr, d_ptr, dy_ptr,
    dx_ptr, dd_partial_ptr,
    T, C,
    stride_xb, stride_xt,
    stride_yb, stride_yt,
    stride_dyb, stride_dyt,
    stride_dxb, stride_dxt,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c_offs < C

    d = tl.load(d_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
    one_m_d = 1.0 - d
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dd = tl.zeros((BLOCK_C,), dtype=tl.float32)

    x_base = x_ptr + pid_b * stride_xb + c_offs
    y_base = y_ptr + pid_b * stride_yb + c_offs
    dy_base = dy_ptr + pid_b * stride_dyb + c_offs
    dx_base = dx_ptr + pid_b * stride_dxb + c_offs

    for rev_t in range(T):
        t = T - 1 - rev_t
        dyt = tl.load(dy_base + t * stride_dyt, mask=mask, other=0.0).to(tl.float32)
        acc = d * acc + dyt
        tl.store(dx_base + t * stride_dxt, one_m_d * acc, mask=mask)

        xt = tl.load(x_base + t * stride_xt, mask=mask, other=0.0).to(tl.float32)
        y_prev = tl.load(y_base + (t - 1) * stride_yt, mask=mask & (t > 0), other=0.0).to(tl.float32)
        dd += acc * (y_prev - xt)

    tl.store(dd_partial_ptr + pid_b * C + c_offs, dd, mask=mask)


class _TritonCausalEMAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: torch.Tensor):
        B, T, C = x.shape
        x_c = x.contiguous()
        d_c = decay.contiguous()
        y = torch.empty_like(x_c)
        BLOCK_C = min(128, triton.next_power_of_2(C))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _causal_ema_fwd_kernel[grid](
            x_c, d_c, y,
            T, C,
            x_c.stride(0), x_c.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_C=BLOCK_C,
        )
        ctx.save_for_backward(x_c, y, d_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, y, d_c = ctx.saved_tensors
        B, T, C = x_c.shape
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dd_partial = torch.empty((B, C), device=x_c.device, dtype=torch.float32)
        BLOCK_C = min(128, triton.next_power_of_2(C))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _causal_ema_bwd_kernel[grid](
            x_c, y, d_c, dy_c,
            dx, dd_partial,
            T, C,
            x_c.stride(0), x_c.stride(1),
            y.stride(0), y.stride(1),
            dy_c.stride(0), dy_c.stride(1),
            dx.stride(0), dx.stride(1),
            BLOCK_C=BLOCK_C,
        )
        dd = dd_partial.sum(dim=0).to(dtype=d_c.dtype)
        return dx, dd


def triton_causal_exp_ema(x: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """Fused Triton causal EMA along time dimension T."""
    return _TritonCausalEMAFn.apply(x, decay)


# =============================================================================
# 3. Fused Chunkwise Associative Householder-WY Kernel (Forward + Exact Backward)
#    Fixed chunk size C = 32 (exact 2x16 block triangular inversion in registers)
# =============================================================================

@triton.jit
def _invert_unit_lower_16x16(A16):
    """Exact register-resident inversion of (I + A16) for strictly lower-triangular 16x16 A16."""
    offs = tl.arange(0, 16)
    T = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)
    for i in range(1, 16):
        # Extract row i of A16: shape (16,)
        a_i = tl.sum(tl.where(offs[:, None] == i, A16, 0.0), axis=0)
        # row_t[j] = -sum_{m<i} a_i[m] * T[m, j]
        row_t = -tl.sum(a_i[:, None] * T, axis=0)
        T = tl.where((offs[:, None] == i) & (offs[None, :] < i), row_t[None, :], T)
    return T


@triton.jit
def _wy_prep_fwd_kernel(
    k_ptr, v_ptr, beta_ptr, log_g_ptr,
    U_ptr, W_ptr, Twy_ptr, Gamma_ptr,
    N_chunks,
    Dk: tl.constexpr,
    Dv: tl.constexpr,
    BDk: tl.constexpr,
    BDv: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """
    Stage A Forward: per-chunk (b, h, n) WY triangular inverse T = (I + A)^{-1}
    using exact 2x16 block inversion in registers, producing U, W, T_wy, Gamma.
    """
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)
    chunk_id = pid_bh * N_chunks + pid_n

    offs_c = tl.arange(0, 32)
    offs_dk = tl.arange(0, BDk)
    offs_dv = tl.arange(0, BDv)
    mask_dk = offs_dk < Dk
    mask_dv = offs_dv < Dv

    t_base = chunk_id * 32
    beta = tl.load(beta_ptr + t_base + offs_c).to(tl.float32)
    log_g = tl.load(log_g_ptr + t_base + offs_c).to(tl.float32)

    # Prefix sum Gamma[r] = sum_{j<=r} log_g[j] <= 0
    Gamma = tl.cumsum(log_g, axis=0)
    tl.store(Gamma_ptr + t_base + offs_c, Gamma)

    # Split K into top 16 (0..15) and bottom 16 (16..31) for fast 2x16 block inversion!
    offs16 = tl.arange(0, 16)
    k0_ptrs = k_ptr + (t_base + offs16[:, None]) * Dk + offs_dk[None, :]
    k1_ptrs = k_ptr + (t_base + 16 + offs16[:, None]) * Dk + offs_dk[None, :]
    K0 = tl.load(k0_ptrs, mask=mask_dk[None, :], other=0.0).to(tl.float32)
    K1 = tl.load(k1_ptrs, mask=mask_dk[None, :], other=0.0).to(tl.float32)

    beta0 = tl.load(beta_ptr + t_base + offs16).to(tl.float32)
    beta1 = tl.load(beta_ptr + t_base + 16 + offs16).to(tl.float32)
    G0 = tl.load(Gamma_ptr + t_base + offs16).to(tl.float32)
    G1 = tl.load(Gamma_ptr + t_base + 16 + offs16).to(tl.float32)

    strict16 = offs16[:, None] > offs16[None, :]
    dec00 = tl.where(strict16, tl.exp(tl.minimum(G0[:, None] - G0[None, :], 0.0)), 0.0)
    dec11 = tl.where(strict16, tl.exp(tl.minimum(G1[:, None] - G1[None, :], 0.0)), 0.0)
    dec10 = tl.exp(tl.minimum(G1[:, None] - G0[None, :], 0.0))

    A00 = beta0[:, None] * dec00 * tl.dot(K0, tl.trans(K0), input_precision=DOT_PREC)
    A11 = beta1[:, None] * dec11 * tl.dot(K1, tl.trans(K1), input_precision=DOT_PREC)
    A10 = beta1[:, None] * dec10 * tl.dot(K1, tl.trans(K0), input_precision=DOT_PREC)

    T00 = _invert_unit_lower_16x16(A00)
    T11 = _invert_unit_lower_16x16(A11)
    # T10 = -T11 @ A10 @ T00
    T10 = -tl.dot(tl.dot(T11, A10, input_precision=DOT_PREC), T00, input_precision=DOT_PREC)

    # Store the four 16x16 blocks of T_wy (32, 32)
    twy_base = Twy_ptr + chunk_id * 1024
    z16 = tl.zeros((16, 16), dtype=tl.float32)
    tl.store(twy_base + offs16[:, None] * 32 + offs16[None, :], T00)
    tl.store(twy_base + offs16[:, None] * 32 + (16 + offs16[None, :]), z16)
    tl.store(twy_base + (16 + offs16[:, None]) * 32 + offs16[None, :], T10)
    tl.store(twy_base + (16 + offs16[:, None]) * 32 + (16 + offs16[None, :]), T11)

    # Compute U = T_wy @ (beta * V) and W = T_wy @ (beta * exp_G * K) directly using the 16x16 blocks!
    v0_ptrs = v_ptr + (t_base + offs16[:, None]) * Dv + offs_dv[None, :]
    v1_ptrs = v_ptr + (t_base + 16 + offs16[:, None]) * Dv + offs_dv[None, :]
    V0 = tl.load(v0_ptrs, mask=mask_dv[None, :], other=0.0).to(tl.float32)
    V1 = tl.load(v1_ptrs, mask=mask_dv[None, :], other=0.0).to(tl.float32)

    Rv0 = beta0[:, None] * V0
    Rv1 = beta1[:, None] * V1
    Rk0 = (beta0 * tl.exp(G0))[:, None] * K0
    Rk1 = (beta1 * tl.exp(G1))[:, None] * K1

    U0 = tl.dot(T00, Rv0, input_precision=DOT_PREC)
    U1 = tl.dot(T10, Rv0, input_precision=DOT_PREC) + tl.dot(T11, Rv1, input_precision=DOT_PREC)
    W0 = tl.dot(T00, Rk0, input_precision=DOT_PREC)
    W1 = tl.dot(T10, Rk0, input_precision=DOT_PREC) + tl.dot(T11, Rk1, input_precision=DOT_PREC)

    tl.store(U_ptr + (t_base + offs16[:, None]) * Dv + offs_dv[None, :], U0, mask=mask_dv[None, :])
    tl.store(U_ptr + (t_base + 16 + offs16[:, None]) * Dv + offs_dv[None, :], U1, mask=mask_dv[None, :])
    tl.store(W_ptr + (t_base + offs16[:, None]) * Dk + offs_dk[None, :], W0, mask=mask_dk[None, :])
    tl.store(W_ptr + (t_base + 16 + offs16[:, None]) * Dk + offs_dk[None, :], W1, mask=mask_dk[None, :])


@triton.jit
def _wy_recurrence_fwd_kernel(
    q_ptr, k_ptr, U_ptr, W_ptr, Gamma_ptr,
    out_ptr, S_hist_ptr,
    N_chunks,
    Dk: tl.constexpr,
    Dv: tl.constexpr,
    BDk: tl.constexpr,
    BDv: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """
    Stage B Forward: single-pass inter-chunk recurrence keeping state S (BDv, BDk)
    resident in registers across all N chunks, computing intra-chunk attention in SRAM.
    """
    pid_bh = tl.program_id(0)

    offs_c = tl.arange(0, 32)
    offs_dk = tl.arange(0, BDk)
    offs_dv = tl.arange(0, BDv)
    mask_dk = offs_dk < Dk
    mask_dv = offs_dv < Dv
    mask_s = mask_dv[:, None] & mask_dk[None, :]
    tril_incl = offs_c[:, None] >= offs_c[None, :]

    S = tl.zeros((BDv, BDk), dtype=tl.float32)

    for n in range(N_chunks):
        chunk_id = pid_bh * N_chunks + n
        t_base = chunk_id * 32

        # Checkpoint S_n for exact backward
        s_ptrs = S_hist_ptr + chunk_id * (Dv * Dk) + offs_dv[:, None] * Dk + offs_dk[None, :]
        tl.store(s_ptrs, S, mask=mask_s)

        Q = tl.load(q_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        K = tl.load(k_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        U = tl.load(U_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)
        W = tl.load(W_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        Gamma = tl.load(Gamma_ptr + t_base + offs_c).to(tl.float32)

        # delta = U - W @ S^T
        delta = U - tl.dot(W, tl.trans(S), input_precision=DOT_PREC)

        exp_G = tl.exp(Gamma)
        Q_dec = Q * exp_G[:, None]

        # On-the-fly intra-chunk causal kernel in SRAM
        dec_incl = tl.where(tril_incl, tl.exp(tl.minimum(Gamma[:, None] - Gamma[None, :], 0.0)), 0.0)
        M = dec_incl * tl.dot(Q, tl.trans(K), input_precision=DOT_PREC)

        O = tl.dot(Q_dec, tl.trans(S), input_precision=DOT_PREC) + tl.dot(M, delta, input_precision=DOT_PREC)
        tl.store(out_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], O, mask=mask_dv[None, :])

        # Inter-chunk state update
        G_end = tl.load(Gamma_ptr + t_base + 31).to(tl.float32)
        K_end = K * tl.exp(tl.minimum(G_end - Gamma, 0.0))[:, None]
        S = tl.exp(G_end) * S + tl.dot(tl.trans(delta), K_end, input_precision=DOT_PREC)


@triton.jit
def _wy_recurrence_bwd_kernel(
    q_ptr, k_ptr, U_ptr, W_ptr, Gamma_ptr, S_hist_ptr, d_out_ptr,
    dQ_ptr, dK_rec_ptr, dU_ptr, dW_ptr, dGamma_rec_ptr,
    N_chunks,
    Dk: tl.constexpr,
    Dv: tl.constexpr,
    BDk: tl.constexpr,
    BDv: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """
    Stage C Backward: reverse inter-chunk scan with dS resident in registers.
    Recomputes delta and M in SRAM from checkpointed S_hist.
    """
    pid_bh = tl.program_id(0)

    offs_c = tl.arange(0, 32)
    offs_dk = tl.arange(0, BDk)
    offs_dv = tl.arange(0, BDv)
    mask_dk = offs_dk < Dk
    mask_dv = offs_dv < Dv
    mask_s = mask_dv[:, None] & mask_dk[None, :]
    tril_incl = offs_c[:, None] >= offs_c[None, :]

    dS = tl.zeros((BDv, BDk), dtype=tl.float32)

    for rev_n in range(N_chunks):
        n = N_chunks - 1 - rev_n
        chunk_id = pid_bh * N_chunks + n
        t_base = chunk_id * 32

        S = tl.load(S_hist_ptr + chunk_id * (Dv * Dk) + offs_dv[:, None] * Dk + offs_dk[None, :], mask=mask_s, other=0.0).to(tl.float32)
        Q = tl.load(q_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        K = tl.load(k_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        U = tl.load(U_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)
        W = tl.load(W_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
        Gamma = tl.load(Gamma_ptr + t_base + offs_c).to(tl.float32)
        dO = tl.load(d_out_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)

        # Recompute chunk intermediates
        delta = U - tl.dot(W, tl.trans(S), input_precision=DOT_PREC)
        exp_G = tl.exp(Gamma)
        Q_dec = Q * exp_G[:, None]
        dec_incl = tl.where(tril_incl, tl.exp(tl.minimum(Gamma[:, None] - Gamma[None, :], 0.0)), 0.0)
        M = dec_incl * tl.dot(Q, tl.trans(K), input_precision=DOT_PREC)

        G_end = tl.load(Gamma_ptr + t_base + 31).to(tl.float32)
        exp_G_end = tl.exp(G_end)
        w_k = tl.exp(tl.minimum(G_end - Gamma, 0.0))
        K_end = K * w_k[:, None]

        # 6) S_next = exp(G_end) * S + delta^T @ K_end
        dS_prev = exp_G_end * dS
        dG_end = exp_G_end * tl.sum(dS * S)
        d_delta = tl.dot(K_end, tl.trans(dS), input_precision=DOT_PREC)
        dK_end = tl.dot(delta, dS, input_precision=DOT_PREC)

        # 5) K_end = diag(exp(G_end - Gamma)) K
        dK = dK_end * w_k[:, None]
        pk = tl.sum(dK_end * K_end, axis=1)
        dGamma = -pk
        dG_end += tl.sum(pk)

        # 4) O = Q_dec @ S^T + M @ delta
        dQ_dec = tl.dot(dO, S, input_precision=DOT_PREC)
        dS_prev += tl.dot(tl.trans(dO), Q_dec, input_precision=DOT_PREC)
        dM = tl.dot(dO, tl.trans(delta), input_precision=DOT_PREC)
        d_delta += tl.dot(tl.trans(M), dO, input_precision=DOT_PREC)

        # 3) M = dec_incl * (Q @ K^T)
        dZ = dM * dec_incl
        dQ = tl.dot(dZ, K, input_precision=DOT_PREC)
        dK += tl.dot(tl.trans(dZ), Q, input_precision=DOT_PREC)
        PM = dM * M
        dGamma += tl.sum(PM, axis=1) - tl.sum(PM, axis=0)

        # 2) Q_dec = exp(Gamma) * Q
        dQ += dQ_dec * exp_G[:, None]
        dGamma += tl.sum(dQ_dec * Q_dec, axis=1)

        # Add dG_end to position 31 of dGamma
        dGamma = tl.where(offs_c == 31, dGamma + dG_end, dGamma)

        # 1) delta = U - W @ S^T
        dU = d_delta
        dW = -tl.dot(d_delta, S, input_precision=DOT_PREC)
        dS_prev -= tl.dot(tl.trans(d_delta), W, input_precision=DOT_PREC)

        # Store chunk gradients
        tl.store(dQ_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], dQ, mask=mask_dk[None, :])
        tl.store(dK_rec_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], dK, mask=mask_dk[None, :])
        tl.store(dU_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], dU, mask=mask_dv[None, :])
        tl.store(dW_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], dW, mask=mask_dk[None, :])
        tl.store(dGamma_rec_ptr + t_base + offs_c, dGamma)

        dS = dS_prev


@triton.jit
def _wy_prep_bwd_kernel(
    k_ptr, v_ptr, beta_ptr, Gamma_ptr, Twy_ptr, U_ptr, W_ptr,
    dU_ptr, dW_ptr, dK_rec_ptr, dGamma_rec_ptr,
    dK_out_ptr, dV_out_ptr, dBeta_out_ptr, dLogG_out_ptr,
    N_chunks,
    Dk: tl.constexpr,
    Dv: tl.constexpr,
    BDk: tl.constexpr,
    BDv: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """
    Stage D Backward: parallel per-chunk analytical backward through WY inverse T = (I+A)^{-1}
    using the exact identity dA = -tril_strict(dRv @ U^T + dRk @ W^T).
    """
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)
    chunk_id = pid_bh * N_chunks + pid_n
    t_base = chunk_id * 32

    offs_c = tl.arange(0, 32)
    offs_dk = tl.arange(0, BDk)
    offs_dv = tl.arange(0, BDv)
    mask_dk = offs_dk < Dk
    mask_dv = offs_dv < Dv

    K = tl.load(k_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
    V = tl.load(v_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + t_base + offs_c).to(tl.float32)
    Gamma = tl.load(Gamma_ptr + t_base + offs_c).to(tl.float32)
    exp_G = tl.exp(Gamma)

    Twy = tl.load(Twy_ptr + chunk_id * 1024 + offs_c[:, None] * 32 + offs_c[None, :]).to(tl.float32)
    U = tl.load(U_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)
    W = tl.load(W_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)

    dU = tl.load(dU_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], mask=mask_dv[None, :], other=0.0).to(tl.float32)
    dW = tl.load(dW_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
    dK = tl.load(dK_rec_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], mask=mask_dk[None, :], other=0.0).to(tl.float32)
    dGamma = tl.load(dGamma_rec_ptr + t_base + offs_c).to(tl.float32)

    # 1) U = Twy @ Rv, W = Twy @ Rk
    Twy_T = tl.trans(Twy)
    dRv = tl.dot(Twy_T, dU, input_precision=DOT_PREC)
    dRk = tl.dot(Twy_T, dW, input_precision=DOT_PREC)

    tril_strict = offs_c[:, None] > offs_c[None, :]
    dA_full = -(tl.dot(dRv, tl.trans(U), input_precision=DOT_PREC) + tl.dot(dRk, tl.trans(W), input_precision=DOT_PREC))
    dA = tl.where(tril_strict, dA_full, 0.0)

    # 2) Rv = beta * V, Rk = beta * exp(Gamma) * K
    dV = beta[:, None] * dRv
    dBeta = tl.sum(dRv * V, axis=1) + exp_G * tl.sum(dRk * K, axis=1)
    be = beta * exp_G
    dK += be[:, None] * dRk
    dGamma += be * tl.sum(dRk * K, axis=1)

    # 3) A[r, j] = 1_{r>j} * beta[r] * exp(Gamma[r] - Gamma[j]) * (K_r . K_j)
    dec_strict = tl.where(tril_strict, tl.exp(tl.minimum(Gamma[:, None] - Gamma[None, :], 0.0)), 0.0)
    kk = tl.dot(K, tl.trans(K), input_precision=DOT_PREC)
    P_Ab = dA * dec_strict * kk
    dBeta += tl.sum(P_Ab, axis=1)
    P_A = beta[:, None] * P_Ab
    dGamma += tl.sum(P_A, axis=1) - tl.sum(P_A, axis=0)

    E = dA * (beta[:, None] * dec_strict)
    dK += tl.dot(E + tl.trans(E), K, input_precision=DOT_PREC)

    # 4) Reverse suffix sum of dGamma -> dLogG
    dLogG = tl.sum(tl.where(offs_c[:, None] >= offs_c[None, :], dGamma[:, None], 0.0), axis=0)

    tl.store(dK_out_ptr + (t_base + offs_c[:, None]) * Dk + offs_dk[None, :], dK, mask=mask_dk[None, :])
    tl.store(dV_out_ptr + (t_base + offs_c[:, None]) * Dv + offs_dv[None, :], dV, mask=mask_dv[None, :])
    tl.store(dBeta_out_ptr + t_base + offs_c, dBeta)
    tl.store(dLogG_out_ptr + t_base + offs_c, dLogG)


class _TritonChunkwiseHouseholderWYFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        log_g: torch.Tensor,
        dot_prec: str = "tf32",
    ):
        B, H, T, Dk = q.shape
        Dv = v.size(-1)
        orig_dtype = q.dtype
        C = 32
        pad = (C - (T % C)) % C

        if pad > 0:
            q_p = F.pad(q, (0, 0, 0, pad)).contiguous()
            k_p = F.pad(k, (0, 0, 0, pad)).contiguous()
            v_p = F.pad(v, (0, 0, 0, pad)).contiguous()
            b_p = F.pad(beta, (0, pad), value=0.0).contiguous()
            lg_p = F.pad(log_g, (0, pad), value=0.0).contiguous()
        else:
            q_p = q.contiguous()
            k_p = k.contiguous()
            v_p = v.contiguous()
            b_p = beta.contiguous()
            lg_p = log_g.contiguous()

        T_pad = q_p.size(2)
        N = T_pad // C
        BH = B * H
        BDk = max(16, triton.next_power_of_2(Dk))
        BDv = max(16, triton.next_power_of_2(Dv))
        assert BDk <= 64 and BDv <= 64, f"head_dim > 64 not supported yet (got Dk={Dk}, Dv={Dv})"

        U = torch.empty((BH, T_pad, Dv), device=q.device, dtype=torch.float32)
        W = torch.empty((BH, T_pad, Dk), device=q.device, dtype=torch.float32)
        Twy = torch.empty((BH, N, C, C), device=q.device, dtype=torch.float32)
        Gamma = torch.empty((BH, T_pad), device=q.device, dtype=torch.float32)
        out_p = torch.empty((BH, T_pad, Dv), device=q.device, dtype=orig_dtype)
        S_hist = torch.empty((BH, N, Dv, Dk), device=q.device, dtype=torch.float32)

        _wy_prep_fwd_kernel[(BH, N)](
            k_p, v_p, b_p, lg_p,
            U, W, Twy, Gamma,
            N,
            Dk=Dk, Dv=Dv, BDk=BDk, BDv=BDv, DOT_PREC=dot_prec,
            num_warps=4,
        )

        _wy_recurrence_fwd_kernel[(BH,)](
            q_p, k_p, U, W, Gamma,
            out_p, S_hist,
            N,
            Dk=Dk, Dv=Dv, BDk=BDk, BDv=BDv, DOT_PREC=dot_prec,
            num_warps=4,
        )

        ctx.save_for_backward(q_p, k_p, v_p, b_p, U, W, Twy, Gamma, S_hist)
        ctx.meta = (B, H, T, T_pad, N, Dk, Dv, BDk, BDv, dot_prec, orig_dtype)
        return out_p.view(B, H, T_pad, Dv)[:, :, :T, :]

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_p, k_p, v_p, b_p, U, W, Twy, Gamma, S_hist = ctx.saved_tensors
        B, H, T, T_pad, N, Dk, Dv, BDk, BDv, dot_prec, orig_dtype = ctx.meta
        BH = B * H
        pad = T_pad - T

        if pad > 0:
            d_out_p = F.pad(grad_out, (0, 0, 0, pad)).contiguous()
        else:
            d_out_p = grad_out.contiguous()

        dQ_p = torch.empty((BH, T_pad, Dk), device=q_p.device, dtype=orig_dtype)
        dK_rec = torch.empty((BH, T_pad, Dk), device=q_p.device, dtype=torch.float32)
        dU = torch.empty((BH, T_pad, Dv), device=q_p.device, dtype=torch.float32)
        dW = torch.empty((BH, T_pad, Dk), device=q_p.device, dtype=torch.float32)
        dGamma_rec = torch.empty((BH, T_pad), device=q_p.device, dtype=torch.float32)

        _wy_recurrence_bwd_kernel[(BH,)](
            q_p, k_p, U, W, Gamma, S_hist, d_out_p,
            dQ_p, dK_rec, dU, dW, dGamma_rec,
            N,
            Dk=Dk, Dv=Dv, BDk=BDk, BDv=BDv, DOT_PREC=dot_prec,
            num_warps=4,
        )

        dK_p = torch.empty((BH, T_pad, Dk), device=q_p.device, dtype=orig_dtype)
        dV_p = torch.empty((BH, T_pad, Dv), device=q_p.device, dtype=orig_dtype)
        dBeta_p = torch.empty((BH, T_pad), device=q_p.device, dtype=b_p.dtype)
        dLogG_p = torch.empty((BH, T_pad), device=q_p.device, dtype=b_p.dtype)

        _wy_prep_bwd_kernel[(BH, N)](
            k_p, v_p, b_p, Gamma, Twy, U, W,
            dU, dW, dK_rec, dGamma_rec,
            dK_p, dV_p, dBeta_p, dLogG_p,
            N,
            Dk=Dk, Dv=Dv, BDk=BDk, BDv=BDv, DOT_PREC=dot_prec,
            num_warps=4,
        )

        return (
            dQ_p.view(B, H, T_pad, Dk)[:, :, :T, :],
            dK_p.view(B, H, T_pad, Dk)[:, :, :T, :],
            dV_p.view(B, H, T_pad, Dv)[:, :, :T, :],
            dBeta_p.view(B, H, T_pad)[:, :, :T],
            dLogG_p.view(B, H, T_pad)[:, :, :T],
            None,
        )


def triton_chunkwise_householder_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    dot_prec: str = "tf32",
) -> torch.Tensor:
    """Fused Triton O(T) Chunkwise Associative Householder-WY operator."""
    return _TritonChunkwiseHouseholderWYFn.apply(q, k, v, beta, log_g, dot_prec)
