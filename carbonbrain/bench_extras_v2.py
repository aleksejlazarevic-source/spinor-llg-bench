"""
Targeted Deep-Dive Probes for CarbonBrain v2:
  1. Long-Context Wall-Clock Crossover (B=2, T=1024 -> 8192):
     Fused Triton AssocHouseholderLLGv2 vs Flash/SDPA LoopedGPT & StandardGPT
  2. CUDA-Graphed O(1) Streaming Generation Throughput (Bytes/sec) at ctx=128 vs ctx=4096
  3. Exact Same-Batch W8A8 INT8 & Q1.15 Quantization Delta +
     Upgraded Longest-Match Episodic Copy Radar (orders 4, 6, 8, 12) on Passkey@512 & @1024
"""

from __future__ import annotations

import os

import copy
import gc
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import LoopedGPT, StandardGPT
from models_v2 import AssocHouseholderLLGv2, ColdNgramHashTable

DEVICE = torch.device("cuda")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "war_and_peace.txt")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "extras_v2_results.json")


def probe_long_context_crossover():
    print("=== Probe 1: Long-Context Crossover (B=2, T=1024 -> 8192, fwd+bwd bf16) ===")
    specs = [
        ("StandardGPT (SDPA)", lambda: StandardGPT(256, d_model=128, n_heads=4, n_layers=4)),
        ("LoopedGPT (SDPA K=6)", lambda: LoopedGPT(256, d_model=168, n_heads=6, n_ticks=6)),
        ("AssocLLG v2 (Triton)", lambda: AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, k_train_range=(6, 6), use_triton=True, dot_prec="tf32")),
    ]
    res = {n: {} for n, _ in specs}
    for name, ctor in specs:
        gc.collect()
        torch.cuda.empty_cache()
        m = ctor().to(DEVICE).train()
        print(f"  [{name}]")
        for T in [1024, 2048, 4096, 8192]:
            gc.collect()
            torch.cuda.empty_cache()
            x = torch.randint(0, 256, (2, T), device=DEVICE)
            y = torch.randint(0, 256, (2, T), device=DEVICE)
            try:
                for _ in range(2):
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, diag = m(x)
                        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.1 * diag["fp_loss"]
                    loss.backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                iters = 5
                t0 = time.perf_counter()
                for _ in range(iters):
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, diag = m(x)
                        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.1 * diag["fp_loss"]
                    loss.backward()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                res[name][str(T)] = {"ms": round(ms, 2), "vram_mb": round(mb, 1)}
                print(f"    T={T:4d}: {ms:7.2f} ms/step | {mb:7.1f} MB VRAM")
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res[name][str(T)] = {"ms": None, "vram_mb": None, "oom": True}
                print(f"    T={T:4d}: OOM")
        del m
    return res


@torch.no_grad()
def probe_cudagraph_streaming():
    print("\n=== Probe 2: CUDA-Graphed O(1) Streaming Generation Throughput ===")
    gc.collect()
    torch.cuda.empty_cache()
    m = AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, use_triton=True).to(DEVICE).eval()

    # Build a static-buffer CUDA Graph for exact O(1) token step!
    K = 6
    H = m.core.nonlocal_op.n_heads
    Dh = m.core.nonlocal_op.head_dim
    M = m.n_spins
    D = m.d_model
    k_buf = m.core.ewald_kernel - 1

    tok_buf = torch.zeros((1,), dtype=torch.long, device=DEVICE)
    pos_buf = torch.zeros((1,), dtype=torch.float32, device=DEVICE)
    S_buf = [torch.zeros((1, H, Dh, Dh), dtype=torch.float32, device=DEVICE) for _ in range(K)]
    E_buf = [torch.zeros((1, k_buf, D), dtype=torch.float32, device=DEVICE) for _ in range(K)]
    G_buf = [torch.zeros((1, M), dtype=torch.float32, device=DEVICE) for _ in range(K)]
    out_logits = torch.zeros((1, 256), dtype=torch.float32, device=DEVICE)

    w_dw = m.core.ewald_local.dw_conv.weight.squeeze(1).transpose(0, 1).unsqueeze(0).contiguous()
    j_ext = (0.5 + F.softplus(m.core.j_ext_raw)).squeeze(0).squeeze(0).unsqueeze(0).contiguous()
    g_decay = torch.sigmoid(m.core.glial_decay_logit).clamp(0.4, 0.992).contiguous()
    eta_g = (0.5 * torch.sigmoid(m.core.glial_eta_logit)).view(1, M).contiguous()
    alpha_base = (0.4 + F.softplus(m.core.alpha_base_raw)).squeeze(0).squeeze(0).unsqueeze(0).contiguous()
    gam = m.core.gamma_prec.squeeze(0).squeeze(0).unsqueeze(0).contiguous()
    omega = m.core.nonlocal_op.omega.contiguous()
    dt = m.core.dt
    inv_hmax2 = 1.0 / (m.core.h_max ** 2)

    def _step_inplace():
        s_ext = F.normalize(m.tok_emb(tok_buf).view(1, M, 3), dim=-1, eps=1e-6)
        s = s_ext
        g_state = torch.zeros((1, M), dtype=torch.float32, device=DEVICE)
        angles = pos_buf * omega
        cos = torch.cos(angles)[None, None, :]
        sin = torch.sin(angles)[None, None, :]

        for k in range(K):
            s_flat = s.reshape(1, D)
            # Ewald
            win = torch.cat([E_buf[k], s_flat.unsqueeze(1)], dim=1)
            E_buf[k].copy_(win[:, 1:, :])
            h_local = m.core.ewald_local.mix((win * w_dw).sum(dim=1))

            # Householder-WY
            q, kk, v = m.core.nonlocal_op.qkv(s_flat).chunk(3, dim=-1)
            q = F.normalize(q.view(1, H, Dh), dim=-1, eps=1e-6)
            kk = F.normalize(kk.view(1, H, Dh), dim=-1, eps=1e-6)
            v = v.view(1, H, Dh)
            q = torch.stack((q[..., 0::2] * cos - q[..., 1::2] * sin, q[..., 0::2] * sin + q[..., 1::2] * cos), dim=-1).flatten(-2)
            kk = torch.stack((kk[..., 0::2] * cos - kk[..., 1::2] * sin, kk[..., 0::2] * sin + kk[..., 1::2] * cos), dim=-1).flatten(-2)
            bg = m.core.nonlocal_op.bg_proj(s_flat)
            beta = (2.0 * torch.sigmoid(bg[:, :H]))[:, :, None]
            g_dec = torch.exp(-F.softplus(bg[:, H:]))[:, :, None, None]

            S_dec = g_dec * S_buf[k]
            sk = torch.matmul(S_dec, kk.unsqueeze(-1)).squeeze(-1)
            delta = beta * (v - sk)
            S_buf[k].copy_(S_dec + torch.matmul(delta.unsqueeze(-1), kk.unsqueeze(-2)))
            o = torch.matmul(S_buf[k], q.unsqueeze(-1)).squeeze(-1)
            h_nonlocal = m.core.nonlocal_op.out_proj(o.reshape(1, D))

            # Anisotropy
            h_aniso = m.core.aniso_out(torch.tanh(m.core.aniso_u(s_flat)) * m.core.aniso_v(s_flat))

            h_loc_3 = h_local.view(1, M, 3)
            h_nl_3 = h_nonlocal.view(1, M, 3)
            h_aniso_3 = h_aniso.view(1, M, 3)
            h_neural = j_ext * s_ext + h_loc_3 + h_nl_3 + h_aniso_3

            # Glial frustration
            frust, _ = m.core._compute_frustration(s, h_loc_3, h_nl_3, h_aniso_3, h_neural)
            G_buf[k].copy_(g_decay * G_buf[k] + (1.0 - g_decay) * frust)
            g_state = (1.0 - eta_g) * g_state + eta_g * G_buf[k]

            h_eff = h_neural + m.core.glial_to_h(g_state).view(1, M, 3)
            alpha_eff = alpha_base * (0.5 + torch.sigmoid(m.core.glial_to_alpha(g_state)).unsqueeze(-1))

            # Strang-Split Cayley LLG
            h_t = h_eff * torch.rsqrt(1.0 + (h_eff * h_eff).sum(dim=-1, keepdim=True) * inv_hmax2)
            vp = (0.25 * dt) * gam * h_t
            c1 = torch.cross(vp, s, dim=-1)
            s1 = s + (2.0 / (1.0 + (vp * vp).sum(dim=-1, keepdim=True))) * (c1 + torch.cross(vp, c1, dim=-1))
            vd = (0.5 * dt) * alpha_eff * torch.cross(s1, h_t, dim=-1)
            c2 = torch.cross(vd, s1, dim=-1)
            s2 = s1 + (2.0 / (1.0 + (vd * vd).sum(dim=-1, keepdim=True))) * (c2 + torch.cross(vd, c2, dim=-1))
            c3 = torch.cross(vp, s2, dim=-1)
            s = s2 + (2.0 / (1.0 + (vp * vp).sum(dim=-1, keepdim=True))) * (c3 + torch.cross(vp, c3, dim=-1))

        out_logits.copy_(m.readout(s.reshape(1, D)))
        pos_buf.add_(1.0)
        tok_buf.copy_(out_logits.argmax(dim=-1))

    # Warmup & verify exact parity vs step_token before capturing!
    s_stream = torch.cuda.Stream()
    s_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_stream):
        for _ in range(5):
            _step_inplace()
    torch.cuda.current_stream().wait_stream(s_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _step_inplace()

    # Verify exact parity after resetting buffers
    st_ref = m.init_stream_state(batch_size=1, n_ticks=K, device=DEVICE, dtype=torch.float32)
    for k in range(K):
        S_buf[k].zero_(); E_buf[k].zero_(); G_buf[k].zero_()
    pos_buf.zero_()
    tok_buf.fill_(80)
    ref_tok = torch.tensor([80], dtype=torch.long, device=DEVICE)
    for _ in range(16):
        l_ref, st_ref, _ = m.step_token(ref_tok, st_ref)
        ref_tok = l_ref.argmax(dim=-1)
        graph.replay()
    torch.cuda.synchronize()
    cg_err = (l_ref - out_logits).abs().max().item()
    assert cg_err < 1e-5, f"CUDA Graph parity failed: {cg_err}"

    stats = {}
    for ctx_len in [128, 4096]:
        pos_buf.fill_(float(ctx_len))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_gen = 1000
        for _ in range(n_gen):
            graph.replay()
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        bps = n_gen / dt_s
        state_kb = sum(t.numel() * t.element_size() for t in S_buf + E_buf + G_buf) / 1024.0
        stats[f"ctx_{ctx_len}"] = {"bytes_per_sec": round(bps, 1), "ms_per_byte": round(dt_s * 1000 / n_gen, 3), "state_kb": round(state_kb, 1)}
        print(f"  [CUDA-Graph O(1) @ ctx={ctx_len:4d}] {bps:7.1f} B/s ({dt_s*1000/n_gen:.3f} ms/byte) | state={state_kb:.1f} KB | parity_err={cg_err:.2e}")
    return stats


def probe_longest_match_copy_radar():
    print("\n=== Probe 3: Longest-Match Episodic Copy Radar (orders 4,6,8,12) on Passkey & Same-Batch Quant ===")
    with open(DATA_PATH, "rb") as f:
        raw = f.read()
    s_idx = raw.find(b"CHAPTER I")
    e_idx = raw.find(b"*** END OF THE PROJECT GUTENBERG EBOOK")
    raw = raw[s_idx:e_idx]
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    data = torch.from_numpy(arr).to(torch.long)
    n = len(data)
    train_data = data[: int(0.90 * n)]
    val_data = data[int(0.90 * n) : int(0.95 * n)]
    test_data = data[int(0.95 * n) :]

    # Quick 600-step AssocHouseholderLLGv2 train to check exact same-batch W8A8/Q1.15 & Upgraded Copy Radar
    torch.manual_seed(42)
    m = AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, k_train_range=(4, 8), rho_target=0.78, use_triton=True).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(2026)
    m.train()
    for step in range(800):
        hi = len(train_data) - 129
        ix = torch.randint(0, hi, (32,), generator=gen)
        chunk = train_data[ix[:, None] + torch.arange(129)[None, :]].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, diag = m(chunk[:, :-1], compute_contraction=(step % 2 == 0))
            loss = F.cross_entropy(logits.reshape(-1, 256), chunk[:, 1:].reshape(-1)) + 0.20 * diag["fp_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    # Exact same-batch quantization check!
    m.eval()
    eval_gen = torch.Generator().manual_seed(1234)
    batches = []
    for _ in range(16):
        hi = len(val_data) - 129
        ix = torch.randint(0, hi, (16,), generator=eval_gen)
        ch = val_data[ix[:, None] + torch.arange(129)[None, :]].to(DEVICE)
        batches.append((ch[:, :-1], ch[:, 1:]))

    @torch.no_grad()
    def eval_fixed(mod):
        tot_nll, tot_n = 0.0, 0
        for xb, yb in batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = mod(xb)
            tot_nll += F.cross_entropy(lg.float().reshape(-1, 256), yb.reshape(-1), reduction="sum").item()
            tot_n += yb.numel()
        return (tot_nll / tot_n) / math.log(2.0)

    fp_bpb = eval_fixed(m)

    def fq(x, levels):
        sc = x.detach().abs().max().clamp(min=1e-8) / levels
        return torch.clamp(torch.round(x / sc), -levels, levels) * sc

    m_w8 = copy.deepcopy(m).eval()
    hooks = []
    with torch.no_grad():
        for mod in m_w8.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.copy_(fq(mod.weight, 127.0))
                hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (fq(inp[0], 127.0),)))
    w8_bpb = eval_fixed(m_w8)
    for h in hooks: h.remove()

    m_q15 = copy.deepcopy(m).eval()
    with torch.no_grad():
        for p in m_q15.parameters():
            p.copy_(fq(p, 32767.0))
    q15_bpb = eval_fixed(m_q15)

    # Compare against StandardGPT on the EXACT same 16 batches (800 steps)
    torch.manual_seed(42)
    gpt = StandardGPT(256, d_model=128, n_heads=4, n_layers=4).to(DEVICE)
    opt2 = torch.optim.AdamW(gpt.parameters(), lr=3e-3, weight_decay=0.01)
    gen2 = torch.Generator().manual_seed(2026)
    gpt.train()
    for _ in range(800):
        hi = len(train_data) - 129
        ix = torch.randint(0, hi, (32,), generator=gen2)
        chunk = train_data[ix[:, None] + torch.arange(129)[None, :]].to(DEVICE)
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = gpt(chunk[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), chunk[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
        opt2.step()
    gpt.eval()
    gpt_fp = eval_fixed(gpt)
    gpt_w8 = copy.deepcopy(gpt).eval()
    hooks2 = []
    with torch.no_grad():
        for mod in gpt_w8.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.copy_(fq(mod.weight, 127.0))
                hooks2.append(mod.register_forward_pre_hook(lambda _m, inp: (fq(inp[0], 127.0),)))
    gpt_w8_bpb = eval_fixed(gpt_w8)
    for h in hooks2: h.remove()
    gpt_q15 = copy.deepcopy(gpt).eval()
    with torch.no_grad():
        for p in gpt_q15.parameters():
            p.copy_(fq(p, 32767.0))
    gpt_q15_bpb = eval_fixed(gpt_q15)

    print(f"  [Exact Same-Batch Quant] AssocLLG v2: dW8A8={w8_bpb - fp_bpb:+.5f}, dQ15={q15_bpb - fp_bpb:+.6f}")
    print(f"  [Exact Same-Batch Quant] StandardGPT: dW8A8={gpt_w8_bpb - gpt_fp:+.5f}, dQ15={gpt_q15_bpb - gpt_fp:+.6f}")

    # Upgraded Longest-Match Suffix Copy Radar (orders 4, 6, 8, 12 using rolling 64-bit hash -> handles >7 bytes!)
    @torch.no_grad()
    def longest_match_copy_bias(idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        device = idx.device
        bias = torch.zeros((B, T, 256), device=device, dtype=torch.float32)
        arr_b = idx.detach().cpu().numpy().astype(np.uint8)
        # Progressive specificity weights: 4->0.4, 6->1.5, 8->4.0, 12->8.0
        for order, weight in [(4, 0.4), (6, 1.5), (8, 4.0), (12, 8.0)]:
            if T <= order:
                continue
            n_pos = T - order + 1
            seed = (0x9E3779B97F4A7C15 ^ ((order * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            h = np.full((B, n_pos), np.uint64(seed), dtype=np.uint64)
            prime = np.uint64(0x100000001B3)
            for k in range(order):
                h = (h ^ arr_b[:, k : k + n_pos].astype(np.uint64)) * prime
            keys = torch.from_numpy(h.view(np.int64)).to(device)
            match = (keys.unsqueeze(2) == keys.unsqueeze(1)) & torch.tril(
                torch.ones((n_pos, n_pos), device=device, dtype=torch.bool), diagonal=-1
            ).unsqueeze(0)
            pos_idx = torch.arange(n_pos, device=device, dtype=torch.float32)
            recency = torch.exp(-0.001 * (pos_idx[:, None] - pos_idx[None, :]).clamp(min=0.0))
            w_m = match.float() * recency.unsqueeze(0)
            cont = idx[:, order : order + n_pos - 1]
            votes = torch.zeros((B, n_pos, 256), device=device, dtype=torch.float32)
            votes.scatter_add_(2, cont.unsqueeze(1).expand(-1, n_pos, -1), w_m[:, :, :-1])
            tot = votes.sum(dim=-1, keepdim=True)
            prob = votes / (tot + 1e-6)
            bias[:, order - 1 :, :] += weight * (tot > 0).float() * prob
        return bias

    # Test on Passkey@512 and Passkey@1024 + Test 4x (512) BPB!
    rng = np.random.default_rng(2026)
    val_bytes = val_data.numpy().astype(np.uint8)
    alphabet = list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
    pk_res = {}
    for filler_len, tag in [(420, "pk_512"), (920, "pk_1024")]:
        c_pure, c_radar, tot = 0, 0, 0
        nll_pure, nll_radar = 0.0, 0.0
        for i in range(32):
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x)
            lg_f = lg.float()
            cb = longest_match_copy_bias(x)
            lg_r = lg_f + 1.25 * cb
            L = len(target)
            tgt = y[0, -L:]
            c_pure += (lg_f[0, -L:].argmax(-1) == tgt).sum().item()
            c_radar += (lg_r[0, -L:].argmax(-1) == tgt).sum().item()
            nll_pure += F.cross_entropy(lg_f[0, -L:], tgt, reduction="sum").item()
            nll_radar += F.cross_entropy(lg_r[0, -L:], tgt, reduction="sum").item()
            tot += L
        pk_res[tag] = {
            "pure_acc_pct": round(c_pure / tot * 100.0, 1),
            "radar_acc_pct": round(c_radar / tot * 100.0, 1),
            "pure_bpb": round((nll_pure / tot) / math.log(2.0), 3),
            "radar_bpb": round((nll_radar / tot) / math.log(2.0), 3),
        }
        print(f"  [Longest-Match Copy Radar {tag}] Pure: {pk_res[tag]['pure_acc_pct']}% ({pk_res[tag]['pure_bpb']} bpb) -> Radar(g_copy=1.25): {pk_res[tag]['radar_acc_pct']}% ({pk_res[tag]['radar_bpb']} bpb)")

    # Verify it ALSO helps (doesn't hurt!) real War & Peace Test 4x (512) BPB!
    t_gen = torch.Generator().manual_seed(1234)
    nll_p4, nll_r4, n4 = 0.0, 0.0, 0
    for _ in range(8):
        hi = len(test_data) - 513
        ix = torch.randint(0, hi, (8,), generator=t_gen)
        ch = test_data[ix[:, None] + torch.arange(513)[None, :]].to(DEVICE)
        xb, yb = ch[:, :-1], ch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(xb)
        lg_f = lg.float()
        cb = longest_match_copy_bias(xb)
        nll_p4 += F.cross_entropy(lg_f.reshape(-1, 256), yb.reshape(-1), reduction="sum").item()
        nll_r4 += F.cross_entropy((lg_f + 1.25 * cb).reshape(-1, 256), yb.reshape(-1), reduction="sum").item()
        n4 += yb.numel()
    bpb_p4 = (nll_p4 / n4) / math.log(2.0)
    bpb_r4 = (nll_r4 / n4) / math.log(2.0)
    print(f"  [Real War & Peace Test 4x (512)] Pure: {bpb_p4:.4f} bpb -> Longest-Match Radar(g=1.25): {bpb_r4:.4f} bpb (delta={bpb_r4-bpb_p4:+.4f})")

    return {
        "exact_same_batch_quant": {
            "AssocLLG_v2": {"dW8A8": round(w8_bpb - fp_bpb, 5), "dQ15": round(q15_bpb - fp_bpb, 6)},
            "StandardGPT": {"dW8A8": round(gpt_w8_bpb - gpt_fp, 5), "dQ15": round(gpt_q15_bpb - gpt_fp, 6)},
        },
        "longest_match_radar": {**pk_res, "test_4x_pure_bpb": round(bpb_p4, 4), "test_4x_radar_bpb": round(bpb_r4, 4)},
    }


def main():
    out = {
        "long_context_b2": probe_long_context_crossover(),
        "cudagraph_streaming": probe_cudagraph_streaming(),
        "quant_and_radar": probe_longest_match_copy_radar(),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved extras to {OUT_JSON}")


if __name__ == "__main__":
    main()
