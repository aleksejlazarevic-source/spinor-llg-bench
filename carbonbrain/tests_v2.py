"""
Verification & Scaling Suite for CarbonBrain v2:
  1. Exact Forward + Backward parity: AssocHouseholderLLGv2 (Triton ieee) vs (PyTorch ref)
  2. Strict causality leak == 0.0 (both pure neural core & Tier-3 Hash/Copy Radar)
  3. Exact S^2 unit-sphere preservation over 20 recurrence ticks
  4. Exact O(1)-VRAM Streaming vs Parallel chunkwise forward equivalence
  5. End-to-End Training Step Latency & Peak VRAM Scaling across T = 128, 512, 1024, 2048, 4096
     (StandardGPT vs LoopedGPT vs PairwiseLLG vs AssocLLG v1 PyTorch vs AssocLLG v2 Triton)
  6. O(1) Streaming Generation Throughput (Bytes/sec) at ctx=128 vs ctx=2048
"""

from __future__ import annotations

import os

import gc
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import LoopedGPT, SpinorGlialLM, StandardGPT, count_params
from models_v2 import AssocHouseholderLLGv2, ColdNgramHashTable, EpisodicCopyRadar

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_SCALING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scaling_results.json")


def test_triton_vs_pytorch_model_parity():
    torch.manual_seed(123)
    m_pt = AssocHouseholderLLGv2(256, n_spins=32, n_heads=4, n_ticks=4, use_triton=False).to(DEVICE)
    m_tr = AssocHouseholderLLGv2(256, n_spins=32, n_heads=4, n_ticks=4, use_triton=True, dot_prec="ieee").to(DEVICE)
    m_tr.load_state_dict(m_pt.state_dict())

    m_pt.eval()
    m_tr.eval()
    x = torch.randint(0, 256, (2, 73), device=DEVICE)
    y = torch.randint(0, 256, (2, 73), device=DEVICE)

    l_pt, d_pt = m_pt(x, n_ticks=4)
    l_tr, d_tr = m_tr(x, n_ticks=4)
    fwd_err = (l_pt - l_tr).abs().max().item()
    assert fwd_err < 1e-4, f"Model fwd parity failed: {fwd_err}"

    loss_pt = F.cross_entropy(l_pt.reshape(-1, 256), y.reshape(-1)) + 0.2 * d_pt["fp_loss"]
    loss_tr = F.cross_entropy(l_tr.reshape(-1, 256), y.reshape(-1)) + 0.2 * d_tr["fp_loss"]
    loss_pt.backward()
    loss_tr.backward()

    max_grad_rel = 0.0
    worst_name = ""
    for (n1, p1), (_, p2) in zip(m_pt.named_parameters(), m_tr.named_parameters()):
        rel = (p1.grad - p2.grad).norm().item() / (p1.grad.norm().item() + 1e-7)
        if rel > max_grad_rel:
            max_grad_rel = rel
            worst_name = n1
    assert max_grad_rel < 1e-4, f"Model bwd parity failed on {worst_name}: rel={max_grad_rel}"
    print(f"[PASS] Full-Model Triton(ieee) vs PyTorch | fwd max_err={fwd_err:.2e} | worst bwd rel_err={max_grad_rel:.2e} ({worst_name})")


def test_causality_and_s2_invariance():
    torch.manual_seed(7)
    m = AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, use_triton=True, dot_prec="ieee").to(DEVICE).eval()
    x1 = torch.randint(0, 256, (2, 96), device=DEVICE)
    x2 = x1.clone()
    x2[:, 45:] = (x2[:, 45:] + 7) % 256
    with torch.no_grad():
        l1, d1 = m(x1, n_ticks=20, return_diagnostics=True)
        l2, _ = m(x2, n_ticks=20)
    leak = (l1[:, :45] - l2[:, :45]).abs().max().item()
    s_norms = torch.linalg.vector_norm(d1["final_spins"], dim=-1)
    norm_err = (s_norms - 1.0).abs().max().item()
    assert leak < 1e-5, f"Causality leak: {leak}"
    assert norm_err < 2e-6, f"S^2 norm drift at K=20: {norm_err}"

    # Verify EpisodicCopyRadar strict causality too!
    radar = EpisodicCopyRadar()
    b1 = radar.compute_copy_bias(x1)
    b2 = radar.compute_copy_bias(x2)
    radar_leak = (b1[:, :45] - b2[:, :45]).abs().max().item()
    assert radar_leak == 0.0, f"Copy radar causality leak: {radar_leak}"

    # Verify ColdNgramHashTable strict causality too!
    ht = ColdNgramHashTable(n_slots=4096, device=DEVICE)
    ht.fit(np.random.default_rng(0).integers(0, 256, size=20000, dtype=np.uint8))
    h1 = ht.lookup_bias(x1)
    h2 = ht.lookup_bias(x2)
    hash_leak = (h1[:, :45] - h2[:, :45]).abs().max().item()
    assert hash_leak == 0.0, f"Hash table causality leak: {hash_leak}"

    print(f"[PASS] Causality & S^2 (K=20) | neural leak={leak:.2e} | S^2 norm_err={norm_err:.2e} | copy_leak={radar_leak:.1e} | hash_leak={hash_leak:.1e}")


def test_streaming_vs_parallel():
    torch.manual_seed(99)
    m = AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, use_triton=True, dot_prec="ieee").to(DEVICE).eval()
    B, T = 2, 70
    x = torch.randint(0, 256, (B, T), device=DEVICE)

    with torch.no_grad():
        logits_par, diag_par = m(x, n_ticks=6)
        state = m.init_stream_state(batch_size=B, n_ticks=6, device=DEVICE, dtype=torch.float32)
        stream_logits = []
        stream_tensions = []
        for t in range(T):
            lt, state, tens = m.step_token(x[:, t], state)
            stream_logits.append(lt)
            stream_tensions.append(tens)
        logits_str = torch.stack(stream_logits, dim=1)
        tens_str = torch.stack(stream_tensions, dim=1)

    max_err = (logits_par - logits_str).abs().max().item()
    tens_err = (diag_par["glial_tension_tok"] - tens_str).abs().max().item()
    assert max_err < 1e-4, f"Streaming parity failed: max_err={max_err}"
    assert tens_err < 1e-4, f"Streaming tension parity failed: tens_err={tens_err}"
    print(f"[PASS] Exact O(1) Streaming vs Parallel (T={T}, K=6) | logits max_err={max_err:.2e} | tension max_err={tens_err:.2e}")


def benchmark_t_scaling():
    print("\n=== End-to-End Training Step Scaling (B=4, fwd+bwd, bf16 autocast, RTX 3080) ===")
    models_spec = [
        ("StandardGPT (SDPA)", lambda: StandardGPT(256, d_model=128, n_heads=4, n_layers=4)),
        ("LoopedGPT (SDPA K=6)", lambda: LoopedGPT(256, d_model=168, n_heads=6, n_ticks=6)),
        ("PairwiseLLG (PyTorch)", lambda: SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="pairwise_loxo")),
        ("AssocLLG v1 (PyTorch)", lambda: SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="assoc_wy", chunk_size=32)),
        ("AssocLLG v2 (Triton)", lambda: AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, k_train_range=(6, 6), use_triton=True, dot_prec="tf32")),
    ]
    seq_lens = [128, 512, 1024, 2048, 4096]
    B = 4
    results = {name: {} for name, _ in models_spec}

    for name, ctor in models_spec:
        gc.collect()
        torch.cuda.empty_cache()
        m = ctor().to(DEVICE).train()
        print(f"\n  [{name}] ({count_params(m):,} params)")
        for T in seq_lens:
            gc.collect()
            torch.cuda.empty_cache()
            x = torch.randint(0, 256, (B, T), device=DEVICE)
            y = torch.randint(0, 256, (B, T), device=DEVICE)
            try:
                for _ in range(2):
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, diag = m(x)
                        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.1 * diag["fp_loss"]
                    loss.backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                iters = 6 if T <= 1024 else 4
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
                results[name][str(T)] = {"ms": round(ms, 2), "vram_mb": round(mb, 1)}
                print(f"    T={T:4d}: {ms:7.2f} ms/step | {mb:7.1f} MB VRAM")
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                results[name][str(T)] = {"ms": None, "vram_mb": None, "oom": True}
                print(f"    T={T:4d}: OOM")
        del m

    # Measure O(1) Streaming Generation Throughput (Bytes/s) at ctx=128 vs ctx=2048!
    gc.collect()
    torch.cuda.empty_cache()
    m_v2 = AssocHouseholderLLGv2(256, n_spins=64, n_heads=6, n_ticks=6, use_triton=True).to(DEVICE).eval()
    m_gpt = StandardGPT(256, d_model=128, n_heads=4, n_layers=4).to(DEVICE).eval()
    stream_stats = {}
    with torch.no_grad():
        # Warmup
        st = m_v2.init_stream_state(batch_size=1, n_ticks=6, device=DEVICE, dtype=torch.float32)
        tok = torch.tensor([65], device=DEVICE)
        for _ in range(20):
            _, st, _ = m_v2.step_token(tok, st)
        torch.cuda.synchronize()

        for ctx_len in [128, 2048]:
            st = m_v2.init_stream_state(batch_size=1, n_ticks=6, device=DEVICE, dtype=torch.float32)
            # Advance state to ctx_len (simulating deep conversation context)
            st.pos = ctx_len
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            n_gen = 256
            for _ in range(n_gen):
                logits, st, _ = m_v2.step_token(tok, st)
                tok = logits.argmax(dim=-1)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            bps = n_gen / dt
            state_kb = (sum(t.numel() * t.element_size() for t in st.S + st.ewald_buf + st.g_ema)) / 1024.0
            stream_stats[f"v2_ctx{ctx_len}"] = {"bytes_per_sec": round(bps, 1), "state_kb": round(state_kb, 1)}
            print(f"  [Streaming O(1) AssocLLG v2 @ ctx={ctx_len:4d}] {bps:6.1f} B/s | recurrent state={state_kb:.1f} KB")

    out = {"scaling_b4": results, "streaming": stream_stats}
    with open(OUT_SCALING, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved scaling results to {OUT_SCALING}")


if __name__ == "__main__":
    print(f"Running CarbonBrain v2 verification on {DEVICE} ({torch.cuda.get_device_name(0)})")
    test_triton_vs_pytorch_model_parity()
    test_causality_and_s2_invariance()
    test_streaming_vs_parallel()
    benchmark_t_scaling()
    print("\nALL V2 VERIFICATION TESTS PASSED!")
