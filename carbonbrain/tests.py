"""Unit tests verifying algebraic exactness, causality, S^2 invariance, and gradients."""

import torch
from models import (
    LoopedGPT,
    SpinorGlialLM,
    StandardGPT,
    causal_exp_ema,
    chunkwise_householder_wy,
    count_params,
    sequential_householder_reference,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_householder_wy_exactness():
    torch.manual_seed(0)
    B, H, T, Dk, Dv = 2, 4, 73, 16, 16  # non-multiple of chunk_size=32!
    q = torch.nn.functional.normalize(torch.randn(B, H, T, Dk, device=DEVICE), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, Dk, device=DEVICE), dim=-1)
    v = torch.randn(B, H, T, Dv, device=DEVICE)
    beta = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=DEVICE))
    log_g = -torch.nn.functional.softplus(torch.randn(B, H, T, device=DEVICE))

    out_chunk = chunkwise_householder_wy(q, k, v, beta, log_g, chunk_size=16)
    out_seq = sequential_householder_reference(q, k, v, beta, log_g)
    max_err = (out_chunk - out_seq).abs().max().item()
    print(f"[PASS] Householder-WY vs Sequential max_err = {max_err:.2e}")
    assert max_err < 1e-4, f"Householder-WY mismatch: {max_err}"

    # Verify gradient parity too
    q1 = q.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)
    v1 = v.clone().requires_grad_(True)
    b1 = beta.clone().requires_grad_(True)
    g1 = log_g.clone().requires_grad_(True)
    chunkwise_householder_wy(q1, k1, v1, b1, g1, chunk_size=16).pow(2).sum().backward()

    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    b2 = beta.clone().requires_grad_(True)
    g2 = log_g.clone().requires_grad_(True)
    sequential_householder_reference(q2, k2, v2, b2, g2).pow(2).sum().backward()

    for name, a, b in [("dq", q1.grad, q2.grad), ("dk", k1.grad, k2.grad), ("dv", v1.grad, v2.grad), ("dbeta", b1.grad, b2.grad), ("dlog_g", g1.grad, g2.grad)]:
        g_err = (a - b).abs().max().item()
        assert g_err < 5e-4, f"Grad mismatch {name}: {g_err}"
    print("[PASS] Householder-WY backward gradients match sequential reference")


def test_causal_ema_exactness():
    torch.manual_seed(1)
    B, T, C = 2, 75, 16
    x = torch.randn(B, T, C, device=DEVICE)
    d = torch.linspace(0.6, 0.98, C, device=DEVICE)
    y_fast = causal_exp_ema(x, d)

    y_ref = []
    state = torch.zeros(B, C, device=DEVICE)
    for t in range(T):
        state = d * state + (1.0 - d) * x[:, t, :]
        y_ref.append(state)
    y_ref = torch.stack(y_ref, dim=1)
    err = (y_fast - y_ref).abs().max().item()
    print(f"[PASS] Causal EMA vs Sequential max_err = {err:.2e}")
    assert err < 1e-5, f"EMA mismatch: {err}"


def test_causality_and_s2_invariance():
    torch.manual_seed(2)
    models = {
        "StandardGPT": StandardGPT(256, d_model=128, n_heads=4, n_layers=4).to(DEVICE),
        "LoopedGPT": LoopedGPT(256, d_model=192, n_heads=6, n_ticks=6).to(DEVICE),
        "PairwiseLLGGlial": SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="pairwise_loxo").to(DEVICE),
        "AssocHouseholderLLG": SpinorGlialLM(256, n_spins=64, n_heads=6, n_ticks=6, nonlocal_mode="assoc_wy").to(DEVICE),
    }
    x1 = torch.randint(0, 256, (2, 48), device=DEVICE)
    x2 = x1.clone()
    x2[:, 24] = (x2[:, 24] + 17) % 256  # perturb token at t=24

    for name, m in models.items():
        m.eval()
        with torch.no_grad():
            y1, d1 = m(x1, n_ticks=10, return_diagnostics=True)
            y2, _ = m(x2, n_ticks=10, return_diagnostics=True)
        # Strict causality: outputs at t < 24 must be IDENTICAL
        leak = (y1[:, :24] - y2[:, :24]).abs().max().item()
        diff_after = (y1[:, 24:] - y2[:, 24:]).abs().max().item()
        assert leak < 1e-5, f"{name} causality leak: {leak}"
        assert diff_after > 1e-4, f"{name} insensitive to input perturbation!"

        extra = ""
        if "final_spins" in d1:
            norms = torch.linalg.vector_norm(d1["final_spins"], dim=-1)
            norm_err = (norms - 1.0).abs().max().item()
            assert norm_err < 1e-5, f"{name} left S^2 sphere: {norm_err}"
            extra = f" | S^2 norm_err={norm_err:.2e}"

        # Verify training backward pass
        m.train()
        logits, diag = m(x1)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), x1.reshape(-1)) + 0.05 * diag["fp_loss"]
        loss.backward()
        grad_norm = sum(p.grad.pow(2).sum().item() for p in m.parameters() if p.grad is not None) ** 0.5
        assert grad_norm > 0 and not torch.isnan(torch.tensor(grad_norm)), f"{name} bad grad!"
        print(f"[PASS] {name:22s} | params={count_params(m):7d} | leak={leak:.1e} | grad={grad_norm:.2f}{extra}")


if __name__ == "__main__":
    print("Running verification tests on:", DEVICE)
    test_householder_wy_exactness()
    test_causal_ema_exactness()
    test_causality_and_s2_invariance()
    print("ALL TESTS PASSED!")
