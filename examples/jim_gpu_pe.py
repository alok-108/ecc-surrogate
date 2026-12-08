"""Batched evaluation, exact analytical Fisher Jacobians, and JAX JIT example.

Demonstrates how `DifferentiableSurrogate` accelerates SBI dataset generation (`dingo-gw`),
gradient-based Bayesian inference (`jim` / `flowMC` / `blackjax`), and conformal OOD
gating (`SurrogateUncertainty`) for catalog PE.
"""

import time
import numpy as np
from eccsur import DifferentiableSurrogate, SurrogateUncertainty, load_model


def main():
    sur = load_model("seobnr-v3")
    diff = DifferentiableSurrogate.from_surrogate(sur)
    uq = SurrogateUncertainty(sur, mismatch_threshold=1e-3)

    # 1. Batched evaluation for SBI training sets (e.g. dingo-gw) or vectorized likelihoods:
    X = sur.space.sample(256, method="sobol", seed=7)
    t0 = time.perf_counter()
    amp, phase = diff.evaluate_batch(X, backend="numpy")
    dt_ms = (time.perf_counter() - t0) * 1e3
    print(f"Evaluated 256 waveforms in {dt_ms:.1f} ms ({dt_ms/256:.3f} ms/wf), shape={amp.shape}")

    # 2. Exact analytical parameter gradients (no finite-diff step tuning):
    _, _, d_amp, d_phase = diff.jacobian(X[:1])
    print("Exact d(phase)/d(theta) shape (1, D_param, L_time):", d_phase.shape)

    # 3. Per-query conformal LOO error & OOD check:
    est = uq.assess(X[:3])
    for i, item in enumerate(est):
        print(f"Query {i}: est_mismatch={item.estimated_mismatch:.2e}, fallback={item.should_fallback} ({item.reason})")

    # 4. Optional JAX jit + vmap + jacfwd path for GPU HMC (jim / flowMC):
    try:
        fn_jit = diff.make_jax_callable()
        import jax.numpy as jnp

        amp_j, ph_j = fn_jit(jnp.asarray(X[:32]))
        print("JAX JIT evaluation succeeded, output shape:", amp_j.shape)
    except ImportError:
        print("Install `pip install 'ecc-surrogate[gpu]'` to enable jax.jit + GPU vmap/grad.")


if __name__ == "__main__":
    main()
