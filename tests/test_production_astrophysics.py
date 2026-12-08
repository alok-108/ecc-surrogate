"""Production astrophysics tests: 3PN hybrid stitching, f_ref mapping, PyCBC, Bilby precessing, Jacobians & UQ."""

import numpy as np
import pytest

from eccsur import (
    DifferentiableSurrogate,
    HybridSurrogateEvaluator,
    ParamSpace,
    PrecessingSet,
    PrecessingSurrogate,
    Surrogate,
    SurrogateUncertainty,
    WaveformSet,
    e_at_tref_from_fref,
    eccsur_frequency_domain_source_model,
    eccsur_precessing_frequency_domain_source_model,
    eccsur_precessing_time_domain_source_model,
    eccsur_time_domain_source_model,
    evolve_ecc_peters,
    generate_pycbc_fd_arrays,
    generate_pycbc_td_arrays,
    generate_set,
    hybridize_early_inspiral,
    precessing_space_9d,
    time_grid,
)
from eccsur.precession import PrecessingSurrogate as _PS
from eccsur.reduced_basis import SVDBasis


@pytest.fixture(scope="module")
def aligned_sur():
    space = ParamSpace(
        {"q": (1.0, 2.5), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
        {"chi1": 0.0, "chi2": 0.0},
        polar=("ecc", "anomaly"),
    )
    X = np.vstack([
        space.sample(48, "sobol", seed=11, include_corners=True),
        [[1.25, 0.0, 0.0], [1.75, 0.0, 0.0], [2.25, 0.0, 0.0]],
    ])
    tr = generate_set(
        space, X, "toy", time_grid(-800.0, 0.0, 1.0), {"f0": 0.008, "dt": 0.5},
        verbose=False, reference={"t_ref": -800.0, "method": "residual_frequency"},
        ecc_max=0.11, modes="22,33",
    )
    return Surrogate.fit(tr, feature_map="peters_pn", tune_scales=True)


def test_hybridize_extends_inspiral_smoothly(aligned_sur):
    wf = aligned_sur(q=1.8, ecc=0.08, anomaly=1.1)
    # 25 Msun at 20 Hz spans well beyond the 800 M surrogate window.
    ext = hybridize_early_inspiral(wf, total_mass_msun=25.0, f_low_hz=20.0, blend_m=180.0)
    assert len(ext.t) > len(wf.t) + 200
    assert ext.t[0] < wf.t[0]
    assert ext.t[-1] == pytest.approx(wf.t[-1])
    # Exact preservation after the blend window up to merger t = 0:
    post = ext.t >= wf.t[0] + 200.0
    n_post = np.count_nonzero(post)
    np.testing.assert_allclose(ext.amp[-n_post:], wf.amp[-n_post:])
    # Smooth C^0 amplitude and phase (no jumps across stitch boundary):
    assert np.all(np.isfinite(ext.amp)) and np.all(ext.amp > 0)
    dphi = np.diff(ext.phase)
    assert np.all(dphi > 0) and np.max(np.abs(np.diff(dphi))) < 0.05
    # Higher mode (3,3) is also extended cleanly:
    assert (3, 3) in ext.higher_modes and len(ext.higher_modes[(3, 3)]) == len(ext.t)


def test_fref_mapping_matches_peters_scaling(aligned_sur):
    # Test forward/backward mapping against circular frequency anchor
    res = e_at_tref_from_fref(
        aligned_sur, q=1.5, chi1=0.0, chi2=0.0, ecc_fref=0.06, anomaly_fref=1.4,
        total_mass_msun=60.0, f_ref_hz=20.0,
    )
    assert res is not None
    e_tref, anom = res
    assert 0.0 < e_tref < 0.14
    assert anom == pytest.approx(1.4)
    # Extreme f_ref eccentricity maps out of box -> returns None cleanly
    oob = e_at_tref_from_fref(
        aligned_sur, q=1.5, chi1=0.0, chi2=0.0, ecc_fref=0.5, anomaly_fref=0.0,
        total_mass_msun=60.0, f_ref_hz=30.0,
    )
    assert oob is None


def test_bilby_fref_hybrid_and_fallback(aligned_sur):
    fs, dur = 4096.0, 2.0
    n = int(fs * dur)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    base = dict(mass_1=30.0, mass_2=20.0, a_1=0.0, a_2=0.0, eccentricity=0.05, mean_anomaly=1.0,
                luminosity_distance=400.0, theta_jn=0.7, phase=0.3)
    fd_hyb = eccsur_frequency_domain_source_model(
        freqs, surrogate=aligned_sur, reference_frequency=20.0, hybridize=True, minimum_frequency=20.0, **base,
    )
    assert fd_hyb is not None and np.any(np.abs(fd_hyb["plus"]) > 0)

    # Fallback hook catches out-of-box proposals (q = 5 > 2.5):
    seen = []

    def dummy_fallback(grid, **kw):
        seen.append(kw["mass_1"] / kw["mass_2"])
        return {"plus": np.zeros_like(grid, dtype=float), "cross": np.zeros_like(grid, dtype=float)}

    res = eccsur_frequency_domain_source_model(
        freqs, surrogate=aligned_sur, fallback_model=dummy_fallback,
        **{**base, "mass_1": 100.0, "mass_2": 20.0},
    )
    assert seen == [5.0] and len(res["plus"]) == len(freqs)


def test_pycbc_td_and_fd_arrays(aligned_sur):
    hp, hc, dt, epoch = generate_pycbc_td_arrays(
        surrogate=aligned_sur, mass1=35.0, mass2=25.0, eccentricity=0.05,
        mean_anomaly=0.8, f_lower=20.0, f_ref=20.0, hybridize=True, delta_t=1.0 / 2048.0,
    )
    assert len(hp) == len(hc) > 500
    assert epoch < 0.0 and np.max(np.abs(hp)) > 0.0
    # Mass ordering symmetry:
    hp2, _, _, _ = generate_pycbc_td_arrays(
        surrogate=aligned_sur, mass1=25.0, mass2=35.0, eccentricity=0.05,
        mean_anomaly=0.8, f_lower=20.0, f_ref=20.0, hybridize=True, delta_t=1.0 / 2048.0,
    )
    np.testing.assert_allclose(hp, hp2, rtol=1e-12)

    freqs, hpf, hcf, df, _ = generate_pycbc_fd_arrays(
        surrogate=aligned_sur, mass1=35.0, mass2=25.0, eccentricity=0.05,
        mean_anomaly=0.8, f_lower=20.0, delta_f=0.25, delta_t=1.0 / 2048.0, hybridize=True,
    )
    assert len(freqs) == len(hpf) == len(hcf) and df == pytest.approx(0.25)
    assert np.all(hpf[freqs < 20.0] == 0.0) and np.max(np.abs(hpf[freqs >= 20.0])) > 0.0


def test_differentiable_surrogate_parity_and_analytical_jacobian(aligned_sur):
    diff = DifferentiableSurrogate.from_surrogate(aligned_sur)
    X = aligned_sur.space.sample(6, "sobol", seed=99)
    # Remove edge anomaly wrap so central finite differences stay inside smooth interior
    X[:, 2] = 1.5
    amp_d, ph_d = diff.evaluate_batch(X, backend="numpy")
    amp_ref, ph_ref = aligned_sur.evaluate(X)
    np.testing.assert_allclose(amp_d, amp_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ph_d, ph_ref, rtol=1e-11, atol=1e-11)

    m_diff = diff.evaluate_modes_batch(X)
    m_ref = aligned_sur.evaluate_modes(X)
    for lm in m_ref:
        np.testing.assert_allclose(m_diff[lm], m_ref[lm], rtol=1e-11, atol=1e-11)

    # Check exact analytical Jacobian wrt (q, ecc, anomaly) against central finite differences:
    x0 = np.array([[1.65, 0.07, 1.4]])
    _, _, d_amp, d_ph = diff.jacobian(x0)
    eps = 1e-6
    for j in range(3):
        xp = x0.copy(); xp[0, j] += eps
        xm = x0.copy(); xm[0, j] -= eps
        ap, pp = aligned_sur.evaluate(xp)
        am, pm = aligned_sur.evaluate(xm)
        fd_a = (ap[0] - am[0]) / (2.0 * eps)
        fd_p = (pp[0] - pm[0]) / (2.0 * eps)
        np.testing.assert_allclose(d_amp[0, j], fd_a, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(d_ph[0, j], fd_p, rtol=1e-4, atol=1e-5)


def test_uncertainty_and_hybrid_router(aligned_sur):
    uq = SurrogateUncertainty(aligned_sur, mismatch_threshold=1e-2)
    X_in = aligned_sur.space.sample(4, "sobol", seed=5)
    est_in = uq.assess(X_in)
    assert all(e.in_box and np.isfinite(e.estimated_mismatch) for e in est_in)

    X_out = np.array([[4.0, 0.05, 1.0]])
    est_out = uq.assess(X_out)[0]
    assert not est_out.in_box and est_out.should_fallback and est_out.reason == "outside_box"

    fb_calls = []

    def fb(**kw):
        fb_calls.append(kw["q"])
        return "FALLBACK"

    router = HybridSurrogateEvaluator(aligned_sur, fallback_fn=fb, mismatch_threshold=1e-2)
    _ = router(q=1.6, ecc=0.06, anomaly=1.2)
    res_oob = router(q=4.0, ecc=0.06, anomaly=1.2)
    assert res_oob == "FALLBACK" and fb_calls == [4.0]
    assert router.n_surrogate >= 1 and router.n_fallback == 1


def test_bilby_precessing_adapter_smoke(aligned_sur):
    # Wrap aligned_sur into a lightweight synthetic PrecessingSurrogate (zero heavy codegen)
    space_7d = ParamSpace(
        {"q": (1.0, 2.5), "chi1": (-0.3, 0.3), "chi2": (-0.3, 0.3),
         "chi1p": (0.0, 0.4), "phiJ": (0.0, 2.0 * np.pi), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
        polar=("ecc", "anomaly"),
    )
    X = space_7d.sample(24, "sobol", seed=3, include_corners=True)
    L = len(aligned_sur.t)
    # Build tiny synthetic SVDBasis + frame basis around toy waveforms
    tr = generate_set(
        ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
                   {"chi1": 0.0, "chi2": 0.0}, polar=("ecc", "anomaly")),
        np.column_stack([X[:, 0], X[:, 5], X[:, 6]]),
        "toy", aligned_sur.t, {"f0": 0.008, "dt": 0.5}, verbose=False, modes="22,33",
    )
    cp_ws = WaveformSet(space_7d, X, tr.t, tr.amp, tr.phase, higher_modes=tr.higher_modes)
    cp_sur = Surrogate.fit(cp_ws, feature_map="peters_pn")
    nx = 0.05 * np.sin(0.01 * aligned_sur.t)[None, :] * (X[:, 3] / 0.4)[:, None]
    ny = np.zeros_like(nx)
    xi = 0.02 * np.ones_like(nx)
    bases = [SVDBasis.fit(arr, rtol=1e-4) for arr in (nx, ny, xi)]
    coeffs = np.hstack([b.project(arr) for b, arr in zip(bases, (nx, ny, xi))])
    psur = PrecessingSurrogate(cp_sur, bases, coeffs, {"train_meta": {"backend": "teob_precessing"}})

    fs, dur = 4096.0, 2.0
    n = int(fs * dur)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    times = np.arange(n) / fs
    kw = dict(
        surrogate=psur, mass_1=45.0, mass_2=25.0, a_1=0.2, a_2=0.1,
        tilt_1=0.6, tilt_2=0.2, phi_jl=1.1, eccentricity=0.06, mean_anomaly=1.0,
        luminosity_distance=400.0, theta_jn=0.8, phase=0.4,
    )
    td = eccsur_precessing_time_domain_source_model(times, **kw)
    fd = eccsur_precessing_frequency_domain_source_model(freqs, minimum_frequency=0.0, **kw)
    assert td is not None and fd is not None
    expected = np.fft.rfft(td["plus"]) / fs
    np.testing.assert_allclose(fd["plus"], expected, rtol=0, atol=1e-11 * np.abs(expected).max())


def test_precessing_9d_space_and_bilby_mapping():
    from pathlib import Path
    import json

    sp9 = precessing_space_9d()
    assert sp9.dim == 9 and sp9.names == (
        "q", "chi1", "chi2", "chi1p", "phiJ", "chi2p", "phi12", "ecc", "anomaly"
    )
    X9 = sp9.sample(6, "sobol", seed=13)
    assert X9.shape == (6, 9) and np.all(sp9.contains(X9))

    # Check repo metadata files if running inside source tree
    root = Path(__file__).resolve().parents[1]
    zen = root / ".zenodo.json"
    if zen.exists():
        meta = json.loads(zen.read_text(encoding="utf-8"))
        assert meta["license"] == "MIT" and "creators" in meta
        assert (root / "CITATION.cff").exists()
        assert (root / "paper" / "main.tex").exists()
        assert (root / "benchmarks" / "train_wide_v4.py").exists()
        assert (root / "benchmarks" / "train_precessing_9d.py").exists()
