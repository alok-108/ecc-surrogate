import json

import numpy as np
import pytest

from eccsur import (
    FrequencyDomainLikelihood,
    ParamSpace,
    RelativeBinningLikelihood,
    Surrogate,
    generate_set,
    sample_posterior,
    time_grid,
)
from eccsur.cli import main


@pytest.fixture(scope="module")
def lik_surrogate():
    gen = ParamSpace({"q": (1.0, 2.2), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-500.0, 0.0, 1.0)
    kw = {"f0": 0.009, "dt": 0.5}
    ref = {"t_ref": -500.0, "method": "residual_frequency"}
    X = gen.sample(80, "sobol", seed=4, include_corners=True)
    X = np.vstack([X, [[1.3, 0.0, 0.0], [1.6, 0.0, 0.0], [1.9, 0.0, 0.0]]])
    ws = generate_set(gen, X, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.10)
    return Surrogate.fit(ws)


def test_exact_and_relative_binning_likelihood_agreement(lik_surrogate):
    truth = {"q": 1.5, "ecc": 0.04, "anomaly": 1.2}
    snr = 20.0
    exact, meta = FrequencyDomainLikelihood.from_injection(
        lik_surrogate, truth, total_mass=60.0, snr=snr, psd="aligo"
    )
    assert meta["zero_noise"]
    # Zero-noise maximum log-likelihood equals 0.5 * SNR^2.
    ll0 = exact.log_likelihood(truth, 60.0)
    assert ll0 == pytest.approx(0.5 * snr**2, rel=1e-6)

    rb = RelativeBinningLikelihood(exact, truth, 60.0, n_bins=96)
    assert rb.log_likelihood(truth, 60.0) == pytest.approx(ll0, abs=5e-2)

    # Perturbed points must match exact logL closely and be strictly below maximum.
    for trial_p, m_try, tc_try in (
        ({"q": 1.53, "ecc": 0.045, "anomaly": 1.25}, 60.15, 2e-4),
        ({"q": 1.48, "ecc": 0.032, "anomaly": 1.15}, 59.85, -1e-4),
    ):
        le = exact.log_likelihood(trial_p, m_try, t_c=tc_try)
        lr = rb.log_likelihood(trial_p, m_try, t_c=tc_try)
        assert le < ll0
        assert lr == pytest.approx(le, abs=0.15)


def test_ensemble_mcmc_recovers_injected_eccentricity(lik_surrogate):
    truth = {"q": 1.5, "ecc": 0.05, "anomaly": 1.0}
    exact, _ = FrequencyDomainLikelihood.from_injection(
        lik_surrogate, truth, total_mass=60.0, snr=25.0, psd="aligo"
    )
    rb = RelativeBinningLikelihood(exact, truth, 60.0, n_bins=80)
    pe = sample_posterior(rb, truth, 60.0, n_walkers=12, n_steps=60, burn_in=20, seed=1)
    assert 0.05 < pe["acceptance_fraction"] < 0.95
    assert abs(pe["summary"]["e_ref"]["median"] - 0.05) < 0.015
    assert abs(pe["summary"]["M_tot"]["median"] - 60.0) < 1.0


def test_v04_cli_commands_end_to_end(tmp_path):
    pytest.importorskip("matplotlib", reason="--plot needs the [plot] extra")
    common = ["--backend", "toy", "--bound", "q", "1", "2", "--bound", "ecc", "0", "0.14",
              "--bound", "anomaly", "0", "6.283185307179586", "--periodic", "anomaly",
              "--fix", "chi1", "0", "--fix", "chi2", "0", "--f0", "0.009",
              "--t-start", "-500", "--t-end", "0", "--dt", "1",
              "--reference-time", "-500", "--ecc-max", "0.10", "--modes", "22,33"]
    tr = tmp_path / "train.npz"
    tr_ref = tmp_path / "train_ref.npz"
    model = tmp_path / "sur.npz"
    meas_json = tmp_path / "meas.json"
    meas_png = tmp_path / "meas.png"
    pe_json = tmp_path / "pe.json"
    pe_png = tmp_path / "pe.png"

    assert main(["generate", *common, "--n", "48", "--corners", "--out", str(tr)]) == 0
    assert main(["build", "--train", str(tr), "--out", str(model)]) == 0
    assert main(["refine", "--train", str(tr), "--model", str(model), "--n-add", "8",
                 "--pool-size", "1024", "--out", str(tr_ref)]) == 0
    assert main(["measurability", "--model", str(model), "--detectors", "aligo", "et_d",
                 "--masses", "60", "100", "--bias-ecc", "0.0", "0.03",
                 "--json", str(meas_json), "--plot", str(meas_png)]) == 0
    assert main(["pe-demo", "--model", str(model), "--total-mass", "60", "--snr", "25",
                 "--ecc", "0.04", "--walkers", "12", "--steps", "40", "--burn", "15",
                 "--json", str(pe_json), "--plot", str(pe_png)]) == 0

    mrep = json.loads(meas_json.read_text())
    assert set(mrep["mass_sweep"]) == {"aligo", "et_d"}
    assert meas_png.exists() and pe_png.exists()
    prep = json.loads(pe_json.read_text())
    assert "e_ref" in prep["posterior_summary"]
