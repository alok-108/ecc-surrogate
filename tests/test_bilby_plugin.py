"""Bilby source-model conventions. Tests marked `bilby` need `pip install bilby` (run in CI)."""

import numpy as np
import pytest

from eccsur import ParamSpace, Surrogate, generate_set, time_grid
from eccsur.bilby_plugin import (
    eccsur_frequency_domain_source_model as fd_model,
    eccsur_time_domain_source_model as td_model,
)

FS, DURATION = 4096.0, 1.0
N = int(FS * DURATION)
FREQS = np.fft.rfftfreq(N, 1.0 / FS)
TIMES = np.arange(N) / FS
PARAMS = dict(mass_1=40.0, mass_2=25.0, a_1=0.0, a_2=0.0, eccentricity=0.06, mean_anomaly=1.3,
              luminosity_distance=400.0, theta_jn=0.7, phase=0.4)


@pytest.fixture(scope="module")
def sur():
    gen = ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    X = np.vstack([gen.sample(60, "sobol", seed=5, include_corners=True),
                   [[1.35, 0.0, 0.0], [1.75, 0.0, 0.0], [2.15, 0.0, 0.0]]])
    tr = generate_set(gen, X, "toy", time_grid(-500.0, 0.0, 1.0), {"f0": 0.009, "dt": 0.5},
                      verbose=False, reference={"t_ref": -500.0, "method": "residual_frequency"},
                      ecc_max=0.11, modes="22,33")
    return Surrogate.fit(tr)


def test_fd_model_is_the_fft_of_the_td_model(sur):
    td = td_model(TIMES, surrogate=sur, **PARAMS)
    fd = fd_model(FREQS, surrogate=sur, minimum_frequency=0.0, **PARAMS)
    for pol in ("plus", "cross"):
        expected = np.fft.rfft(td[pol]) / FS  # bilby.core.utils.nfft normalisation
        np.testing.assert_allclose(fd[pol], expected, rtol=0, atol=1e-12 * np.abs(expected).max())


def test_peak_sits_at_t0_with_inspiral_wrapped_to_the_end(sur):
    td = td_model(TIMES, surrogate=sur, **PARAMS)
    power = td["plus"] ** 2 + td["cross"] ** 2
    k = int(np.argmax(power))
    assert k < 0.01 * N or k > 0.99 * N  # coalescence at the segment origin (cyclic)
    assert np.count_nonzero(power[N // 2:]) > 0.05 * N  # the inspiral occupies the end
    assert np.all(power[int(0.01 * N): N // 2] == 0.0)


def test_relative_binning_edges_return_exact_grid_values(sur):
    full = fd_model(FREQS, surrogate=sur, **PARAMS)
    edges = FREQS[[25, 60, 140, 400, 900]]
    sparse = fd_model(FREQS, surrogate=sur, fiducial=0, frequency_bin_edges=edges, **PARAMS)
    np.testing.assert_array_equal(sparse["plus"], full["plus"][[25, 60, 140, 400, 900]])
    fiducial = fd_model(FREQS, surrogate=sur, fiducial=1, frequency_bin_edges=edges, **PARAMS)
    np.testing.assert_array_equal(fiducial["plus"], full["plus"])
    with pytest.raises(ValueError):
        fd_model(FREQS, surrogate=sur, fiducial=0, frequency_bin_edges=edges + 0.3, **PARAMS)


def test_arbitrary_frequencies_are_interpolated_accurately(sur):
    full = fd_model(FREQS, surrogate=sur, **PARAMS)
    f_arb = np.concatenate([[0.5], FREQS[100:600:7] + 0.0])  # not an rfft grid
    arb = fd_model(f_arb, surrogate=sur, **PARAMS)
    ref = full["plus"][100:600:7]
    err = np.abs(arb["plus"][1:] - ref).max() / np.abs(full["plus"]).max()
    assert err < 2e-2


def test_out_of_model_points_return_none(sur):
    assert fd_model(FREQS, surrogate=sur, **{**PARAMS, "eccentricity": 0.3}) is None
    assert fd_model(FREQS, surrogate=sur, **{**PARAMS, "a_1": 0.3}) is None  # no spins in this model
    assert fd_model(FREQS, surrogate=sur, **{**PARAMS, "mass_1": 100.0, "mass_2": 20.0}) is None  # q = 5


def test_mass_labels_can_be_swapped(sur):
    a = fd_model(FREQS, surrogate=sur, **PARAMS)
    b = fd_model(FREQS, surrogate=sur, **{**PARAMS, "mass_1": PARAMS["mass_2"], "mass_2": PARAMS["mass_1"]})
    np.testing.assert_allclose(a["plus"], b["plus"])


@pytest.mark.parametrize("backend", ["teob", "seobnr"])
def test_teob_backend_scales_by_symmetric_mass_ratio_nu(sur, backend):
    """TEOB-convention modes are h_{lm}/nu; Bilby physical strain must restore nu = m1*m2/(m1+m2)^2."""
    base = fd_model(FREQS, surrogate=sur, **PARAMS)
    orig_meta = sur.meta.get("train_meta")
    try:
        sur.meta["train_meta"] = {"backend": backend}
        scaled = fd_model(FREQS, surrogate=sur, **PARAMS)
    finally:
        if orig_meta is None:
            sur.meta.pop("train_meta", None)
        else:
            sur.meta["train_meta"] = orig_meta
    m1, m2 = PARAMS["mass_1"], PARAMS["mass_2"]
    nu = (m1 * m2) / ((m1 + m2) ** 2)
    tol = 1e-12 * float(np.abs(base["plus"]).max())
    np.testing.assert_allclose(scaled["plus"], nu * base["plus"], rtol=1e-12, atol=tol)
    np.testing.assert_allclose(scaled["cross"], nu * base["cross"], rtol=1e-12, atol=tol)


def test_segment_shorter_than_waveform_raises(sur):
    short = np.arange(256) / FS
    with pytest.raises(ValueError):
        td_model(short, surrogate=sur, **PARAMS)


# ---------------------------------------------------------------- real Bilby


@pytest.fixture(scope="module")
def bilby_setup(sur):
    bilby = pytest.importorskip("bilby")
    from eccsur.bilby_plugin import make_bilby_waveform_generator

    bilby.core.utils.logger.setLevel("ERROR")
    start = 1_000_000_000.0
    inj = {**PARAMS, "ra": 1.2, "dec": -0.4, "psi": 0.3, "geocent_time": start + 0.6}
    wfg = make_bilby_waveform_generator(sur, duration=DURATION, sampling_frequency=FS,
                                        minimum_frequency=20.0)
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    for ifo in ifos:
        ifo.minimum_frequency = 20.0
    ifos.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=DURATION, start_time=start)
    pols = wfg.frequency_domain_strain(inj)
    for ifo in ifos:
        ifo.inject_signal_from_waveform_polarizations(injection_polarizations=pols, parameters=inj)
    return bilby, wfg, ifos, inj


@pytest.mark.bilby
def test_bilby_likelihood_peaks_at_the_injection(bilby_setup):
    bilby, wfg, ifos, inj = bilby_setup
    like = bilby.gw.likelihood.GravitationalWaveTransient(ifos, wfg)
    like.parameters.update(inj)
    at_truth = like.log_likelihood_ratio()
    snr2 = sum(ifo.meta_data["optimal_SNR"] ** 2 for ifo in ifos)
    assert snr2 > 25.0
    assert at_truth == pytest.approx(0.5 * snr2, rel=1e-6)  # zero noise: <d,h> - <h,h>/2 = <h,h>/2
    for dt in (-2e-3, 2e-3):
        like.parameters.update({**inj, "geocent_time": inj["geocent_time"] + dt})
        assert like.log_likelihood_ratio() < at_truth


@pytest.mark.bilby
def test_bilby_time_and_frequency_domain_generators_agree(bilby_setup, sur):
    bilby, wfg_fd, _, inj = bilby_setup
    from eccsur.bilby_plugin import make_bilby_waveform_generator

    wfg_td = make_bilby_waveform_generator(sur, duration=DURATION, sampling_frequency=FS, domain="time")
    a = wfg_fd.frequency_domain_strain(inj)
    b = wfg_td.frequency_domain_strain(inj)
    band = wfg_fd.frequency_array >= 20.0
    for pol in ("plus", "cross"):
        scale = np.abs(a[pol][band]).max()
        assert np.abs(a[pol][band] - b[pol][band]).max() < 1e-10 * scale


@pytest.mark.bilby
def test_bilby_relative_binning_matches_the_full_likelihood(bilby_setup, sur):
    bilby, wfg, ifos, inj = bilby_setup
    from eccsur.bilby_plugin import make_bilby_waveform_generator

    full = bilby.gw.likelihood.GravitationalWaveTransient(ifos, wfg)
    # Relative binning rewrites its generator's waveform_arguments, so it needs its own.
    wfg_rb = make_bilby_waveform_generator(sur, duration=DURATION, sampling_frequency=FS,
                                           minimum_frequency=20.0)
    rb = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(
        ifos, wfg_rb, fiducial_parameters=dict(inj), epsilon=0.025)
    for shift in (0.0, 0.004):
        p = {**inj, "eccentricity": inj["eccentricity"] + shift}
        full.parameters.update(p)
        rb.parameters.update(p)
        assert rb.log_likelihood_ratio() == pytest.approx(full.log_likelihood_ratio(), abs=0.1)


@pytest.mark.bilby
def test_bilby_time_and_distance_marginalization(bilby_setup, sur, tmp_path):
    bilby, wfg, ifos, inj = bilby_setup
    priors = bilby.core.prior.PriorDict()
    for k, v in inj.items():
        priors[k] = bilby.core.prior.DeltaFunction(v, name=k)
    priors["luminosity_distance"] = bilby.core.prior.Uniform(100.0, 1000.0, name="luminosity_distance")
    priors["geocent_time"] = bilby.core.prior.Uniform(
        inj["geocent_time"] - 0.05, inj["geocent_time"] + 0.05, name="geocent_time"
    )
    like = bilby.gw.likelihood.GravitationalWaveTransient(
        ifos, wfg, priors=priors,
        time_marginalization=True, distance_marginalization=True, phase_marginalization=False,
        jitter_time=True, distance_marginalization_lookup_table=str(tmp_path / "dl.npz"),
    )
    # Bilby replaces marginalised priors with reference DeltaFunctions (d_L=1 Mpc, t_c=start_time),
    # so draw from the mutated ``priors`` just like ``bilby.run_sampler`` does.
    p_ref = priors.sample()
    p_ref["time_jitter"] = 0.0
    like.parameters.update(p_ref)
    ll = like.log_likelihood_ratio()
    assert np.isfinite(ll) and ll > 10.0
    sample = like.generate_posterior_sample_from_marginalized_likelihood()
    assert 100.0 <= sample["luminosity_distance"] <= 1000.0
    assert abs(sample["geocent_time"] - inj["geocent_time"]) < 0.05


@pytest.mark.bilby
def test_bilby_dynesty_marginalized_smoke(bilby_setup, sur, tmp_path):
    """End-to-end dynesty + time/distance marginalization + npool=2 smoke test."""
    bilby, _, ifos, inj = bilby_setup
    from eccsur.bilby_plugin import make_bilby_waveform_generator

    sur_path = tmp_path / "toy_sur.npz"
    sur.save(sur_path)
    wfg = make_bilby_waveform_generator(str(sur_path), duration=DURATION, sampling_frequency=FS, minimum_frequency=20.0)
    priors = bilby.core.prior.PriorDict()
    for k, v in inj.items():
        priors[k] = bilby.core.prior.DeltaFunction(v, name=k)
    priors["eccentricity"] = bilby.core.prior.Uniform(0.0, 0.11, name="eccentricity")
    priors["mean_anomaly"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="mean_anomaly", boundary="periodic")
    priors["luminosity_distance"] = bilby.core.prior.Uniform(200.0, 800.0, name="luminosity_distance")
    priors["geocent_time"] = bilby.core.prior.Uniform(
        inj["geocent_time"] - 0.02, inj["geocent_time"] + 0.02, name="geocent_time"
    )
    like = bilby.gw.likelihood.GravitationalWaveTransient(
        ifos, wfg, priors=priors,
        time_marginalization=True, distance_marginalization=True, phase_marginalization=False,
        jitter_time=True, distance_marginalization_lookup_table=str(tmp_path / "dl_smoke.npz"),
    )
    res = bilby.run_sampler(
        likelihood=like, priors=priors, sampler="dynesty",
        nlive=30, dlogz=2.0, sample="rwalk", walks=6, maxmcmc=500, npool=2,
        check_point_plot=False, print_method="interval-60", outdir=str(tmp_path), label="smoke",
        save=False, plot=False, verbose=False, seed=42,
    )
    assert np.isfinite(res.log_evidence) and len(res.posterior) >= 10
    assert abs(float(res.posterior["eccentricity"].median()) - 0.06) < 0.015
