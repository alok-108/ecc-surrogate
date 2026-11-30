# ecc-surrogate

Fast surrogate models for the (2,2) mode of eccentric binary-black-hole waveforms, built to
emulate the effective-one-body model **TEOBResumS-Dalí**.

The goal is a fast emulator: given a parameter point, it should return the model's waveform in
about a millisecond, so that it can sit inside parameter estimation. The science question it
should help answer is **how well residual eccentricity can be measured** by current and
future detectors.

> **Status (v0.1, Dec 2026): early prototype.** The full pipeline (generate → reduce → interpolate
> → validate) runs and is tested. TEOBResumS-Dalí builds and runs in CI, but so far only a
> tiny smoke run has been done (see below). The convergence numbers come from the toy model
> and say nothing about the physics.

## Why a surrogate

TEOBResumS-Dalí integrates the EOB equations of motion for every waveform. Its own eccentric
example script reports about 0.1 to 0.2 s per waveform from below 20 Hz at 50 Msun. Bayesian
parameter estimation needs millions of waveform calls, and studying how well small
eccentricities can be measured needs many such runs. Existing eccentric surrogates are mostly
non-spinning and (2,2)-only (see references). An aligned-spin eccentric surrogate with higher
modes is still an open gap.

## What is here

| Piece | Module | State |
|---|---|---|
| TEOBResumS-Dalí (2,2) generator, geometric units, peak-aligned | `eccsur.generators.teob_dali` | working; built from `v1.1.2-Dali` and run in CI (`teob-dali` job) |
| Toy eccentric inspiral (Kepler orbit + Peters 1964 radiation reaction + Newtonian quadrupole) | `eccsur.generators.toy_newtonian` | working; matches the quadrupole amplitude and Peters inspiral time to about 1e-9 |
| Parameter space and training design (Sobol, Halton, LHS, corners, periodic anomaly) | `eccsur.sampling` | working |
| Aligned waveform sets on a common time grid | `eccsur.dataset` | working |
| SVD reduced basis for amplitude and phase | `eccsur.reduced_basis` | working |
| RBF interpolation of basis coefficients (`scipy.interpolate.RBFInterpolator`) | `eccsur.surrogate` | working (baseline) |
| Mismatch: white noise and aLIGO-PSD weighted, maximised over time and phase | `eccsur.metrics` | working |
| CLI `eccsur generate / build / validate` | `eccsur.cli` | working |
| Colab notebook for the first real TEOBResumS-Dalí run | `notebooks/colab_teob_dali.ipynb` | ready to run |

## Install

```bash
pip install -e ".[dev]"
pytest              # TEOB tests are skipped unless EOBRun_module is installed
```

### TEOBResumS-Dalí (Linux, Colab or CI)

The PyPI package `teobresums` is the quasi-circular **GIOTTO** branch, and its Python wrapper
does not read `ecc` or `anomaly`. Build the eccentric branch from a Dali tag instead:

```bash
sudo apt-get install -y libgsl-dev
git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git
cd teobresums/Python && pip install .
```

`eccsur generate --backend teob` runs `check_eccentric_support()` first and stops if the
installed build ignores eccentricity.

## Quick start (toy backend, any OS)

```bash
COMMON="--backend toy --bound q 1 3 --bound ecc 0 0.2 --fix chi1 0 --fix chi2 0 --fix anomaly 3.141592653589793"
eccsur generate $COMMON --n 64 --corners --seed 1 --out data/train.npz
eccsur generate $COMMON --n 32 --method uniform --seed 7 --out data/test.npz
eccsur build    --train data/train.npz --out models/sur.npz
eccsur validate --model models/sur.npz --test data/test.npz --total-mass 60 --json results/val.json --plot results/worst.png
```

```python
from eccsur import Surrogate
sur = Surrogate.load("models/sur.npz")
wf = sur(q=2.0, ecc=0.1)        # wf.t in M, wf.h22 = amp * exp(-1j * phase), peak (or end) at t = 0
```

Swap `--backend toy` for `--backend teob` to use the real model (add `--t-end 50` to keep the ringdown).

## Method (baseline)

1. Draw training points with a low-discrepancy sequence and add the corners of the box.
2. Generate each waveform. Shift it so the alignment point (amplitude peak for TEOB, end of
   inspiral for the toy) sits at t = 0 and the phase is 0 there. Then resample onto a common
   grid (default: from -4000 M to 0, dt = 1 M).
3. Fit SVD bases separately to the amplitude and the unwrapped phase, truncated at a relative
   Frobenius tolerance (1e-4 for amplitude, 1e-6 for phase).
4. Interpolate the basis coefficients over the parameter box with an RBF interpolant
   (thin-plate spline by default). Periodic parameters such as the anomaly enter as (cos, sin).
5. Validate on held-out points with the white-noise mismatch, L2 error, max phase and
   amplitude errors, and an aLIGO-weighted mismatch at a chosen total mass.

## First TEOBResumS-Dalí smoke run (CI, 1 Dec 2026)

Setup: q in [1, 2], e0 in [0, 0.1] at M f0 = 0.004, anomaly fixed to pi, no spins, window
from -2000 M to +50 M. 28 training waveforms (24 Sobol points plus 4 corners) and 8 uniform
test points.

| Measure | Median | Max |
|---|---|---|
| White-noise mismatch | 2.4e-4 | 4.7e-3 |
| aLIGO mismatch, M = 60 Msun, f_low = 20 Hz | 9.0e-5 | 2.7e-3 |

On the CI runner, TEOBResumS-Dalí takes about 147 ms per waveform and the surrogate about
0.07 ms, roughly 2000 times faster. This is a smoke test, not a result:
- There are only 8 test points and the box is small.
- At 60 Msun the waveforms start at about 23 Hz, so the aLIGO mismatch misses 20 to 23 Hz.

## Baseline results on the toy model (pipeline check only)

Setup: box q in [1, 3], e0 in [0, 0.2] at M f0 = 0.004, anomaly fixed, spins 0, window of
4000 M. 32 held-out uniform test points. White-noise mismatch:

| Training points | Amp / phase SVD rank | Median mismatch | Max mismatch |
|---|---|---|---|
| 68 | 43 / 48 | 4.4e-3 | 6.8e-2 |
| 132 | 54 / 60 | 3.4e-3 | 6.9e-2 |
| 260 | 62 / 69 | 2.8e-3 | 1.1e-1 |
| 516 | 67 / 74 | 4.0e-4 | 2.6e-2 |

One surrogate call takes about 0.2 to 0.3 ms on a laptop CPU.

**What this shows.** The naive amplitude/phase decomposition converges slowly for eccentric
signals. The error oscillates at the orbital period: when q and e change, the periastron
bursts move in time relative to merger, and interpolating amplitude(t) directly blurs them
together. The SVD barely compresses the data (rank about 0.6N). This is the known reason why
eccentric surrogates split the signal into eccentric harmonics or modulation functions
(gwharmone, gwNRHME). On a smaller, easier box (q 1 to 2, e up to 0.1, 400 M window, 64
training points) the same baseline reaches a median mismatch of about 2e-7.

## Roadmap

- [x] v0.1: pipeline, toy backend, SVD + RBF baseline, mismatches, CLI, tests, Colab notebook, CI job that builds TEOBResumS-Dalí
- [x] TEOBResumS-Dalí built from the Dali tag and checked in CI, plus a small smoke surrogate
- [ ] Full TEOBResumS-Dalí training set (non-spinning, q 1 to 3, e up to 0.2) and a convergence study against the toy numbers above
- [ ] Better decomposition for eccentric signals: residuals with respect to the quasi-circular waveform, eccentric-harmonic or modulation-function split, or a time variable tied to the orbit
- [ ] Free mean anomaly; aligned spins (the open gap); then higher modes
- [ ] Eccentricity defined at a reference frequency with the standardised `gw_eccentricity` definition
- [ ] Use the surrogate for measurability studies of small (residual) eccentricity: Fisher-matrix first, then Bayesian runs
- [ ] Compare RBF/GPR with a learned surrogate (neural operator)

## References (checked on arXiv)

- TEOBResumS eccentric model: Chiaramello & Nagar, arXiv:2001.11736 (PRD 101, 101501); Nagar, Bonino & Rettegno, arXiv:2101.08624 (PRD 103, 104021). Code: https://github.com/teobresums/teobresums (GPL-3.0; not bundled here).
- Eccentric surrogates: Islam et al., *gwharmone*, arXiv:2504.12420; Nee et al., *NRSurE_q4NoSpin_22*, arXiv:2510.00106; Islam et al., *gwNRHME*, arXiv:2604.17868.
- Meshfree interpolation for fast parameter estimation: Sharma, Pathak, Roy & Sengupta, arXiv:2508.04172.
- Measuring eccentricity: Lower et al., arXiv:1806.05350; Saini, arXiv:2308.07565; Fumagalli et al., arXiv:2405.14945 (PRD 110, 063012).

## License

MIT for this code. TEOBResumS is a separate GPL-3.0 project that you install yourself; this
repository does not include or modify its source.
