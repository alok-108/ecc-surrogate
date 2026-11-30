# ecc-surrogate

Fast surrogate models for the (2,2) mode of eccentric binary-black-hole waveforms, built to
emulate the effective-one-body model **TEOBResumS-Dalí**. The goal is a waveform in under
a millisecond that can sit inside parameter estimation, so that we can ask **how well
residual eccentricity can be measured**.

> **Status (v0.2, Dec 2026): research prototype.** Every number below was produced by CI
> runs against real TEOBResumS-Dalí (built from the `v1.1.2-Dali` tag). The waveform is
> non-spinning or aligned-spin, (2,2) mode only, over a 4000 M window ending just after
> merger.

## Results so far (TEOBResumS-Dalí)

Box: q in [1, 3], e_ref up to 0.2, mean anomaly free, no spins. Labels are e and l measured
at t_ref = -4000 M (start of the window). 441 training waveforms; 96 held-out uniform points.

| Mismatch | Median | Max |
|---|---|---|
| White noise (time and phase optimised) | 4.1e-6 | 5.8e-4 |
| aLIGO design, M = 60 Msun, f_low = 20 Hz | 1.5e-6 | 2.1e-4 |
| aLIGO design, M = 120 Msun | 3.9e-7 | 4.8e-5 |

One surrogate call takes 0.15 to 0.4 ms. One TEOBResumS-Dalí call takes 0.15 to 0.27 s on the
same CI runners (it depends on load), so the surrogate is about three orders of magnitude
faster.

![convergence](docs/figures/convergence_teob.png)

What the plot shows (full table: [docs/results](docs/results/teob_convergence_2026-12-01.md)):

- **Where e and l are defined matters most.** Labelling waveforms by the generator inputs at
  the starting frequency (red) leaves the periastron bursts inside the window winding
  through several cycles across the box. Labelling by e and l measured at the window start
  (blue) removes the winding.
  - With about 60 waveforms the median is 4.6e-5 against 9.9e-3, about 200 times better.
  - With about 500 the red median catches up (2.2e-6 against 4.1e-6), but its worst case is
    still 2.4e-2 against 5.8e-4, 40 times worse.
  - The blue box also covers one more dimension, the anomaly. See [docs/METHOD.md](docs/METHOD.md).
- **Aligned spins are the hard part** (green, 5-D). The median falls slowly, to 8.5e-4 at
  about 1800 waveforms. That is the open gap in the literature and the next research step,
  not a solved problem.

## How eccentricity is measured

`eccsur.measure_eccentricity` implements the standardised, waveform-based definition of
Shaikh et al. 2023 (arXiv:2302.11257), using pericentres from omega22 - omega22_circ.

- On the Newtonian toy model it recovers the Keplerian e(t) to about 1e-6 for e from 0.002
  to 0.25.
- On 8 TEOBResumS-Dalí waveforms (two with spin) it agrees with the reference
  `gw_eccentricity` package: e within a relative 4.8e-5, mean anomaly within 3.1e-4 rad
  ([results](docs/results/crosscheck_gw_eccentricity_2026-12-01.json)).
- Labels with e_omega22 < 0 are rejected rather than kept. This happens for a handful of
  very small eccentricities.
- TEOBResumS-Dalí is continuous as e0 tends to 0: its mismatch against the ecc = 0
  waveform scales as e0^2 (1e-10 at 1e-5, 1.5e-4 at 1e-2). So the explicit e = 0 anchor
  points are consistent with the eccentric runs.

## Install

```bash
pip install -e ".[dev]"
pytest              # 35 tests; the 3 TEOB tests are skipped unless EOBRun_module is installed
```

TEOBResumS-Dalí needs Linux, Colab or CI. The PyPI `teobresums` package is the quasi-circular
**GIOTTO** branch and its wrapper ignores `ecc` and `anomaly`, so build from a Dali tag:

```bash
sudo apt-get install -y libgsl-dev
git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git
cd teobresums/Python && pip install .
```

`eccsur generate --backend teob` checks first that the build really produces eccentric
waveforms.

## Quick start

```bash
BOX="--backend teob --bound q 1 3 --bound ecc 0 0.3 --bound anomaly 0 6.283185307179586 --periodic anomaly \
     --fix chi1 0 --fix chi2 0 --t-start -4000 --t-end 50 --reference-time -4000 --ecc-max 0.2 --jobs 4"
eccsur generate $BOX --n 512 --corners --out data/train.npz
eccsur generate $BOX --n 128 --method uniform --seed 7 --circular-fraction 0 --out data/test.npz
eccsur build    --train data/train.npz --out models/sur.npz
eccsur validate --model models/sur.npz --test data/test.npz --total-mass 60 120 --json results/val.json --plot results/worst.png
```

```python
from eccsur import Surrogate, measure_eccentricity
sur = Surrogate.load("models/sur.npz")
wf = sur(q=2.0, ecc=0.1, anomaly=1.0)   # e and l at t = -4000 M; wf.t in M, wf.h22 = amp*exp(-1j*phase), peak at t = 0
```

Use `--backend toy` to run the whole pipeline on any OS with a Newtonian eccentric inspiral.
It is for development only and says nothing about physics.

Benchmarks: `bash benchmarks/run_convergence.sh {f0|reference|spin} results` locally, or the
manual workflow *Benchmark (TEOBResumS-Dali)* on GitHub Actions. That workflow also runs the
`gw_eccentricity` cross-check.

## Layout

| Module | Purpose |
|---|---|
| `eccsur.generators` | TEOBResumS-Dalí (2,2) generator and Newtonian toy model; peak alignment |
| `eccsur.eccentricity` | standardised e_gw and mean anomaly from the waveform |
| `eccsur.sampling` | parameter boxes, Sobol/Halton/LHS designs, periodic and polar (e, l) coordinates |
| `eccsur.dataset` | aligned waveform sets; relabelling by reference e and l |
| `eccsur.reduced_basis`, `eccsur.surrogate` | SVD bases for amplitude and phase, quintic-RBF interpolation |
| `eccsur.metrics`, `eccsur.validate` | white and aLIGO-weighted mismatches, timing, reports |
| `benchmarks/` | convergence studies, summary plots, `gw_eccentricity` cross-check |
| `notebooks/colab_teob_dali.ipynb` | the same on Colab |

## Roadmap

- [x] TEOBResumS-Dalí built and tested in CI; surrogate pipeline with mismatches and benchmarks
- [x] Reference-time (e, l) labels with the standardised definition, cross-checked against `gw_eccentricity`
- [x] Non-spinning surrogate: median mismatch about 4e-6 over q 1 to 3, e up to 0.2, free anomaly
- [ ] Aligned spins to the same accuracy: compress the eccentric modulation (residual with respect to the quasi-circular waveform, eccentric harmonics, modulation functions) and sample more densely
- [ ] Higher modes
- [ ] Labels at a reference frequency (for example 10 or 20 Hz) as well as a reference time
- [ ] Use the surrogate to study how well small eccentricity can be measured: Fisher matrix first, then Bayesian runs (with relative binning or meshfree likelihoods)
- [ ] Compare with a learned surrogate (neural operator)

## References (checked on arXiv)

- TEOBResumS eccentric model: Chiaramello & Nagar, arXiv:2001.11736; Nagar, Bonino & Rettegno, arXiv:2101.08624. Code: https://github.com/teobresums/teobresums (GPL-3.0; not bundled here).
- Eccentricity definition: Shaikh et al., arXiv:2302.11257; `gw_eccentricity` package.
- Eccentric surrogates: Islam et al., *gwharmone*, arXiv:2504.12420; Nee et al., *NRSurE_q4NoSpin_22*, arXiv:2510.00106; Islam et al., *gwNRHME*, arXiv:2604.17868.
- Meshfree interpolation for fast parameter estimation: Sharma, Pathak, Roy & Sengupta, arXiv:2508.04172.
- Measuring eccentricity: Lower et al., arXiv:1806.05350; Saini, arXiv:2308.07565; Fumagalli et al., arXiv:2405.14945.

## License

MIT for this code. TEOBResumS is a separate GPL-3.0 project that you install yourself. This
repository does not include or modify its source.
