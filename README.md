# ecc-surrogate

Fast surrogate models for the (2,2) mode of eccentric binary-black-hole waveforms, built to
emulate the effective-one-body model **TEOBResumS-Dalí**. The goal is a waveform in under
a millisecond that can sit inside parameter estimation, so that we can ask **how well
residual eccentricity can be measured**.

> **Status (v0.3, Dec 2026): research prototype.** Every number below was produced by CI
> runs against real TEOBResumS-Dalí (built from the `v1.1.2-Dali` tag). The waveform is the
> (2,2) mode over a 4000 M window ending just after merger. Non-spinning and aligned-spin
> eccentric binaries are covered; precession and higher modes are not yet.

## Results so far (TEOBResumS-Dalí)

Labels are e and l measured at t_ref = -4000 M (the window start), with the mean anomaly
free. Test points are held out and drawn uniformly.

| Box | Training waveforms | White mismatch, median / max | aLIGO 60 Msun, median / max | aLIGO 120 Msun, median / max |
|---|---|---|---|---|
| q 1-3, e <= 0.2, no spin (3-D) | 441 | 4.1e-6 / 5.8e-4 | 1.5e-6 / 2.1e-4 | 3.9e-7 / 4.8e-5 |
| q 1-3, chi1 and chi2 in [-0.5, 0.5], e <= 0.2 (5-D) | 3524 | 1.2e-5 / 2.6e-3 | 8.6e-6 / 5.6e-3 | 2.2e-6 / 1.7e-3 |

The aLIGO mismatches use the analytic zero-detuned high-power PSD with f_low = 20 Hz. One
surrogate call takes 0.2 to 0.6 ms. One TEOBResumS-Dalí call takes 0.15 to 0.33 s on the
same CI runners, so the surrogate is roughly 500 to 1000 times faster.

![convergence](docs/figures/convergence_teob.png)

What the plot shows (full tables: [docs/results](docs/results/teob_convergence_2026-12-01.md)):

- **Where e and l are defined matters most.** Labelling waveforms by the generator inputs at
  the starting frequency (red) leaves the periastron bursts inside the window winding
  through several cycles across the box. Labelling by e and l measured at the window start
  (blue) removes the winding.
  - With about 60 waveforms the median is 4.6e-5 against 9.9e-3, about 200 times better.
  - With about 500 the red median catches up (2.2e-6 against 4.1e-6), but its worst case is
    still 2.4e-2 against 5.8e-4, 40 times worse.
  - The blue box also covers one more dimension, the anomaly. See [docs/METHOD.md](docs/METHOD.md).
- **Aligned spins need the right coordinates and length scales** (green). Interpolating in
  (chi_eff, chi_a) with per-parameter length scales tuned by exact leave-one-out error
  lowers the 5-D median 14 times (1.7e-4 to 1.2e-5 at 3524 waveforms) and the worst case
  7 times. The ablation ([figure](docs/figures/ablation_spin_teob.png)) shows that both
  parts are needed:
  - tuning alone gives about 2 times;
  - the chi_eff basis without tuning gives nothing (tested together with the twin split);
  - splitting off the quasi-circular twin adds nothing on top.

  The learned scales make physical sense: chi_eff gets 4 to 5 times the resolution of q and
  e, and chi_a about half. The error falls about 4 times per doubling of N.
- **What is still hard:** high eccentricity with spins. In the 5-D model with 3524
  waveforms:
  - the median is 5e-6 for e < 0.05 and 2.2e-4 for e between 0.15 and 0.2;
  - the worst point is 2.6e-3;
  - 81% of test points are below 1e-4 and 94% below 1e-3.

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
pytest              # 41 tests; the 3 TEOB tests are skipped unless EOBRun_module is installed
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

For aligned spins, add `--bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5` (instead of `--fix`)
when generating, and build with the configuration that won the ablation:

```bash
eccsur build --train data/train.npz --spin-basis eff --tune-scales --out models/sur_spin.npz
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
| `eccsur.reduced_basis`, `eccsur.surrogate` | SVD bases, quintic-RBF interpolation, LOO-tuned length scales, optional quasi-circular twin split |
| `eccsur.metrics`, `eccsur.validate` | white and aLIGO-weighted mismatches, timing, reports |
| `benchmarks/` | convergence studies, summary plots, `gw_eccentricity` cross-check |
| `notebooks/colab_teob_dali.ipynb` | the same on Colab |

## Roadmap

- [x] TEOBResumS-Dalí built and tested in CI; surrogate pipeline with mismatches and benchmarks
- [x] Reference-time (e, l) labels with the standardised definition, cross-checked against `gw_eccentricity`
- [x] Non-spinning surrogate: median mismatch about 4e-6 over q 1 to 3, e up to 0.2, free anomaly
- [x] Aligned spins: (chi_eff, chi_a) coordinates with LOO-tuned length scales, median 1.2e-5 at 3524 waveforms
- [ ] Bring the high-eccentricity worst case down: more points near e_max (greedy or adaptive placement), eccentric harmonics, modulation functions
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
