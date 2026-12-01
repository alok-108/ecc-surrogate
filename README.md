# ecc-surrogate

Fast surrogate models for eccentric, aligned-spin, multi-mode binary-black-hole waveforms,
built to emulate the effective-one-body model **TEOBResumS-Dalí**. The goal is a waveform in
about a millisecond that can sit directly inside parameter estimation, so that we can answer
**how well residual eccentricity can be measured**.

> **Status (v0.4, Dec 2026): research prototype.** Every physics number below was produced by
> CI runs against real TEOBResumS-Dalí (built from the `v1.1.2-Dali` tag). Non-spinning and
> aligned-spin eccentric binaries are covered across `(2,2), (2,1), (3,3), (4,4)` over a
> 4000 M window ending just after merger; spin precession is not included yet.

## Results (real TEOBResumS-Dalí `v1.1.2-Dali`)

Labels are `e_ref` and mean anomaly `l_ref` measured at `t_ref = -4000 M` (the window start)
with the standardised waveform-based definition, leaving the anomaly free. Test points are
held out and drawn uniformly.

### 1. Surrogate accuracy & speed

| Model | Modes | Training waveforms | White (2,2) med / max | aLIGO 60 Msun med / max | aLIGO 120 Msun med / max | Single-call time |
|---|---|---:|---|---|---|---|
| Non-spinning `q 1-3, e <= 0.2` (3-D) | `(2,2)` | 441 | 4.1e-6 / 5.8e-4 | 1.5e-6 / 2.1e-4 | 3.9e-7 / 4.8e-5 | 0.2–0.6 ms |
| Aligned-spin `q 1-3, chi1,2 in [-0.5, 0.5], e <= 0.2` (5-D) | `(2,2)` | 3524 | 1.2e-5 / 2.6e-3 | 8.6e-6 / 5.6e-3 | 2.2e-6 / 1.7e-3 | 0.2–0.6 ms |
| **Aligned-spin multi-mode (5-D, LOO-adaptive)** | **`(2,2),(2,1),(3,3),(4,4)`** | **2137** | **3.6e-5 / 4.9e-3** | **3.5e-5 / 3.6e-3** | **9.1e-6 / 8.8e-4** | **1.7–2.0 ms** |

On the same CI runners, one TEOBResumS-Dalí call takes `150–330 ms` (`264 ms` with 4 modes),
giving **500–1000x** speedup for `(2,2)` and **135–153x** single-call (`~280x` batched) for
all four modes simultaneously. Higher modes are decomposed in the **co-orbital frame**
`h^{co}_{lm}(t) = h_{lm}(t) exp(+i (m/2) phi_22(t))`, which stays smooth through zero
amplitude for odd-`m` modes at equal mass/spin and matches TEOBResumS's internal polarization
sum (`compute_hpc`) to machine precision (`< 1e-12`).

![convergence](docs/figures/convergence_teob.png)

### 2. LOO-guided adaptive enrichment (5-D multi-mode, equal budget)

In 5-D aligned-spin space, uniform Sobol sampling leaves worst-case errors near high
eccentricity and extreme spin. Using exact Rippa leave-one-out residuals (`eccsur refine`)
for two adaptive enrichment rounds (`1552 -> 2137` waveforms) against uniform Sobol
(`2038` waveforms) on the same 104 held-out TEOBResumS-Dalí waveforms cuts worst-case
mismatches across every mode and polarization by **1.7x to 7.4x**:

| Metric (104 held-out TEOBResumS-Dalí waveforms) | Uniform Sobol (`N=2038`) med / max | LOO-Adaptive (`N=2137`) med / max | Max-error gain |
|---|---|---|---|
| `(2,2)` aLIGO 60 Msun | 2.8e-5 / 8.6e-3 | 3.5e-5 / **3.6e-3** | **2.3x** |
| `(2,2)` aLIGO 120 Msun | 7.2e-6 / 3.1e-3 | 9.1e-6 / **8.8e-4** | **3.6x** |
| `(2,1)` white | 5.5e-5 / 3.9e-1 | 4.7e-5 / **5.3e-2** | **7.4x** |
| `(3,3)` white | 4.8e-4 / 4.3e-2 | 5.1e-4 / **2.0e-2** | **2.1x** |
| `(4,4)` white | 8.6e-4 / 7.8e-2 | 9.6e-4 / **3.6e-2** | **2.1x** |
| 4-mode polarization `iota = 60°` (aLIGO 60 Msun) | 1.0e-4 / 1.6e-2 | 1.0e-4 / **4.8e-3** | **3.3x** |
| 4-mode polarization `iota = 90°` (aLIGO 60 Msun) | 1.2e-4 / 1.9e-2 | 1.4e-4 / **6.5e-3** | **2.9x** |

![Multi-mode adaptive comparison](docs/figures/teob_v04_multimode_adaptive.png)

### 3. How well can we measure residual eccentricity?

Using the 5-D aligned-spin multi-mode TEOBResumS-Dalí surrogate inside a fixed-grid Fisher
Information Matrix (`eccsur measurability`, non-singular Cartesian `(e_x, e_y)` basis) and
Cutler–Vallisneri systematic-bias calculator (full tables:
[teob_v04_science_2026-12-01.md](docs/results/teob_v04_science_2026-12-01.md)):

- **Detector comparison (`q = 2.0, chi1 = 0.2, chi2 = -0.1, SNR = 20`, scaling as `1/SNR`):**
  At `M = 60 Msun` (`f_start = 18.7 Hz`), the `3 sigma` minimum measurable eccentricity is
  `e_min(20 Hz) ~ 0.126` in **aLIGO Design**, `0.103` in **LIGO A+ / LIGO-India**, and
  `0.100` in **ET-D**. At `M = 120 Msun`, low-frequency sensitivity in `A+` and `ET-D`
  drops `e_min(20 Hz)` to **`0.065` (A+)** and **`0.045` (ET-D)** at `SNR = 20` (conservative
  upper bounds for 3G detectors since the `4000 M` window starts at `9.4 Hz`; at `SNR = 100`,
  `ET-D` reaches `e_min(20 Hz) < 0.009`).
- **Strong `(e, chi_eff)` degeneracy & higher-mode degeneracy breaking:**
  In `LIGO A+`, `rho(e, chi_eff) = +0.71` at `60 Msun`. Including higher modes
  `(2,1), (3,3), (4,4)` for an unequal-mass binary (`q = 2.5, M = 80 Msun, SNR = 20`) cuts
  `sigma(chi_eff)` by **3.45x** (`0.208 -> 0.060`) and tightens `sigma_e` by **6.2%** at
  edge-on inclination.
- **Circular-template spin bias (Cutler–Vallisneri):**
  Recovering an eccentric TEOBResumS-Dalí signal (`M = 60 Msun`, `LIGO A+`) with a
  quasi-circular template biases effective spin **negatively** (eccentric inspiral shortening
  mimics anti-aligned spin): `Delta chi_eff = -0.114` at `e_ref = 0.02`, `-0.282` at
  `e_ref = 0.05`. This exceeds `1 sigma` statistical uncertainty at `e_ref ~ 0.042` (`SNR = 20`)
  and `e_ref ~ 0.017` (`SNR = 50`) — **well before eccentricity is `3 sigma` detectable**.

![Measurability and spin bias](docs/figures/teob_v04_measurability.png)

### 4. Zero-inverse-crime relative-binning Bayesian PE recovery

Injecting a **genuine held-out TEOBResumS-Dalí waveform** (`M = 60 Msun, q = 1.852,
chi_eff = -0.336, e_ref = 0.0603`, `LIGO A+`, `SNR = 25`) and recovering all 6 parameters
using the 5-D surrogate inside `RelativeBinningLikelihood` (`77` frequency bins,
`|logL_RB - logL_exact| = 0.24` out of `308.4` = `0.08%`) completes in **`16.9 s`** on CPU:

- Recovered **`e_ref = 0.0588 ± 0.0264`** (truth `0.0603`, Fisher `1 sigma = 0.0317`),
  **`M_tot = 60.26 ± 0.86`**, **`q = 1.860 ± 0.100`**, **`chi_eff = -0.312 ± 0.045`**.
- On a real TEOBResumS-Dalí quasi-circular null injection (`e_true = 0.0`), the posterior
  centres on `(e_x, e_y) = (-0.003 ± 0.027, -0.003 ± 0.028)` with 95% upper limit `e_ref < 0.070`.

![Relative-binning Bayesian recovery](docs/figures/teob_v04_pe_recovery.png)

### Key lessons from earlier ablations (`v0.2`–`v0.3`)

Full tables: [teob_convergence_2026-12-01.md](docs/results/teob_convergence_2026-12-01.md),
[ablation figure](docs/figures/ablation_spin_teob.png), [docs/METHOD.md](docs/METHOD.md).

- **Reference-time labels beat `f0` labels by 40–200x:** labelling `(e, l)` at `t_ref = -4000 M`
  eliminates radial-phase winding across the box.
- **`(chi_eff, chi_a)` + Rippa LOO length scales cut 5-D error 14x** (`1.7e-4 -> 1.2e-5` median
  at 3524 waveforms); both ingredients are required together (`chi_eff` receives 4–5x the
  resolution of `q, e`; `chi_a` receives ~0.4x).
- **Standardised eccentricity (`eccsur.measure_eccentricity`):** agrees with `gw_eccentricity`
  to `4.8e-5` relative in `e` and `3.1e-4 rad` in mean anomaly across 8 TEOBResumS-Dalí cases
  ([crosscheck](docs/results/crosscheck_gw_eccentricity_2026-12-01.json)), and now also
  supports physical reference-frequency evaluation (`measure_at_frequency`, `evolve_ecc_peters`).

## Install

```bash
pip install -e ".[dev]"
pytest              # 57 tests (4 TEOB tests skipped unless EOBRun_module is installed)
```

TEOBResumS-Dalí needs Linux, Colab or CI. The PyPI `teobresums` package is the quasi-circular
**GIOTTO** branch and its wrapper ignores `ecc` and `anomaly`, so build from a Dali tag:

```bash
sudo apt-get install -y libgsl-dev
git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git
cd teobresums/Python && pip install .
```

## Quick start

```bash
# 1. Generate multi-mode aligned-spin training and test sets
BOX="--backend teob --bound q 1 3 --bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5 \
     --bound ecc 0 0.3 --bound anomaly 0 6.283185307179586 --periodic anomaly \
     --t-start -4000 --t-end 50 --reference-time -4000 --ecc-max 0.2 --modes 22,21,33,44 --jobs 4"
eccsur generate $BOX --n 1800 --corners --out data/train.npz
eccsur generate $BOX --n 128 --method uniform --seed 7 --circular-fraction 0 --out data/test.npz

# 2. Fit, adaptively refine high-LOO-error pockets, and validate
eccsur build    --train data/train.npz --spin-basis eff --tune-scales --out models/sur.npz
eccsur refine   --train data/train.npz --model models/sur.npz --n-add 300 --jobs 4 --out data/train_ref.npz
eccsur build    --train data/train_ref.npz --spin-basis eff --tune-scales --out models/sur_ref.npz
eccsur validate --model models/sur_ref.npz --test data/test.npz --total-mass 60 120 --json results/val.json

# 3. Residual eccentricity measurability, Cutler-Vallisneri spin bias, and relative-binning PE
eccsur measurability --model models/sur_ref.npz --detectors aligo aplus ce et_d --masses 40 60 80 100 120 \
                     --snr 20 --json results/meas.json --plot results/meas.png
eccsur pe-demo       --model models/sur_ref.npz --detector aplus --total-mass 60 --snr 25 --ecc 0.06 \
                     --json results/pe.json --plot results/pe.png
```

```python
from eccsur import Surrogate, fisher_analysis, measure_at_frequency
sur = Surrogate.load("models/sur_ref.npz")
wf = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
hp, hc = wf.polarizations(inclination=1.05, phi_ref=0.0)   # all stored modes (2,2)+(2,1)+(3,3)+(4,4)
res = fisher_analysis(sur, {"q": 2.0, "chi1": 0.2, "chi2": -0.1, "ecc": 0.0, "anomaly": 0.0}, 60.0, psd="aplus")
```

Use `--backend toy` to run the entire pipeline locally on any OS (development/testing only;
not physics). Run the full CI science suite via `python benchmarks/run_v04_science.py` or the
manual GitHub Actions workflow *Benchmark (TEOBResumS-Dali)* (`only_v04_science=true`).

## Layout

| Module | Purpose |
|---|---|
| `eccsur.modes` | TEOBResumS `KINDEX` mode map, Wigner-$d$ `${}_{-2}Y_{\ell m}`, co-orbital transforms, polarisation synthesis |
| `eccsur.generators` | TEOBResumS-Dalí multi-mode generator and Newtonian toy backend; peak alignment |
| `eccsur.eccentricity` | standardised `e_gw`, `l_gw`, reference-frequency mapping (`measure_at_frequency`), Peters scaling |
| `eccsur.sampling` | parameter boxes, Sobol/Halton/LHS designs, periodic and polar `(e, l)` coordinates, `(chi_eff, chi_a)` |
| `eccsur.dataset` | aligned multi-mode waveform sets, reference relabelling, dataset concatenation |
| `eccsur.reduced_basis`, `eccsur.surrogate` | SVD bases, co-orbital multi-mode RBF interpolation, exact Rippa LOO tuning |
| `eccsur.adaptive` | LOO-guided kriging-believer batch enrichment with node-crowding protection |
| `eccsur.metrics`, `eccsur.validate` | white & PSD mismatches (`aligo`, `aplus`, `ce`, `et_d`), real-strain polarization mismatch, reports |
| `eccsur.measurability` | fixed-grid Fisher matrix (`e_x, e_y`), distinguishability threshold, Cutler–Vallisneri spin bias |
| `eccsur.likelihood` | exact & relative-binning (sparse-DFT) frequency-domain likelihoods, affine-invariant ensemble MCMC |
| `benchmarks/` | convergence studies, `gw_eccentricity` cross-check, full v0.4.0 science benchmark |
| `notebooks/colab_teob_dali.ipynb` | Colab runner |

## Roadmap

- [x] TEOBResumS-Dalí built and tested in CI; surrogate pipeline with mismatches and benchmarks
- [x] Reference-time `(e, l)` labels with the standardised definition, cross-checked against `gw_eccentricity`
- [x] Non-spinning 3-D surrogate: median white mismatch `4.1e-6` (`q 1-3, e <= 0.2`)
- [x] Aligned spins (5-D): `(chi_eff, chi_a)` + Rippa LOO length scales, median `1.2e-5` at 3524 waveforms
- [x] Multi-mode aligned-spin eccentric surrogate (`(2,2), (2,1), (3,3), (4,4)`) in co-orbital frame
- [x] LOO-guided adaptive enrichment (`eccsur refine`) cutting worst-case 5-D multi-mode errors 2–7x
- [x] Reference-frequency eccentricity mapping (`10 / 20 Hz`) + Peters radiation-reaction helper
- [x] Residual eccentricity measurability (`aLIGO`, `A+`, `CE`, `ET-D`), Cutler–Vallisneri spin bias, and zero-inverse-crime relative-binning Bayesian PE recovery
- [ ] Extend inspiral window (`-10000 M` or eccentric-harmonic / modulation compression) for full low-frequency 3G (`5 Hz`) coverage and lower SVD rank
- [ ] Compare against NR eccentric catalogues (`SXS` / `RIT`) for TEOBResumS-Dalí waveform systematics
- [ ] Compare with a learned neural-operator surrogate

## References (checked on arXiv)

- TEOBResumS eccentric model: Chiaramello & Nagar, arXiv:2001.11736; Nagar, Bonino & Rettegno, arXiv:2101.08624. Code: https://github.com/teobresums/teobresums (GPL-3.0; not bundled here).
- Eccentricity definition: Shaikh et al., arXiv:2302.11257; `gw_eccentricity` package.
- Eccentric surrogates: Islam et al., *gwharmone*, arXiv:2504.12420; Nee et al., *NRSurE_q4NoSpin_22*, arXiv:2510.00106; Islam et al., *gwNRHME*, arXiv:2604.17868.
- Relative binning & meshfree PE: Zackay, Dai & Venumadhav, arXiv:1806.08792; Sharma, Pathak, Roy & Sengupta, arXiv:2508.04172.
- Measuring residual eccentricity & spin bias: Cutler & Vallisneri, PRD 76, 104018 (2007); Lower et al., arXiv:1806.05350; Saini, arXiv:2308.07565; Fumagalli et al., arXiv:2405.14945.

## License

MIT for this code. TEOBResumS is a separate GPL-3.0 project that you install yourself. This
repository does not include or modify its source.
