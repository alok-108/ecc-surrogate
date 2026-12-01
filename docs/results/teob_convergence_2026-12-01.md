# TEOBResumS-Dalí benchmark results (CI, 1 Dec 2026)

Window -4000 M to +50 M, (2,2) mode. Mismatches are white-noise (time/phase optimised) unless labelled aLIGO (analytic zero-detuned high-power PSD, f_low = 20 Hz). Model time is the TEOBResumS-Dalí call on a loaded 2-core CI runner.

## Main comparison

- f0: q in [1,3], e0 in [0,0.2] at M f0 = 0.004, anomaly fixed (2-D).
- reference: q in [1,3], e and l measured at t = -4000 M with e <= 0.2, anomaly free (3-D).
- spin: as reference, plus chi1 and chi2 in [-0.5, 0.5] (5-D).

| experiment | N train | N test | SVD ranks | white median | white max | aLIGO 60 Msun median / max | aLIGO 120 Msun median / max | surrogate [ms] | model [ms] |
|---|---|---|---|---|---|---|---|---|---|
| f0 | 68 | 128 | 36/44 | 9.9e-03 | 4.1e-01 | 4.3e-03 / 1.3e-01 | 9.3e-04 / 2.7e-02 | 0.20 | 337 |
| f0 | 132 | 128 | 43/52 | 2.5e-03 | 2.9e-01 | 1.0e-03 / 9.8e-02 | 2.1e-04 / 2.2e-02 | 0.39 | 337 |
| f0 | 260 | 128 | 47/57 | 1.3e-04 | 1.2e-01 | 5.9e-05 / 4.7e-02 | 1.2e-05 / 1.3e-02 | 0.23 | 337 |
| f0 | 516 | 128 | 50/59 | 2.2e-06 | 2.4e-02 | 1.2e-06 / 1.1e-02 | 2.8e-07 / 3.1e-03 | 0.23 | 337 |
| reference-direct | 57 | 96 | 35/43 | 4.6e-05 | 3.4e-02 | 1.7e-05 / 3.0e-02 | 4.7e-06 / 6.3e-03 | 0.22 | 329 |
| reference-direct | 112 | 96 | 44/53 | 1.7e-05 | 4.2e-03 | 8.8e-06 / 3.3e-03 | 2.2e-06 / 8.8e-04 | 0.42 | 329 |
| reference-direct | 222 | 96 | 51/63 | 1.4e-05 | 1.4e-03 | 6.2e-06 / 1.2e-03 | 1.5e-06 / 3.2e-04 | 0.28 | 329 |
| reference-direct | 441 | 96 | 54/68 | 4.1e-06 | 5.8e-04 | 1.5e-06 / 2.1e-04 | 3.9e-07 / 4.8e-05 | 0.28 | 329 |
| spin-direct | 446 | 104 | 93/98 | 3.1e-03 | 1.2e-01 | 3.7e-03 / 1.4e-01 | 9.8e-04 / 3.4e-02 | 0.33 | 331 |
| spin-direct | 886 | 104 | 99/104 | 1.5e-03 | 4.0e-02 | 1.9e-03 / 6.4e-02 | 4.6e-04 / 1.8e-02 | 0.37 | 331 |
| spin-direct | 1768 | 104 | 103/107 | 8.5e-04 | 3.1e-02 | 6.9e-04 / 4.4e-02 | 1.8e-04 / 1.8e-02 | 0.44 | 331 |
| spin-direct | 3524 | 104 | 105/108 | 1.7e-04 | 1.8e-02 | 1.5e-04 / 3.2e-02 | 3.8e-05 / 9.9e-03 | 0.52 | 331 |
| spin-eff-tuned | 446 | 104 | 93/98 | 7.1e-04 | 5.4e-02 | 4.7e-04 / 3.1e-02 | 1.1e-04 / 8.0e-03 | 0.36 | 331 |
| spin-eff-tuned | 886 | 104 | 99/104 | 1.6e-04 | 1.6e-02 | 1.3e-04 / 9.8e-03 | 3.1e-05 / 3.9e-03 | 0.39 | 331 |
| spin-eff-tuned | 1768 | 104 | 103/107 | 4.3e-05 | 8.2e-03 | 3.0e-05 / 7.5e-03 | 7.5e-06 / 2.6e-03 | 0.46 | 331 |
| spin-eff-tuned | 3524 | 104 | 105/108 | 1.2e-05 | 2.6e-03 | 8.6e-06 / 5.6e-03 | 2.2e-06 / 1.7e-03 | 0.56 | 331 |

## Aligned-spin ablation (5-D)

- direct: amplitude and phase interpolated as they are.
- tuned: per-parameter length scales chosen by leave-one-out error.
- eff: (chi_eff, chi_a) coordinates.
- circ: quasi-circular twin times an eccentric correction.

From an earlier run with N up to about 1800: circ alone gave 8.7e-4 and circ-eff without tuning gave 9.4e-4 (median, N = 1768). Neither helps without tuning.

| experiment | N train | N test | SVD ranks | white median | white max | aLIGO 60 Msun median / max | aLIGO 120 Msun median / max | surrogate [ms] | model [ms] |
|---|---|---|---|---|---|---|---|---|---|
| spin-circ-eff-tuned | 446 | 104 | 75/121 | 6.1e-04 | 4.9e-02 | 4.5e-04 / 2.9e-02 | 1.2e-04 / 7.6e-03 | 0.59 | 331 |
| spin-circ-eff-tuned | 886 | 104 | 80/128 | 1.4e-04 | 1.5e-02 | 1.3e-04 / 9.0e-03 | 3.4e-05 / 4.8e-03 | 0.62 | 331 |
| spin-circ-eff-tuned | 1768 | 104 | 83/132 | 5.1e-05 | 8.9e-03 | 4.4e-05 / 7.2e-03 | 1.1e-05 / 2.5e-03 | 0.70 | 331 |
| spin-circ-eff-tuned | 3524 | 104 | 84/135 | 1.2e-05 | 2.9e-03 | 9.0e-06 / 5.9e-03 | 2.0e-06 / 2.2e-03 | 0.84 | 331 |
| spin-direct | 446 | 104 | 93/98 | 3.1e-03 | 1.2e-01 | 3.7e-03 / 1.4e-01 | 9.8e-04 / 3.4e-02 | 0.33 | 331 |
| spin-direct | 886 | 104 | 99/104 | 1.5e-03 | 4.0e-02 | 1.9e-03 / 6.4e-02 | 4.6e-04 / 1.8e-02 | 0.37 | 331 |
| spin-direct | 1768 | 104 | 103/107 | 8.5e-04 | 3.1e-02 | 6.9e-04 / 4.4e-02 | 1.8e-04 / 1.8e-02 | 0.44 | 331 |
| spin-direct | 3524 | 104 | 105/108 | 1.7e-04 | 1.8e-02 | 1.5e-04 / 3.2e-02 | 3.8e-05 / 9.9e-03 | 0.52 | 331 |
| spin-direct-tuned | 446 | 104 | 93/98 | 2.1e-03 | 6.9e-02 | 1.8e-03 / 7.3e-02 | 4.7e-04 / 1.9e-02 | 0.33 | 331 |
| spin-direct-tuned | 886 | 104 | 99/104 | 1.1e-03 | 3.6e-02 | 1.1e-03 / 4.4e-02 | 2.7e-04 / 1.6e-02 | 0.58 | 331 |
| spin-direct-tuned | 1768 | 104 | 103/107 | 2.9e-04 | 1.6e-02 | 2.4e-04 / 2.3e-02 | 6.2e-05 / 8.4e-03 | 0.43 | 331 |
| spin-direct-tuned | 3524 | 104 | 105/108 | 8.9e-05 | 1.2e-02 | 7.3e-05 / 1.4e-02 | 2.0e-05 / 6.7e-03 | 0.57 | 331 |
| spin-eff-tuned | 446 | 104 | 93/98 | 7.1e-04 | 5.4e-02 | 4.7e-04 / 3.1e-02 | 1.1e-04 / 8.0e-03 | 0.36 | 331 |
| spin-eff-tuned | 886 | 104 | 99/104 | 1.6e-04 | 1.6e-02 | 1.3e-04 / 9.8e-03 | 3.1e-05 / 3.9e-03 | 0.39 | 331 |
| spin-eff-tuned | 1768 | 104 | 103/107 | 4.3e-05 | 8.2e-03 | 3.0e-05 / 7.5e-03 | 7.5e-06 / 2.6e-03 | 0.46 | 331 |
| spin-eff-tuned | 3524 | 104 | 105/108 | 1.2e-05 | 2.6e-03 | 8.6e-06 / 5.6e-03 | 2.2e-06 / 1.7e-03 | 0.56 | 331 |

## Non-spinning variants (3-D)

| experiment | N train | N test | SVD ranks | white median | white max | aLIGO 60 Msun median / max | aLIGO 120 Msun median / max | surrogate [ms] | model [ms] |
|---|---|---|---|---|---|---|---|---|---|
| reference-circ | 57 | 96 | 30/44 | 2.3e-05 | 3.9e-02 | 1.1e-05 / 3.2e-02 | 2.4e-06 / 6.7e-03 | 0.36 | 329 |
| reference-circ | 112 | 96 | 36/58 | 1.2e-05 | 1.0e-02 | 5.5e-06 / 6.6e-03 | 1.1e-06 / 1.8e-03 | 0.39 | 329 |
| reference-circ | 222 | 96 | 41/69 | 1.8e-05 | 1.3e-03 | 8.7e-06 / 9.3e-04 | 2.2e-06 / 2.6e-04 | 0.43 | 329 |
| reference-circ | 441 | 96 | 44/77 | 5.4e-06 | 5.6e-04 | 2.1e-06 / 2.0e-04 | 5.5e-07 / 4.5e-05 | 0.43 | 329 |
| reference-circ-tuned | 57 | 96 | 30/44 | 2.1e-05 | 3.5e-02 | 1.2e-05 / 2.3e-02 | 2.9e-06 / 5.3e-03 | 0.42 | 329 |
| reference-circ-tuned | 112 | 96 | 36/58 | 1.2e-05 | 1.0e-02 | 5.5e-06 / 6.6e-03 | 1.1e-06 / 1.8e-03 | 0.44 | 329 |
| reference-circ-tuned | 222 | 96 | 41/69 | 3.1e-05 | 1.8e-03 | 1.2e-05 / 1.6e-03 | 2.6e-06 / 4.5e-04 | 0.42 | 329 |
| reference-circ-tuned | 441 | 96 | 44/77 | 7.3e-06 | 4.7e-04 | 3.8e-06 / 1.7e-04 | 8.0e-07 / 3.7e-05 | 0.43 | 329 |
| reference-direct | 57 | 96 | 35/43 | 4.6e-05 | 3.4e-02 | 1.7e-05 / 3.0e-02 | 4.7e-06 / 6.3e-03 | 0.22 | 329 |
| reference-direct | 112 | 96 | 44/53 | 1.7e-05 | 4.2e-03 | 8.8e-06 / 3.3e-03 | 2.2e-06 / 8.8e-04 | 0.42 | 329 |
| reference-direct | 222 | 96 | 51/63 | 1.4e-05 | 1.4e-03 | 6.2e-06 / 1.2e-03 | 1.5e-06 / 3.2e-04 | 0.28 | 329 |
| reference-direct | 441 | 96 | 54/68 | 4.1e-06 | 5.8e-04 | 1.5e-06 / 2.1e-04 | 3.9e-07 / 4.8e-05 | 0.28 | 329 |
