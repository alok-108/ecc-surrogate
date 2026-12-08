# Pretrained model cards

Generated from `eccsur.models.MODELS` (a test checks that this file and the registry agree).
Checkpoints are attached to GitHub releases and are not part of the PyPI wheel. Fetch them with
`eccsur download-model <name>` or `eccsur.load_model(<name>)`; both verify the SHA-256 below before use.

```bash
pip install ecc-surrogate
eccsur models                    # this table, in the terminal
eccsur download-model seobnr-v3  # verified copy in the cache; prints the path
```

```python
from eccsur import load_model
sur = load_model("seobnr-v3")
wf = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
```

Common to all models: geometric units with `h/nu` normalisation, time window `[-4000, +50] M` relative to the (2,2)
amplitude peak, eccentricity `ecc` and mean anomaly `anomaly` defined as the standardised `(e_gw, l_gw)` at
`t_ref = -4000 M` (see [METHOD.md §2](METHOD.md)). **Points outside the listed domain raise an error; the models
never extrapolate.** All accuracy numbers are mismatches (`1 - overlap`) on held-out waveforms of the
underlying model, measured by the project itself; they have not yet been reproduced independently.

| Name | Status | Kind | Underlying model | Size | Release |
|---|---|---|---|---:|---|
| `seobnr-v3` | validated | aligned | SEOBNRv5EHM (pyseobnr 0.3.7) | 46 MB | [v3.0.0](https://github.com/alok-108/ecc-surrogate/releases/download/v3.0.0/surrogate_v3_seobnr_5d_4mode.npz) |
| `teob-v2` | validated | aligned | TEOBResumS-Dali v1.1.2-Dali | 48 MB | [v2.0.0](https://github.com/alok-108/ecc-surrogate/releases/download/v2.0.0/surrogate_v2_teob_dali_5d_4mode.npz) |
| `teob-e040-v3` | validated | aligned | TEOBResumS-Dali v1.1.2-Dali | 77 MB | [v3.0.0](https://github.com/alok-108/ecc-surrogate/releases/download/v3.0.0/surrogate_v3_teob_5d_4mode_e040.npz) |
| `precessing-v3` | experimental | precessing | TEOBResumS-Dali v1.1.2-Dali (precessing) | 60 MB | [v3.0.0](https://github.com/alok-108/ecc-surrogate/releases/download/v3.0.0/surrogate_v3_teob_precessing_7d_4mode.npz) |

## `seobnr-v3`

- **Underlying model:** SEOBNRv5EHM (pyseobnr 0.3.7)
- **Domain:** `q` ∈ [1.0, 3.0], `chi1` ∈ [-0.5, 0.5], `chi2` ∈ [-0.5, 0.5], `ecc` ∈ [0.0, 0.2], `anomaly` ∈ [0.0, 2pi]
- **Modes:** (2,2), (2,1), (3,3), (4,4)
- **Training waveforms:** 2,936
- **Accuracy:** vs SEOBNRv5EHM, 107 held-out: (2,2) white 6.1e-6 median / 3.7e-4 max; aLIGO 60 Msun max 2.5e-4. vs 18 SXS NR runs: (2,2) median 8.2e-5, max 7.9e-4.
- **Limitations:** e_gw(-4000 M) <= 0.2 only. Largest NR error at the box corner q = 1, chi1 = -0.5 (SXS:BBH:0089, 7.9e-4, vs 3.0e-4 for SEOBNRv5EHM itself).
- **Aliases:** `seobnr`
- **File:** `surrogate_v3_seobnr_5d_4mode.npz` (46,406,662 bytes)
- **SHA-256:** `ee4362086dedf8557bea1af5dfa251d0414c7dcb3ed288b3bf70a673cb40523c`

## `teob-v2`

- **Underlying model:** TEOBResumS-Dali v1.1.2-Dali
- **Domain:** `q` ∈ [1.0, 3.0], `chi1` ∈ [-0.5, 0.5], `chi2` ∈ [-0.5, 0.5], `ecc` ∈ [0.0, 0.2], `anomaly` ∈ [0.0, 2pi]
- **Modes:** (2,2), (2,1), (3,3), (4,4)
- **Training waveforms:** 2,857
- **Accuracy:** vs TEOBResumS-Dali, 104 held-out: (2,2) white 1.4e-5 median / 3.5e-4 max; aLIGO 60 Msun max 5.1e-4. vs 18 SXS NR runs: (2,2) median 6.7e-4, max 1.1e-3.
- **Limitations:** e_gw(-4000 M) <= 0.2 only. NR fidelity is limited by TEOBResumS-Dali itself (about 8x further from NR than SEOBNRv5EHM); prefer seobnr-v3 unless TEOB is required.
- **Aliases:** `teob`
- **File:** `surrogate_v2_teob_dali_5d_4mode.npz` (48,029,484 bytes)
- **SHA-256:** `d14b5966e4dd4991f7d873bf8b161f0d47e76f367ea8cd46248f751c5e9704da`

## `teob-e040-v3`

- **Underlying model:** TEOBResumS-Dali v1.1.2-Dali
- **Domain:** `q` ∈ [1.0, 3.0], `chi1` ∈ [-0.5, 0.5], `chi2` ∈ [-0.5, 0.5], `ecc` ∈ [0.0, 0.4], `anomaly` ∈ [0.0, 2pi]
- **Modes:** (2,2), (2,1), (3,3), (4,4)
- **Training waveforms:** 3,281
- **Accuracy:** vs TEOBResumS-Dali, 111 held-out: (2,2) white 1.5e-4 median / 9.9e-3 max. By e: <0.1 median 2.5e-5 (max 7.7e-4); 0.3-0.4 median 1.6e-3 (max 9.9e-3).
- **Limitations:** Accuracy falls with eccentricity; worst case ~1e-2 above e = 0.3. For e <= 0.2 use teob-v2 (more accurate there). Not compared with NR above e = 0.2.
- **Aliases:** `teob-e040`
- **File:** `surrogate_v3_teob_5d_4mode_e040.npz` (76,764,795 bytes)
- **SHA-256:** `304060985c6adef1d61ee23c019f81c7b7ba119677f24fac680d10e7d583fe03`

## `precessing-v3` (experimental)

- **Underlying model:** TEOBResumS-Dali v1.1.2-Dali (precessing)
- **Domain:** `q` ∈ [1.0, 3.0], `chi1` ∈ [-0.4, 0.4], `chi2` ∈ [-0.4, 0.4], `chi1p` ∈ [0.0, 0.5], `phiJ` ∈ [0.0, 2pi], `ecc` ∈ [0.0, 0.2], `anomaly` ∈ [0.0, 2pi]
- **Modes:** (2,2), (2,1), (3,3), (4,4) co-precessing (all `l ≤ 4` inertial modes on output)
- **Training waveforms:** 2,572
- **Accuracy:** vs TEOBResumS-Dali, 79 held-out, complex strain, worst of 5 orientations: median 7.3e-4, p95 1.9e-2, max 8.1e-2 (61% < 1e-3, 91% < 1e-2).
- **Limitations:** EXPERIMENTAL. Single-spin precession only (chi2 aligned). Errors up to ~8e-2 at e > 0.15 (odd co-precessing modes). Experimental Bilby precessing adapter available (`eccsur_precessing_*`), but accuracy is not yet suitable for production PE or compared with NR.
- **Aliases:** `precessing`
- **File:** `surrogate_v3_teob_precessing_7d_4mode.npz` (59,901,143 bytes)
- **SHA-256:** `2ede171e1351dc9dbd06baa88b33bc5612031e7fed983a3c755f7213a67f81e0`

## Choosing a model

- Aligned spins, `e ≤ 0.2`, closest to numerical relativity: **`seobnr-v3`**.
- Need TEOBResumS-Dalí specifically, `e ≤ 0.2`: **`teob-v2`**.
- `0.2 < e ≤ 0.4`: **`teob-e040-v3`**, with errors up to ~1e-2 above `e = 0.3`; budget for it.
- Precessing spins: **`precessing-v3`** is for exploration only. It is not suitable for parameter estimation yet.
