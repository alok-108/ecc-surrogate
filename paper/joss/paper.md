---
title: 'ecc-surrogate: Fast Multi-Mode Eccentric Gravitational-Wave Surrogates and Bayesian Inference Software'
tags:
  - Python
  - gravitational waves
  - astrophysics
  - reduced-order modeling
  - surrogate models
  - Bayesian inference
authors:
  - name: Alok Pandey
    affiliation: 1
affiliations:
  - name: Indian Institute of Technology Patna, Bihar, India
    index: 1
date: 08 December 2026
bibliography: paper.bib
---

# Summary

`ecc-surrogate` (`eccsur`) is an open-source Python package for constructing and deploying reduced-order surrogate models of eccentric binary-black-hole gravitational waveforms. Distributed on PyPI (`pip install ecc-surrogate`) with zero compiled runtime dependencies beyond NumPy and SciPy, it provides millisecond evaluation of four gravitational-wave multipoles `(2,2)`, `(2,1)`, `(3,3)`, and `(4,4)` trained on `SEOBNRv5EHM` and `TEOBResumS-Dalí`, along with drop-in `Bilby`, `PyCBC`, relative-binning, early-inspiral hybridization, analytical parameter Jacobians (plus optional `JAX` JIT acceleration), and conformal uncertainty gating.

# Statement of Need

Full Bayesian parameter estimation of eccentric compact binaries requires millions of waveform evaluations. Calling time-domain effective-one-body (EOB) integrators directly (`~81 ms` for `SEOBNRv5EHM`, `~202 ms` for `TEOBResumS-Dalí`) turns single-event analyses into multi-day cluster workloads and renders simulation-based inference training sets costly. Existing circular surrogates cannot represent eccentricity, while earlier eccentric surrogates often lack higher modes, aligned spins, standardized reference-frequency definitions, or drop-in `Bilby`/`PyCBC` packaging.

`ecc-surrogate` resolves these bottlenecks through:

1. **Standardized reference-time coordinate manifold (`peters_pn`):** Uses $(e_{\mathrm{gw}}, l_{\mathrm{gw}})$ at $t_{\mathrm{ref}} = -4000\,M$ [@Shaikh2023], $m$-parity-split co-orbital mode bases, and a Peters (1964) quadrupole flux embedding [@Peters1964] that cuts worst-case held-out mismatch by $\sim 14\times$ and beats deep-learning baselines (`FNO-1D`, `ResMLP`) by $38\times$ at fixed 5-D training budgets.
2. **Verified pretrained checkpoints & LVK compatibility:** Fetches SHA-256 verified models (`seobnr-v3`, `teob-v2`, `teob-e040-v3`, experimental `precessing-v3`), maps physical `reference_frequency` (Hz) into $t_{\mathrm{ref}}$, attaches $C^1$ 1.5PN/Peters early inspirals down to $20\,\mathrm{Hz}$ for lighter binaries (`4,051 -> 46,680` samples at $25\,M_\odot$), and plugs into `Bilby` [@Ashton2019] and `PyCBC` via registered entry points.
3. **End-to-end verification:** Benchmarked against 18 public SXS numerical-relativity runs ($8.2 \times 10^{-5}$ median mismatch for `seobnr-v3`), 4-detector H1–L1–V1–A1 `Bilby` $P$–$P$ calibration ($N=32$, combined $p=0.44$), and real GWOSC detections (`GW150914`, `GW170814`, `GW190521_074359`).

# References
