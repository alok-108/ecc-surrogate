"""Registry of the published pretrained checkpoints, with checksum-verified download and caching.

Checkpoints are too large for the PyPI wheel, so they are attached to GitHub releases and
fetched on demand::

    from eccsur import load_model
    sur = load_model("seobnr-v3")        # downloads once, verifies SHA-256, caches

    $ eccsur models                      # list names, domains and status
    $ eccsur download-model seobnr-v3    # print the cached path

The cache directory is ``$ECCSUR_CACHE`` if set, else ``%LOCALAPPDATA%\\eccsur`` on Windows and
``$XDG_CACHE_HOME/eccsur`` (default ``~/.cache/eccsur``) elsewhere. A file in the cache is used
only if its SHA-256 matches the registry; anything else is downloaded again.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["MODELS", "ModelCard", "ChecksumError", "cache_dir", "list_models", "model_info",
           "download_model", "load_model", "sha256_file"]

_REPO = "https://github.com/alok-108/ecc-surrogate/releases/download"


@dataclass(frozen=True)
class ModelCard:
    """Everything needed to fetch, check and responsibly use one checkpoint."""

    name: str
    filename: str
    release: str
    sha256: str
    size: int
    kind: str  # "aligned" | "precessing"
    backend: str
    status: str  # "validated" | "experimental"
    domain: dict
    modes: tuple
    window: tuple
    n_train: int
    accuracy: str
    limitations: str
    aliases: tuple = field(default_factory=tuple)

    @property
    def url(self) -> str:
        return f"{_REPO}/{self.release}/{self.filename}"


_ALIGNED_MODES = ((2, 2), (2, 1), (3, 3), (4, 4))
_BOX5 = {"q": (1.0, 3.0), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5), "ecc": (0.0, 0.2), "anomaly": (0.0, "2pi")}

MODELS: dict[str, ModelCard] = {m.name: m for m in (
    ModelCard(
        name="seobnr-v3", filename="surrogate_v3_seobnr_5d_4mode.npz", release="v3.0.0",
        sha256="ee4362086dedf8557bea1af5dfa251d0414c7dcb3ed288b3bf70a673cb40523c", size=46406662,
        kind="aligned", backend="SEOBNRv5EHM (pyseobnr 0.3.7)", status="validated",
        domain=_BOX5, modes=_ALIGNED_MODES, window=(-4000.0, 50.0), n_train=2936,
        accuracy="vs SEOBNRv5EHM, 107 held-out: (2,2) white 6.1e-6 median / 3.7e-4 max; aLIGO 60 Msun "
                 "max 2.5e-4. vs 18 SXS NR runs: (2,2) median 8.2e-5, max 7.9e-4.",
        limitations="e_gw(-4000 M) <= 0.2 only. Largest NR error at the box corner q = 1, chi1 = -0.5 "
                    "(SXS:BBH:0089, 7.9e-4, vs 3.0e-4 for SEOBNRv5EHM itself).",
        aliases=("seobnr",)),
    ModelCard(
        name="teob-v2", filename="surrogate_v2_teob_dali_5d_4mode.npz", release="v2.0.0",
        sha256="d14b5966e4dd4991f7d873bf8b161f0d47e76f367ea8cd46248f751c5e9704da", size=48029484,
        kind="aligned", backend="TEOBResumS-Dali v1.1.2-Dali", status="validated",
        domain=_BOX5, modes=_ALIGNED_MODES, window=(-4000.0, 50.0), n_train=2857,
        accuracy="vs TEOBResumS-Dali, 104 held-out: (2,2) white 1.4e-5 median / 3.5e-4 max; aLIGO 60 Msun "
                 "max 5.1e-4. vs 18 SXS NR runs: (2,2) median 6.7e-4, max 1.1e-3.",
        limitations="e_gw(-4000 M) <= 0.2 only. NR fidelity is limited by TEOBResumS-Dali itself "
                    "(about 8x further from NR than SEOBNRv5EHM); prefer seobnr-v3 unless TEOB is required.",
        aliases=("teob",)),
    ModelCard(
        name="teob-e040-v3", filename="surrogate_v3_teob_5d_4mode_e040.npz", release="v3.0.0",
        sha256="304060985c6adef1d61ee23c019f81c7b7ba119677f24fac680d10e7d583fe03", size=76764795,
        kind="aligned", backend="TEOBResumS-Dali v1.1.2-Dali", status="validated",
        domain={**_BOX5, "ecc": (0.0, 0.4)}, modes=_ALIGNED_MODES, window=(-4000.0, 50.0), n_train=3281,
        accuracy="vs TEOBResumS-Dali, 111 held-out: (2,2) white 1.5e-4 median / 9.9e-3 max. By e: "
                 "<0.1 median 2.5e-5 (max 7.7e-4); 0.3-0.4 median 1.6e-3 (max 9.9e-3).",
        limitations="Accuracy falls with eccentricity; worst case ~1e-2 above e = 0.3. For e <= 0.2 use "
                    "teob-v2 (more accurate there). Not compared with NR above e = 0.2.",
        aliases=("teob-e040",)),
    ModelCard(
        name="precessing-v3", filename="surrogate_v3_teob_precessing_7d_4mode.npz", release="v3.0.0",
        sha256="2ede171e1351dc9dbd06baa88b33bc5612031e7fed983a3c755f7213a67f81e0", size=59901143,
        kind="precessing", backend="TEOBResumS-Dali v1.1.2-Dali (precessing)", status="experimental",
        domain={"q": (1.0, 3.0), "chi1": (-0.4, 0.4), "chi2": (-0.4, 0.4), "chi1p": (0.0, 0.5),
                "phiJ": (0.0, "2pi"), "ecc": (0.0, 0.2), "anomaly": (0.0, "2pi")},
        modes=_ALIGNED_MODES, window=(-4000.0, 50.0), n_train=2572,
        accuracy="vs TEOBResumS-Dali, 79 held-out, complex strain, worst of 5 orientations: median 7.3e-4, "
                 "p95 1.9e-2, max 8.1e-2 (61% < 1e-3, 91% < 1e-2).",
        limitations="EXPERIMENTAL. Single-spin precession only (chi2 aligned). Errors up to ~8e-2 at "
                    "e > 0.15 (odd co-precessing modes). No Bilby source model. Not compared with NR.",
        aliases=("precessing",)),
)}


def _resolve(name: str) -> ModelCard:
    if name in MODELS:
        return MODELS[name]
    for card in MODELS.values():
        if name in card.aliases or name == card.filename:
            return card
    raise KeyError(f"unknown model {name!r}; available: {', '.join(MODELS)}")


def model_info(name: str) -> ModelCard:
    """The :class:`ModelCard` of a registered checkpoint (by name, alias or file name)."""
    return _resolve(name)


def list_models() -> list[ModelCard]:
    return list(MODELS.values())


def cache_dir() -> Path:
    env = os.environ.get("ECCSUR_CACHE")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "eccsur"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser() / "eccsur"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class ChecksumError(RuntimeError):
    """A downloaded or cached checkpoint does not match the registry's SHA-256."""


def _fetch(url: str, dest: Path, size: int, progress: bool) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "eccsur-model-download"})
    done = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if progress:
                print(f"\r  {done / 1e6:6.1f} / {size / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)


def download_model(name: str, directory: str | Path | None = None, force: bool = False,
                   progress: bool = False) -> Path:
    """Path of a verified local copy of checkpoint ``name``, downloading it if needed.

    The file is written to ``<name>.part`` first and only moved into place after its size and
    SHA-256 match the registry, so an interrupted or tampered download never looks valid.
    """
    card = _resolve(name)
    directory = Path(directory).expanduser() if directory else cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / card.filename
    if path.exists() and not force:
        if path.stat().st_size == card.size and sha256_file(path) == card.sha256:
            return path
        path.unlink()  # stale or corrupt copy
    part = path.with_name(path.name + ".part")
    try:
        _fetch(card.url, part, card.size, progress)
        got_size = part.stat().st_size
        if got_size != card.size:
            raise ChecksumError(f"{card.filename}: downloaded {got_size} bytes, expected {card.size}")
        digest = sha256_file(part)
        if digest != card.sha256:
            raise ChecksumError(f"{card.filename}: SHA-256 {digest} does not match registry {card.sha256}")
        os.replace(part, path)
    finally:
        if part.exists():
            part.unlink()
    return path


def load_model(name: str, directory: str | Path | None = None, progress: bool = False):
    """Download (if needed), verify and load a registered checkpoint.

    Returns a :class:`~eccsur.surrogate.Surrogate` for aligned-spin models and a
    :class:`~eccsur.precession.PrecessingSurrogate` for the precessing one.
    """
    card = _resolve(name)
    path = download_model(card.name, directory, progress=progress)
    if card.kind == "precessing":
        from .precession import PrecessingSurrogate

        return PrecessingSurrogate.load(path)
    from .surrogate import Surrogate

    return Surrogate.load(path)
