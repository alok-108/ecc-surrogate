"""Pretrained-model registry, checksum-verified downloads, and corrupt-checkpoint handling."""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import eccsur.models as models
from eccsur import (CheckpointError, ChecksumError, ParamSpace, PrecessingSurrogate, Surrogate, generate_set,
                    model_info, time_grid)
from eccsur.cli import main

# ----------------------------------------------------------------------------- registry


def test_registry_is_consistent():
    names = set()
    for card in models.list_models():
        assert re.fullmatch(r"[0-9a-f]{64}", card.sha256), card.name
        assert card.size > 1_000_000
        assert card.status in ("validated", "experimental")
        assert card.kind in ("aligned", "precessing")
        assert card.url == f"https://github.com/alok-108/ecc-surrogate/releases/download/{card.release}/{card.filename}"
        assert card.filename.endswith(".npz")
        assert {"q", "ecc", "anomaly"} <= set(card.domain)
        for key in (card.name, *card.aliases):
            assert key not in names, f"duplicate model key {key}"
            names.add(key)
    assert model_info("precessing").status == "experimental"
    assert model_info("seobnr").name == "seobnr-v3"
    with pytest.raises(KeyError, match="available"):
        model_info("no-such-model")


def test_cache_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ECCSUR_CACHE", str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c"


def test_cli_models_json(capsys):
    main(["models", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert {r["name"] for r in rows} == set(models.MODELS)
    assert all(r["url"].startswith("https://github.com/") for r in rows)


# ------------------------------------------------------------------- download & checksums


@pytest.fixture()
def fake_model(tmp_path, monkeypatch):
    """Register a small local 'release asset' and serve it through a fake fetcher."""
    src = tmp_path / "served" / "fake.npz"
    src.parent.mkdir()
    np.savez(src, header=np.array("{}"), x=np.arange(500_000, dtype=float))
    card = models.ModelCard(
        name="fake-v0", filename="fake.npz", release="v0", sha256=models.sha256_file(src),
        size=src.stat().st_size, kind="aligned", backend="toy", status="experimental",
        domain={"q": (1, 2), "ecc": (0, 0.1), "anomaly": (0, "2pi")}, modes=((2, 2),), window=(-1.0, 0.0),
        n_train=1, accuracy="-", limitations="-")
    monkeypatch.setitem(models.MODELS, card.name, card)
    calls = []

    def fetch(url, dest, size, progress):
        calls.append(url)
        shutil.copyfile(src, dest)

    monkeypatch.setattr(models, "_fetch", fetch)
    return card, src, calls


def test_download_verifies_and_caches(fake_model, tmp_path):
    card, src, calls = fake_model
    p = models.download_model(card.name, tmp_path / "cache")
    assert p.read_bytes() == src.read_bytes() and len(calls) == 1
    assert models.download_model(card.name, tmp_path / "cache") == p and len(calls) == 1  # cache hit
    p.write_bytes(p.read_bytes()[:-10])  # corrupt the cached copy -> fetched again
    models.download_model(card.name, tmp_path / "cache")
    assert len(calls) == 2 and models.sha256_file(p) == card.sha256


def test_tampered_download_is_rejected_and_not_left_behind(fake_model, tmp_path, monkeypatch):
    card, src, _ = fake_model
    data = bytearray(src.read_bytes())
    data[len(data) // 2] ^= 0xFF  # same size, different bytes

    monkeypatch.setattr(models, "_fetch", lambda url, dest, size, progress: Path(dest).write_bytes(bytes(data)))
    with pytest.raises(ChecksumError, match="SHA-256"):
        models.download_model(card.name, tmp_path / "cache")
    assert not any((tmp_path / "cache").iterdir())  # neither the file nor a .part remains


def test_truncated_download_is_rejected(fake_model, tmp_path, monkeypatch):
    card, src, _ = fake_model
    monkeypatch.setattr(models, "_fetch",
                        lambda url, dest, size, progress: Path(dest).write_bytes(src.read_bytes()[:1000]))
    with pytest.raises(ChecksumError, match="bytes"):
        models.download_model(card.name, tmp_path / "cache")


# ----------------------------------------------------------------------- corrupt checkpoints


@pytest.fixture(scope="module")
def toy_checkpoint(tmp_path_factory):
    space = ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.1)}, {"chi1": 0.0, "chi2": 0.0, "anomaly": np.pi})
    train = generate_set(space, space.sample(40, "sobol", seed=1, include_corners=True), "toy",
                         time_grid(-300.0, 0.0, 1.0), {"f0": 0.012, "dt": 0.5}, verbose=False)
    path = tmp_path_factory.mktemp("ckpt") / "toy.npz"
    Surrogate.fit(train).save(path)
    return path


def test_valid_checkpoint_roundtrips(toy_checkpoint):
    w = Surrogate.load(toy_checkpoint)(q=1.5, ecc=0.05)
    assert np.all(np.isfinite(w.h22))


@pytest.mark.parametrize("damage", ["truncate", "garbage", "flip"])
def test_corrupt_checkpoint_raises_checkpoint_error(toy_checkpoint, tmp_path, damage):
    data = toy_checkpoint.read_bytes()
    bad = tmp_path / f"{damage}.npz"
    if damage == "truncate":
        bad.write_bytes(data[: len(data) // 2])
    elif damage == "garbage":
        bad.write_bytes(os.urandom(4096))
    else:
        b = bytearray(data)
        for i in range(len(b) // 3, len(b) // 3 + 64):
            b[i] ^= 0xFF
        bad.write_bytes(bytes(b))
    with pytest.raises(CheckpointError, match=str(bad.name)):
        Surrogate.load(bad)(q=1.5, ecc=0.05)


def test_wrong_kind_of_checkpoint(toy_checkpoint):
    with pytest.raises(CheckpointError):
        PrecessingSurrogate.load(toy_checkpoint)


def test_missing_checkpoint_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        Surrogate.load(tmp_path / "nope.npz")


# ------------------------------------------------------------------ live published models


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("ECCSUR_NETWORK_TESTS"), reason="set ECCSUR_NETWORK_TESTS=1 to download")
def test_published_model_downloads_and_evaluates(tmp_path):
    from eccsur import load_model

    sur = load_model("teob-v2", tmp_path)
    w = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
    assert np.all(np.isfinite(w.h22)) and 1.0 < np.abs(w.h22).max() < 2.0
    with pytest.raises(ValueError, match="training box"):
        sur(q=4.0, chi1=0.0, chi2=0.0, ecc=0.05, anomaly=0.0)


def test_model_cards_document_match_registry():
    doc = Path(__file__).resolve().parents[1] / "docs" / "MODEL_CARDS.md"
    if not doc.exists():
        pytest.skip("docs/ not present (installed-package test run)")
    text = doc.read_text(encoding="utf-8")
    for card in models.list_models():
        assert f"`{card.name}`" in text and card.sha256 in text and f"{card.size:,} bytes" in text, card.name
