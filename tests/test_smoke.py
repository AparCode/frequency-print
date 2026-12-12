"""Lightweight smoke tests for FrequencyPrint.

These tests use synthetic audio and randomly initialized models only. They do not
download pretrained weights, datasets or copyrighted audio, and they do not train.
They check that the code imports, produces correctly shaped tensors and that the
FastAPI service starts and answers requests. They say nothing about model accuracy.
"""

import importlib

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import preprocess as pp
from datasets import AudioDataset
from models import ResNet18, ResNet34, SimpleCNN

SAMPLE_RATE = 32000


def write_tone(path, seconds=3.0, freq=440.0, sr=SAMPLE_RATE):
    """Write a short synthetic sine tone to disk and return its path."""
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sf.write(path, (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)
    return path


@pytest.mark.parametrize("model_cls", [SimpleCNN, ResNet18, ResNet34])
def test_model_forward_shape(model_cls):
    model = model_cls(num_classes=2).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 2)


def test_dataset_builds_model_input_from_audio(tmp_path):
    wav = write_tone(tmp_path / "tone.wav")
    dataset = AudioDataset(pd.DataFrame([{"path": str(wav), "label": 1}]), augment=False)

    inputs, label = dataset[0]

    assert inputs.shape == (3, 224, 224)
    assert torch.isfinite(inputs).all()
    assert label.item() == 1


def test_manifest_labels_and_source_metadata(tmp_path):
    fake_dir = tmp_path / "data" / "fake" / "FakeMusicCaps" / "generator_a"
    real_dir = tmp_path / "data" / "real"
    fake_dir.mkdir(parents=True)
    real_dir.mkdir(parents=True)
    write_tone(fake_dir / "clip1.wav", seconds=0.5)
    write_tone(real_dir / "clip2.wav", seconds=0.5)

    manifest = pp.build_master_list(
        paths=[tmp_path / "data" / "fake", tmp_path / "data" / "real"],
        labels=[0, 1],
        filetype="wav",
    )

    assert list(manifest.columns) == pp.MANIFEST_COLUMNS
    assert sorted(manifest["label"].tolist()) == [0, 1]
    fake_row = manifest[manifest["label"] == 0].iloc[0]
    assert fake_row["source_dataset"] == "FakeMusicCaps"
    assert fake_row["generator_family"] == "generator_a"


def test_threshold_search_stays_in_range():
    train = importlib.import_module("train")
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.4, 0.6, 0.9]

    threshold, score = train.find_best_threshold(labels, probs)

    assert 0.05 <= threshold <= 0.95
    assert score == pytest.approx(1.0)


@pytest.fixture
def app_module(tmp_path, monkeypatch):
    """Import app.py with a randomly initialized SimpleCNN checkpoint."""
    train = importlib.import_module("train")
    ckpt_path = tmp_path / "simplecnn_random.pth"
    train.save_infer_chkpt(
        SimpleCNN(num_classes=2),
        epoch=0,
        best_val_loss=0.0,
        model_name="simplecnn",
        path=str(ckpt_path),
        decision_threshold=0.48,
    )
    monkeypatch.setenv("MODEL_CHECKPOINT", str(ckpt_path))
    import app

    return importlib.reload(app)


def test_api_health_meta_and_predict(app_module, tmp_path):
    from fastapi.testclient import TestClient

    wav = write_tone(tmp_path / "upload.wav")
    with TestClient(app_module.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["ok"] is True
        assert health.json()["model"] == "simplecnn"

        assert client.get("/api/meta").json()["upload_field"] == "audio"
        assert client.get("/").status_code == 200

        with open(wav, "rb") as handle:
            response = client.post("/predict", files={"audio": ("upload.wav", handle, "audio/wav")})

    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"real", "fake"}
    assert 0.0 <= body["prob_real"] <= 1.0
    assert body["threshold"] == pytest.approx(0.48)
    assert body["label"] == ("real" if body["prob_real"] >= 0.48 else "fake")


def test_api_requires_a_checkpoint(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_CHECKPOINT", raising=False)
    import app

    app = importlib.reload(app)
    monkeypatch.setattr(app, "CHECKPOINT_CANDIDATES", [tmp_path / "missing.pth"])

    with pytest.raises(FileNotFoundError):
        app.InferenceService()
