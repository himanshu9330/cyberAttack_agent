"""Unit tests for ModelBundle.load, integrity checks, and PreprocessBundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinelai.inference.loader import (
    ArtifactIntegrityError,
    ModelBundle,
    ModelLoadError,
    _find_benign_class,
)

MODEL_DIR = Path("ids_production_model (1)")


def test_loader_loads_real_artifacts_without_isolation_forest() -> None:
    bundle = ModelBundle.load(MODEL_DIR)

    assert bundle.supervised_model_type == "RandomForestClassifier"
    assert bundle.anomaly_detector_type == "Autoencoder"
    assert len(bundle.raw_columns) == 70
    assert len(bundle.feature_names) == 20
    assert len(bundle.class_names) == 15
    assert bundle.benign_class.lower() == "benign"
    assert "ids_isolation_forest.joblib" not in bundle.file_hashes
    assert "ids_supervised.joblib" in bundle.file_hashes
    assert "ids_autoencoder.keras" in bundle.file_hashes
    assert "ids_preprocessor.joblib" in bundle.file_hashes

    # Verify PreprocessBundle matches calling the underlying sklearn pipeline directly.
    rng = np.random.default_rng(42)
    raw_df = pd.DataFrame(
        rng.uniform(0.0, 1000.0, size=(8, len(bundle.raw_columns))),
        columns=bundle.raw_columns,
    )
    bundle_out = bundle.preprocess.transform(raw_df)
    direct_out = bundle.preprocess.pipeline.transform(raw_df[bundle.raw_columns])
    assert list(bundle_out.columns) == bundle.feature_names
    np.testing.assert_allclose(bundle_out.to_numpy(), direct_out, rtol=0.0, atol=0.0)


def test_loader_rejects_tampered_file(tmp_path: Path) -> None:
    bundle = ModelBundle.load(MODEL_DIR)
    tampered_dir = tmp_path / "models"
    shutil.copytree(MODEL_DIR, tampered_dir)

    # Tamper with config.json while pinning original hashes.
    cfg_path = tampered_dir / "config.json"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError):
        ModelBundle.load(tampered_dir, pinned_hashes=bundle.file_hashes)


def test_loader_rejects_mismatched_feature_count(tmp_path: Path) -> None:
    bad_dir = tmp_path / "models"
    shutil.copytree(MODEL_DIR, bad_dir)

    cfg_path = bad_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["selected_features"] = cfg["selected_features"][:-1]  # 19 != 20
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="Feature count mismatch"):
        ModelBundle.load(bad_dir)


def test_loader_rejects_missing_benign_class(tmp_path: Path) -> None:
    bad_dir = tmp_path / "models"
    shutil.copytree(MODEL_DIR, bad_dir)

    cfg_path = bad_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["classes"][0] = "NotBenign"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="No benign class found"):
        ModelBundle.load(bad_dir)


def test_find_benign_class_dynamic_index_and_case() -> None:
    idx, name = _find_benign_class(["Bot", "DDoS", "BENIGN", "Infilteration"], [0, 1, 2, 3])
    assert idx == 2
    assert name == "BENIGN"
