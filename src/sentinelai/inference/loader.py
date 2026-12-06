"""Read-only model bundle loader for the hybrid RF + Autoencoder pipeline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from sentinelai.schemas import ModelInfo

logger = logging.getLogger(__name__)

# Artifacts consumed from MODEL_DIR. Note: ids_isolation_forest.joblib is intentionally excluded.
REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "config.json",
    "ids_preproc.py",
    "ids_preprocessor.joblib",
    "ids_supervised.joblib",
    "ids_autoencoder.keras",
)
OPTIONAL_HASHED_ARTIFACTS: tuple[str, ...] = ("ref_scores.npz",)


class ModelLoadError(RuntimeError):
    """Raised when model artifacts fail validation, compatibility, or smoke checks."""


class ArtifactIntegrityError(ModelLoadError):
    """Raised when a model artifact fails SHA-256 verification."""


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_version_tuple(version_str: str) -> tuple[int, int, int]:
    """Extract numeric (major, minor, patch) from a PEP 440 version string."""
    parts: list[int] = []
    for token in version_str.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        if len(parts) == 3:
            break
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _ensure_writable_keras_home() -> None:
    """Ensure KERAS_HOME points to a readable/writable directory before importing TensorFlow.

    In sandboxed or restricted environments ~/.keras/keras.json may be unreadable;
    falling back to a temp directory prevents TensorFlow/Keras import from raising PermissionError.
    """
    if os.environ.get("KERAS_HOME"):
        return
    default_keras = Path.home() / ".keras"
    keras_json = default_keras / "keras.json"
    try:
        default_keras.mkdir(parents=True, exist_ok=True)
        if keras_json.exists():
            keras_json.read_text(encoding="utf-8")
        probe = default_keras / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "sentinelai_keras"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(fallback)


def _import_keras() -> Any:
    """Import keras from TensorFlow lazily after ensuring KERAS_HOME is writable."""
    _ensure_writable_keras_home()
    from tensorflow import keras  # noqa: PLC0415

    return keras


def _check_library_versions(expected_versions: dict[str, str]) -> dict[str, str]:
    """Validate installed runtime library versions against config.json.

    Fails fast on major version mismatches (which break pickle/Keras ABI) and
    emits warnings on minor/patch differences.
    """
    _ensure_writable_keras_home()
    import tensorflow as tf  # noqa: PLC0415

    installed: dict[str, str] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
        "tensorflow": tf.__version__,
    }

    for lib, installed_ver in installed.items():
        expected_ver = expected_versions.get(lib)
        if not expected_ver:
            continue
        inst_tuple = _parse_version_tuple(installed_ver)
        exp_tuple = _parse_version_tuple(str(expected_ver))
        if inst_tuple[0] != exp_tuple[0]:
            raise ModelLoadError(
                f"Major version mismatch for '{lib}': expected {expected_ver}, "
                f"installed {installed_ver}"
            )
        if inst_tuple != exp_tuple:
            msg = (
                f"Minor/patch version difference for '{lib}': config.json={expected_ver}, "
                f"installed={installed_ver}"
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)

    return installed


def _load_ids_preproc_module(preproc_py_path: Path) -> Any:
    """Load ids_preproc.py from MODEL_DIR so joblib can unpickle FunctionTransformer funcs."""
    spec = importlib.util.spec_from_file_location("ids_preproc", preproc_py_path)
    if spec is None or spec.loader is None:
        raise ModelLoadError(f"Could not create import spec for {preproc_py_path}")
    module = importlib.util.module_from_spec(spec)
    # Register under 'ids_preproc' because ids_preprocessor.joblib references that module name.
    sys.modules["ids_preproc"] = module
    spec.loader.exec_module(module)
    return module


def _find_benign_class(class_names: Sequence[str], supervised_classes: Any) -> tuple[int, str]:
    """Locate the benign class dynamically using a case-insensitive match."""
    matches = [
        (idx, name)
        for idx, name in enumerate(class_names)
        if str(name).strip().lower() == "benign"
    ]
    if not matches:
        raise ModelLoadError(
            f"No benign class found in config.json classes: {list(class_names)}"
        )
    if len(matches) > 1:
        raise ModelLoadError(
            f"Ambiguous benign classes found in config.json: {matches}"
        )

    benign_idx, benign_name = matches[0]
    sup_classes_list = list(supervised_classes)
    if len(sup_classes_list) != len(class_names):
        raise ModelLoadError(
            f"Supervised model class count ({len(sup_classes_list)}) does not match "
            f"config.json class count ({len(class_names)})"
        )

    # Verify whether supervised model predicts integer indices [0..N-1] or string names.
    if all(isinstance(c, (int, np.integer)) for c in sup_classes_list):
        if sup_classes_list != list(range(len(class_names))):
            raise ModelLoadError(
                f"Expected supervised classes_ to be 0..{len(class_names)-1}, got {sup_classes_list}"
            )
    else:
        str_matches = [
            idx for idx, c in enumerate(sup_classes_list) if str(c).strip().lower() == "benign"
        ]
        if str_matches != [benign_idx]:
            raise ModelLoadError(
                f"Supervised classes_ {sup_classes_list} disagree with config.json benign index {benign_idx}"
            )

    return benign_idx, str(benign_name)


class PreprocessBundle:
    """Adapter around the fitted preprocessing Pipeline returning labeled DataFrames."""

    def __init__(
        self,
        pipeline: Any,
        raw_columns: Sequence[str],
        feature_names: Sequence[str],
    ) -> None:
        self.pipeline = pipeline
        self.raw_columns = list(raw_columns)
        self.feature_names = list(feature_names)

    def transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing and return a DataFrame with `feature_names` columns."""
        missing = [c for c in self.raw_columns if c not in raw_df.columns]
        if missing:
            raise ModelLoadError(
                f"Cannot preprocess DataFrame missing raw columns: {missing[:5]}"
            )

        ordered = raw_df[self.raw_columns]
        transformed = self.pipeline.transform(ordered)
        arr = np.asarray(transformed)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names):
            raise ModelLoadError(
                f"Preprocessing output shape {arr.shape} does not match expected feature width "
                f"{len(self.feature_names)}"
            )
        return pd.DataFrame(arr, columns=self.feature_names, index=raw_df.index)


@dataclass
class ModelBundle:
    """Validated, read-only hybrid IDS model bundle (Random Forest + Autoencoder)."""

    model_dir: Path
    preprocess: PreprocessBundle
    supervised: Any
    autoencoder: Any
    raw_columns: list[str]
    feature_names: list[str]
    class_names: list[str]
    benign_class: str
    benign_class_id: int
    ae_threshold: float
    file_hashes: dict[str, str]
    model_version: str
    versions: dict[str, str]
    supervised_model_type: str
    anomaly_detector_type: str
    supervised_test_metrics: dict[str, float]
    anomaly_test_metrics: dict[str, float]
    target_fpr: float | None = None

    @classmethod
    def load(
        cls,
        model_dir: Path | str,
        *,
        pinned_hashes: dict[str, str] | None = None,
        check_versions: bool = True,
    ) -> ModelBundle:
        """Load and verify artifacts in place from `model_dir`.

        Note: `ids_isolation_forest.joblib` is never loaded.
        """
        root = Path(model_dir)
        if not root.is_dir():
            raise ModelLoadError(f"MODEL_DIR does not exist or is not a directory: {root}")

        # 1. Verify required artifacts exist and compute SHA-256 digests at startup.
        file_hashes: dict[str, str] = {}
        for filename in REQUIRED_ARTIFACTS:
            path = root / filename
            if not path.is_file():
                raise ModelLoadError(f"Required artifact missing: {path}")
            file_hashes[filename] = compute_file_sha256(path)

        for filename in OPTIONAL_HASHED_ARTIFACTS:
            path = root / filename
            if path.is_file():
                file_hashes[filename] = compute_file_sha256(path)

        # 2. Enforce optional pinned SHA-256 hashes (e.g. from settings.json).
        if pinned_hashes:
            for filename, expected_hash in pinned_hashes.items():
                actual_hash = file_hashes.get(filename)
                if actual_hash is None:
                    raise ArtifactIntegrityError(
                        f"Pinned artifact '{filename}' was not found in {root}"
                    )
                if actual_hash.lower() != expected_hash.strip().lower():
                    raise ArtifactIntegrityError(
                        f"SHA-256 mismatch for '{filename}': expected {expected_hash}, "
                        f"got {actual_hash}"
                    )

        # 3. Parse and validate config.json.
        try:
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelLoadError(f"Failed to parse config.json: {exc}") from exc

        class_names = [str(c) for c in cfg.get("classes", [])]
        selected_features = [str(f) for f in cfg.get("selected_features", [])]
        thresholds = cfg.get("thresholds", {})
        ae_threshold_raw = thresholds.get("Autoencoder")

        if len(class_names) < 2:
            raise ModelLoadError("config.json 'classes' must contain at least 2 classes")
        if not selected_features:
            raise ModelLoadError("config.json 'selected_features' must be non-empty")
        if ae_threshold_raw is None or not math.isfinite(float(ae_threshold_raw)) or float(ae_threshold_raw) <= 0.0:
            raise ModelLoadError(
                f"Invalid config.json thresholds['Autoencoder']: {ae_threshold_raw!r}"
            )
        ae_threshold = float(ae_threshold_raw)

        config_versions = {str(k): str(v) for k, v in cfg.get("versions", {}).items()}
        if check_versions:
            runtime_versions = _check_library_versions(config_versions)
        else:
            runtime_versions = config_versions

        # 4. Load preprocessing, supervised Random Forest, and Keras Autoencoder.
        try:
            _load_ids_preproc_module(root / "ids_preproc.py")
            preprocessor = joblib.load(root / "ids_preprocessor.joblib")
            supervised = joblib.load(root / "ids_supervised.joblib")
            keras = _import_keras()
            autoencoder = keras.models.load_model(root / "ids_autoencoder.keras")
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model artifacts from {root}: {exc}") from exc

        if not hasattr(preprocessor, "feature_names_in_"):
            raise ModelLoadError("Loaded preprocessor is missing feature_names_in_")
        raw_columns = [str(c) for c in preprocessor.feature_names_in_]

        if not hasattr(supervised, "n_features_in_") or not hasattr(supervised, "classes_"):
            raise ModelLoadError("Loaded supervised model missing n_features_in_ or classes_")

        sup_n_features = int(supervised.n_features_in_)
        if sup_n_features != len(selected_features):
            raise ModelLoadError(
                f"Feature count mismatch: supervised expects {sup_n_features}, "
                f"config.json selected_features has {len(selected_features)}"
            )

        ae_in_width = int(autoencoder.input_shape[-1])
        ae_out_width = int(autoencoder.output_shape[-1])
        if ae_in_width != len(selected_features) or ae_out_width != len(selected_features):
            raise ModelLoadError(
                f"Autoencoder I/O shape ({ae_in_width}->{ae_out_width}) does not match "
                f"selected_features width {len(selected_features)}"
            )

        benign_idx, benign_name = _find_benign_class(class_names, supervised.classes_)

        preprocess_bundle = PreprocessBundle(
            pipeline=preprocessor,
            raw_columns=raw_columns,
            feature_names=selected_features,
        )

        # Deterministic composite hash over the active hybrid artifacts.
        core_hashes = {name: file_hashes[name] for name in REQUIRED_ARTIFACTS}
        model_version = hashlib.sha256(
            json.dumps(core_hashes, sort_keys=True).encode("utf-8")
        ).hexdigest()

        # Optionally merge real evaluation metrics from metrics.json if present alongside config.json.
        metrics_override: dict[str, Any] = {}
        metrics_json_path = root / "metrics.json"
        if metrics_json_path.is_file():
            try:
                metrics_override = json.loads(metrics_json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse optional metrics.json: %s", exc)

        sup_metrics = {
            str(k): float(v)
            for k, v in (
                metrics_override.get("supervised_test_metrics")
                or cfg.get("supervised_test_metrics", {})
            ).items()
        }
        anom_metrics = {
            str(k): float(v)
            for k, v in (
                metrics_override.get("anomaly_test_metrics")
                or cfg.get("anomaly_test_metrics", {})
            ).items()
        }
        target_fpr_raw = metrics_override.get("target_fpr", cfg.get("target_fpr"))
        target_fpr = float(target_fpr_raw) if target_fpr_raw is not None else None

        bundle = cls(
            model_dir=root,
            preprocess=preprocess_bundle,
            supervised=supervised,
            autoencoder=autoencoder,
            raw_columns=raw_columns,
            feature_names=selected_features,
            class_names=class_names,
            benign_class=benign_name,
            benign_class_id=benign_idx,
            ae_threshold=ae_threshold,
            file_hashes=file_hashes,
            model_version=model_version,
            versions=runtime_versions,
            supervised_model_type=type(supervised).__name__,
            anomaly_detector_type=str(cfg.get("anomaly_detector", "Autoencoder")),
            supervised_test_metrics=sup_metrics,
            anomaly_test_metrics=anom_metrics,
            target_fpr=target_fpr,
        )
        bundle._run_smoke_test()
        return bundle

    def _run_smoke_test(self) -> None:
        """Verify end-to-end transform + RF + Autoencoder execution on 5 synthetic rows."""
        smoke_df = pd.DataFrame(
            np.zeros((5, len(self.raw_columns)), dtype=np.float64),
            columns=self.raw_columns,
        )
        try:
            z_df = self.preprocess.transform(smoke_df)
            z = z_df.to_numpy(dtype=np.float32, copy=False)
            proba = self.supervised.predict_proba(z)
            recon = self.autoencoder.predict(z, batch_size=5, verbose=0)
        except Exception as exc:
            raise ModelLoadError(f"5-row startup smoke test failed: {exc}") from exc

        if z.shape != (5, len(self.feature_names)) or not np.all(np.isfinite(z)):
            raise ModelLoadError(f"Smoke test invalid preprocessed output shape/values: {z.shape}")
        if proba.shape != (5, len(self.class_names)) or not np.all(np.isfinite(proba)):
            raise ModelLoadError(f"Smoke test invalid supervised output shape/values: {proba.shape}")
        if recon.shape != (5, len(self.feature_names)) or not np.all(np.isfinite(recon)):
            raise ModelLoadError(f"Smoke test invalid autoencoder output shape/values: {recon.shape}")

    def to_model_info(self, *, sup_conf: float, rf_low_conf_flag: float) -> ModelInfo:
        """Serialize bundle metadata into the `/api/v1/model-info` contract."""
        return ModelInfo(
            model_dir=str(self.model_dir),
            model_version=self.model_version,
            supervised_model_type=self.supervised_model_type,
            anomaly_detector_type=self.anomaly_detector_type,
            ae_threshold=self.ae_threshold,
            sup_conf=sup_conf,
            rf_low_conf_flag=rf_low_conf_flag,
            benign_class=self.benign_class,
            benign_class_id=self.benign_class_id,
            class_names=self.class_names,
            raw_columns=self.raw_columns,
            selected_features=self.feature_names,
            file_hashes=self.file_hashes,
            versions=self.versions,
        )
