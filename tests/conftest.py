"""Pytest session setup ensuring Windows DLL import ordering and writable cache paths."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Preload faiss before TensorFlow/oneDNN threads initialize on Windows to avoid 0xc0000008.
import faiss  # noqa: F401

if not os.environ.get("KERAS_HOME"):
    keras_dir = Path.home() / ".keras"
    try:
        keras_dir.mkdir(parents=True, exist_ok=True)
        probe = keras_dir / ".probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "sentinelai_keras")
