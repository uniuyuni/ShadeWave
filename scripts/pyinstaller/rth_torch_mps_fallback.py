"""
PyInstaller runtime hook for macOS app environment defaults.

Keep the frozen app close to the stable VS Code launch environment for native
runtime noise and PyTorch/MPS behavior.  Debug-only paths, PYTHONPATH, and
project-local conda variables are intentionally omitted because the bundle
should resolve its own packaged resources.
"""
from __future__ import annotations

import os
import sys

if getattr(sys, "frozen", False) and sys.platform == "darwin":
    os.environ.setdefault("OMP_DISPLAY_ENV", "FALSE")
    os.environ.setdefault("KMP_WARNINGS", "0")
    os.environ.setdefault("LIBOMP_VERBOSE", "0")
    os.environ.setdefault("ENABLE_PJRT_COMPATIBILITY", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "FALSE")

    # PyTorch models can hit MPS-unsupported operators.  CPU fallback avoids
    # terminating the app.  (SAM 3.1 no longer uses PyTorch; it runs on MLX.)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    os.environ.setdefault("PYTORCH_MPS_FAST_MATH", "1")

    # Match the app's intended Quick Select v4 defaults from launch.json.
    os.environ.setdefault("QS_DRAW_V4", "1")
    os.environ.setdefault("QS_V4_EDGE_SNAP", "1")
    os.environ.setdefault("QS_V4_SNAP_ALPHA", "1")
    os.environ.setdefault("PLATYPUS_SPLASH_SCREEN", "1")
