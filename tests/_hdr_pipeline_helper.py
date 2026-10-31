"""Headless lv1/lv2/last runner shared by the HDR goal tests."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
import effects
import params
import pipeline
from test_headless_real_pipeline_flow import install_headless_config


def run_pipeline(img, overrides, size=None):
    """Run lv1 -> lv2 -> last with fresh effects. Returns float32 HxWx3."""
    install_headless_config()
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    param = {
        "original_img_size": (w, h),
        "crop_rect": (0.0, 0.0, 1.0, 1.0),
        "color_temperature_reset": 5000,
        "color_tint_reset": 0,
    }
    param.update(overrides)
    disp_info = (0, 0, max(w, h), max(w, h), 1.0)
    params.set_disp_info(param, disp_info)
    efconfig = effects.EffectConfig()
    efconfig.disp_info = param["disp_info"]
    efconfig.resolution_scale = 1.0
    efs = effects.create_effects()
    out, r1, st = pipeline.pipeline_lv1(img, efs, param, efconfig, False)
    out, r2, st = pipeline.pipeline_lv2(out, efs, param, efconfig, r1, st)
    out = pipeline.pipeline_last(out, efs, param, efconfig, False)
    if isinstance(out, tuple):
        out = out[0]
    return np.asarray(out, dtype=np.float32)
