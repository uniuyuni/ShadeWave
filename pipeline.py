
import numpy as np
import cv2
import itertools
import logging
import json
import os
import threading
import time
import weakref
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

import config
import params
import effects
import cores.core as core
from cores import highlight_shoulder
import utils.utils as utils
from enums import EffectMode, PipelineStatus

_PIPELINE_TIMING_ENABLED = os.getenv("PLATYPUS_PIPELINE_TIMING", "0") == "1"
_PIPELINE_TIMING_EVERY = max(1, int(os.getenv("PLATYPUS_PIPELINE_TIMING_EVERY", "1")))
_PIPELINE_TIMING_LOCK = threading.Lock()
_PIPELINE_TIMING_FRAME_SEQ = 0
_PIPELINE_TIMING_LOG_STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
_DEBUG_MASK_GEOMETRY = os.getenv("PLATYPUS_DEBUG_MASK_GEOMETRY", "0").strip().lower() in {"1", "true", "yes", "on"}
_DEBUG_MASK_ZOOM_SYNC = os.getenv("PLATYPUS_DEBUG_MASK_ZOOM_SYNC", "0").strip().lower() in {"1", "true", "yes", "on"}
_DEBUG_PIPELINE_STATS = os.getenv("PLATYPUS_DEBUG_PIPELINE_STATS", "0").strip().lower() in {"1", "true", "yes", "on"}
_DEBUG_PIPELINE_STATS_VERBOSE = os.getenv("PLATYPUS_DEBUG_PIPELINE_STATS_VERBOSE", "0").strip().lower() in {"1", "true", "yes", "on"}
_DEBUG_PIPELINE_STATS_EFFECTS = {
    name.strip()
    for name in os.getenv(
        "PLATYPUS_DEBUG_PIPELINE_STATS_EFFECTS",
        "color_temperature,input_lut,look_lut,color_separation,hls2rgb2,vignette",
    ).split(",")
    if name.strip()
}
_DEBUG_PIPELINE_STATS_LABELS = {
    name.strip()
    for name in os.getenv(
        "PLATYPUS_DEBUG_PIPELINE_STATS_LABELS",
        "primary crop,primary after lv2,primary after lv3",
    ).split(",")
    if name.strip()
}


def preview_full_render_enabled(current_tab):
    if current_tab == "Ge":
        value = os.getenv("PLATYPUS_GE_PREVIEW_RENDER", "full")
    else:
        value = os.getenv("PLATYPUS_DRAG_PREVIEW_RENDER", "fast")
    return str(value).strip().lower() in {"1", "true", "yes", "on", "full", "quality", "complete"}


def preview_drain_all_enabled(current_tab):
    if current_tab == "Ge":
        value = os.getenv("PLATYPUS_GE_PREVIEW_DRAIN_ALL", "1")
    else:
        value = os.getenv("PLATYPUS_DRAG_PREVIEW_DRAIN_ALL", "0")
    return str(value).strip().lower() in {"1", "true", "yes", "on", "full", "all"}


def preview_allow_stale_enabled(current_tab):
    if current_tab == "Ge":
        value = os.getenv("PLATYPUS_GE_PREVIEW_ALLOW_STALE", "1")
    else:
        value = os.getenv("PLATYPUS_DRAG_PREVIEW_ALLOW_STALE", "1")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def drag_half_res_enabled():
    # スライダードラッグ中の lv1-lv2 半解像度プレビューのキルスイッチ。
    # 0/false で完全に旧挙動へ戻る。
    value = os.getenv("PLATYPUS_DRAG_HALF_RES", "1")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# lv1-lv2 half-res の縮小率。座標系は efconfig.disp_info[4] / resolution_scale /
# preview_res_scale へ同率で反映される前提なので、変更時もそこだけで完結する。
DRAG_HALF_RES_FACTOR = 0.5

# 直前フレームの half-res 状態。解像度をハッシュに含めない効果(例: UnsharpMask)が
# 別解像度の diff を再利用しないよう、切り替わりフレームで lv1reset を強制するために持つ。
_drag_half_res_prev_state = {"primary": False}


def _mask_geom_debug(message, *args):
    if _DEBUG_MASK_GEOMETRY:
        logging.warning("[MASK_GEOM] " + message, *args)


def _mask_zoom_sync_debug(message, *args):
    if _DEBUG_MASK_ZOOM_SYNC:
        logging.warning("[MASK_ZOOM_SYNC] " + message, *args)


def _debug_pipeline_param_summary(effect_name, param, effect=None):
    if not _DEBUG_PIPELINE_STATS or param is None:
        return ""
    keys_by_effect = {
        "color_temperature": (
            "switch_white_balance",
            "color_temperature_reset",
            "color_temperature",
            "color_tint_reset",
            "color_tint",
            "color_Y",
        ),
        "input_lut": ("switch_lut", "lut_name", "lut_intensity", "lut_to_log", "lut_output", "rgb_or_raw", "auto_exposure"),
        "look_lut": ("switch_lut", "lut_name", "lut_intensity", "lut_to_log", "lut_output"),
        "exposure": ("exposure",),
        "contrast": ("contrast",),
        "tone": ("high_light", "light", "dark", "shadow"),
        "level": ("black_level", "white_level", "gamma"),
        "color_separation": (
            "switch_global",
            "shadow_chroma_clean",
            "shadow_chroma_threshold",
            "color_separation",
            "chroma_clarity",
            "color_density",
            "subtractive_saturation",
            "detail_tonemap",
        ),
        "clahe": ("switch_clahe", "clahe_clip_limit", "clahe_tile_grid_size"),
        "hls": ("hue", "lightness", "saturation2"),
        "vs_and_saturation": ("saturation", "vibrance"),
        "curves": ("tonecurve", "tonecurve_red", "tonecurve_green", "tonecurve_blue"),
        "film_emulation": (
            "film_mode",
            "film_latitude",
            "film_contrast",
            "film_color_bias",
            "film_color_drift",
            "film_dye_purity",
            "film_layer_crosstalk",
            "film_halation",
            "film_aging",
            "film_intensity",
        ),
        "solid_color": ("solid_color", "solid_color_intensity"),
        "unsharp_mask": ("unsharp_mask", "unsharp_mask_radius", "unsharp_mask_amount"),
        "grain": (
            "switch_grain",
            "grain_amount",
            "grain_size",
            "grain_roughness",
            "grain_shadow",
            "grain_highlight",
            "grain_color",
            "grain_seed",
        ),
        "capture_sharpening": ("switch_capture_sharpening", "capture_sharpening_amount"),
        "vignette": (
            "switch_vignette",
            "vignette_intensity",
            "vignette_radius_percent",
            "vignette_softness",
        ),
    }
    keys = keys_by_effect.get(effect_name)
    if not keys:
        return ""
    values = []
    for key in keys:
        try:
            if effect is not None:
                value = effect._get_param(param, key)
                source = "param" if key in param else "default"
                values.append(f"{key}={value!r}({source})")
            elif key in param:
                values.append(f"{key}={param[key]!r}")
        except Exception:
            if key in param:
                values.append(f"{key}={param[key]!r}")
    return " params={" + ", ".join(values) + "}" if values else ""


def _debug_pipeline_image_stats(label, img, *, effect_name=None, param=None, effect=None, state=None):
    if not _DEBUG_PIPELINE_STATS:
        return
    if not _DEBUG_PIPELINE_STATS_VERBOSE:
        if effect_name is None and label not in _DEBUG_PIPELINE_STATS_LABELS:
            return
        if effect_name is not None and effect_name not in _DEBUG_PIPELINE_STATS_EFFECTS:
            return
    if img is None:
        logging.warning("[PIPELINE_STATS] %s image=None", label)
        return
    try:
        arr = np.asarray(img)
        if arr.size == 0:
            logging.warning("[PIPELINE_STATS] %s shape=%s empty", label, getattr(arr, "shape", None))
            return
        finite = np.isfinite(arr)
        finite_count = int(np.count_nonzero(finite))
        total_count = int(arr.size)
        if finite_count == 0:
            logging.warning(
                "[PIPELINE_STATS] %s shape=%s dtype=%s finite=0/%d",
                label,
                arr.shape,
                arr.dtype,
                total_count,
            )
            return

        finite_values = arr[finite]
        msg_parts = [
            f"[PIPELINE_STATS] {label}",
            f"shape={arr.shape}",
            f"dtype={arr.dtype}",
            f"finite={finite_count}/{total_count}",
            f"min={float(np.min(finite_values)):.6g}",
            f"max={float(np.max(finite_values)):.6g}",
            f"mean={float(np.mean(finite_values)):.6g}",
            f"neg={int(np.count_nonzero(arr < 0))}",
            f"over1={int(np.count_nonzero(arr > 1))}",
        ]
        if arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[..., :3]
            ch_min = np.nanmin(rgb, axis=(0, 1))
            ch_max = np.nanmax(rgb, axis=(0, 1))
            ch_mean = np.nanmean(rgb, axis=(0, 1))
            msg_parts.extend([
                "ch_min=({:.6g},{:.6g},{:.6g})".format(*ch_min),
                "ch_max=({:.6g},{:.6g},{:.6g})".format(*ch_max),
                "ch_mean=({:.6g},{:.6g},{:.6g})".format(*ch_mean),
            ])
            luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            shadow = np.isfinite(luma) & (luma >= 0.0) & (luma < 0.03)
            if np.any(shadow):
                shadow_rgb = rgb[shadow]
                shadow_spread = np.max(shadow_rgb, axis=1) - np.min(shadow_rgb, axis=1)
                shadow_mean = np.nanmean(shadow_rgb, axis=0)
                msg_parts.extend([
                    f"shadow_px={int(np.count_nonzero(shadow))}",
                    f"shadow_spread_mean={float(np.nanmean(shadow_spread)):.6g}",
                    "shadow_ch_mean=({:.6g},{:.6g},{:.6g})".format(*shadow_mean),
                ])
        if state:
            msg_parts.append(f"state={state}")
        if effect_name:
            msg_parts.append(_debug_pipeline_param_summary(effect_name, param, effect=effect))
        logging.warning(" ".join(part for part in msg_parts if part))
    except Exception:
        logging.exception("[PIPELINE_STATS] failed to inspect %s", label)


def _mask_geom_id(mask):
    if mask is None:
        return None
    mask_id = getattr(mask, "mask_id", "")
    short_id = str(mask_id)[:8] if mask_id else "no-id"
    return f"{mask.__class__.__name__}:{short_id}@{id(mask):x}"


def _mask_geom_image_stats(image):
    if image is None:
        return None
    try:
        return {
            "shape": tuple(int(v) for v in image.shape),
            "hash": hash(np.ascontiguousarray(image).tobytes()),
            "min": float(np.nanmin(image)),
            "max": float(np.nanmax(image)),
            "sum": float(np.nansum(image)),
            "nonzero": int(np.count_nonzero(image)),
        }
    except Exception:
        return {"shape": getattr(image, "shape", None)}


def _mask_geom_weight_stats(weight):
    if weight is None:
        return None
    try:
        weight = np.asarray(weight, dtype=np.float32)
        if weight.ndim == 3:
            weight = np.mean(np.abs(weight), axis=2)
        total = float(np.nansum(weight))
        stats = {
            "shape": tuple(int(v) for v in weight.shape),
            "sum": total,
            "max": float(np.nanmax(weight)),
            "nonzero": int(np.count_nonzero(weight)),
        }
        if total > 0.0:
            yy, xx = np.indices(weight.shape, dtype=np.float32)
            stats["cx"] = float(np.nansum(xx * weight) / total)
            stats["cy"] = float(np.nansum(yy * weight) / total)
        return stats
    except Exception:
        return {"shape": getattr(weight, "shape", None)}


def _mask_geom_param_summary(param):
    if not param:
        return {}
    keys = (
        "switch_mask_geometry",
        "mask_rotation",
        "mask_translation_x",
        "mask_translation_y",
        "mask_scale_x",
        "mask_scale_y",
        "mask_flip_mode",
    )
    return {key: param.get(key) for key in keys if key in param}

def _effective_mask2_draw_effect_param(composit_mask):
    """Draw Effects は Composit レイヤーの設定だけを使う。"""
    return composit_mask.effects_param


def _depth_map_as_rgb(depth_map):
    depth_map = np.asarray(depth_map, dtype=np.float32)
    if depth_map.ndim == 2:
        return np.repeat(depth_map[:, :, np.newaxis], 3, axis=2)
    if depth_map.ndim == 3 and depth_map.shape[2] == 1:
        return np.repeat(depth_map, 3, axis=2)
    return depth_map


def _depth_map_from_rgb(depth_map):
    depth_map = np.asarray(depth_map, dtype=np.float32)
    if depth_map.ndim == 3:
        return depth_map[:, :, 0]
    return depth_map


def _apply_primary_geometry_to_depth_map(depth_map, primary_param, efconfig):
    geometry_param = dict(primary_param)
    geometry_effect = effects.GeometryEffect()
    geometry_efconfig = effects.EffectConfig()
    geometry_efconfig.mode = getattr(efconfig, "mode", EffectMode.PREVIEW)
    geometry_efconfig.crop_editing = getattr(efconfig, "crop_editing", False)
    geometry_efconfig.full_preview = getattr(efconfig, "full_preview", False)
    geometry_efconfig.loading_flag = getattr(efconfig, "loading_flag", -1)
    depth_rgb = _depth_map_as_rgb(depth_map)
    transformed = geometry_effect.make_diff(depth_rgb, geometry_param, geometry_efconfig)
    if transformed is None:
        transformed = depth_rgb
    return _depth_map_from_rgb(transformed)


def _ai_image_cache_from_state(state):
    if state.get("ai_image_cache") is not None:
        return state.get("ai_image_cache")
    return getattr(state.get("mask_editor2"), "ai_image_cache", None)


def _primary_geometry_depth_cache_key(primary_param, efconfig):
    keys = (
        "rotation",
        "rotation2",
        "flip_mode",
        "switch_distortion_correction",
        "lens_distortion_strength",
        "lens_distortion_scale",
        "correct_horizontal",
        "correct_vertical",
        "focal_length",
        "four_points",
        "reference_lines",
        "mesh_size",
        "control_points",
    )
    return {
        "params": {key: primary_param.get(key) for key in keys if key in primary_param},
        "mode": getattr(efconfig, "mode", EffectMode.PREVIEW).value,
        "crop_editing": bool(getattr(efconfig, "crop_editing", False)),
        "full_preview": bool(getattr(efconfig, "full_preview", False)),
    }


def _deferred_geometry_depth_cache_key(deferred_geometry):
    if deferred_geometry is None:
        return None
    return {
        "hash": deferred_geometry.get("hash"),
        "width": deferred_geometry.get("width"),
        "height": deferred_geometry.get("height"),
        "matrix": deferred_geometry.get("matrix"),
        "transform_type": deferred_geometry.get("transform_type"),
        "border_mode": deferred_geometry.get("border_mode"),
        "lens_strength": deferred_geometry.get("lens_strength", 0.0),
        "lens_scale": deferred_geometry.get("lens_scale", 1.0),
        "interpolation": deferred_geometry.get("interpolation"),
    }


def _current_depth_map_cache_key(depth_cache_key, state, efconfig):
    context = state.get("current_context") or {}
    return [
        "depth-current",
        depth_cache_key,
        {
            "mode": context.get("mode"),
            "disp_info": context.get("disp_info"),
            "texture": [context.get("texture_width"), context.get("texture_height")],
            "crop_rect": context.get("crop_rect"),
            "is_zoomed": context.get("is_zoomed", False),
            "click": [context.get("click_x"), context.get("click_y")],
            "center_pos": context.get("center_pos"),
            "zoom_ratio": context.get("zoom_ratio", 1.0),
            "deferred_geometry": _deferred_geometry_depth_cache_key(context.get("deferred_geometry")),
            "geometry": (
                None
                if context.get("deferred_geometry") is not None
                else _primary_geometry_depth_cache_key(state["primary_param"], efconfig)
            ),
        },
    ]


def _fit_depth_map_to_current_context(depth_map, depth_cache_key, state, efconfig):
    context = state.get("current_context") or {}
    if context.get("space") != "current":
        return depth_map

    frame_cache_key = (
        id(depth_map),
        tuple(int(v) for v in getattr(depth_map, "shape", ())),
        int(state.get("context_version", 0)),
    )
    if state.get("current_depth_cache_key") == frame_cache_key:
        return state.get("current_depth_cache")

    def compute_current_depth():
        deferred_geometry = context.get("deferred_geometry")
        if deferred_geometry is not None:
            if context.get("is_zoomed"):
                current_depth, _ = core.transform_zoom_crop_image(
                    depth_map,
                    deferred_geometry["matrix"],
                    deferred_geometry["width"],
                    deferred_geometry["height"],
                    context["disp_info"],
                    context["crop_rect"],
                    context["texture_width"],
                    context["texture_height"],
                    context["click_x"],
                    context["click_y"],
                    context.get("center_pos"),
                    zoom_ratio=context.get("zoom_ratio", 1.0),
                    border_mode=deferred_geometry.get("border_mode", "reflect"),
                    transform_type=deferred_geometry.get("transform_type", "affine"),
                    lens_strength=deferred_geometry.get("lens_strength", 0.0),
                    lens_scale=deferred_geometry.get("lens_scale", 1.0),
                    mesh_map_x=deferred_geometry.get("mesh_map_x"),
                    mesh_map_y=deferred_geometry.get("mesh_map_y"),
                    interpolation=deferred_geometry.get("interpolation"),
                )
            else:
                current_depth, _ = core.transform_crop_image(
                    depth_map,
                    deferred_geometry["matrix"],
                    deferred_geometry["width"],
                    deferred_geometry["height"],
                    context["disp_info"],
                    context["texture_width"],
                    context["texture_height"],
                    border_mode=deferred_geometry.get("border_mode", "reflect"),
                    transform_type=deferred_geometry.get("transform_type", "affine"),
                    lens_strength=deferred_geometry.get("lens_strength", 0.0),
                    lens_scale=deferred_geometry.get("lens_scale", 1.0),
                    mesh_map_x=deferred_geometry.get("mesh_map_x"),
                    mesh_map_y=deferred_geometry.get("mesh_map_y"),
                    interpolation=deferred_geometry.get("interpolation", "area"),
                )
        else:
            transformed_depth = _apply_primary_geometry_to_depth_map(depth_map, state["primary_param"], efconfig)
            if context.get("mode") == "export":
                x1, y1, x2, y2 = params.get_crop_rect(state["primary_param"])
                current_depth = transformed_depth[y1:y2, x1:x2]
            else:
                current_depth, _ = core.crop_image(
                    transformed_depth,
                    context["disp_info"],
                    context["crop_rect"],
                    context["texture_width"],
                    context["texture_height"],
                    context["click_x"],
                    context["click_y"],
                    context.get("is_zoomed", False),
                    context.get("center_pos"),
                    zoom_ratio=context.get("zoom_ratio", 1.0),
                )
        return np.asarray(current_depth, dtype=np.float32)

    derived_cache_key = _current_depth_map_cache_key(depth_cache_key, state, efconfig)
    ai_image_cache = _ai_image_cache_from_state(state)
    if ai_image_cache is not None and hasattr(ai_image_cache, "get_derived_depth_map"):
        current_depth = ai_image_cache.get_derived_depth_map(derived_cache_key, compute_current_depth)
    else:
        current_depth = compute_current_depth()

    state["current_depth_cache_key"] = frame_cache_key
    state["current_depth_cache"] = current_depth
    return current_depth


def _set_ai_depth_map_current_context(efconfig, **context):
    setter = getattr(efconfig, "_set_ai_depth_map_current_context", None)
    if callable(setter):
        setter(**context)


def _install_ai_depth_map_getter(efconfig, source_image, primary_param, mask_editor2=None, ai_image_cache=None):
    state = {
        "source_image": source_image,
        "primary_param": primary_param,
        "mask_editor2": mask_editor2,
        "ai_image_cache": ai_image_cache,
        "current_context": {"space": "original"},
        "context_version": 0,
        "current_depth_cache_key": None,
        "current_depth_cache": None,
    }

    def set_current_context(**context):
        state["current_context"] = context
        state["context_version"] += 1
        state["current_depth_cache_key"] = None
        state["current_depth_cache"] = None

    def get_ai_depth_map(space="current", allow_compute=True):
        from cores.mask2 import cache_keys, inference_runtime

        original_image_size = tuple(primary_param["original_img_size"])
        cache_key = cache_keys.depth_cache_key(
            original_image_size,
            inference_runtime.DEPTH_MAP_ALGORITHM_VERSION,
        )

        def compute_depth_map():
            if source_image is None:
                raise RuntimeError("source image is required to compute AI depth map")
            return inference_runtime.predict_depth_map(source_image)

        if allow_compute:
            editor_getter = getattr(mask_editor2, "get_ai_depth_map", None)
            if callable(editor_getter):
                depth_map = editor_getter(cache_key, compute_depth_map)
            elif ai_image_cache is not None:
                depth_map = ai_image_cache.get_depth_map(cache_key, compute_depth_map)
            else:
                depth_map = compute_depth_map()
        else:
            # peek のみ: 既に作成済みの depth だけ使い、重い推論は走らせない。
            editor_peek = getattr(mask_editor2, "peek_ai_depth_map", None)
            if callable(editor_peek):
                depth_map = editor_peek(cache_key)
            elif ai_image_cache is not None:
                depth_map = ai_image_cache.peek_depth_map(cache_key)
            else:
                depth_map = None
            if depth_map is None:
                return None

        if space == "original":
            return depth_map
        if space != "current":
            raise ValueError(f"unsupported AI depth map space: {space!r}")
        return _fit_depth_map_to_current_context(depth_map, cache_key, state, efconfig)

    efconfig._set_ai_depth_map_current_context = set_current_context
    efconfig.get_ai_depth_map = get_ai_depth_map


def _is_nan_inf_debug_enabled():
    env = os.getenv("PLATYPUS_DEBUG_NAN_INF")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"}
    try:
        return bool(config.get_config("debug_nan_inf_check"))
    except Exception:
        return False


def _next_pipeline_frame_id():
    global _PIPELINE_TIMING_FRAME_SEQ
    with _PIPELINE_TIMING_LOCK:
        _PIPELINE_TIMING_FRAME_SEQ += 1
        return _PIPELINE_TIMING_FRAME_SEQ


def _pipeline_timing_log_path():
    root = os.getenv("PIXI_PROJECT_ROOT") or os.getcwd()
    out_dir = os.path.join(root, ".profiles")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"pipeline_timing-{_PIPELINE_TIMING_LOG_STAMP}.jsonl")


def _new_pipeline_timing(is_drag):
    if not _PIPELINE_TIMING_ENABLED:
        return None
    frame_id = _next_pipeline_frame_id()
    return {
        "frame_id": frame_id,
        "is_drag": bool(is_drag),
        "frame_start": time.perf_counter(),
        "frame_start_unix_ms": int(time.time() * 1000),
        "frame_start_iso": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
        "effect_total_ms": 0.0,
        "loop_orchestration_ms": 0.0,
        "overhead_components_ms": {},
        "cache_events": {},
        "reeffect_reasons": {},
        "sections_ms": {},
        "effects": {},  # effect_name -> counters
    }


def _timing_add_section_ms(timing, section, elapsed_ms):
    if timing is None:
        return
    timing["sections_ms"][section] = timing["sections_ms"].get(section, 0.0) + float(elapsed_ms)


def _timing_count(bucket, key, value):
    bucket[key] = bucket.get(key, 0) + int(value)


def _timing_record_effect(
    timing,
    effect_name,
    make_ms,
    apply_ms,
    iteration_ms,
    overhead_components=None,
    cache_event=None,
    reeffect_reason=None,
):
    if timing is None:
        return
    make_ms = float(make_ms)
    apply_ms = float(apply_ms)
    iteration_ms = float(iteration_ms)
    effect_ms = make_ms + apply_ms
    loop_overhead_ms = max(0.0, iteration_ms - effect_ms)
    overhead_components = overhead_components or {}

    timing["effect_total_ms"] += effect_ms
    timing["loop_orchestration_ms"] += loop_overhead_ms

    bucket = timing["effects"].setdefault(
        effect_name,
        {
            "calls": 0,
            "make_ms": 0.0,
            "apply_ms": 0.0,
            "effect_ms": 0.0,
            "loop_overhead_ms": 0.0,
            "overhead_components_ms": {},
            "cache_events": {},
            "reeffect_reasons": {},
        },
    )
    bucket["calls"] += 1
    bucket["make_ms"] += make_ms
    bucket["apply_ms"] += apply_ms
    bucket["effect_ms"] += effect_ms
    bucket["loop_overhead_ms"] += loop_overhead_ms
    if cache_event:
        _timing_count(timing["cache_events"], cache_event, 1)
        _timing_count(bucket["cache_events"], cache_event, 1)
    if reeffect_reason:
        _timing_count(timing["reeffect_reasons"], reeffect_reason, 1)
        _timing_count(bucket["reeffect_reasons"], reeffect_reason, 1)
    known = 0.0
    for comp, value in overhead_components.items():
        value = float(value)
        known += value
        timing["overhead_components_ms"][comp] = timing["overhead_components_ms"].get(comp, 0.0) + value
        bucket["overhead_components_ms"][comp] = bucket["overhead_components_ms"].get(comp, 0.0) + value
    unknown = max(0.0, loop_overhead_ms - known)
    timing["overhead_components_ms"]["unknown_ms"] = timing["overhead_components_ms"].get("unknown_ms", 0.0) + unknown
    bucket["overhead_components_ms"]["unknown_ms"] = bucket["overhead_components_ms"].get("unknown_ms", 0.0) + unknown


def _timing_effect_name(efconfig, level, effect_name):
    layer = getattr(efconfig, "pipeline_layer_label", "primary")
    if layer:
        return f"{layer}.lv{level}.{effect_name}"
    return f"lv{level}.{effect_name}"


def _timing_mask_layer_label(mask, index):
    mask_id = str(getattr(mask, "mask_id", ""))[:8]
    return f"mask{index}:{mask_id}" if mask_id else f"mask{index}"


def _reset_effect_cache_event(effect):
    if hasattr(effect, "_last_cache_event"):
        effect._last_cache_event = None


def _classify_cache_event(effect, pre_hash, pre_diff, diff, reeffected):
    event = getattr(effect, "_last_cache_event", None)
    if event:
        return event
    post_hash = getattr(effect, "hash", None)
    post_diff = getattr(effect, "diff", None)
    if diff is None and post_diff is None:
        return "no_output_after_reset" if reeffected else "no_output"
    if reeffected:
        return "recomputed_after_reset"
    if pre_hash == post_hash and pre_diff is post_diff:
        return "hit"
    return "miss"


def _finalize_pipeline_timing(timing):
    if timing is None:
        return
    frame_total_ms = (time.perf_counter() - timing["frame_start"]) * 1000.0
    effect_total_ms = timing["effect_total_ms"]
    loop_orchestration_ms = timing["loop_orchestration_ms"]
    non_effect_non_loop_ms = max(0.0, frame_total_ms - effect_total_ms - loop_orchestration_ms)

    payload = {
        "frame_id": timing["frame_id"],
        "is_drag": timing["is_drag"],
        "loading_flag": timing.get("loading_flag"),
        "image_fidelity": timing.get("image_fidelity"),
        "input_shape": timing.get("input_shape"),
        "frame_start_unix_ms": timing.get("frame_start_unix_ms"),
        "frame_start_iso": timing.get("frame_start_iso"),
        "logged_at_unix_ms": int(time.time() * 1000),
        "logged_at_iso": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
        "frame_total_ms": round(frame_total_ms, 4),
        "effect_total_ms": round(effect_total_ms, 4),
        "loop_orchestration_ms": round(loop_orchestration_ms, 4),
        "non_effect_non_loop_ms": round(non_effect_non_loop_ms, 4),
        "overhead_components_ms": {k: round(v, 4) for k, v in timing["overhead_components_ms"].items()},
        "cache_events": dict(timing["cache_events"]),
        "reeffect_reasons": dict(timing["reeffect_reasons"]),
        "sections_ms": {k: round(v, 4) for k, v in timing["sections_ms"].items()},
        "effects": {},
    }
    for name, stats in timing["effects"].items():
        row = {}
        for key, value in stats.items():
            if key == "overhead_components_ms":
                row[key] = {k: round(v, 4) for k, v in value.items()}
            elif isinstance(value, float):
                row[key] = round(value, 4)
            else:
                row[key] = value
        payload["effects"][name] = row
    if payload["frame_id"] % _PIPELINE_TIMING_EVERY != 0:
        return
    try:
        with open(_pipeline_timing_log_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception as e:
        logger.warning("pipeline timing write failed: %s", e)


def _configure_preview_effect_config(efconfig, current_tab, mask2_active):
    is_geometry_tab = current_tab == "Ge"
    mask2_geometry_full_preview = is_geometry_tab and mask2_active

    efconfig.current_tab = current_tab
    efconfig.full_preview = is_geometry_tab
    # Mask2 ON 中の Ge タブは「マスク Geometry モード」であって画像 crop の編集ではないので
    # CropEffect には crop_editing=False を渡し、CropEditor を開く/disp_info を永続更新する
    # 経路には入れない。表示だけは process_pipeline 内の local disp_info で full-preview にする。
    efconfig.crop_editing = is_geometry_tab and not mask2_active

    return mask2_geometry_full_preview


class AsyncPipelineManager:
    def __init__(self, worker):
        self.worker = worker
        # Cache for async results: (effect_name, param_hash) -> {'status': ..., 'result': ..., 'task_id': ...}
        self.cache = {} 
        self.current_pipeline_version = 0

    def set_pipeline_version(self, version):
        if self.current_pipeline_version != version:
            self.current_pipeline_version = version
            # Clear cache for the new version? or keep valid results?
            # For now, simplistic: we rely on param_hash.
            pass

    def get_pipeline_version(self):
        return self.current_pipeline_version

    def get_result(self, effect_name, param_hash):
        key = (effect_name, param_hash)
        res = self.cache.get(key)
        logger.debug(
            "get_result %s %s -> %s",
            effect_name,
            param_hash,
            res["status"] if res else "None",
        )
        return res

    def discard_result(self, effect_name, param_hash):
        self.cache.pop((effect_name, param_hash), None)

    def discard_effect_results(self, effect_name):
        for key in [key for key in self.cache if key[0] == effect_name]:
            del self.cache[key]

    def _discard_running_results(self):
        keys = [key for key, value in self.cache.items() if value.get('status') == 'RUNNING']
        if keys:
            logger.warning("Discarding async RUNNING cache entries after worker restart: %s", keys)
        for key in keys:
            del self.cache[key]

    def submit_task(self, effect_name, img, params, efconfig, param_hash):
        key = (effect_name, param_hash)
        
        # Check if already submitted
        if key in self.cache:
            if self.cache[key]['status'] in ['RUNNING', 'COMPLETE']:
                logger.debug(
                    "submit_task HIT %s %s status=%s",
                    effect_name,
                    param_hash,
                    self.cache[key]["status"],
                )
                return self.cache[key]
        
        logger.debug(
            "submit_task MISS %s %s. Existing keys: %s",
            effect_name,
            param_hash,
            [k for k in self.cache.keys() if k[0] == effect_name],
        )

        # Check if ANY task for this effect is running (to support cancellation/restart)
        # If we are submitting a NEW task for the same effect, it means parameters changed.
        # We should kill the old one to save resources.
        restarted_worker = False
        for existing_key, info in list(self.cache.items()):
            if existing_key[0] == effect_name and info['status'] == 'RUNNING':
                # Found a running task for this effect but with different params (since we define key by param_hash)
                # Restart worker to kill it
                self.worker.restart()
                restarted_worker = True
                # Mark as cancelled in cache? 
                # Actually restart clears the worker, so all running tasks are dead.
                # We should probably clear 'RUNNING' status in cache?
                # But simple restart is enough, subsequent polls will fail or timed out?
                # Actually if we restart locally, we should clear the cache of running items.
                break
        
        if restarted_worker:
            self._discard_running_results()
                
        # Submit
        # We need to ensure 'img' is CPU accessible and ready
        if isinstance(img, np.ndarray):
            # Clone efconfig just in case
            # efconfig object might not be picklable? It seems simple enough.
            try:
                task_id = self.worker.submit_task(effect_name, img, params, efconfig)
            except Exception:
                logger.exception(
                    "Async task submit failed: effect=%s param_hash=%s image_shape=%s",
                    effect_name,
                    param_hash,
                    getattr(img, "shape", None),
                )
                return None
            self.cache[key] = {
                'status': 'RUNNING',
                'task_id': task_id,
                'result': None
            }
            logger.info(
                "Async task cached as RUNNING: effect=%s param_hash=%s task_id=%s",
                effect_name,
                param_hash,
                task_id,
            )
            return self.cache[key]
        else:
            logging.error(f"Cannot submit task for {effect_name}: Image is not ndarray")
            return None

    def cancel_effect(self, effect_name):
        # Check if we have running tasks for this effect
        running = False
        keys_to_remove = []
        for key, info in self.cache.items():
            if key[0] == effect_name:
                # Only remove running tasks from cache? 
                # If we remove COMPLETE tasks, we lose cache when toggling visibility.
                if info['status'] == 'RUNNING':
                    keys_to_remove.append(key)
                    running = True
        
        if running:
            self.worker.cancel_effect(effect_name)
            self._discard_running_results()
            
        # Also remove the explicitly cancelled running entries; they may already be gone.
        for k in keys_to_remove:
            self.cache.pop(k, None)

    def update_result(self, task_id, result_image):
        # Update cache with result
        for key, value in self.cache.items():
            if value.get('task_id') == task_id:
                value['status'] = 'COMPLETE'
                value['result'] = result_image
                return key
        logger.warning(
            "Async result had no cache entry: task_id=%s result_shape=%s cache_keys=%s",
            task_id,
            getattr(result_image, "shape", None),
            list(self.cache.keys()),
        )
        return None
    
    def cancel_all(self, restart_idle=True):
        if restart_idle or self.worker.has_pending_tasks():
            self.worker.cancel_all()
        self.cache.clear()

    def clear_completed_cache(self):
        keys = [
            key for key, value in self.cache.items()
            if isinstance(value, dict) and value.get("status") == "COMPLETE"
        ]
        for key in keys:
            del self.cache[key]
        return len(keys)


def _stable_lv0_hash_component(effect_name, effect, param, efconfig):
    """stable_upstream_hash に混ぜる lv0 エフェクトの値を返す。

    Crop の hash は表示範囲 disp_info を含み、ズーム/パンで変わってしまう。
    ズームに依存しない推定キーにするため、Crop だけは crop_rect と crop_editing を使う。
    crop_editing は CropEditor 開閉で見える画像(未クロップ)が変わるのでキーに残す。
    """
    if effect_name == 'crop':
        crop_rect = params.get_crop_rect(param)
        return (
            bool(getattr(efconfig, 'crop_editing', False)),
            tuple(crop_rect) if crop_rect is not None else None,
        )
    return getattr(effect, 'hash', None)


def process_pipeline(img, crop_image, is_zoomed, zoom_ratio, texture_width, texture_height, click_x, click_y, primary_effects, primary_param, mask_editor2, processor, pipeline_version, current_tab, loading_flag=-1, is_drag=False, center_pos=None, mask2_active=False, ai_image_cache=None, drag_quality=False, slider_dragging=False):
    pipeline_drag_preview = bool(is_drag) and not preview_full_render_enabled(current_tab)
    timing = _new_pipeline_timing(is_drag)
    if timing is not None:
        _t0 = time.perf_counter()
    if not params.has_original_img_size(primary_param):
        logging.warning("process_pipeline: original_img_size 未定義のため処理しません")
        if timing is not None:
            _timing_add_section_ms(timing, "guard", (time.perf_counter() - _t0) * 1000.0)
            _finalize_pipeline_timing(timing)
        return None, crop_image
    if timing is not None:
        _timing_add_section_ms(timing, "guard", (time.perf_counter() - _t0) * 1000.0)

    params.ensure_initial_crop_rect(primary_param)

    # クロップ情報を得る、ない場合元のクロップ情報から展開
    if timing is not None:
        _t0 = time.perf_counter()
    disp_info = params.get_disp_info(primary_param)
    if disp_info is None:
        disp_info = core.convert_rect_to_info(params.get_crop_rect(primary_param), config.get_preview_texture_side()/max(primary_param['original_img_size']))
        params.set_disp_info(primary_param, disp_info)
    if timing is not None:
        _timing_add_section_ms(timing, "disp_info", (time.perf_counter() - _t0) * 1000.0)

    # 環境設定
    if timing is not None:
        _t0 = time.perf_counter()
    efconfig = effects.EffectConfig()
    efconfig.disp_info = disp_info
    efconfig.is_zoomed = is_zoomed
    efconfig.zoom_ratio = zoom_ratio
    efconfig.mode = EffectMode.PREVIEW
    efconfig.resolution_scale = core.calc_resolution_scale(primary_param['original_img_size'], 1.0)
    mask2_geometry_full_preview = _configure_preview_effect_config(
        efconfig,
        current_tab,
        mask2_active,
    )
    # スライダードラッグ中の half-res プレビュー。Ge タブ(クロップ/ジオメトリ編集)と
    # mask2 full-preview では座標系リスクを避けるため常に無効。テクスチャサイズや
    # primary_param の disp_info には一切触れず、lv1-lv2 の内部だけで完結させる。
    efconfig.slider_dragging = bool(slider_dragging)
    efconfig.drag_half_res = (
        bool(drag_quality)
        and not pipeline_drag_preview
        and not mask2_geometry_full_preview
        and current_tab != "Ge"
        and drag_half_res_enabled()
    )

    # Initialize basic input hash
    efconfig.loading_flag = loading_flag
    efconfig.image_fidelity = primary_param.get('image_fidelity')
    efconfig.scene_referred = highlight_shoulder.source_is_scene_referred(primary_param)
    efconfig.file_path = primary_param.get('_source_file_path')
    efconfig.upstream_hash = hash(id(img))
    efconfig.stable_upstream_hash = hash((
        efconfig.file_path,
        efconfig.image_fidelity,
        tuple(getattr(img, "shape", ())),
        str(getattr(img, "dtype", "")),
        tuple(primary_param.get('original_img_size', ())),
    ))
    efconfig.pipeline_timing = timing
    efconfig.pipeline_layer_label = "primary"
    efconfig.debug_nan_inf_check = _is_nan_inf_debug_enabled()
    _install_ai_depth_map_getter(efconfig, img, primary_param, mask_editor2=mask_editor2, ai_image_cache=ai_image_cache)
    if timing is not None:
        timing["loading_flag"] = loading_flag
        timing["image_fidelity"] = efconfig.image_fidelity
        timing["input_shape"] = tuple(getattr(img, "shape", ()))
        timing["drag_half_res"] = efconfig.drag_half_res
    if timing is not None:
        _timing_add_section_ms(timing, "efconfig_setup", (time.perf_counter() - _t0) * 1000.0)

    if mask_editor2 is not None:
        mask_editor2.set_texture_size(texture_width, texture_height)

    # 背景レイヤー
    if timing is not None:
        _t0 = time.perf_counter()
    img0, lv1reset, pre_rotation_img, _ = pipeline_lv0(img, primary_effects, primary_param, efconfig, processor=processor)
    disp_info = params.get_disp_info(primary_param) # Cropによって値が更新されてるかも
    if mask2_geometry_full_preview:
        msize = max(primary_param['original_img_size'][0], primary_param['original_img_size'][1])
        disp_info = (0, 0, msize, msize, config.get_preview_texture_side() / msize)
    if timing is not None:
        _timing_add_section_ms(timing, "pipeline_lv0", (time.perf_counter() - _t0) * 1000.0)

    if timing is not None:
        _t0 = time.perf_counter()
    if crop_image is None or lv1reset == True:
        _mask_zoom_sync_debug(
            "pipeline crop_refresh frame=%s crop_none=%s lv1reset=%s is_zoomed=%s zoom_ratio=%.3f click=(%.2f,%.2f) center_pos=%s in_disp=%s texture=%sx%s",
            pipeline_version, crop_image is None, lv1reset, is_zoomed, zoom_ratio,
            click_x, click_y, center_pos, disp_info, texture_width, texture_height,
        )
        _mask_geom_debug(
            "process_pipeline crop refresh crop_image_none=%s lv1reset=%s center_pos=%s texture=%sx%s",
            crop_image is None,
            lv1reset,
            center_pos,
            texture_width,
            texture_height,
        )
        deferred_geometry = getattr(efconfig, "deferred_geometry_transform", None)
        if deferred_geometry is not None:
            _mask_geom_debug(
                "process_pipeline deferred_geometry interpolation=%s crop_editing=%s is_zoomed=%s crop_none=%s lv1reset=%s",
                deferred_geometry.get("interpolation"),
                getattr(efconfig, "crop_editing", False),
                is_zoomed,
                crop_image is None,
                lv1reset,
            )
            try:
                if is_zoomed:
                    imgc, disp_info2 = core.transform_zoom_crop_image(
                        pre_rotation_img,
                        deferred_geometry["matrix"],
                        deferred_geometry["width"],
                        deferred_geometry["height"],
                        disp_info,
                        params.get_crop_rect(primary_param),
                        texture_width,
                        texture_height,
                        click_x,
                        click_y,
                        center_pos,
                        zoom_ratio=zoom_ratio,
                        border_mode=deferred_geometry.get("border_mode", "reflect"),
                        transform_type=deferred_geometry.get("transform_type", "affine"),
                        lens_strength=deferred_geometry.get("lens_strength", 0.0),
                        lens_scale=deferred_geometry.get("lens_scale", 1.0),
                        mesh_map_x=deferred_geometry.get("mesh_map_x"),
                        mesh_map_y=deferred_geometry.get("mesh_map_y"),
                        interpolation=deferred_geometry.get("interpolation"),
                    )
                else:
                    imgc, disp_info2 = core.transform_crop_image(
                        pre_rotation_img,
                        deferred_geometry["matrix"],
                        deferred_geometry["width"],
                        deferred_geometry["height"],
                        disp_info,
                        texture_width,
                        texture_height,
                        border_mode=deferred_geometry.get("border_mode", "reflect"),
                        transform_type=deferred_geometry.get("transform_type", "affine"),
                        lens_strength=deferred_geometry.get("lens_strength", 0.0),
                        lens_scale=deferred_geometry.get("lens_scale", 1.0),
                        mesh_map_x=deferred_geometry.get("mesh_map_x"),
                        mesh_map_y=deferred_geometry.get("mesh_map_y"),
                        interpolation=deferred_geometry.get("interpolation", "area"),
                    )
            except Exception:
                logging.exception("deferred geometry preview failed; falling back to two-pass crop")
                imgc, disp_info2 = core.crop_image(img0, disp_info, params.get_crop_rect(primary_param), texture_width, texture_height, click_x, click_y, is_zoomed, center_pos, zoom_ratio=zoom_ratio)
        else:
            imgc, disp_info2 = core.crop_image(img0, disp_info, params.get_crop_rect(primary_param), texture_width, texture_height, click_x, click_y, is_zoomed, center_pos, zoom_ratio=zoom_ratio)
        _mask_zoom_sync_debug(
            "pipeline crop_result frame=%s out_disp=%s imgc_shape=%s primary_disp_before_set=%s",
            pipeline_version, disp_info2, getattr(imgc, "shape", None),
            params.get_disp_info(primary_param),
        )
        if not mask2_geometry_full_preview:
            params.set_disp_info(primary_param, disp_info2)
        # 新規クロップ生成時は下流を必ず更新
        lv1reset = True
        
    else:
        _mask_zoom_sync_debug(
            "pipeline crop_reuse frame=%s is_zoomed=%s zoom_ratio=%.3f disp=%s crop_shape=%s",
            pipeline_version, is_zoomed, zoom_ratio, disp_info, getattr(crop_image, "shape", None),
        )
        _mask_geom_debug(
            "process_pipeline crop reuse crop_shape=%s disp_info=%s",
            getattr(crop_image, "shape", None),
            disp_info,
        )
        imgc = crop_image
        disp_info2 = disp_info
    mask_editor2.set_primary_param(primary_param, disp_info2, redraw_mask=False)
    mask_editor2.set_ref_image(imgc, pre_rotation_img)
    _debug_pipeline_image_stats("primary crop", imgc, param=primary_param)
    #mask_editor2.update()
    if timing is not None:
        _timing_add_section_ms(timing, "crop_and_mask_ref", (time.perf_counter() - _t0) * 1000.0)

    # 環境設定更新
    if timing is not None:
        _t0 = time.perf_counter()
    efconfig.disp_info = disp_info2
    efconfig.resolution_scale = core.calc_resolution_scale(primary_param['original_img_size'], disp_info2[4])
    _set_ai_depth_map_current_context(
        efconfig,
        space="current",
        mode="preview",
        disp_info=disp_info2,
        crop_rect=params.get_crop_rect(primary_param),
        texture_width=texture_width,
        texture_height=texture_height,
        click_x=click_x,
        click_y=click_y,
        is_zoomed=is_zoomed,
        center_pos=center_pos,
        zoom_ratio=zoom_ratio,
        deferred_geometry=getattr(efconfig, "deferred_geometry_transform", None),
    )
    if timing is not None:
        _timing_add_section_ms(timing, "efconfig_update", (time.perf_counter() - _t0) * 1000.0)
    
    if not pipeline_drag_preview:
        if timing is not None:
            _t0 = time.perf_counter()
        img2, lv4reset = pipeline2(imgc, None, primary_effects, primary_param, mask_editor2, efconfig, lv1reset, processor=processor)
        if timing is not None:
            _timing_add_section_ms(timing, "pipeline2", (time.perf_counter() - _t0) * 1000.0)
            _t0 = time.perf_counter()
        img2 = pipeline_last(img2, primary_effects, primary_param, efconfig, prev_reset=lv4reset, processor=processor)
        if timing is not None:
            _timing_add_section_ms(timing, "pipeline_last", (time.perf_counter() - _t0) * 1000.0)
    else:
        img2 = imgc
        # Drag/space preview intentionally skips lv1-lv4, but the crop may have
        # changed. Do not keep this crop cache for the next normal frame, because
        # many downstream effects cache full processed images and rely on
        # lv1reset=True to invalidate those caches.
        crop_image = None

    _finalize_pipeline_timing(timing)
    return img2, crop_image if pipeline_drag_preview else imgc

def export_pipeline(img, primary_effects, primary_param, mask_editor2):
    if not params.has_original_img_size(primary_param):
        logging.error("export_pipeline: original_img_size 未定義のため処理しません")
        return None

    params.ensure_initial_crop_rect(primary_param)

    # 環境設定
    disp_info = core.convert_rect_to_info(params.get_crop_rect(primary_param), 1) # 倍率１で作成
    params.set_disp_info(primary_param, disp_info) # コピーしとく
    efconfig = effects.EffectConfig()
    efconfig.disp_info = disp_info
    efconfig.is_zoomed = True
    efconfig.mode = EffectMode.EXPORT
    efconfig.resolution_scale = core.calc_resolution_scale(primary_param['original_img_size'], disp_info[4])
    efconfig.current_tab = None
    efconfig.crop_editing = False
    efconfig.full_preview = False
    efconfig.image_fidelity = primary_param.get('image_fidelity')
    efconfig.scene_referred = highlight_shoulder.source_is_scene_referred(primary_param)
    efconfig.file_path = primary_param.get('_source_file_path')
    efconfig.upstream_hash = hash(id(img))
    efconfig.stable_upstream_hash = hash((
        efconfig.file_path,
        efconfig.image_fidelity,
        tuple(getattr(img, "shape", ())),
        str(getattr(img, "dtype", "")),
        tuple(primary_param.get('original_img_size', ())),
    ))
    efconfig.debug_nan_inf_check = _is_nan_inf_debug_enabled()
    _install_ai_depth_map_getter(efconfig, img, primary_param, mask_editor2=mask_editor2)

    # 背景レイヤー
    img0, lv1reset, pre_rotation_img, _ = pipeline_lv0(img, primary_effects, primary_param, efconfig, processor=None)

    # ここでクロップ (Export: Apply Crop FIRST)
    x1, y1, x2, y2 = params.get_crop_rect(primary_param)
    imgc = img0[y1:y2, x1:x2]
    _set_ai_depth_map_current_context(
        efconfig,
        space="current",
        mode="export",
        disp_info=disp_info,
        crop_rect=params.get_crop_rect(primary_param),
        texture_width=imgc.shape[1],
        texture_height=imgc.shape[0],
        click_x=0,
        click_y=0,
        is_zoomed=True,
        center_pos=None,
        zoom_ratio=1.0,
        deferred_geometry=None,
    )
    
    mask_editor2.set_texture_size(imgc.shape[1], imgc.shape[0])
    mask_editor2.set_primary_param(primary_param, disp_info)    
    mask_editor2.set_ref_image(imgc, pre_rotation_img) 
    mask_editor2.update()

    img2, lv4reset = pipeline2(imgc, None, primary_effects, primary_param, mask_editor2, efconfig, lv1reset, processor=None)
    img2 = pipeline_last(img2, primary_effects, primary_param, efconfig, prev_reset=lv4reset, processor=None)
    
    return img2

# マスク画像が変わるたびに進む番号 (マスク合成の「前回と同じか」の判定用)
_composite_versions = itertools.count()


def pipeline2(imgc, crop, primary_effects, primary_param, mask_editor2, efconfig, lv1reset=False, processor=None):
    # Initial status is COMPLETE because we start fresh or with completed image
    upstream_status = PipelineStatus.COMPLETE

    previous_layer_label = getattr(efconfig, "pipeline_layer_label", "primary")
    efconfig.pipeline_layer_label = "primary"
    _debug_pipeline_image_stats("primary pipeline2 input", imgc, param=primary_param)

    drag_half_res = bool(getattr(efconfig, "drag_half_res", False))
    # half-res 状態が前フレームと切り替わったら lv1 起点で全効果を再計算させる。
    # 解像度を param_hash に含めない効果(例: UnsharpMask)が、別解像度で作った diff を
    # そのまま返してしまうと出力サイズが変わり表示/マスク系が壊れるため。
    if _drag_half_res_prev_state["primary"] != drag_half_res:
        _drag_half_res_prev_state["primary"] = drag_half_res
        lv1reset = True

    if drag_half_res:
        src = np.asarray(core.type_convert(imgc, np.ndarray))
        full_h, full_w = int(src.shape[0]), int(src.shape[1])
        half_w = max(1, int(round(full_w * DRAG_HALF_RES_FACTOR)))
        half_h = max(1, int(round(full_h * DRAG_HALF_RES_FACTOR)))
        small = cv2.resize(src, (half_w, half_h), interpolation=cv2.INTER_AREA)
        # スケール系だけ縮小率に合わせる。disp_info の crop 座標(元画像座標系)は不変。
        # primary_param / mask_editor2 / テクスチャサイズには一切触れない。
        saved_disp_info = efconfig.disp_info
        saved_resolution_scale = efconfig.resolution_scale
        efconfig.disp_info = (
            saved_disp_info[0], saved_disp_info[1],
            saved_disp_info[2], saved_disp_info[3],
            saved_disp_info[4] * DRAG_HALF_RES_FACTOR,
        )
        efconfig.resolution_scale = saved_resolution_scale * DRAG_HALF_RES_FACTOR
        efconfig.preview_res_scale = DRAG_HALF_RES_FACTOR
        # 同一パラメータでもフル解像度時とは別キャッシュにする(async 効果等の保険)。
        efconfig.upstream_hash = hash((efconfig.upstream_hash, "drag_half_res"))
        try:
            img1, lv2reset, upstream_status = pipeline_lv1(small, primary_effects, primary_param, efconfig, lv1reset, upstream_status, processor)
            _debug_pipeline_image_stats("primary after lv1", img1, param=primary_param)
            img2, lv3reset, upstream_status = pipeline_lv2(img1, primary_effects, primary_param, efconfig, lv2reset, upstream_status, processor)
        finally:
            efconfig.disp_info = saved_disp_info
            efconfig.resolution_scale = saved_resolution_scale
            efconfig.preview_res_scale = 1.0
        # lv3(mask2)以降は常にフル解像度で動かすため、出力サイズを必ず元に戻す。
        img2 = np.asarray(core.type_convert(img2, np.ndarray))
        if img2.shape[0] != full_h or img2.shape[1] != full_w:
            # NEAREST だと 2x2 ブロック状の段差が出てドラッグ中だけ画が荒れて見える。
            # LINEAR は凸結合なので HDR の >1.0 値もオーバーシュート/クリップしない(CUBIC/LANCZOS はリンギングするので不可)。
            img2 = cv2.resize(img2, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
    else:
        img1, lv2reset, upstream_status = pipeline_lv1(imgc, primary_effects, primary_param, efconfig, lv1reset, upstream_status, processor)
        _debug_pipeline_image_stats("primary after lv1", img1, param=primary_param)
        img2, lv3reset, upstream_status = pipeline_lv2(img1, primary_effects, primary_param, efconfig, lv2reset, upstream_status, processor)
    _debug_pipeline_image_stats("primary after lv2", img2, param=primary_param)
    img3, lv1reset, upstream_status = pipeline_lv3(img2, primary_effects, primary_param, efconfig, lv3reset, upstream_status, processor)
    _debug_pipeline_image_stats("primary after lv3", img3, param=primary_param)

    # マスクレイヤー
    # 合成の入力 (下の層・そのマスクの段・マスク画像・描画の指定) が前のフレームと同じなら、下流を作り直さない
    composites = primary_effects[3]['mask2'].composite_states
    seen = {}
    chain = ()
    if mask_editor2 is not None:
        mask_list = mask_editor2.get_mask_list()
        for i, mask in enumerate(mask_list):
            if not mask.is_composit():
                continue

            state = composites.get(mask)
            # 下の層の並びが変わった (削除・並べ替えなど) ときは、この層の段も作り直す
            if state is None or state["below"] != chain:
                lv1reset = True
            
            # Masks usually are light-weight or handled within their own simple pipeline.
            # Allowing async for masks might be complex due to dependency on 'upstream_status' of the base image?
            # Actually, `img3` is the base.
            
            # Reset upstream status for mask pipeline? 
            # The base image `img3` might be a preview. 
            # If `img3` is preview, the result of mask composite will also be preview quality.
            # But the mask *itself* generation might be heavy.
            # For now, let's pass current upstream_status.
            
            efconfig.pipeline_layer_label = _timing_mask_layer_label(mask, i)
            img2, lv2reset, _ = pipeline_lv1(img3, mask.effects, mask.effects_param, efconfig, lv1reset, upstream_status, processor)
            img2, lv1reset, _ = pipeline_lv2(img2, mask.effects, mask.effects_param, efconfig, lv2reset, upstream_status, processor)

            img2 = core.type_convert(img2, np.ndarray)
            img3 = core.type_convert(img3, np.ndarray)

            if _DEBUG_MASK_GEOMETRY:
                _mask_geom_debug(
                    "pipeline2 before_mask_image layer=%s composit=%s params=%s img3=%s img2=%s",
                    _timing_mask_layer_label(mask, i),
                    _mask_geom_id(mask),
                    _mask_geom_param_summary(getattr(mask, 'effects_param', None)),
                    _mask_geom_image_stats(img3),
                    _mask_geom_image_stats(img2),
                )
            mask_image = mask.get_mask_image()
            if crop is not None:
                mask_image = mask_image[crop[1]:crop[3], crop[0]:crop[2]]
            mask2_param = _effective_mask2_draw_effect_param(mask)
            if _DEBUG_MASK_GEOMETRY:
                _mask_geom_debug(
                    "pipeline2 apply_mask_draw_effects layer=%s composit=%s mask=%s mask_weight=%s draw_params=%s resolution_scale=%s",
                    _timing_mask_layer_label(mask, i),
                    _mask_geom_id(mask),
                    _mask_geom_image_stats(mask_image),
                    _mask_geom_weight_stats(mask_image),
                    _mask_geom_param_summary(mask2_param),
                    getattr(efconfig, "resolution_scale", 1.0),
                )
            draw_key = repr(sorted(mask2_param.items()))
            # この層の段がどれも出力しないときは img2 が入力そのもの (chain で追っている)
            layer_output = img2 if img2 is not img3 else None
            mask_same = state is not None and np.array_equal(state["mask"], mask_image)
            key = (
                mask,
                efconfig.upstream_hash,
                draw_key,
                getattr(efconfig, "resolution_scale", 1.0),
                state["version"] if mask_same else next(_composite_versions),
            )
            # lv1reset はここまでで「下かこの層の段が作り直された」を表す
            lv1reset = (
                lv1reset
                or state is None
                or state["key"] != key
                or (state["output"]() if state["output"] is not None else None) is not layer_output
            )
            if mask_same:
                mask_copy = state["mask"]
            else:
                # 書き出しは次のフレームが無いので、原寸のマスクは持たない
                mask_copy = None if efconfig.mode == EffectMode.EXPORT else np.array(mask_image, copy=True)
            seen[mask] = {
                "below": chain,
                "key": key,
                "version": key[-1],
                "mask": mask_copy,
                "output": None if layer_output is None else weakref.ref(layer_output),
            }
            chain += (key,)
            img3_before_mask_apply = img3 if not _DEBUG_MASK_GEOMETRY else img3.copy()
            img3 = core.apply_mask_draw_effects(
                img3, mask_image, img2, mask2_param,
                resolution_scale=getattr(efconfig, "resolution_scale", 1.0),
            )
            # Mask composition mutates the image between lv3 and pipeline_last.
            # Mix it into the upstream hash so final-stage cached effects do
            # not reuse a result made from the previous mask position.
            child_state = tuple(
                (
                    getattr(child, "mask_id", None),
                    maskop,
                    getattr(child, "image_mask_cache_hash", None),
                    getattr(child, "segment_mask_cache_hash", None),
                    getattr(child, "depth_map_mask_cache_hash", None),
                    getattr(child, "faces_mask_cache_hash", None),
                )
                for child, maskop in getattr(mask, "mask_list", [])
            )
            efconfig.upstream_hash = hash((
                efconfig.upstream_hash,
                "mask_composite",
                getattr(mask, "mask_id", None),
                child_state,
                hash(draw_key),
            ))
            if _DEBUG_MASK_GEOMETRY:
                _mask_geom_debug(
                    "pipeline2 after_apply layer=%s composit=%s img3=%s delta_weight=%s",
                    _timing_mask_layer_label(mask, i),
                    _mask_geom_id(mask),
                    _mask_geom_image_stats(img3),
                    _mask_geom_weight_stats(img3 - img3_before_mask_apply),
                )

    # 層が減った (最後のマスクを消した) 場合も下流を作り直す
    if primary_effects[3]['mask2'].composite_chain != chain:
        lv1reset = True
    primary_effects[3]['mask2'].composite_chain = chain
    composites.clear()
    composites.update(seen)
    # 何も変わっていなければ前の合成結果を返す (下流は入力の同一性でも「変わっていない」と分かる)
    mask2 = primary_effects[3]['mask2']
    if chain and not lv1reset and mask2.composite_output is not None:
        img3 = mask2.composite_output
    mask2.composite_output = img3 if chain and efconfig.mode != EffectMode.EXPORT else None

    efconfig.pipeline_layer_label = previous_layer_label
    return img3, lv1reset

def pipeline_lv0(img, effects, param, efconfig, processor=None):
    efconfig.current_level = 0
    lv0 = effects[0]
    lv1reset = False
    
    pre_rotation_img = None
    
    rgb = img
    upstream_status = PipelineStatus.COMPLETE # Initial input is complete
    
    efconfig.processor = processor
    efconfig.layer_status = PipelineStatus.COMPLETE
    
    for i, n in enumerate(lv0):
        _iter_t0 = time.perf_counter() if getattr(efconfig, "pipeline_timing", None) is not None else None
        overhead_components = {}
        reeffected = False
        reeffect_reason = None
        # Update upstream status for the effect
        if _iter_t0 is not None:
            _t = time.perf_counter()
            efconfig.upstream_status = upstream_status
            overhead_components["set_upstream_status_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            efconfig.upstream_status = upstream_status
        
        if lv1reset == True:
            if _iter_t0 is not None:
                _t = time.perf_counter()
                lv0[n].reeffect()
                overhead_components["reeffect_ms"] = overhead_components.get("reeffect_ms", 0.0) + (time.perf_counter() - _t) * 1000.0
            else:
                lv0[n].reeffect()
            reeffected = True
            reeffect_reason = "previous_lv0_effect_changed"
            
        if n == 'geometry':
            if _iter_t0 is not None:
                _t = time.perf_counter()
                pre_rotation_img = rgb
                overhead_components["special_case_ms"] = overhead_components.get("special_case_ms", 0.0) + (time.perf_counter() - _t) * 1000.0
            else:
                pre_rotation_img = rgb
            
        if _iter_t0 is not None:
            _t = time.perf_counter()
            pre_diff = lv0[n].diff
            overhead_components["pre_diff_read_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            pre_diff = lv0[n].diff
        pre_hash = getattr(lv0[n], "hash", None)
        
        _make_t0 = time.perf_counter() if _iter_t0 is not None else None
        _reset_effect_cache_event(lv0[n])
        diff = lv0[n].make_diff(rgb, param, efconfig)
        make_ms = (time.perf_counter() - _make_t0) * 1000.0 if _make_t0 is not None else 0.0
        cache_event = _classify_cache_event(lv0[n], pre_hash, pre_diff, diff, reeffected)
        apply_ms = 0.0
        if diff is not None:
            _apply_t0 = time.perf_counter() if _iter_t0 is not None else None
            rgb = lv0[n].apply_diff(rgb)
            apply_ms = (time.perf_counter() - _apply_t0) * 1000.0 if _apply_t0 is not None else 0.0
            
        # Update upstream hash
        if _iter_t0 is not None:
            _t = time.perf_counter()
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv0[n], 'hash', None)))
            efconfig.stable_upstream_hash = hash((efconfig.stable_upstream_hash, n, _stable_lv0_hash_component(n, lv0[n], param, efconfig)))
            overhead_components["upstream_hash_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv0[n], 'hash', None)))
            efconfig.stable_upstream_hash = hash((efconfig.stable_upstream_hash, n, _stable_lv0_hash_component(n, lv0[n], param, efconfig)))

        # Update upstream status if layer became preview
        if _iter_t0 is not None:
            _t = time.perf_counter()
            if efconfig.layer_status == PipelineStatus.PREVIEW:
                upstream_status = PipelineStatus.PREVIEW
            overhead_components["status_propagation_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if efconfig.layer_status == PipelineStatus.PREVIEW:
                upstream_status = PipelineStatus.PREVIEW

        if _iter_t0 is not None:
            _t = time.perf_counter()
            if pre_diff is not diff or pre_hash != getattr(lv0[n], "hash", None):
                lv1reset = True
            overhead_components["reset_flag_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if pre_diff is not diff or pre_hash != getattr(lv0[n], "hash", None):
                lv1reset = True
        if _iter_t0 is not None:
            _timing_record_effect(
                efconfig.pipeline_timing,
                _timing_effect_name(efconfig, 0, n),
                make_ms,
                apply_ms,
                (time.perf_counter() - _iter_t0) * 1000.0,
                overhead_components,
                cache_event,
                reeffect_reason,
            )
            
    if pre_rotation_img is None:
        pre_rotation_img = rgb

    return rgb, lv1reset, pre_rotation_img, upstream_status

def pipeline_lv1(img, effects, param, efconfig, prev_reset=False, upstream_status=PipelineStatus.COMPLETE, processor=None):
    lv1 = effects[1]
    efconfig.current_level = 1
    lv2reset = prev_reset

    # Set status for this layer
    efconfig.upstream_status = upstream_status
    efconfig.layer_status = PipelineStatus.COMPLETE
    efconfig.processor = processor

    rgb = img
    for i, n in enumerate(lv1):
        _iter_t0 = time.perf_counter() if getattr(efconfig, "pipeline_timing", None) is not None else None
        overhead_components = {}
        reeffected = False
        reeffect_reason = None
        if not lv1[n].runs_at(param, 1):
            if lv1[n].leave_level(1):
                lv2reset = True
            continue
        if lv2reset == True:
            if _iter_t0 is not None:
                _t = time.perf_counter()
                lv1[n].reeffect()
                overhead_components["reeffect_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                lv1[n].reeffect()
            reeffected = True
            reeffect_reason = "upstream_or_previous_lv1_effect_changed"
            
        if _iter_t0 is not None:
            _t = time.perf_counter()
            pre_diff = lv1[n].diff
            overhead_components["pre_diff_read_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            pre_diff = lv1[n].diff
        pre_hash = getattr(lv1[n], "hash", None)
        _make_t0 = time.perf_counter() if _iter_t0 is not None else None
        _reset_effect_cache_event(lv1[n])
        diff = lv1[n].make_diff(rgb, param, efconfig)
        make_ms = (time.perf_counter() - _make_t0) * 1000.0 if _make_t0 is not None else 0.0
        cache_event = _classify_cache_event(lv1[n], pre_hash, pre_diff, diff, reeffected)
        apply_ms = 0.0
        if diff is not None:
            rgb = diff
        _debug_pipeline_image_stats(
            f"{getattr(efconfig, 'pipeline_layer_label', 'primary')} lv1 {n}",
            rgb,
            effect_name=n,
            param=param,
            effect=lv1[n],
            state="changed" if diff is not None else "noop",
        )
        if getattr(efconfig, "debug_nan_inf_check", False):
            if _iter_t0 is not None:
                _t = time.perf_counter()
                utils.print_nan_inf(rgb, f"lv1-{n}")
                overhead_components["nan_inf_check_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                utils.print_nan_inf(rgb, f"lv1-{n}")
        
        # Update upstream hash
        if _iter_t0 is not None:
            _t = time.perf_counter()
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv1[n], 'hash', None)))
            overhead_components["upstream_hash_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv1[n], 'hash', None)))

        if _iter_t0 is not None:
            _t = time.perf_counter()
            if pre_diff is not diff or pre_hash != getattr(lv1[n], "hash", None):
                lv2reset = True
            overhead_components["reset_flag_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if pre_diff is not diff or pre_hash != getattr(lv1[n], "hash", None):
                lv2reset = True
        if _iter_t0 is not None:
            _timing_record_effect(
                efconfig.pipeline_timing,
                _timing_effect_name(efconfig, 1, n),
                make_ms,
                apply_ms,
                (time.perf_counter() - _iter_t0) * 1000.0,
                overhead_components,
                cache_event,
                reeffect_reason,
            )
            
    return rgb, lv2reset, efconfig.layer_status

def pipeline_lv2(rgb, effects, param, efconfig, prev_reset=False, upstream_status=PipelineStatus.COMPLETE, processor=None):
    lv2 = effects[2]
    efconfig.current_level = 2
    lv3reset = prev_reset

    efconfig.upstream_status = upstream_status
    efconfig.layer_status = PipelineStatus.COMPLETE
    efconfig.processor = processor

    for i, n in enumerate(lv2):
        _iter_t0 = time.perf_counter() if getattr(efconfig, "pipeline_timing", None) is not None else None
        overhead_components = {}
        reeffected = False
        reeffect_reason = None
        if not lv2[n].runs_at(param, 2):
            if lv2[n].leave_level(2):
                lv3reset = True
            continue
        if lv3reset == True:
            if _iter_t0 is not None:
                _t = time.perf_counter()
                lv2[n].reeffect()
                overhead_components["reeffect_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                lv2[n].reeffect()
            reeffected = True
            reeffect_reason = "upstream_or_previous_lv2_effect_changed"

        if _iter_t0 is not None:
            _t = time.perf_counter()
            pre_diff = lv2[n].diff
            overhead_components["pre_diff_read_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            pre_diff = lv2[n].diff
        pre_hash = getattr(lv2[n], "hash", None)
        _make_t0 = time.perf_counter() if _iter_t0 is not None else None
        _reset_effect_cache_event(lv2[n])
        diff = lv2[n].make_diff(rgb, param, efconfig)
        make_ms = (time.perf_counter() - _make_t0) * 1000.0 if _make_t0 is not None else 0.0
        cache_event = _classify_cache_event(lv2[n], pre_hash, pre_diff, diff, reeffected)
        apply_ms = 0.0
        if diff is not None:
            _apply_t0 = time.perf_counter() if _iter_t0 is not None else None
            rgb = lv2[n].apply_diff(rgb)
            apply_ms = (time.perf_counter() - _apply_t0) * 1000.0 if _apply_t0 is not None else 0.0
        _debug_pipeline_image_stats(
            f"{getattr(efconfig, 'pipeline_layer_label', 'primary')} lv2 {n}",
            rgb,
            effect_name=n,
            param=param,
            effect=lv2[n],
            state="changed" if diff is not None else "noop",
        )
        if getattr(efconfig, "debug_nan_inf_check", False):
            if _iter_t0 is not None:
                _t = time.perf_counter()
                utils.print_nan_inf(rgb, f"lv2-{n}")
                overhead_components["nan_inf_check_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                utils.print_nan_inf(rgb, f"lv2-{n}")
        
        # Update upstream hash
        if _iter_t0 is not None:
            _t = time.perf_counter()
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv2[n], 'hash', None)))
            overhead_components["upstream_hash_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv2[n], 'hash', None)))

        if _iter_t0 is not None:
            _t = time.perf_counter()
            if pre_diff is not diff:
                lv3reset = True
            overhead_components["reset_flag_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if pre_diff is not diff:
                lv3reset = True
        if _iter_t0 is not None:
            _timing_record_effect(
                efconfig.pipeline_timing,
                _timing_effect_name(efconfig, 2, n),
                make_ms,
                apply_ms,
                (time.perf_counter() - _iter_t0) * 1000.0,
                overhead_components,
                cache_event,
                reeffect_reason,
            )

    return rgb, lv3reset, efconfig.layer_status

def pipeline_lv3(rgb, effects, param, efconfig, prev_reset=False, upstream_status=PipelineStatus.COMPLETE, processor=None):
    efconfig.current_level = 3
    lv3 = effects[3]
    lv4reset = prev_reset

    efconfig.upstream_status = upstream_status
    efconfig.layer_status = PipelineStatus.COMPLETE
    efconfig.processor = processor

    for i, n in enumerate(lv3):            
        _iter_t0 = time.perf_counter() if getattr(efconfig, "pipeline_timing", None) is not None else None
        overhead_components = {}
        reeffected = False
        reeffect_reason = None
        if lv4reset == True:
            if _iter_t0 is not None:
                _t = time.perf_counter()
                lv3[n].reeffect()
                overhead_components["reeffect_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                lv3[n].reeffect()
            reeffected = True
            reeffect_reason = "upstream_or_previous_lv3_effect_changed"

        if _iter_t0 is not None:
            _t = time.perf_counter()
            pre_diff = lv3[n].diff
            overhead_components["pre_diff_read_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            pre_diff = lv3[n].diff
        pre_hash = getattr(lv3[n], "hash", None)
        _make_t0 = time.perf_counter() if _iter_t0 is not None else None
        _reset_effect_cache_event(lv3[n])
        diff = lv3[n].make_diff(rgb, param, efconfig)
        make_ms = (time.perf_counter() - _make_t0) * 1000.0 if _make_t0 is not None else 0.0
        cache_event = _classify_cache_event(lv3[n], pre_hash, pre_diff, diff, reeffected)
        apply_ms = 0.0
        if diff is not None:
            _apply_t0 = time.perf_counter() if _iter_t0 is not None else None
            rgb = lv3[n].apply_diff(rgb)
            apply_ms = (time.perf_counter() - _apply_t0) * 1000.0 if _apply_t0 is not None else 0.0
        _debug_pipeline_image_stats(
            f"{getattr(efconfig, 'pipeline_layer_label', 'primary')} lv3 {n}",
            rgb,
            effect_name=n,
            param=param,
            effect=lv3[n],
            state="changed" if diff is not None else "noop",
        )
        if getattr(efconfig, "debug_nan_inf_check", False):
            if _iter_t0 is not None:
                _t = time.perf_counter()
                utils.print_nan_inf(rgb, f"lv3-{n}")
                overhead_components["nan_inf_check_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                utils.print_nan_inf(rgb, f"lv3-{n}")
        
        # Update upstream hash
        if _iter_t0 is not None:
            _t = time.perf_counter()
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv3[n], 'hash', None)))
            overhead_components["upstream_hash_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            efconfig.upstream_hash = hash((efconfig.upstream_hash, n, getattr(lv3[n], 'hash', None)))
        
        if _iter_t0 is not None:
            _t = time.perf_counter()
            if pre_diff is not diff:
                lv4reset = True
            overhead_components["reset_flag_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if pre_diff is not diff:
                lv4reset = True
        if _iter_t0 is not None:
            _timing_record_effect(
                efconfig.pipeline_timing,
                _timing_effect_name(efconfig, 3, n),
                make_ms,
                apply_ms,
                (time.perf_counter() - _iter_t0) * 1000.0,
                overhead_components,
                cache_event,
                reeffect_reason,
            )

    return rgb, lv4reset, efconfig.layer_status

def pipeline_last(rgb, effects, param, efconfig, prev_reset=False, processor=None):
    efconfig.current_level = 4
    lv4 = effects[4]
    lv5reset = prev_reset
    
    # Last layer usually tone curve etc, fast. No async needed probably.
    # But for consistency:
    efconfig.upstream_status = PipelineStatus.COMPLETE # Last layer doesn't propagate? 
    # Actually pipeline_last is usually blocking/sync.
    efconfig.processor = processor

    for i, n in enumerate(lv4):            
        _iter_t0 = time.perf_counter() if getattr(efconfig, "pipeline_timing", None) is not None else None
        overhead_components = {}
        reeffected = False
        reeffect_reason = None
        if lv5reset == True:
            if _iter_t0 is not None:
                _t = time.perf_counter()
                lv4[n].reeffect()
                overhead_components["reeffect_ms"] = (time.perf_counter() - _t) * 1000.0
            else:
                lv4[n].reeffect()
            reeffected = True
            reeffect_reason = "upstream_or_previous_lv4_effect_changed"

        if _iter_t0 is not None:
            _t = time.perf_counter()
            pre_diff = lv4[n].diff
            overhead_components["pre_diff_read_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            pre_diff = lv4[n].diff
        pre_hash = getattr(lv4[n], "hash", None)
        _make_t0 = time.perf_counter() if _iter_t0 is not None else None
        _reset_effect_cache_event(lv4[n])
        diff = lv4[n].make_diff(rgb, param, efconfig)
        make_ms = (time.perf_counter() - _make_t0) * 1000.0 if _make_t0 is not None else 0.0
        cache_event = _classify_cache_event(lv4[n], pre_hash, pre_diff, diff, reeffected)
        apply_ms = 0.0
        if diff is not None:
            _apply_t0 = time.perf_counter() if _iter_t0 is not None else None
            rgb = lv4[n].apply_diff(rgb)
            apply_ms = (time.perf_counter() - _apply_t0) * 1000.0 if _apply_t0 is not None else 0.0
        _debug_pipeline_image_stats(
            f"{getattr(efconfig, 'pipeline_layer_label', 'primary')} lv4 {n}",
            rgb,
            effect_name=n,
            param=param,
            effect=lv4[n],
            state="changed" if diff is not None else "noop",
        )

        if _iter_t0 is not None:
            _t = time.perf_counter()
            if pre_diff is not diff:
                lv5reset = True
            overhead_components["reset_flag_ms"] = (time.perf_counter() - _t) * 1000.0
        else:
            if pre_diff is not diff:
                lv5reset = True
        if _iter_t0 is not None:
            _timing_record_effect(
                efconfig.pipeline_timing,
                _timing_effect_name(efconfig, 4, n),
                make_ms,
                apply_ms,
                (time.perf_counter() - _iter_t0) * 1000.0,
                overhead_components,
                cache_event,
                reeffect_reason,
            )

    return rgb

def pipeline_curve(rgb, effects, param, efconfig):
    rgb2 = None

    def ensure_output():
        nonlocal rgb2
        if rgb2 is None:
            rgb2 = rgb.copy()
        return rgb2

    # トーンカーブ
    diff = effects['tonecurve'].make_diff(rgb, param, efconfig)
    if diff is not None:
        rgb2 = effects['tonecurve'].apply_diff(ensure_output())
    diff = effects['tonecurve_red'].make_diff(rgb, param, efconfig)
    if diff is not None:
        rgb2 = ensure_output()
        rgb2[..., 0:1] = effects['tonecurve_red'].apply_diff(rgb2[..., 0:1])
    diff = effects['tonecurve_green'].make_diff(rgb, param, efconfig)
    if diff is not None:
        rgb2 = ensure_output()
        rgb2[..., 1:2] = effects['tonecurve_green'].apply_diff(rgb2[..., 1:2])
    diff = effects['tonecurve_blue'].make_diff(rgb, param, efconfig)
    if diff is not None:
        rgb2 = ensure_output()
        rgb2[..., 2:3] = effects['tonecurve_blue'].apply_diff(rgb2[..., 2:3])
    
    # グレーディング(Lightroom方式: 色ずらし量を加算合成する)
    # grading1/grading2は独立した曲線で選ぶ輝度域が重なり得るため、片方の結果に
    # もう片方を上書きで適用(逐次適用)すると、順序に結果が依存したり、片方が
    # 変えた輝度を基準に次の曲線が選択域を誤判定したりする。そこで両者のゲインを
    # 同じ基準画像(ここまでの合成結果)から計算し、対数空間で加算してから一度に
    # 適用して順序に依存しないようにする(リニアでの加算は暗部で色相反転するため)。
    diff1 = effects['grading1'].make_diff(rgb, param, efconfig)
    diff2 = effects['grading2'].make_diff(rgb, param, efconfig)
    if diff1 is not None or diff2 is not None:
        base = ensure_output()
        # 選択重み・対数ゲイン合算・適用を融合カーネルで1パスにする
        # (GradingEffect.compute_log_gains + apply_log_gains と等価)
        rgb2 = effects['grading1'].apply_fused(base, [effects['grading1'], effects['grading2']])

    return rgb2

_CURVE_GAIN_NEUTRAL = np.float32(1.0)


def _fuse_curve_gains(effects, names, index_sources, param, efconfig):
    """独立した乗算ゲイン系カーブ群(H/L/Sそれぞれのindexで引く)を1回の合成に畳み込む。

    各カーブの make_diff は `gain(index) * accumulator` を返す実装なので、
    accumulator に中立値 1.0 (スカラー)を渡せば副作用なく純粋なゲイン配列だけを
    取り出せる(effect クラス自体は一切変更しない)。3本を毎フレーム逐次
    read-modify-write していたのを、ゲインを1回だけ掛け合わせてから
    accumulator に1回だけ適用する形に変える。index は常に元チャンネル
    (前段カーブの出力ではない)なので、合成順序を変えても数式上は等価
    (float32 の丸め順序だけがわずかに変わる)。
    """
    combined = None
    any_active = False
    for name, index in zip(names, index_sources):
        gain = effects[name].make_diff([index, _CURVE_GAIN_NEUTRAL], param, efconfig)
        if gain is None:
            continue
        any_active = True
        combined = gain if combined is None else combined * gain
    return combined, any_active


def pipeline_vs_and_saturation(hls, effects, param, efconfig):

    hls_h = hls2_h = hls[..., 0]
    hls_l = hls[..., 1]
    hls_s = hls[..., 2]
    changed = False

    # 「Lum」は実際の明るさ＝gain で扱う。L(正規化輝度)は色の性質（gainで正規化済み）で
    # 明暗情報を持たないため、輝度カーブの入力には実輝度 Y=L*gain を使い、出力は gain を
    # 乗算する。これにより暗部/明部を正しく選択でき、輝度操作で彩度が漏れない。
    # gain が無い(3ch)場合は従来通り L を操作する（vs カーブ有効時は変換で必ず4chになる）。
    has_gain = hls.shape[-1] > 3
    if has_gain:
        hls_g = hls[..., 3]
        lum_acc = hls_g                   # 輝度操作の対象 = gain
        luma_index = hls_l * hls_g        # カーブ入力 = 実輝度（オリジナル）
    else:
        lum_acc = hls_l                   # フォールバック: 従来通り L を操作
        luma_index = hls_l

    # Hのみ
    diff = effects['HuevsHue'].make_diff([hls_h, hls2_h], param, efconfig)
    if diff is not None:
        hls2_h = effects['HuevsHue'].apply_diff(hls2_h)
        changed = True

    # Lグループ(HuevsLum/LumvsLum/SatvsLum): 3本のゲインを1回の配列パスに畳み込んでから
    # accumulator(gain)へ1回だけ適用する。呼び出し元の VSandSaturationEffect.make_diff は
    # 「needed」になるたび全カーブを reeffect() してから呼ぶ(effects.py 参照)ため、ここで
    # 個々のカーブの再計算要否を判定するカスケードは元々不要(常に全て新規計算になる)。
    lum_gain, lum_active = _fuse_curve_gains(
        effects, ('HuevsLum', 'LumvsLum', 'SatvsLum'), (hls_h, luma_index, hls_s), param, efconfig,
    )
    if lum_active:
        lum_acc = lum_acc * lum_gain
        changed = True

    # Sグループ(HuevsSat/LumvsSat/SatvsSat)も同様に畳み込み、彩度/vibrance は
    # 蓄積後の値に依存する非線形処理のため従来どおり最後に別ステップで適用する。
    sat_gain, sat_active = _fuse_curve_gains(
        effects, ('HuevsSat', 'LumvsSat', 'SatvsSat'), (hls_h, luma_index, hls_s), param, efconfig,
    )
    hls2_s = hls_s * sat_gain if sat_active else hls_s
    if sat_active:
        changed = True

    diff = effects['saturation'].make_diff(hls2_s, param, efconfig)
    if diff is not None:
        hls2_s = effects['saturation'].apply_diff(hls2_s)
        changed = True

    if not changed:
        return None

    # 出力チャンネルの組み立て。L(正規化輝度)は保持し、輝度変更は gain に反映する。
    if has_gain:
        channels = [hls2_h, hls_l, hls2_s, lum_acc]
        # 4ch を超える追加チャンネル（あれば）はそのまま結合
        for i in range(4, hls.shape[-1]):
            channels.append(hls[..., i])
    else:
        channels = [hls2_h, lum_acc, hls2_s]

    return np.stack(channels, axis=-1)
