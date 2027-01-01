#!/usr/bin/env python3
"""エフェクトの出力を基準として固定し、あとから照合する (削っても他が変わらないことの確認)。

設計書 docs/feature-triage-stage0-1-design.md §3.3。

    pixi run effect-baseline --write [--force]            # 基準を作る
    pixi run effect-baseline --check                      # 現在の出力を基準と比べる
    pixi run effect-baseline --check --removed subpixel_shift   # 削除したエフェクトのケースは無くてよい

本番の書き出しと同じ pipeline.export_pipeline を通し、lv0 から last までの出力を記録する。
基準は tests/fixtures/local/effect_baseline/ (git 管理外)。
--only <部分文字列> はケース名で絞る。--write と一緒に使うと確認だけして保存しない。

終了コード: 0 一致 / 1 違い・効いていないケース・ケースの増減・実行エラー / 2 比較できない・使い方の誤り
"""
import argparse
import glob
import hashlib
import importlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# 黙って別の実装に切り替わるのを止める。各アダプターが import 時や実行時に読むので、import より前に設定する。
STRICT_ENVS = sorted({
    name for f in glob.glob(str(ROOT / "effect_backends" / "*.py"))
    for name in re.findall(r"PLATYPUS_[A-Z_]+_STRICT", pathlib.Path(f).read_text(encoding="utf-8"))
})
os.environ.update({name: "1" for name in STRICT_ENVS})
os.environ["KIVY_NO_ARGS"] = "1"        # Kivy に引数を解釈させない

import cv2
import numpy as np
from scipy.special import erfc

import config
import effects
import pipeline
from cores import bokeh_character
from cores.bokeh_refine import cache as bokeh_refine_cache
from run_tests import fingerprint
from test_headless_real_pipeline_flow import MaskEditorStub, install_headless_config

BASELINE_DIR = ROOT / "tests" / "fixtures" / "local" / "effect_baseline"
PHOTO = ROOT / "tests" / "fixtures" / "edge_refine_snow_600.png"
WIDTH, HEIGHT = 384, 256
INPUTS = ("synthetic", "photo")      # 専用の入力 "bokeh" は玉ボケ補正のケースだけが使う
EV_FLOOR = 1e-4     # EV の差はこの値で下を切ってから log2 を取る

BASE_PARAM = {
    "original_img_size": (WIDTH, HEIGHT),
    "img_size": (WIDTH, HEIGHT),
    "rgb_or_raw": "rgb",        # raw にすると Capture Sharpening が全ケースで働く
    "color_temperature_reset": 5000,
    "color_tint_reset": 0,
    "exif_data": {},
}


def _case(name, covers, values, control=None, inputs=INPUTS):
    """covers: このケースが受け持つ create_effects() の鍵。control: 「効いていない」の比較相手の設定 (既定は何も動かさない)。"""
    return {"name": name, "covers": (covers,) if isinstance(covers, str) else tuple(covers),
            "values": values, "control": control or {}, "inputs": inputs}


_S_CURVE = [(0.0, 0.0), (0.25, 0.18), (0.75, 0.85), (1.0, 1.0)]
_WEIGHT_CURVE = [(0.0, 1.0), (0.5, 0.7), (1.0, 0.0)]
_HUE_CURVE = [(0.0, 0.5), (0.3, 0.62), (0.6, 0.4), (1.0, 0.5)]
_HLS = ("rgb2hls2", "hls2rgb2")
_VS = _HLS + ("vs_and_saturation",)

CASES = [
    _case("noop", (), {}),
    _case("combined", (), {
        "exposure": 0.7, "contrast": 30, "highlight": -40, "shadow": 40, "clarity": 30, "texture": 30,
        "dehaze": 20, "saturation": 20, "vibrance": 20, "vignette_intensity": -30}),
    # lv0
    # 合成画像と実写には検出される玉ボケが無いので、専用の入力を使う
    _case("bokeh_refine", "bokeh_refine", {"bokeh_refine": True}, inputs=("bokeh",)),
    _case("bokeh_character_soft", "bokeh_refine", {"bokeh_character": 60, "bokeh_character_ball": 60}),
    _case("remove_chromatic_aberration", "remove_chromatic_aberration",
          {"rca_enabled": True, "rca_purple_amount": 60, "rca_green_amount": 60}),
    _case("capture_sharpening", "capture_sharpening",
          {"rgb_or_raw": "raw", "capture_sharpening_amount": 80},
          control={"rgb_or_raw": "raw", "capture_sharpening_amount": 0}),
    _case("lens_character", "lens_character",
          {"lens_character_glare": 50, "lens_character_rendering": 40, "lens_character_density": 30}),
    _case("subpixel_shift", "subpixel_shift", {"subpixel_shift": True}),
    _case("exposure_fusion_debevec", "exposure_fusion_debevec", {"exposure_fusion_debevec": True}),
    _case("cross_filter", "cross_filter", {
        "cross_filter_num_points": 4, "cross_filter_length": 60, "cross_filter_threshold": 30,
        "cross_filter_intensity": 50, "cross_filter_distance": 10, "cross_filter_random": 0}),
    # lv1
    _case("lensblur_filter", "lensblur_filter", {"lensblur_filter": 30}),
    _case("mosaic", "mosaic", {"mosaic": 400}),
    # lv2
    _case("color_temperature", "color_temperature", {"color_temperature": 6500, "color_tint": 10}),
    _case("flare_removal", "flare_removal", {"flare_removal": 60, "flare_range": 30}),
    _case("opf", "opf", {"opf_preset": "OPF 550-L", "opf_focal_35mm": 35}),
    _case("chiaroscuro", "chiaroscuro", {"chiaroscuro_falloff": 2.0}),
    _case("exposure", "exposure", {"exposure": 0.7}),
    _case("contrast", "contrast", {"contrast": 40}),
    _case("tone_shadow_highlight", "tone", {"shadow": 40, "highlight": -40}),
    _case("tone_mid_white_black", "tone", {"midtone": 30, "white": 25, "black": -20}),
    _case("level", "level", {"black_level": 20, "mid_level": 110, "white_level": 230}),
    _case("tonecurve", "curves", {"tonecurve": _S_CURVE}),
    _case("tonecurve_rgb", "curves", {"tonecurve_red": _S_CURVE, "tonecurve_green": [(0.0, 0.0), (0.5, 0.58), (1.0, 1.0)],
                                      "tonecurve_blue": [(0.0, 0.05), (1.0, 0.95)]}),
    _case("color_grading", "curves", {
        "grading1": _WEIGHT_CURVE, "grading1_hue": 220, "grading1_sat": 40,
        "grading2": _WEIGHT_CURVE[::-1], "grading2_hue": 40, "grading2_lum": 60}),
    _case("dehaze", "dehaze", {"dehaze": 40}),
    _case("light_noise_reduction", "light_noise_reduction",
          {"light_noise_reduction": 40, "light_color_noise_reduction": 40}),
    _case("clarity", "clarity", {"clarity": 50}),
    _case("texture", "texture", {"texture": 50}),
    _case("microcontrast", "microcontrast", {"microcontrast": 50}),
    _case("color_separation", "color_separation", {
        "shadow_chroma_clean": 30, "color_separation": 40, "chroma_clarity": 30, "color_density": 30,
        "subtractive_saturation": 30, "opponent_contrast": 30, "detail_tonemap": 20}),
    _case("clahe", "clahe", {"clahe": 50}),
    _case("hls", ("hls",) + _HLS, {"hls_red_hue": 20, "hls_blue_sat": 40, "hls_green_lum": -30}),
    _case("saturation", _VS, {"saturation": 30, "vibrance": 30}),
    _case("vs_hue_curves", _VS, {"HuevsHue": _HUE_CURVE, "HuevsLum": _HUE_CURVE, "HuevsSat": _HUE_CURVE}),
    _case("vs_lum_sat_curves", _VS, {"LumvsLum": _HUE_CURVE, "LumvsSat": _HUE_CURVE,
                                     "SatvsLum": _HUE_CURVE, "SatvsSat": _HUE_CURVE}),
    _case("clean_highlight", "clean_highlight", {"clean_highlight": 60, "clean_highlight_threshold": 40}),
    _case("color_harmony", "color_harmony", {"harmony_unify": 60, "harmony_glaze": 30}),
    _case("lens_simulator_coating_ca", "lens_simulator",
          {"coating_preset": "Vintage No-Coat", "lateral_ca": 50}),
    _case("lens_simulator_shaped_sunstar", "lens_simulator", {"shaped_bokeh": 40, "sunstar_strength": 60}),
    # 四隅の画素が毎回変わりうる (polar 逆変換で書かれない画素が残る)。ほかの確認を巻き込まないよう単独にする
    _case("lens_simulator_swirl", "lens_simulator", {"swirl_bokeh": 50}),
    _case("film_emulation", "film_emulation", {"film_mode": "Negative", "film_halation": 30}),
    _case("solid_color", "solid_color", {"solid_color_hue": 30, "solid_color_sat": 60, "solid_opacity": 30}),
    _case("orton", "orton", {"orton_intensity": 60}),
    _case("glow", "glow", {"glow_black": 60, "glow_gauss": 20, "glow_opacity": 50}),
    _case("airy_glow", "airy_glow", {"airy_glow": 60}),
    _case("unsharp_mask", "unsharp_mask", {"unsharp_mask_amount": 60}),
    _case("painterly", "painterly", {"painterly_abstraction": 50, "painterly_brush": 50}),
    _case("watercolor", "watercolor", {"watercolor_amount": 80}),
    # lv4
    _case("vignette", "vignette", {"vignette_intensity": -50}),
    _case("grain", "grain", {"grain_amount": 40, "grain_size": 30}),
    _case("paper_print", "paper_print", {"paper_type": "Matte", "paper_dust": 30}),
]

EXCLUDED = {
    "loading_wait": "読み込み完了を待つだけで、画を変えない",
    "ai_noise_reduction": "モデルが要る",
    "psf_restoration": "回折補正は EXIF (絞り、画素ピッチ) が要る。無いと何もしない",
    "lens_modifier": "EXIF (レンズ名) が要る。無いと何もしない",
    "inpaint": "モデルと入力のマスクが要る",
    "patchmatch_inpaint": "入力のマスクが要る",
    "color_match": "参照画像が要る",
    "geometry": "画面での操作の結果が要る",
    "crop": "画面での操作の結果が要る",
    "face": "モデル (顔の検出) が要る",
    "distortion": "画面での操作の結果が要る",
    "lens_ghost": "画面での操作の結果が要る",
    "scratch": "乱数の種が無く、毎回結果が変わる",
    "frosted_glass": "乱数の種が無く、毎回結果が変わる",
    "input_lut": "LUT のファイルが要る",
    "look_lut": "LUT のファイルが要る",
    "light_rays": "画面での操作の結果が要る",
    "mask2": "画面での操作の結果が要る",
    "mask_geometry": "画面での操作の結果が要る",
}


# ---------------------------------------------------------------- 入力

def synthetic_image():
    """0〜8 の勾配、彩度の高い色票、負の値を含む帯、細い線と点光源、縁に年輪のある玉ボケ (線形、float32)。"""
    rng = np.random.default_rng(0)
    img = np.full((HEIGHT, WIDTH, 3), 0.08, np.float32)
    img[0:48] = np.linspace(0.0, 8.0, WIDTH, dtype=np.float32)[None, :, None]
    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0.9, 0.4, 0.2), (0.2, 0.05, 0.7)]
    for i, c in enumerate(colors):
        img[52:92, i * 48 + 4:i * 48 + 44] = np.array(c, np.float32) * 0.8
    img[96:120] = np.linspace(-0.2, 0.4, WIDTH, dtype=np.float32)[None, :, None] * np.array([1.0, -0.5, 0.7], np.float32)
    # 細い線と、紫と緑の縁を持つ白い棒 (色収差の除去が効くように)
    for x in range(8, 150, 7):
        img[126:186, x:x + 1 + (x % 3 == 0)] = 0.9
    img[126:186, 170:200] = 2.0
    img[126:186, 167:170] = (0.5, 0.05, 0.8)
    img[126:186, 200:203] = (0.05, 0.6, 0.15)
    for x, y in ((230, 140), (260, 165), (300, 135), (340, 170), (370, 145)):
        img[y:y + 2, x:x + 2] = 8.0
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    for cx, cy, r in ((40, 222, 22), (110, 220, 26), (190, 224, 18), (270, 218, 28), (345, 224, 20)):
        d = np.hypot(xx - cx, yy - cy)
        disc = np.clip(r - d + 0.5, 0, 1)
        profile = 1.2 + 0.25 * np.cos(d * 1.4) + 0.6 * np.exp(-((d - (r - 2)) / 1.5) ** 2)
        img = img * (1 - disc[..., None]) + (disc * profile)[..., None] * np.array([1.0, 0.85, 0.6], np.float32)
    img = img + rng.normal(0.0, 0.004, img.shape).astype(np.float32)
    return np.ascontiguousarray(img, dtype=np.float32)


def bokeh_image():
    """玉ボケ補正が検出する、暗い背景に縁の明るい玉ボケ 1 個 (線形、float32)。

    合成画像には置けない: 検出は雑音や上部の明るい勾配があると働かず、位置と大きさにも敏感。
    """
    img = np.full((HEIGHT, WIDTH, 3), 0.004, np.float32)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    d = np.hypot(xx - 275.47, yy - 135.68)
    for c, (scale, tint) in enumerate(((1.0, 1.0), (1.01, 0.85), (1.02, 0.65))):
        r = 18.26 * scale
        rim = 1 + 0.593 * np.minimum(d / r, 1.2) ** 6
        img[..., c] += (0.959 * tint * rim * 0.5 * erfc((d - r) / (1.38 * np.sqrt(2.0)))).astype(np.float32)
    return img


def photo_image():
    """実写の PNG を sRGB の逆変換で線形化して、中央の 384x256 を切り出す。"""
    bgr = cv2.imread(str(PHOTO), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"入力画像を読めない: {PHOTO}")
    v = bgr[..., ::-1].astype(np.float32) / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    top, left = (lin.shape[0] - HEIGHT) // 2, (lin.shape[1] - WIDTH) // 2
    return np.ascontiguousarray(lin[top:top + HEIGHT, left:left + WIDTH])


# ---------------------------------------------------------------- 実行

class _Errors(logging.Handler):
    """エフェクトが例外を握って素通りすることがあるので、ERROR 以上のログを失敗として数える。"""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage()[:300])


def run_export(image, values, cache_root):
    """新しいエフェクトと param で 1 回書き出す。解析のキャッシュは毎回空にする。"""
    cache = pathlib.Path(tempfile.mkdtemp(dir=cache_root))
    bokeh_character._CACHE_DIR = cache / "character"
    bokeh_character.clear_cache()
    bokeh_refine_cache._DISK_DIR = cache / "refine"
    bokeh_refine_cache._cache.update(key=None, analysis=None)

    param = {**BASE_PARAM, **values}
    out = pipeline.export_pipeline(image.copy(), effects.create_effects(), param, MaskEditorStub())
    out = np.array(out, dtype=np.float32, copy=True, order="C")
    if out.shape != image.shape:
        raise RuntimeError(f"出力の大きさが入力と違う: {out.shape}")
    return out


def digest(array):
    h = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def describe(array):
    return {"sha256": digest(array), "mean": float(array.mean()), "max": float(array.max()), "min": float(array.min())}


def input_images():
    return {"synthetic": synthetic_image(), "photo": photo_image(), "bokeh": bokeh_image()}


def run_cases(cases, keep_output):
    """ケースを実行する。keep_output(名前, 出力) を呼び、(記録, 効いていない名前, エラー, 所要秒) を返す。"""
    images = input_images()
    records, ineffective, errors, seconds = {}, [], [], {}
    handler = _Errors()
    logging.getLogger().addHandler(handler)
    cache_root = tempfile.mkdtemp(prefix="effect_baseline_")
    try:
        for input_name, image in images.items():
            controls = {}
            for case in cases:
                if input_name not in case["inputs"]:
                    continue
                name = f"{input_name}__{case['name']}"
                start = time.time()
                handler.messages.clear()
                try:
                    out = run_export(image, case["values"], cache_root)
                    if case["name"] != "noop":
                        key = json.dumps(case["control"], sort_keys=True)
                        if key not in controls:
                            controls[key] = run_export(image, case["control"], cache_root)
                        if np.array_equal(out, controls[key], equal_nan=True):
                            ineffective.append(name)
                except Exception as e:
                    logging.debug("case failed", exc_info=True)
                    errors.append(f"{name}: {type(e).__name__}: {e}")
                    continue
                finally:
                    seconds[name] = time.time() - start
                errors.extend(f"{name}: ログに ERROR: {m}" for m in handler.messages)
                records[name] = describe(out)
                keep_output(name, out)
    finally:
        logging.getLogger().removeHandler(handler)
        shutil.rmtree(cache_root, ignore_errors=True)
    return records, ineffective, errors, seconds


# ---------------------------------------------------------------- 照合

def backend_statuses():
    statuses = {}
    for path in sorted((ROOT / "effect_backends").glob("*_adapter.py")):
        module = importlib.import_module(f"effect_backends.{path.stem}")
        if hasattr(module, "backend_status"):
            s = module.backend_status()
            statuses[path.stem] = {"backend": s.backend, "native": bool(s.native)}
        elif hasattr(module, "native_enabled"):
            statuses[path.stem] = {"native": bool(module.native_enabled())}
    from cores.bokeh_refine import native
    statuses["bokeh_refine_native"] = {"native": bool(native.enabled())}
    return statuses


def git_output(*args):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args],
                          capture_output=True, text=True, check=True).stdout


def header():
    return {
        "backends": backend_statuses(),
        "fingerprint": fingerprint(),
        "git_head": git_output("rev-parse", "HEAD").strip(),
        "git_uncommitted": git_output("status", "--porcelain").splitlines(),
        "inputs": {name: digest(image) for name, image in input_images().items()},
    }


def select_cases(only, removed):
    """表が create_effects() の全部の鍵を覆っているか確かめて、実行するケースを返す。"""
    keys = {key for layer in effects.create_effects() for key in layer}
    listed = {key for case in CASES for key in case["covers"]} | set(EXCLUDED)
    problems = [f"ケースも除外の理由も無いエフェクト: {k}" for k in sorted(keys - listed)]
    problems += [f"表にあるが create_effects() に無い: {k} (削除したなら --removed {k})"
                 for k in sorted(listed - keys - removed)]
    problems += [f"--removed {k} だが create_effects() に残っている" for k in sorted(removed & keys)]
    if problems:
        print("\n".join(problems), file=sys.stderr)
        raise SystemExit(2)
    cases = [c for c in CASES if not removed & set(c["covers"])]
    if only:
        cases = [c for c in cases if c["name"] == "noop" or only in c["name"]]
    return cases


def difference(base, current):
    """(線形値の最大の差, EV の最大の差, 差のある画素の割合)。"""
    if base.shape != current.shape:
        return None
    changed = (base != current) & ~(np.isnan(base) & np.isnan(current))
    if not changed.any():
        return 0.0, 0.0, 0.0
    a, b = base[changed].astype(np.float64), current[changed].astype(np.float64)
    ev = np.abs(np.log2(np.maximum(a, EV_FLOOR)) - np.log2(np.maximum(b, EV_FLOOR)))
    return float(np.max(np.abs(a - b))), float(np.max(ev)), float(changed.any(axis=-1).mean())


def print_excluded():
    print("\n基準に入れないエフェクト:")
    for key, reason in EXCLUDED.items():
        print(f"  {key}: {reason}")


def print_slowest(seconds):
    slowest = sorted(seconds.items(), key=lambda kv: -kv[1])[:5]
    print("時間のかかった出力: " + ", ".join(f"{n} {s:.1f}s" for n, s in slowest))


def write(args):
    index = BASELINE_DIR / "baseline.json"
    if index.is_file() and not args.force and not args.only:
        print(f"基準が既にある。上書きするなら --force: {index}", file=sys.stderr)
        return 2
    started = time.time()
    cases = select_cases(args.only, args.removed)
    head = header()
    staging = pathlib.Path(tempfile.mkdtemp(prefix="effect_baseline_out_"))
    try:
        records, ineffective, errors, seconds = run_cases(
            cases, lambda name, out: np.savez_compressed(staging / f"{name}.npz", out=out))
        for title, items in (("エラー", errors), ("効いていない (比較相手と同じ出力)", ineffective)):
            if items:
                print(f"{title}:\n  " + "\n  ".join(items))
        print_excluded()
        print_slowest(seconds)
        summary = f"ケース {len(cases)}、出力 {len(records)}、所要 {time.time() - started:.0f} 秒"
        if errors or ineffective:
            print(f"NG: 基準は保存しない。{summary}")
            return 1
        if args.only:
            print(f"OK (--only のため保存しない): {summary}")
            return 0
        BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        index.unlink(missing_ok=True)   # 途中で止まったとき、古い索引と新しい出力が混ざらないように
        for old in BASELINE_DIR.glob("*.npz"):
            old.unlink()
        for f in staging.glob("*.npz"):
            shutil.move(f, BASELINE_DIR / f.name)
        index.write_text(json.dumps({**head, "outputs": records}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"基準を書き出した: {BASELINE_DIR} ({summary})")
        return 0
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def check(args):
    index = BASELINE_DIR / "baseline.json"
    if not index.is_file():
        print(f"基準が無い。先に --write で作ること: {index}", file=sys.stderr)
        return 2
    baseline = json.loads(index.read_text(encoding="utf-8"))
    started = time.time()
    cases = select_cases(args.only, args.removed)
    head = header()
    if args.removed:    # 削除したエフェクトの部品は、今は無くてよい
        for name in sorted(set(baseline["backends"]) - set(head["backends"])):
            print(f"予定した削除で無くなった部品: {name}")
            del baseline["backends"][name]
    for field, title in (("backends", "実行経路 (バックエンドの状態)"), ("inputs", "入力画像")):
        if baseline[field] != head[field]:
            differs = sorted(k for k in set(baseline[field]) | set(head[field])
                             if baseline[field].get(k) != head[field].get(k))
            print(f"比較できない: {title} が基準と違う: {', '.join(differs)}", file=sys.stderr)
            return 2
    if baseline["fingerprint"] != head["fingerprint"]:
        print("注意: 環境の指紋が基準と違う (パッケージ、external、effect_backends の .so、環境変数、run_tests.py のどれか)")

    differences = []

    def compare(name, out):
        expected = baseline["outputs"].get(name)
        if expected is None or digest(out) == expected["sha256"]:
            return
        with np.load(BASELINE_DIR / f"{name}.npz") as z:
            differences.append((name, difference(z["out"], out)))

    records, ineffective, errors, seconds = run_cases(cases, compare)

    planned = {c["name"] for c in CASES if args.removed & set(c["covers"])}
    expected_names = {n for n in baseline["outputs"]
                      if not args.only or n.split("__", 1)[1] == "noop" or args.only in n.split("__", 1)[1]}
    current_names = {f"{i}__{c['name']}" for c in cases for i in c["inputs"]}
    missing = sorted(expected_names - current_names)
    removed_ok = [n for n in missing if n.split("__", 1)[1] in planned]
    missing = [n for n in missing if n not in removed_ok]
    added = sorted(current_names - set(baseline["outputs"]))

    if removed_ok:
        print("予定した削除で無くなった出力: " + ", ".join(removed_ok))
    for title, items in (("基準にあって今は無い出力", missing), ("基準に無い出力", added),
                         ("エラー", errors), ("効いていない (比較相手と同じ出力)", ineffective)):
        if items:
            print(f"{title}:\n  " + "\n  ".join(items))
    if differences:
        print(f"違う出力 (EV は {EV_FLOOR:g} で下を切って比較):")
        print("  出力 | 最大の差 (線形) | 最大の差 (EV) | 差のある画素")
        for name, d in differences:
            if d is None:
                print(f"  {name} | 大きさが違う")
            else:
                print(f"  {name} | {d[0]:.3g} | {d[1]:.3g} | {d[2]:.4%}")
    print_slowest(seconds)
    compared = [n for n in records if n in baseline["outputs"]]
    print(f"一致 {len(compared) - len(differences)} / 比較 {len(compared)} 出力、所要 {time.time() - started:.0f} 秒")
    ok = not (differences or missing or added or errors or ineffective)
    print("OK" if ok else "NG")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="基準を作る")
    mode.add_argument("--check", action="store_true", help="基準と比べて報告")
    ap.add_argument("--force", action="store_true", help="基準があっても --write で上書きする")
    ap.add_argument("--only", default=None, help="ケース名にこの文字列を含むものと noop だけ処理する")
    ap.add_argument("--removed", action="append", default=[], metavar="エフェクト名",
                    help="削除したエフェクト (create_effects() の鍵)。そのケースは無くてよい。複数回指定できる")
    args = ap.parse_args(argv)
    args.removed = set(args.removed)
    install_headless_config(WIDTH)
    return write(args) if args.write else check(args)


if __name__ == "__main__":
    sys.exit(main())
