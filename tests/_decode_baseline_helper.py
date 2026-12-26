"""RAW デコーダー (libraw_enhanced) の出力を固定するための共通ロジック。

設計書 docs/decode-pv2-design.md §5.1 の基準データ作成と照合に使う。
scripts/decode_baseline.py (CLI) と tests/test_decode_baseline.py から呼ばれる。
照合の判定 compare() はデコードを伴わない純粋関数なので、単体でテストできる。
"""
import contextlib
import datetime
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIBRAW_ENHANCED_DIR = ROOT / "external" / "libraw_enhanced"
LIBRAW_INFO_JSON = LIBRAW_ENHANCED_DIR / "external" / "LibRaw-master" / ".shadewave-libraw.json"
DEFAULT_MANIFEST = ROOT / "tests" / "fixtures" / "local" / "decode_testset.json"
DEFAULT_BASELINE = ROOT / "tests" / "fixtures" / "local" / "decode_baseline.json"
PHOTO_ROOT_ENV = "SHADEWAVE_PHOTO_ROOT"
DEFAULT_PHOTO_ROOT = "~/Pictures/Photos"

# ハイライト方式3 で、デコーダーに色収差の後処理と ProPhoto 化まで任せた引数 (アプリは同じ処理を
# cores/decode_profile.py でデコーダーの外に分けて掛ける)。
# enum は JSON に残すため名前で持ち、デコード時に lre の値へ解決する。
_BASE_KWARGS = {
    "output_color": ("ColorSpace", "ProPhotoRGB"),
    "demosaic_algorithm": ("DemosaicAlgorithm", "AMaZE"),
    "output_bps": 32,
    "use_camera_wb": True,
    "gamma": [1.0, 1.0],
    "half_size": False,
    "highlight_mode": 3,
    "defringe": True,
    "defringe_green": True,
    "lateral_ca_correction": True,
    "axial_ca_correction": True,
    "use_gpu_acceleration": True,
    "preprocess": False,
}

# 変種名 → 基本引数への上書き
_VARIANT_OVERRIDES = {
    "app": {},
    "rebuild_prophoto": {"highlight_mode": 3},
    "rebuild_raw": {"highlight_mode": 3, "output_color": ("ColorSpace", "Raw")},
    "preprocess": {"preprocess": True},
    # 倍率色収差の補正だけを切った変種。「倍率色収差の推定を入れ替えても、それ以外の処理は変わらない」ことの証明に使う
    "app_no_lateral": {"lateral_ca_correction": False},
    # 軸上色収差・デフリンジだけを切った変種。「色収差の後処理の正規化を変えても、それ以外の処理は変わらない」ことの証明に使う
    "app_no_chroma": {"axial_ca_correction": False, "defringe": False, "defringe_green": False},
    "rebuild_raw_no_lateral": {"highlight_mode": 3, "output_color": ("ColorSpace", "Raw"),
                               "lateral_ca_correction": False},
}


def variant_definitions():
    """変種ごとの引数を JSON 化できる形 (enum は名前、タプルはリスト) で返す。"""
    return {name: {**_BASE_KWARGS, **over} for name, over in _VARIANT_OVERRIDES.items()}


def _resolve_kwargs(definition, lre):
    """variant_definitions() の1件を postprocess に渡せる引数へ戻す。"""
    kwargs = {}
    for key, val in definition.items():
        if isinstance(val, (list, tuple)) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], str):
            val = getattr(getattr(lre, val[0]), val[1])
        elif isinstance(val, list):
            val = tuple(val)
        kwargs[key] = val
    return kwargs


@contextlib.contextmanager
def suppress_native_output():
    """C++ 側が出す標準出力・標準エラーをファイル記述子レベルで捨てる。"""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved + [devnull]:
            os.close(fd)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def photo_root():
    return pathlib.Path(os.environ.get(PHOTO_ROOT_ENV, DEFAULT_PHOTO_ROOT)).expanduser()


def load_manifest(path=DEFAULT_MANIFEST):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["images"]


def missing_files(images):
    root = photo_root()
    return [im["path"] for im in images if not (root / im["path"]).is_file()]


def _round7(x):
    return float(f"{float(x):.7g}")


def array_stats(arr):
    """診断用の統計 (float64 で計算し有効数字7桁に丸める)。"""
    a = arr if arr.ndim == 3 else arr[..., None]
    chans = a.shape[-1]
    stats = {
        "min": [_round7(a[..., c].astype(np.float64).min()) for c in range(chans)],
        "max": [_round7(a[..., c].astype(np.float64).max()) for c in range(chans)],
        "mean": [_round7(a[..., c].astype(np.float64).mean()) for c in range(chans)],
    }
    maxch = a.max(axis=-1) if arr.ndim == 3 else arr
    stats["p999_maxch"] = _round7(np.percentile(maxch.astype(np.float64), 99.9))
    return stats


def output_record(img, threshold, color_matrix):
    img = np.ascontiguousarray(img)
    rec = {
        "dtype": str(img.dtype),
        "shape": list(img.shape),
        "sha256": hashlib.sha256(img.tobytes()).hexdigest(),
        "stats": array_stats(img),
        "threshold": None if threshold is None else float(threshold),
        "color_matrix": None,
        "color_matrix_sha256": None,
    }
    if color_matrix is not None:
        cm = np.asarray(color_matrix)
        rec["color_matrix"] = cm.tolist()
        rec["color_matrix_sha256"] = hashlib.sha256(
            np.ascontiguousarray(cm, dtype=np.float32).tobytes()).hexdigest()
    return rec


def decode_variant(lre, raw_path, definition):
    """1変種をデコードして記録を返す。毎回新しい raw を開く。"""
    kwargs = _resolve_kwargs(definition, lre)
    with suppress_native_output():
        with lre.imread(str(raw_path)) as raw:
            img = raw.postprocess(**kwargs)
            threshold = raw.get_threshold()
            color_matrix = raw.color_matrix
            return output_record(img, threshold, color_matrix)


def decode_image(lre, entry, definitions=None):
    definitions = definitions or variant_definitions()
    path = photo_root() / entry["path"]
    return {
        "path": entry["path"],
        "category": entry.get("category"),
        "raw_sha256": sha256_file(path),
        "variants": {name: decode_variant(lre, path, d) for name, d in definitions.items()},
    }


def build_images(images, progress=None):
    """全画像をデコードして画像記録のリストを返す。progress(i, n, path, 秒) を各画像後に呼ぶ。"""
    import time
    import libraw_enhanced as lre
    defs = variant_definitions()
    out = []
    for i, entry in enumerate(images, 1):
        t0 = time.time()
        out.append(decode_image(lre, entry, defs))
        if progress:
            progress(i, len(images), entry["path"], time.time() - t0)
    return out


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", str(LIBRAW_ENHANCED_DIR), *args],
                           capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def libraw_enhanced_git_state():
    status = _git("status", "--porcelain")
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_describe": _git("describe", "--tags", "--always"),
    }


def build_meta(manifest_path=DEFAULT_MANIFEST):
    import importlib.metadata
    import libraw_enhanced as lre
    version = getattr(lre, "__version__", None)
    if version is None:
        try:
            version = importlib.metadata.version("libraw_enhanced")
        except Exception:
            version = None
    libraw_info = None
    if LIBRAW_INFO_JSON.is_file():
        with open(LIBRAW_INFO_JSON, encoding="utf-8") as f:
            libraw_info = json.load(f)
    plat = json.loads(json.dumps(lre.get_platform_info(), default=str))
    # GPU の演算結果はチップの世代で変わりうるので、チップ名も残す (get_platform_info には無い)
    try:
        plat["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                      capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        plat["chip"] = None
    return {
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "libraw_enhanced": {"version": version, "module_file": getattr(lre, "__file__", None),
                            **libraw_enhanced_git_state()},
        "libraw": libraw_info,
        "platform": {**plat, "numpy": np.__version__, "python": platform.python_version()},
        "variants": variant_definitions(),
        "manifest_sha256": sha256_file(manifest_path),
    }


def build_current(images, manifest_path=DEFAULT_MANIFEST, progress=None):
    """基準と同じ形式の現在の状態 (meta + images) を作る。"""
    return {"meta": build_meta(manifest_path), "images": build_images(images, progress)}


# 同じ機械かどうかを見るキー (python_version などソフト側は除く)
_DEVICE_KEYS = ("platform", "machine", "metal_support", "apple_silicon", "chip")


def _stat_diff_text(a, b):
    """統計の差を人が読める文字列にする。"""
    parts = []
    for key in ("min", "max", "mean"):
        for c, (x, y) in enumerate(zip(a.get(key, []), b.get(key, []))):
            if x != y:
                parts.append(f"{key}[ch{c}] {x:g} -> {y:g} (差 {y - x:+.3g})")
    x, y = a.get("p999_maxch"), b.get("p999_maxch")
    if x != y and x is not None and y is not None:
        parts.append(f"p999_maxch {x:g} -> {y:g} (差 {y - x:+.3g})")
    return "; ".join(parts) if parts else "統計値は一致 (ごくわずかな差)"


def compare(baseline, current):
    """基準と現在を比べ、問題点の日本語メッセージのリストを返す (空なら OK)。

    現在側に無い画像は「見つからない」として報告する。--only のように一部だけ比べたい場合は、
    呼ぶ側が基準側を絞ってから渡す。
    """
    problems = []
    bm, cm = baseline.get("meta", {}), current.get("meta", {})
    b_sha = (bm.get("libraw") or {}).get("sha")
    c_sha = (cm.get("libraw") or {}).get("sha")
    if b_sha != c_sha:
        problems.append(f"LibRaw 本体が変わった ({b_sha} -> {c_sha})。"
                        "これだけでも出力が変わることがある。基準を作り直す必要があるか確認すること")
    bp, cp = bm.get("platform") or {}, cm.get("platform") or {}
    for k in _DEVICE_KEYS:
        if (k in bp or k in cp) and bp.get(k) != cp.get(k):
            problems.append(f"[注意] 実行環境の情報が基準と違う: {k} {bp.get(k)!r} -> {cp.get(k)!r}。"
                            "基準は同じ機械でしか有効でない")

    cur_images = {im["path"]: im for im in current.get("images", [])}
    for bim in baseline.get("images", []):
        path = bim["path"]
        cim = cur_images.get(path)
        if cim is None:
            problems.append(f"テスト用 RAW が見つからない: {path}")
            continue
        if bim["raw_sha256"] != cim["raw_sha256"]:
            problems.append(f"テスト用 RAW の中身が変わった (基準を作り直す必要がある): {path}")
            continue
        for name, bv in bim["variants"].items():
            cv = cim["variants"].get(name)
            if cv is None:
                problems.append(f"{path} [{name}]: 現在側に変種が無い")
                continue
            if bv["shape"] != cv["shape"] or bv["dtype"] != cv["dtype"]:
                problems.append(f"{path} [{name}]: 形式が違う {bv['dtype']}{bv['shape']} -> {cv['dtype']}{cv['shape']}")
            elif bv["sha256"] != cv["sha256"]:
                problems.append(f"{path} [{name}]: 出力のハッシュが違う。"
                                f"{_stat_diff_text(bv['stats'], cv['stats'])}")
            if bv.get("threshold") != cv.get("threshold"):
                problems.append(f"{path} [{name}]: threshold が違う {bv.get('threshold')} -> {cv.get('threshold')}")
            if bv.get("color_matrix_sha256") != cv.get("color_matrix_sha256"):
                problems.append(f"{path} [{name}]: color_matrix が違う")
    return problems


def filter_images(images, only):
    return [im for im in images if not only or only in im["path"]]
