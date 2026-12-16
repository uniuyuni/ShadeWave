"""ShadeWave helper for nagi_denoise (NagiV2) AI noise reduction.

nagi_denoise はリニアライト float32 HWC RGB をそのまま受け取り、1.0 超の
HDR 値を保持したままデノイズして返す。SCUNet 時代に helper 側で行っていた
log1p トーンマップ往復と低周波転送は不要 —— ハイライトガード、クロマ
クリーンアップ、シームレスなタイル合成はすべて nagi_denoise 内部で行われる。

``input_blend`` は 0.0 に固定する。素の出力とベース画像のブレンドは
ShadeWave 側の ai_noise_reduction_intensity スライダーが担当するため、
ここで混ぜると二重ブレンドになる。
"""
from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from utils.external_paths import PROJECT_ROOT, external_path

# nagi_denoise は姉妹プロジェクト（pip install せず external/ から import する）。
# リポジトリ root には scripts/ や tests/ もあるため、先頭ではなく末尾に足して
# ShadeWave 側の同名パッケージが必ず優先されるようにする。
_NAGI_ROOT = external_path("nagi_denoise").resolve()
if _NAGI_ROOT.is_dir() and str(_NAGI_ROOT) not in sys.path:
    sys.path.append(str(_NAGI_ROOT))

from nagi_denoise import assets as nagi_assets
from nagi_denoise import coreml as nagi_coreml
from nagi_denoise.pipeline import denoise as nagi_pipeline

try:
    import waitinfo
except Exception:  # pragma: no cover - waitinfo は GUI 側でのみ存在
    waitinfo = None


class NagiDenoiseCancelledError(RuntimeError):
    """タイル境界でキャンセルされたときに送出される。"""


# 重みは ShadeWave の慣習に合わせて ./checkpoints/nagi_denoise/ に置く
# （setup.sh が Hugging Face から取得する）。ここに無ければ nagi_denoise 自身の
# 解決チェーン（$NAGI_DENOISE_WEIGHTS → HF キャッシュ → Hub ダウンロード）に委ねる。
CHECKPOINT_DIR = Path(
    os.environ.get("NAGI_DENOISE_CHECKPOINT_DIR", str(PROJECT_ROOT / "checkpoints" / "nagi_denoise"))
)

# CoreML の書き出しグラフは 768 固定。torch バックエンドでも同じ幾何を使う。
DEFAULT_TILE = 768
DEFAULT_OVERLAP = 64
# 本番の重みは C0 の ANE 版 (checkpoints/nagi_denoise/README_C0.md)。ANE を使うため "all"。
# 旧 ft2 の書き出しは ANE で壊れるので、ft2 に戻すときは必ず "cpu_and_gpu" に戻すこと
# (環境変数 NAGI_DENOISE_COMPUTE_UNITS でも上書きできる)。
DEFAULT_COMPUTE_UNITS = os.environ.get("NAGI_DENOISE_COMPUTE_UNITS", "all")
DEFAULT_BACKEND = os.environ.get("NAGI_DENOISE_BACKEND", "coreml")

_progress_callback = None
_cancel_callback = None


def set_progress_callback(callback) -> None:
    global _progress_callback
    _progress_callback = callback


def set_cancel_callback(callback) -> None:
    global _cancel_callback
    _cancel_callback = callback


def is_cancelled_error(exc: Exception) -> bool:
    return isinstance(exc, NagiDenoiseCancelledError)


def _set_wait_text(text: str) -> None:
    if waitinfo is not None:
        waitinfo.set_text("ai_noise_reduction", text)


def _cancel_requested() -> bool:
    if _cancel_callback is None:
        return False
    try:
        return bool(_cancel_callback())
    except Exception:
        logging.exception("Nagi Denoise cancel callback failed")
        return False


def _raise_if_cancelled(where: str) -> None:
    if _cancel_requested():
        raise NagiDenoiseCancelledError(f"Nagi Denoise cancelled {where}")


def _report_progress(done: int, total: int) -> None:
    _set_wait_text(f"Nagi Denoise {done} / {total}")
    if _progress_callback is not None:
        try:
            _progress_callback(int(done), int(total))
        except Exception:
            logging.exception("Nagi Denoise progress callback failed")


def _local_asset(name: str) -> Path | None:
    """checkpoints/nagi_denoise/<name> があればそれを返す（無ければ None）。"""
    path = CHECKPOINT_DIR / name
    return path if path.exists() else None


def _tile_count(height: int, width: int, tile: int, overlap: int) -> int:
    """nagi_denoise のタイル格子と同じ数え方（infer._tiled_forward と同一の式）。"""
    if height <= tile and width <= tile:
        return 1
    stride = max(1, tile - overlap)

    def axis(length: int) -> int:
        starts = list(range(0, max(length - tile, 0) + 1, stride))
        if not starts or starts[-1] + tile < length:
            starts.append(max(0, length - tile))
        return len(starts)

    return axis(height) * axis(width)


@contextmanager
def _cancelable_engine_predict(engine, total: int = 0):
    """エンジンのタイル単位 forward を包み、進捗報告とキャンセル確認を挟む。

    CoreML エンジンは ``engine.model.predict``、torch の Denoiser は
    ``engine.model.forward`` が 1 タイル 1 回呼ばれる。差し替えられない
    オブジェクトの場合は計測を諦め、粗い粒度のキャンセル確認だけに落ちる。
    """
    model = getattr(engine, "model", None)
    attr = None
    if model is not None:
        for candidate in ("predict", "forward"):
            if callable(getattr(model, candidate, None)):
                attr = candidate
                break
    if attr is None:
        yield
        return

    original = getattr(model, attr)
    # nn.Module の forward はクラス側にしかないので、復元時は属性ごと消す。
    had_own_attr = attr in getattr(model, "__dict__", {})
    state = {"done": 0}

    def wrapped(*args, **kwargs):
        _raise_if_cancelled("before tile prediction")
        result = original(*args, **kwargs)
        state["done"] += 1
        _report_progress(state["done"], max(total, state["done"]))
        return result

    try:
        setattr(model, attr, wrapped)
    except Exception:
        logging.warning("Nagi Denoise: %s を差し替えられないため進捗計測を省略します", attr)
        yield
        return

    try:
        yield
    finally:
        try:
            if had_own_attr:
                setattr(model, attr, original)
            else:
                delattr(model, attr)
        except Exception:
            logging.exception("Nagi Denoise: %s の復元に失敗", attr)


def _pad_to_min(image: np.ndarray, minimum: int) -> tuple[np.ndarray, tuple[int, int]]:
    """CoreML の固定グラフ用に、短辺が tile 未満なら対称パディングで埋める。"""
    h, w = image.shape[:2]
    pad_h = max(0, minimum - h)
    pad_w = max(0, minimum - w)
    if pad_h == 0 and pad_w == 0:
        return image, (h, w)
    pad = ((0, pad_h), (0, pad_w), (0, 0))
    try:
        padded = np.pad(image, pad, mode="symmetric")
    except Exception:
        padded = np.pad(image, pad, mode="edge")
    return padded, (h, w)


class NagiDenoiseEngine:
    """ロード済みモデルと、denoise() へ毎回渡す引数を保持する。"""

    def __init__(self, backend: str, engine, kwargs: dict):
        self.backend = backend
        self.engine = engine
        self.kwargs = kwargs

    @property
    def tile(self) -> int:
        return int(self.kwargs.get("tile", DEFAULT_TILE))

    @property
    def overlap(self) -> int:
        return int(self.kwargs.get("overlap", DEFAULT_OVERLAP))

    def __repr__(self) -> str:  # pragma: no cover - デバッグ用
        return f"NagiDenoiseEngine(backend={self.backend!r}, tile={self.tile})"


def setup(
    backend: str | None = None,
    device: str = "auto",
    tile: int = DEFAULT_TILE,
    overlap: int = DEFAULT_OVERLAP,
    compute_units: str = DEFAULT_COMPUTE_UNITS,
) -> NagiDenoiseEngine:
    """モデルをロードして推論エンジンを返す。

    backend が "coreml"（既定）で coremltools が使えない場合は torch へ落ちる。
    """
    backend = (backend or DEFAULT_BACKEND).lower()
    if backend not in ("coreml", "torch"):
        raise ValueError(f"backend は 'coreml' か 'torch': {backend!r}")
    if backend == "coreml" and not nagi_coreml.is_available():
        logging.warning("Nagi Denoise: coremltools が無いため torch バックエンドを使います")
        backend = "torch"

    kwargs: dict = {
        "backend": backend,
        "tile": int(tile),
        "overlap": int(overlap),
        # ブレンドは ShadeWave の強度スライダー側で行う
        "input_blend": 0.0,
    }

    if backend == "coreml":
        package = nagi_assets.resolve_coreml_package(_local_asset(nagi_assets.COREML_FP16_PACKAGE))
        kwargs["coreml_package"] = package
        kwargs["coreml_compute_units"] = compute_units
        logging.info("Nagi Denoise (CoreML) をロード中: %s", package)
    else:
        weights = nagi_assets.resolve_weights(_local_asset(nagi_assets.WEIGHTS_FILENAME))
        kwargs["weights"] = str(weights)
        kwargs["device"] = device
        logging.info("Nagi Denoise (torch) をロード中: %s", weights)

    # denoise() と同じキャッシュを温めつつ、進捗計測用のエンジン実体を得る。
    # 非公開 API なので、取れなければ計測を諦めて denoise() の遅延ロードに任せる。
    engine = None
    try:
        if backend == "coreml":
            engine = nagi_pipeline._get_coreml_denoiser(package, compute_units, int(tile))
        else:
            engine = nagi_pipeline._get_denoiser(kwargs["weights"], device)
    except AttributeError:
        logging.warning("Nagi Denoise: 内部キャッシュ API が見つからないため進捗計測を省略します")

    logging.info("Nagi Denoise model loaded (backend=%s, tile=%s)", backend, tile)
    return NagiDenoiseEngine(backend, engine, kwargs)


def predict(engine: NagiDenoiseEngine, np_image: np.ndarray) -> np.ndarray:
    """リニアライト float32 (H, W, 3) をデノイズして同じ形・型で返す。"""
    image = np.ascontiguousarray(np.asarray(np_image, dtype=np.float32))
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"(H, W, 3) のリニア RGB が必要です: shape={image.shape}")
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

    _raise_if_cancelled("before inference")

    logging.info("Nagi Denoise Predicting... (backend=%s)", engine.backend)
    _set_wait_text("Nagi Denoise...")
    t0 = time.time()

    work = image[..., :3]
    crop_to = None
    if engine.backend == "coreml":
        # CoreML の書き出しグラフはタイル固定なので、tile 未満の画像は埋めてから通す。
        work, crop_to = _pad_to_min(work, engine.tile)

    total = _tile_count(work.shape[0], work.shape[1], engine.tile, engine.overlap)
    _report_progress(0, total)
    with _cancelable_engine_predict(engine.engine, total):
        result = nagi_pipeline.denoise(work, **engine.kwargs)

    _raise_if_cancelled("after inference")

    if crop_to is not None:
        result = result[: crop_to[0], : crop_to[1]]
    if image.shape[-1] > 3:
        merged = image.copy()
        merged[..., :3] = result
        result = merged

    logging.info("Nagi Denoise completed in %.2f seconds, tiles=%s", time.time() - t0, total)
    _set_wait_text("")
    return np.ascontiguousarray(result, dtype=np.float32)


def predict_helper(engine: NagiDenoiseEngine, np_image: np.ndarray) -> np.ndarray:
    return predict(engine, np_image)


if __name__ == "__main__":
    logging.info("Nagi Denoise helper")
    logging.info("checkpoint_dir=%s", CHECKPOINT_DIR)
    for name in (nagi_assets.WEIGHTS_FILENAME, nagi_assets.COREML_FP16_PACKAGE):
        path = CHECKPOINT_DIR / name
        logging.info("%s exists=%s", path, path.exists())
