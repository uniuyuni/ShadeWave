"""AI 消去 (`effects.InpaintEffect`) のエンジン。nagi_inpaint2 を使う。

**契約** (InpaintEffect.make_diff が塗った箇所ごとに呼ぶ):

    client = setup()
    image  = predict_helper(client, image, mask, bbox)   # in-place 更新して同じ配列を返す

  image: (H, W, 3) float32 RGB リニア。**1.0 超 (HDR) をそのまま保つ**
  mask : (H, W) or (H, W, 1) float32、1 が除去対象。**画像全体のマスク**
  bbox : (x, y, w, h)。`mask_editor_touch_up` が `core.get_multiple_mask_bbox` で
         塗った箇所ごとに分割済み。**この呼び出しは bbox の中だけを消す**

**保証** (nagi_inpaint2 側のテストで担保):

  - マスクの外は 1 ビットも変わらない
  - 費用はマスクの面積だけに依存する (40MP でも 1 箇所 6〜8 秒)

**配置** (setup.sh が行う):

  - コード: `external/nagi_inpaint2` (nagi_denoise と同じく pip install せず sys.path に足す)
  - 重み  : `checkpoints/nagi_inpaint2/` (14 件 4.47GB。一覧は nagi_inpaint2/assets.py)。
            `$NAGI_INPAINT2_MODELS` で上書きできる

**モデルは使い回す。** 読込みは 31〜76 秒・常駐 7GB かかるので、`setup()` は
初回だけ読み、以後は同じものを返す。InpaintEffect は常駐する非同期ワーカー
(別プロセス) で動くので、2 回目以降の消去は読込み無しで済む。
キャンセルするとワーカーごと再起動するため、その後の初回は読み直しになる。

**候補を 2 つ返す口** (`predict_candidates`) もある。実測の採用率は 1 案 (YOEO) 75.0%、
2 案 88.3%。いまの InpaintEffect は 1 案を受け取る作りなので `predict_helper` を使う。
"""
from __future__ import annotations

import logging
import os
import sys
import threading

import numpy as np

from utils.external_paths import PROJECT_ROOT, external_path

# **sys.path の末尾に足す。** nagi_inpaint2 のリポジトリ直下には eval/ や data/ もあるので、
# 先頭に足すと ShadeWave 側の同名モジュールを上書きしかねない (nagi_denoise と同じ理由)。
_ROOT = external_path("nagi_inpaint2").resolve()
if _ROOT.is_dir() and str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

# 重みの場所は import より前に決める (nagi_inpaint2.paths が読む)。
# 明示した場所だけを見て、無ければ他を探さない (別の重みを黙って使わないため)。
WEIGHTS_DIR = os.environ.setdefault(
    "NAGI_INPAINT2_MODELS", str(PROJECT_ROOT / "checkpoints" / "nagi_inpaint2"))

from nagi_inpaint2 import api as _api          # noqa: E402
from nagi_inpaint2 import assets as _assets    # noqa: E402

_lock = threading.Lock()
_pipe = None


class NagiInpaint2WeightsMissing(RuntimeError):
    """重みが揃っていない。InpaintEffect の失敗ダイアログにそのまま出る。"""


def _check_weights() -> None:
    missing = _assets.check(WEIGHTS_DIR)
    if missing:
        names = ", ".join(a.path for a in missing[:3]) + (" ..." if len(missing) > 3 else "")
        raise NagiInpaint2WeightsMissing(
            f"AI 消去の重みが揃っていません ({len(missing)}/{len(_assets.ASSETS)} 件不足: {names})。"
            f" setup.sh を実行するか、"
            f"`python -m nagi_inpaint2.fetch --dest {WEIGHTS_DIR}` で取得してください。")


def setup(device: str = "mps"):
    """パイプラインを返す。**読込みは初回だけ。** 2 回目以降は同じものを返す。"""
    global _pipe
    with _lock:
        if _pipe is None:
            _check_weights()
            logging.info("nagi_inpaint2 をロード中 (%s, 重み %s)", _ROOT, WEIGHTS_DIR)
            pipe, dev = _api.setup(device=device)
            logging.info("nagi_inpaint2 ロード完了 (%s, %s)", dev, ", ".join(pipe.cores))
            _pipe = (pipe, dev)
        return _pipe


def release() -> None:
    """モデルを手放す (メモリが逼迫したとき用)。次の `setup()` で読み直す。"""
    global _pipe
    with _lock:
        _pipe = None
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def predict_helper(client, image, mask, bbox, prompt=None):
    """**in-place 更新して同じ配列を返す。** `prompt` は他 helper と形を揃えるためだけの引数。"""
    pipe = client[0]
    logging.info("nagi_inpaint2 で消去中 bbox=%s", tuple(int(v) for v in bbox))
    if not (isinstance(image, np.ndarray) and image.dtype == np.float32 and image.flags.writeable):
        image = np.ascontiguousarray(image, dtype=np.float32)
    return _api.predict_helper(pipe, image, np.asarray(mask, dtype=np.float32), bbox)


def predict_candidates(client, image, mask, bbox):
    """`{手法名: (y, x, パッチ)}`。**image は書き換えない。** 2 案を並べる UI 用。"""
    image = np.ascontiguousarray(image, dtype=np.float32)
    return _api.predict_candidates(client[0], image, np.asarray(mask, dtype=np.float32), bbox)
