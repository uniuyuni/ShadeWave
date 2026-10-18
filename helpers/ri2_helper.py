"""nagi_inpaint2 (v2) を使う除去ヘルパー。`ri_helper.py` と同一契約。

v1 (`ri_helper.py` -> nagi_inpaint) の後継。**既存の ri_helper は残してある**ので、
`effects.py` の import を差し替えるだけで行き来できる。

    import helpers.ri2_helper as helper      # ← ここを差し替えるだけ

契約は runware / sdxl / ri の各ヘルパーと同じ:

    client = setup()
    image  = predict_helper(client, image, mask, bbox)   # in-place + 同じ配列を返す

  image: (H, W, 3) float32 RGB リニア。**1.0 超 (HDR) 可**
  mask : (H, W) or (H, W, 1) float32、1 が除去対象。**画像全体のマスク**
  bbox : (x, y, w, h)。`mask_editor_touch_up` が箇所ごとに分割済み

**bbox は尊重される。** 離れた 2 箇所を塗っても、各呼び出しはその箇所だけを
原寸 512² で処理する (全体を 1 クロップにすると縮小が入り、実測で品質が
原寸に 12 対 1 で負ける経路に落ちるため)。

**マスク外は 1 ビットも変わらない** (v2 側のテストで担保)。

**候補を 2 つ出せる** — `predict_candidates()` を参照。実測 (v2 の全 60 件、
ユーザ本人による絶対評価):

    LaMa 単独     63.3%   0.63 秒/箇所
    YOEO 単独     75.0%   5.3  秒/箇所
    2 案          88.3%   5.9  秒/箇所

現行 UI は結果を 1 枚しか受け取らない (`_set_diff_list_from_result`) ので、
`predict_helper` は採用率の高い YOEO を 1 枚返す。
2 案を出すには UI 側の対応が要る。

**重み**: nagi_inpaint2 の `models/` を見る (呼び出し元の作業ディレクトリに
依存しない)。別の場所に置くなら環境変数 `NAGI_INPAINT2_MODELS`。
"""

import logging
import os
import sys

import numpy as np

# nagi_inpaint2 は姉妹プロジェクト（インストール不要でパス追加して使う）
_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.environ.get("RI2_PROJECT"),
    os.path.join(_HERE, "..", "..", "nagi_inpaint2"),
    os.path.join(_HERE, "..", "..", "..", "LibraryProjects", "nagi_inpaint2"),
    os.path.expanduser("~/LibraryProjects/nagi_inpaint2"),
]
_PROJECT = None
for _c in _CANDIDATES:
    if _c and os.path.isdir(os.path.join(_c, "nagi_inpaint2")):
        _PROJECT = os.path.abspath(_c)
        break
if _PROJECT is None:
    raise ImportError(
        "nagi_inpaint2 が見つからない。RI2_PROJECT にパスを設定すること。"
        f" 探した場所: {[c for c in _CANDIDATES if c]}")
if _PROJECT not in sys.path:
    sys.path.insert(0, _PROJECT)

from nagi_inpaint2 import api as _api          # noqa: E402


def setup(device="mps"):
    """`(pipeline, device)` を返す。**モデルは重いので使い回すこと** (約 7GB)。"""
    logging.info("nagi_inpaint2 (%s) をロード中...", _PROJECT)
    pipe, dev = _api.setup(device=device)
    logging.info("nagi_inpaint2 ロード完了 (%s, %s)", dev, ", ".join(pipe.cores))
    return (pipe, dev)


def predict(pipe, image, mask):
    """画像全体に対する単発インペイント (小さい画像用)。"""
    return _api.predict(pipe[0], np.ascontiguousarray(image, dtype=np.float32),
                        np.asarray(mask, dtype=np.float32))


def predict_helper(pipe, image, mask, bbox, prompt=None):
    """`ri_helper.predict_helper` と同一契約。**in-place 更新して同じ配列を返す。**

    `prompt` は受け取るだけで使わない (v2 の除去コアは文章条件を取らない)。
    引数の形を他のヘルパーと揃えるために置いてある。
    """
    logging.info("nagi_inpaint2 で除去中 bbox=%s", tuple(bbox))
    image = np.ascontiguousarray(image, dtype=np.float32)
    return _api.predict_helper(pipe[0], image, mask, bbox)


def predict_candidates(pipe, image, mask, bbox):
    """`{手法名: (y, x, パッチ)}` を返す。**image は書き換えない。**

    UI で 2 案を並べるための口。貼るのは呼び出し側:

        cands = predict_candidates(pipe, img, mask, bbox)
        for name, (y, x, q) in cands.items():
            out = img.copy()
            out[y:y + q.shape[0], x:x + q.shape[1], :3] = q
    """
    image = np.ascontiguousarray(image, dtype=np.float32)
    return _api.predict_candidates(pipe[0], image, mask, bbox)
