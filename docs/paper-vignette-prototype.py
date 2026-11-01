"""塗り残し (Paper Vignette) の試作コード。docs/painted-look-design.md の「保留中の機能」の参照用。

水彩の試作 (2026-11-01) の途中で生まれた表現。主役は塗り、画面の周辺は不規則な縁で紙の白へ
塗り残す。水彩画調そのものとは方向が違うが、独立した表現として残しておく。

製品のコードではない。表示用 sRGB (0..1) で書いてあり、HDR・元画像座標へのノイズ固定・ズーム一致は
考えていない。実装するときは painted look の共通原則 (設計書の「共通の原則」) に従うこと。

使い方 (pixi 環境):
    pixi run python docs/paper-vignette-prototype.py 入力画像 出力画像 [深度.npy]
"""
import importlib.util
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("painterly_proto", os.path.join(_HERE, "painterly-prototype.py"))
_proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_proto)

PAPER = np.array([0.975, 0.965, 0.94], np.float32)


def noise(h, w, sigma, seed):
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6)


def coverage_map(h, w, keep, s, border=0.22, reach=0.55, raggedness=0.30):
    """塗る量 (1 = 塗る、0 = 紙の白のまま)。

    画面の端から短辺 × border の距離で塗り残しへ移り、その境目だけを低周波ノイズで不規則に揺らす
    (内側には穴を開けない)。主役 (keep) は必ず塗る。
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge_d = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]) / (border * min(h, w))
    t = (edge_d - reach + raggedness * noise(h, w, 9 * s, 31) + 0.10 * noise(h, w, 2 * s, 32)) / 0.25
    c = np.clip(t, 0, 1)
    c = c * c * (3 - 2 * c)
    return np.maximum(c, np.clip(keep * 1.5, 0, 1))


def paper_vignette(disp, depth=None, amount=1.0, transparency=0.6):
    """主役は塗り、周辺は紙の白へ塗り残す。transparency は絵の具の透明感 (全体を明るく軽くする)。"""
    h, w = disp.shape[:2]
    s = max(h, w) / 600.0
    keep, _ = _proto.keep_and_far(depth, h, w)
    keep = cv2.GaussianBlur(keep, (0, 0), 6 * s)
    # 透明な絵の具: 顔料の量 (紙の白からどれだけ暗いか) を減らす
    img = 1 - (1 - disp) * (1 - transparency * 0.45)
    cov = 1 - amount * (1 - coverage_map(h, w, keep, s))
    out = 1 - (1 - img) * cov[..., None]
    return np.clip(out * PAPER, 0, 1)


if __name__ == "__main__":
    src = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    depth = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    out = paper_vignette(src, depth)
    cv2.imwrite(sys.argv[2], cv2.cvtColor((out * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
