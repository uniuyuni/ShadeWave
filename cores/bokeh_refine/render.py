"""段階 F: 描き直し。解析結果（玉ボケごとの K・tau・edge_weight・信頼度）から差分を作り、入力へ加える。"""
import numpy as np


def render(img, analysis, texture_strength=100.0):
    """新しい float32 配列 O = I + delta を返す。texture_strength は 0-100。
    受理された玉ボケの ROI の外は入力とビット単位で一致する。"""
    src = np.asarray(img)
    out = np.array(src, dtype=np.float32, copy=True)
    s = float(np.clip(texture_strength, 0.0, 100.0)) / 100.0
    if s <= 0.0 or analysis is None:
        return out
    rois = []
    for d in analysis.active:
        y0, y1, x0, x1 = d.roi
        if y1 > out.shape[0] or x1 > out.shape[1]:
            continue
        delta = d.k_smooth * d.tau * (d.edge_weight[None] * np.float32(-s * d.weight))
        # ROI の長方形は隣の玉ボケと重なりうる（支持域は重ならない）ので、差分は加算する（上書きすると隣の補正を消す）
        out[y0:y1, x0:x1, :3] += np.nan_to_num(delta.transpose(1, 2, 0))
        rois.append((y0, y1, x0, x1))
    # 正の入力から新たな負値を作らない。差分が 0 の画素は入力のままなので、ビット単位で変わらない
    for (y0, y1, x0, x1) in rois:
        patch = np.asarray(src[y0:y1, x0:x1, :3], dtype=np.float32)
        np.maximum(out[y0:y1, x0:x1, :3], np.minimum(patch, 0.0), out=out[y0:y1, x0:x1, :3])
    return out
