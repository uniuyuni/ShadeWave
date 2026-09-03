"""チャンネル別の黒浮き(ベーリンググレア)を除去して色の濁りを取る。

大気や鏡筒内での散乱光(グレア)は R/G/B に均等には乗らない。青空下なら B に、
夕景なら R に多く乗る。そのため輝度で一律に黒レベルを動かす Level(Black) では
色被りが残り、黒を締めるほど逆にくすんで見える。

ここでは各チャンネル独立に「本来の黒(=グレア量)」を推定して減算し、
減算で縮んだレンジを 3ch 共通のスカラーゲインで戻す:

    out_c = (src_c - offset_c) * white / (white - mean(offset))

ゲインをチャンネルごとに変える(白点を各chで固定する)実装も考えられるが、それだと
黒から抜いたはずの色被りが中間調で比例的に復活してしまう。グレアは加算なので
逆演算も減算だけであるべきで、ゲインは明るさを戻すためだけの共通係数にする。
結果として、黒から白までどの階調でも色被りだけが消え、彩度カーブは一切触らない。
"""

from __future__ import annotations

import cv2
import numpy as np

# ゲインの上限(= white が offset に近すぎる破綻画像でも暴れないようにする)
_MAX_GAIN = 4.0
# 推定に使う縮小画像の最大辺。面積平均で縮めることでノイズの下振れを均し、
# 「たまたま暗いノイズ画素」に floor が引きずられるのを防ぐ。
_SAMPLE_MAX_SIDE = 256


def estimate_flare(rgb, percentile=0.1, max_side=_SAMPLE_MAX_SIDE):
    """各チャンネルのグレア量と、共通の白基準を推定する。

    Returns:
        (offset, white): offset は shape (3,) float32 の非負ベクトル、
        white はスカラー float。推定不能なら (zeros(3), 0.0)。
    """
    src = np.asarray(rgb, dtype=np.float32)
    if src.ndim != 3 or src.shape[-1] != 3 or src.size == 0:
        return np.zeros(3, dtype=np.float32), 0.0

    h, w = src.shape[:2]
    longer = max(h, w)
    if longer > max_side:
        scale = max_side / float(longer)
        sample = cv2.resize(
            src,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sample = src

    flat = sample.reshape(-1, 3)
    # 回転/台形補正で生じた完全な黒のパディングは被写体ではないので除外する。
    # これを入れないと floor が常に 0 になり、補正が全く効かなくなる。
    valid = np.any(flat > 0.0, axis=1)
    if int(np.count_nonzero(valid)) >= 64:
        flat = flat[valid]

    p = float(np.clip(percentile, 0.0, 20.0))
    offset = np.percentile(flat, p, axis=0).astype(np.float32)
    offset = np.maximum(offset, np.float32(0.0))

    # 白基準は 3ch 共通のスカラー。上位パーセンタイルの最大値を使い、
    # 白飛び1画素に引っ張られないようにする。
    white = float(np.max(np.percentile(flat, 99.9, axis=0)))
    if not np.isfinite(white) or white <= 0.0:
        return np.zeros(3, dtype=np.float32), 0.0

    return offset, white


def resolve_offset(offset, amount=1.0, neutral=0.5):
    """推定値から実際に減算する量を作る。

    amount: 全体の強さ(0-1)。
    neutral: 3ch 共通成分(= 純粋な黒締め)をどれだけ引くか(0-1)。
        0 なら色被り成分だけを抜き、輝度はほぼ変えない。
        1 なら共通成分も全部引くので黒がしっかり締まる。
    """
    offset = np.maximum(np.asarray(offset, dtype=np.float32).reshape(3), np.float32(0.0))
    amount = float(np.clip(amount, 0.0, 1.0))
    neutral = float(np.clip(neutral, 0.0, 1.0))
    if amount == 0.0:
        return np.zeros(3, dtype=np.float32)

    common = float(np.min(offset))
    effective = (offset - common) + common * neutral
    return (effective * amount).astype(np.float32, copy=False)


def apply_flare_removal(rgb, offset, white, amount=1.0, neutral=0.5):
    """推定済みのグレア量を減算し、レンジをゲインで戻す。

    offset/white は estimate_flare の戻り値。amount=0 は入力オブジェクトをそのまま返す。
    """
    src = np.asarray(rgb, dtype=np.float32)
    white = float(white)
    if white <= 0.0:
        return rgb

    effective = resolve_offset(offset, amount=amount, neutral=neutral)
    if not np.any(effective > 0.0):
        return rgb

    # ゲインは 3ch 共通。white - offset が小さすぎると発散するので下限で押さえる。
    denom = max(white - float(np.mean(effective)), white / _MAX_GAIN)
    gain = np.float32(white / denom)

    out = (src - effective.reshape(1, 1, 3)) * gain
    # 新たに負値を作らない(既に負だった画素の下限は保つ)。既存効果と同じ約束。
    return np.maximum(out, np.minimum(src, np.float32(0.0)))
