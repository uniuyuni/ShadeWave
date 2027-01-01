"""二線ボケの修復 (実写で採った方式): ボケの中の細い筋 (明るい稜線と暗い谷) だけを弱める。Kivy 非依存の純関数。

ボケの形を作り替える方式 (試作だけにある bokeh_reshape.py) は、合成画像では正しく動くが、実写では全体がぼけて使えなかった
(実際のボケの形は「円 + 縁」で表せず、白飛びもある)。こちらは形を仮定せず、筋そのものを削るので、葉や空の形が残る。
中身は attenuate_rings (玉の輪の仕上げと同じ処理) を、強さに応じて繰り返すだけ。
"""
from dataclasses import dataclass

import cv2
import numpy as np

from effect_backends import bokeh_character_adapter as backend
from effect_backends.bokeh_character_reference import RINGS, _smoothstep
from effect_backends.fine_lines import behind_lines

PASSES = 3      # 強さ 1 でかける回数。1 回では太い筋が半分ほど残り、3 回を超えても変化は小さい


def repair_double_lines(img, radius, amount=1.0, balls=None, scale=1.0, min_radius=0.0):
    """ボケの中の筋を弱める。入力は変えずに新しい画像を返す。

    img     (H, W, 3) float32 リニア
    radius  img と同じ大きさの、元画像 px 単位のボケ半径 (DefocusMap.radius_px)。筋とみなす太さは、この半径に比例する
    amount  0〜1。0 なら入力と同じ
    balls   玉ボケ x, y, r [img の px]。髪などの細い線を守る処理が、玉の縁を線と間違えないために使う
    min_radius  ボケた所のボケ半径の下限 [元画像 px]。全面がボケた写真では、半径のマップが実際の 1/5 ほどに出て筋を拾えない
                (鋭い縁が 1 つも無いため)。そのときに手で与える。ピントの合った所には効かない
    ピントの合った所と、そこにつながる髪などの細い線は変えない。
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0:
        return img.copy()

    def weaken(back, radius):
        out, left = back, amount * PASSES
        while left > 1e-6:           # 端数のぶんは、最後の 1 回を弱くかける
            out = backend.attenuate_rings(out, radius, min(left, 1.0), scale=scale)
            left -= 1.0
        return out

    radius = np.asarray(radius, np.float32)
    if np.any(np.asarray(min_radius) > 0):       # ボケていると分かっている所だけ引き上げる。min_radius は画像でもよい (depth_min_radius)
        blurred = _smoothstep(*RINGS.gate, radius).astype(np.float32)
        radius = radius + blurred * (np.maximum(radius, np.asarray(min_radius, np.float32)) - radius)
    return behind_lines(img, radius, weaken, scale=scale, balls=balls)


# ---- 筋の大きさを自動で決める
#
# 二線ボケのレンズで全面がボケた写真は、ボケの縁が鋭いので、ボケ半径のマップが実際の 1/5 ほどに出る。
# その筋と、少しだけピントを外した本物の細部は、その場所だけを見ても区別がつかない (太さごとの線の量、玉の検出、
# 縁の傾きの自己相関、ケプストラムなどを試して、どれも分けられなかった)。そこで写真全体から、自信があるときだけ決める。

@dataclass(frozen=True)
class AutoSizeConfig:
    work: int = 800                    # 形を調べる縮尺 (長辺 px)
    radii: tuple = (2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40)      # その縮尺で試す半径
    levels: tuple = (15, 25, 35, 50, 65, 75, 85)    # 明暗を分けるしきい値: 暗い方から数えた画素の割合 [%]。明るさの幅で決めると、空と地面の 2 分割だけで「太い」になる
    loss: float = 0.10                 # 細い所とみなす面積の割合
    in_focus: float = 0.0021           # マップの下側 5% の半径 / 長辺 がこれ以上なら、ピントの合った所は無いとみなす (1643 px で 3.5 px)
    fat: float = 0.013                 # 明るい所の太さ / 長辺 がこれ以上なら「太い」(二線ボケの 3 枚は 0.016 以上、ほかの写真は 0.010 以下)
    gain: float = 1.5                  # 太さ → ボケ半径。玉の見える 1 枚 (_IGP2816) で合わせただけで、±30% ほどの目安
    cap: float = 0.04                  # 返す半径の上限 / 長辺


AUTO_SIZE = AutoSizeConfig()


def _thin_loss_radius(shape, cfg, where=None):
    """形を半径 r の円で開いた (細い所を落とした) とき、面積が cfg.loss だけ減る r。減らなければ最大の半径。where があれば、その中の面積だけ数える。"""
    shape = shape.astype(np.uint8)
    where = np.ones(shape.shape, bool) if where is None else where
    area, last_r, last_loss = float(shape[where].sum()), 0.0, 0.0
    for r in cfg.radii:
        opened = cv2.morphologyEx(shape, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        loss = 1.0 - float(opened[where].sum()) / area
        if loss >= cfg.loss:
            return last_r + (r - last_r) * (cfg.loss - last_loss) / max(loss - last_loss, 1e-6)
        last_r, last_loss = float(r), loss
    return float(cfg.radii[-1])


def bright_thickness(img, config=AUTO_SIZE, where=None):
    """明るい所の太さ [img の px]。しきい値を変えた中で、いちばん細く出たもの (いちばん厳しい見方)。where (bool の画像) があれば、その範囲だけを見る。

    大きいボケは、ボケの円より細い、はっきりした明暗を作れない。筋は全体の明暗に比べて浅いので、しきい値をほとんど横切らない。
    少しだけピントを外した本物の細部 (小枝・花びら) は横切って、形をぎざぎざにする。
    """
    cfg = config
    f = cfg.work / max(img.shape[:2])
    Y = cv2.resize(np.asarray(img, np.float32)[..., :3] @ np.float32([0.2126, 0.7152, 0.0722]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    Y = cv2.GaussianBlur(Y, (0, 0), 1.0)
    if where is not None:                      # この範囲の中だけで、しきい値も面積も決める
        where = cv2.resize(where.astype(np.uint8), Y.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        if where.mean() < 0.02:
            return 0.0
    inside = Y if where is None else Y[where]
    found = []
    for q in cfg.levels:
        bright = Y > np.percentile(inside, q)
        share = bright.mean() if where is None else bright[where].mean()
        if 0.05 < share < 0.95:                # 白飛びなどで同じ値が並ぶと、分けられないことがある
            found.append(_thin_loss_radius(bright, cfg, where))
    return min(found) / f if found else 0.0


def auto_min_radius(img, radius, config=AUTO_SIZE):
    """repair_double_lines の min_radius にわたす値 [img の px] を写真全体から決める。自信が無ければ 0 (= マップのまま)。

    写真の一部ではなく、全体を渡すこと。次の両方が成り立つときだけ 0 以外を返す:
      1. ピントの合った所がどこにも無い (マップの半径の下側 5% でも、長辺の 0.21% 以上)
      2. 明るい所が太い (bright_thickness が長辺の 1.3% 以上)
    ピントの合った被写体の後ろが二線ボケ、という写真では 0 を返す (手動の大きさで補う)。
    戻り値は (半径, 判断の内訳)。
    """
    cfg, side = config, max(img.shape[:2])
    sharpest, thick = float(np.percentile(radius, 5)), bright_thickness(img, cfg)
    info = dict(sharpest=sharpest, thickness=thick, no_focus=sharpest >= cfg.in_focus * side, fat=thick >= cfg.fat * side,
                suggest=min(cfg.gain * thick, cfg.cap * side))
    return (info["suggest"] if info["no_focus"] and info["fat"] else 0.0), info


# ---- 奥行き (Depth Pro) があるとき: ピントの合った距離から遠い所だけ引き上げる
#
# 少しだけピントを外した本物の細部 (ピントの合った花と同じ枝) は、奥行きではピントの近くにある。
# 大きくボケた背景は遠くにある。ボケ半径のマップだけでは区別できなかったこの 2 つを、奥行きで分ける。

@dataclass(frozen=True)
class DepthSizeConfig:
    focus: float = 0.0007          # ピントが合っているとみなすボケ半径 / 長辺 (下限 3 px)
    min_focus: float = 0.02        # ピントの合った画素がこの割合より少なければ、基準が無いので決めない
    bins: int = 20                 # 奥行きを分ける数
    sharp_share: float = 0.5       # その奥行きの画素のうち、ピントの合った画素がこの割合以上なら「ピントの合った距離」
    bin_min: float = 0.01          # 画素がこの割合より少ない奥行きは見ない。被写体と背景の境目で奥行きがにじんだ画素を、ピントの合った距離に数えないため
    far: tuple = (0.15, 0.30)      # その範囲からの離れ方 (正規化逆深度)。0〜1 の「遠さ」に写す範囲
    top: float = 90.0              # 遠い所のボケ半径の代表: マップの この %点。縁の鋭いボケではマップが小さく出るので、上側を採る


DEPTH_SIZE = DepthSizeConfig()


def depth_min_radius(radius, depth, img=None, config=DEPTH_SIZE, auto=AUTO_SIZE):
    """repair_double_lines の min_radius にわたす画像 [px] を、奥行きから作る。決められなければ None。

    radius  ボケ半径のマップ [px]
    depth   正規化逆深度 (近 = 1、遠 = 0)。radius と同じ大きさ
    img     あれば、遠い所の明るい部分の太さからもボケの大きさを見積もる (bright_thickness)。縁の鋭いボケでは、遠い所でもマップが
            小さいままなので、マップだけでは大きさが分からない。細かい本物の模様がある背景では太さが小さく出るので、引き上がらない
    戻り値は (min_radius の画像, 内訳)。ピントの合った距離の近くは 0 (= マップのまま)。
    """
    cfg = config
    radius, depth = np.asarray(radius, np.float32), np.asarray(depth, np.float32)
    sharp = radius < max(3.0, cfg.focus * max(radius.shape))
    if sharp.mean() < cfg.min_focus:
        return None, dict(reason="ピントの合った所が少ない", focus_share=float(sharp.mean()))
    # ピントの合った距離: その奥行きにある画素の半分以上がピントの合っている区間。
    # ボケた背景にも「鋭い」と測られる画素が少し混ざるので、ピントの合った画素の奥行きをそのまま集めると範囲が背景まで広がる
    which = np.minimum((depth * cfg.bins).astype(np.int32), cfg.bins - 1)
    count = np.bincount(which.ravel(), minlength=cfg.bins)
    share = np.bincount(which.ravel(), sharp.ravel(), cfg.bins) / np.maximum(count, 1)
    focused = np.nonzero((share >= cfg.sharp_share) & (count >= cfg.bin_min * depth.size))[0]
    if len(focused) == 0:
        return None, dict(reason="ピントの合った距離が決まらない", focus_share=float(sharp.mean()))
    far_side, near = focused.min() / cfg.bins, (focused.max() + 1) / cfg.bins
    gap = np.maximum(np.maximum(far_side - depth, depth - near), 0.0)          # ピントの合った範囲の外へ、どれだけ離れているか
    far = _smoothstep(*cfg.far, gap).astype(np.float32)
    if not (far > 0.5).any():
        return None, dict(reason="ピントから遠い所が無い", focus_share=float(sharp.mean()), band=(float(far_side), float(near)))
    size = float(np.percentile(radius[far > 0.5], cfg.top))
    thick = 0.0 if img is None else bright_thickness(img, auto, far > 0.5)
    size = max(size, min(auto.gain * thick, auto.cap * max(radius.shape)))
    return far * np.float32(size), dict(focus_share=float(sharp.mean()), band=(float(far_side), float(near)),
                                        far_share=float((far > 0.5).mean()), thickness=thick, size=size)
