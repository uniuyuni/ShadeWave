"""ボケ質 (Bokeh character): ボケを柔らかく / 硬くし、玉ボケの輪と二線ボケの筋を弱める。Kivy 非依存。

入力は float32 ProPhoto リニアの元画像 (crop・幾何変換の前)。

  analyze()       画素ごとのボケ半径と玉ボケの一覧。写真 1 枚で 1 分以上かかる
  render()        解析結果を使った描き直し。強さを動かしたときはこれだけを再実行する
  get_analysis()  キャッシュ付きの解析
  remove_rings()  輪の除去。本体の bokeh_refine に、重なった玉に強い flatten_ball_rings を続ける
  weaken_lines()  二線ボケの筋を弱める
  apply()         輪の除去、二線ボケ、柔らかく / 硬くを続けて行う。Effect が呼ぶ入口

解析はディスクにも残す。計算中に強さを変えると ASYNC ワーカーのプロセスが作り直され、書き出しもワーカーとは別のプロセスで動くため、
メモリだけのキャッシュでは同じ写真を何度も解析してしまう。
"""
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cores import defocus_map, faint_balls
from cores.bokeh_refine import image_fingerprint, refine_bokeh
from effect_backends import bokeh_character_adapter as backend
from effect_backends import bokeh_lines
from effect_backends.bokeh_character_reference import ball_mask

# 解析の組み合わせ方を変えたら上げる (推定そのものの変更は defocus_map.ALGORITHM_VERSION)
ANALYSIS_VERSION = 1

_CACHE_DIR = Path(tempfile.gettempdir()) / "shadewave_bokeh_character"
_CACHE_FILES = 8                       # 1 枚あたり約 11 MB
_LINE_SIZE_MAX = 0.04                  # 筋の大きさ 100 のときのボケ半径 / 長辺。自動で決めるときの上限と同じ
_DEPTH_SIDE = 1024                     # 二線ボケに使う奥行きの長辺 [px]。被写体と背景を分けるだけなので、原寸は要らない
_last = {"key": None, "analysis": None}
_rings = {"key": None, "out": None, "refined": None}      # 輪を除いた画像の控え (1 件)


@dataclass(frozen=True)
class Analysis:
    r_norm: np.ndarray                 # (h, w) ボケ半径 / 元画像の長辺
    balls: np.ndarray                  # (N, 3) x, y, r [元画像 px]


def analyze(img):
    seeds = faint_balls.find_seed_balls(img)
    # ここでは AI 深度を使わない。深度の有無で解析が変わると、保存した解析を使い回せない (深度は weaken_lines で使う)
    r_norm = defocus_map.estimate_defocus(img, balls=seeds[:, :3]).r_norm
    faint = faint_balls.find_faint_balls(img, seeds, defocus_map.radius_px(r_norm, img.shape))
    return Analysis(r_norm, np.vstack([seeds[:, :3], faint[:, :3]]).astype(np.float32))


def render(img, analysis, other=0.0, ball=0.0):
    """柔らかく / 硬くする。入力は変えずに新しい画像を返す。

    other, ball  -100〜100。正で柔らかく、負で硬く。ball は玉ボケの範囲、other はそれ以外のボケ
    """
    other, ball = float(other) / 100.0, float(ball) / 100.0
    if other == 0 and ball == 0:
        return img.copy()

    radius, balls = defocus_map.radius_px(analysis.r_norm, img.shape), analysis.balls
    where = ball_mask(img.shape, np.column_stack([balls, np.ones(len(balls), np.float32)]))
    out = img
    # 玉ボケとその他で向きが違うときは両方をかける。硬くした縁をぼかさないよう、柔らかくするほうを先にする
    if max(other, ball) > 0:
        out = backend.soften_behind_lines(out, radius, max(other, 0.0), balls=balls, ball=where, ball_amount=max(ball, 0.0))
    if min(other, ball) < 0:
        out = backend.harden_bokeh(out, radius, max(-other, 0.0), ball=where, ball_amount=max(-ball, 0.0))
    return out


# ---- キャッシュ

def _cache_file(key):
    shape, dtype, digest = key
    return _CACHE_DIR / f"{shape[1]}x{shape[0]}_{digest}_{defocus_map.ALGORITHM_VERSION}.{ANALYSIS_VERSION}.npz"


def _load(path):
    try:
        with np.load(path) as z:
            analysis = Analysis(z["r_norm"], z["balls"])
        os.utime(path)                 # 最近使ったものから残す
        return analysis
    except FileNotFoundError:
        return None
    except Exception:
        logging.warning("bokeh_character: 解析キャッシュを読めないため計算し直します: %s", path, exc_info=True)
        return None


def _save(path, analysis):
    """読み込み中のプロセスに書きかけを見せないよう、別名で書いてから置き換える。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        with open(part, "wb") as f:
            np.savez(f, r_norm=analysis.r_norm, balls=analysis.balls)
        os.replace(part, path)
        files = sorted(path.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[_CACHE_FILES:]:
            old.unlink(missing_ok=True)
    except OSError:
        logging.warning("bokeh_character: 解析キャッシュを保存できません", exc_info=True)


def analysis_name(img):
    """この画像の解析をディスクに置くときの名前。.pmck には、この名前と中身の組で入れる (read_entry / write_entry)。"""
    return _cache_file(image_fingerprint(img)).name


def _entry_path(name):
    if Path(name).name != name or not name.endswith(".npz"):     # .pmck から来る名前。フォルダの外を指させない
        raise ValueError(f"bad analysis name: {name!r}")
    return _CACHE_DIR / name


def has_entry(name):
    return _entry_path(name).exists()


def read_entry(name):
    return _load(_entry_path(name))


def write_entry(name, analysis):
    _save(_entry_path(name), analysis)


def get_analysis(img):
    key = image_fingerprint(img)
    if _last["key"] == key:
        return _last["analysis"]
    analysis = _load(_cache_file(key))
    if analysis is None:
        analysis = analyze(img)
        _save(_cache_file(key), analysis)
    _last.update(key=key, analysis=analysis)
    return analysis


def clear_cache():
    """メモリのキャッシュだけを消す。"""
    _last.update(key=None, analysis=None)
    _rings.update(key=None, out=None, refined=None)


def remove_rings(img, strength=100.0):
    """玉ボケの輪を除く。戻り値は (画像, bokeh_refine の解析)。strength は 0〜100。戻り値の画像は書き換えないこと (控えを返す)。

    bokeh_refine は離れて写った玉に、flatten_ball_rings は重なった玉に強いので、順に両方をかける。
    """
    key = (image_fingerprint(img), float(strength))
    if _rings["key"] == key:
        return _rings["out"], _rings["refined"]
    with ThreadPoolExecutor(1) as side:    # 玉とボケ量の解析は入力だけで決まるので、本体の補正と同時に進める
        pending = side.submit(get_analysis, img)
        out, refined = refine_bokeh(img, strength, return_analysis=True)
        analysis = pending.result()
    out = backend.flatten_ball_rings(out, analysis.balls, min(float(strength) / 100.0, 1.0),
                                     radius=defocus_map.radius_px(analysis.r_norm, img.shape))
    _rings.update(key=key, out=out, refined=refined)
    return out, refined


def small_depth(depth):
    """AI 深度 (元画像と同じ大きさ) を、apply にわたす大きさに縮める。プレビュー (ワーカーへ送る) と書き出しで同じものを使う。"""
    depth = np.asarray(depth, np.float32)
    depth = depth[..., 0] if depth.ndim == 3 else depth
    f = _DEPTH_SIDE / max(depth.shape)
    return depth.copy() if f >= 1 else cv2.resize(depth, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def line_floor(img, radius, size=0.0, depth=None):
    """二線ボケの筋を拾うための、ボケ半径の下限 [px] (数か、画像)。0 なら解析のまま。

    size   1〜100 なら手動 (100 で長辺の 4%)。0 なら自動で、確かなときだけ引き上げる
    depth  small_depth の結果。あれば、ピントの合った距離から遠い所だけを引き上げる。無いとき・距離が決まらないときは写真全体で決める
    """
    if size > 0:
        return min(float(size), 100.0) / 100.0 * _LINE_SIZE_MAX * max(img.shape[:2])
    if depth is not None:
        depth = cv2.resize(depth, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        floor, _ = bokeh_lines.depth_min_radius(radius, depth, img)
        if floor is not None:
            return floor
    return bokeh_lines.auto_min_radius(img, radius)[0]


def weaken_lines(img, analysis, strength, size=0.0, depth=None):
    """二線ボケの筋を弱める (strength 0〜100)。入力は変えずに新しい画像を返す。"""
    radius = defocus_map.radius_px(analysis.r_norm, img.shape)
    return bokeh_lines.repair_double_lines(img, radius, strength / 100.0, balls=analysis.balls,
                                           min_radius=line_floor(img, radius, size, depth))


def apply(img, rings=0.0, other=0.0, ball=0.0, lines=0.0, line_size=0.0, depth=None):
    """玉ボケの輪を除き (rings 0〜100)、二線ボケの筋を弱め (lines 0〜100)、続けて柔らかく / 硬くする (other, ball -100〜100)。

    戻り値は (新しい画像, bokeh_refine の解析。輪を除かないときは None)。
    柔らかさだけを変えたときは、輪を除いた画像の控えを使う (輪の処理は写真 1 枚で数十秒かかる)。
    """
    out, refined = remove_rings(img, rings) if rings > 0 else (img, None)
    if lines > 0:                  # 硬くした縁を筋と間違えないよう、硬くするより先
        out = weaken_lines(out, get_analysis(img), lines, line_size, depth)
    if other or ball:
        return render(out, get_analysis(img), other, ball), refined
    return (out if lines > 0 else out.copy()), refined
