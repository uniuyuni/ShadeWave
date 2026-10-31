"""背景の照明を EV で落とし、被写体だけに光を残す (painted look の明暗法)。

照明の当たり方を変える処理なので、トーンカーブより前のシーン線形で、画素ごとのスカラーゲインとして掛ける。
スカラーなので色相・彩度比は変わらず、f(k*x) = k*f(x) (露出不変) を満たし、HDR (>1) も負値もそのまま通る。
どこでも 1.0 では clip しない。

    gain(x)  = 2^(-falloff * (1 - light(x)))

深度が無いとき (または被写体の深度が決まらないとき):
    light = focus
    focus : 光の中心からの距離で決まる円形の減衰。半径の INNER_RATIO までは 1、半径で 0 になる (smoothstep)
深度があるとき:
    light = max(edge * wide, halo * focus)
    subject : 被写体らしさ。中心付近の深度 (中央値) と同じか手前なら 1、奥ほど 0
    edge    : subject を小さくぼかしたもの (輪郭をなじませる。被写体の内側は 1 のまま)
    halo    : subject を半径の 60% でぼかしたもの (被写体の周囲への光の染み出し)
    wide    : focus の SUBJECT_REACH 倍の半径版。被写体には半径の 2 倍まで光を届かせ、被写体全体を照らして背景だけを落とす
focus だけだと、中心から離れた顔や肩まで暗くなってしまうため wide を使う。

境界のなじみ (ガウスぼかし) は subject にだけ掛ける。focus にまで掛けると中心の光量が 0.5 程度まで落ち、
背景が半径の 1.6 倍離れても 0.06 の光が残って、Falloff で指定した EV どおりに背景が落ちなくなるため。

光の中心は param の値、無ければ DEFAULT_CENTER。深度の近い側の重心で自動に決める方法は、手前の小物
(ヘルメットなど) に中心が引っ張られて顔が暗くなったため廃止した。

光マップは長辺 MAP_MAX_SIDE の縮小解像度で計算してから拡大する (大きなぼかしを安く掛けるため)。

被写体の深度 d_s と幅 δ は画像全体 (ズームしていない深度) から estimate_subject() で一度だけ求める。
ズーム中の可視領域だけの深度から求めると、背景しか映らないときに背景が被写体になってしまうため、
build_light_map() は自分では推定せず、渡された値だけを使う。

Kivy 非依存。入力は線形 ProPhoto RGB (D50) float32 (..., 3)。深度は Depth Pro 正規化 (近=1.0 / 遠=0.0)。
"""
import cv2
import numpy as np

INNER_RATIO = 0.4       # 半径の 40% までは完全に光が当たる
FEATHER_RATIO = 0.6     # 被写体マップに掛けるガウスの sigma = 半径の 60% (境界のなじみ。UI から外して固定)
SUBJECT_EDGE_RATIO = 0.05  # 被写体の輪郭そのものをなじませる sigma (半径比)。被写体の内側は 1 のまま残し、輪郭だけ柔らかくする
MAP_MAX_SIDE = 512      # ゲインマップはこの長辺で計算してから拡大する (大きなぼかしを安く)
DEFAULT_CENTER = (0.5, 0.4)   # 光の中心の既定 (crop 比率)。肖像画で顔が来やすい位置
SUBJECT_REACH = 2.0     # 被写体には半径の 2 倍まで光を届かせる (被写体全体を照らし、背景だけを落とす)
SUBJECT_SPREAD = 0.08   # 被写体判定の幅 δ = 0.08 × (深度の p95 − p5)

_ESTIMATE_MAX_SIDE = 256
_MIN_SPREAD = 1.0e-3    # 深度がほぼ一様なときの δ の下限
_BLUR_WORK_SIGMA = 24.0  # 大きなガウスは、sigma がこの値になる解像度まで縮めてから掛ける


def _smoothstep(edge0, edge1, x):
    """edge0 以下で 0、edge1 以上で 1 になる滑らかな階段 (edge0 < edge1)。"""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _depth_2d(depth):
    """深度を (H, W) float32 にそろえる。3ch なら最初のチャンネル。"""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth


def _resize_depth(depth, width, height):
    """非有限を除いて重み付きで縮小する (nan が周囲へ広がらないように)。

    返り値は (縮小した深度, 有効画素マスク)。有効でない画素の深度は nan。
    """
    valid = np.isfinite(depth)
    if depth.shape[:2] == (height, width):
        return np.where(valid, depth, np.nan).astype(np.float32, copy=False), valid
    num = cv2.resize(np.where(valid, depth, 0.0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    ok = den > 1.0e-3
    small = np.where(ok, num / np.maximum(den, 1.0e-3), np.nan).astype(np.float32)
    return small, ok


def estimate_subject(depth, radius_ratio, center=None):
    """光の中心と被写体の深度を、画像全体の深度から求める。(cx, cy, d_s, spread)

    center は crop 比率の (cx, cy)。None なら DEFAULT_CENTER。
    d_s: 中心から INNER_RATIO·radius_ratio·min(H, W) 画素以内の深度の中央値 (radius_ratio は crop 短辺に対する
         半径の比率)。画素が無ければ中心に最も近い画素の値。深度が無い・非有限なら nan (被写体判定をしない)。
    spread: δ = max(SUBJECT_SPREAD × (p95 − p5), 下限)。深度の全体から求める。
    """
    if center is None:
        center = DEFAULT_CENTER
    cx, cy = float(center[0]), float(center[1])
    if depth is None:
        return cx, cy, float('nan'), _MIN_SPREAD
    depth = _depth_2d(depth)
    h, w = depth.shape[:2]
    f = min(1.0, _ESTIMATE_MAX_SIDE / float(max(h, w)))
    sw, sh = max(1, int(round(w * f))), max(1, int(round(h * f)))
    small, ok = _resize_depth(depth, sw, sh)
    if not ok.any():
        return cx, cy, float('nan'), _MIN_SPREAD

    ys, xs = np.mgrid[:sh, :sw].astype(np.float32)
    dist = np.hypot(xs - np.float32(cx * sw - 0.5), ys - np.float32(cy * sh - 0.5))
    inner_radius = INNER_RATIO * float(radius_ratio) * min(sh, sw)
    d_s = _inner_median(small, ok, dist, inner_radius)
    p5, p95 = np.percentile(small[ok], (5.0, 95.0))
    return cx, cy, d_s, max(SUBJECT_SPREAD * float(p95 - p5), _MIN_SPREAD)


def _inner_median(depth_small, ok, dist, inner_radius):
    """中心から inner_radius 以内の有効な深度の中央値。画素が無ければ中心に最も近い有効画素の値。"""
    near = ok & (dist <= inner_radius)
    if near.any():
        return float(np.median(depth_small[near]))
    nearest = np.where(ok, dist, np.inf)
    iy, ix = np.unravel_index(int(np.argmin(nearest)), nearest.shape)
    return float(depth_small[iy, ix])


def _gaussian(img, sigma):
    """大きな sigma でも安く掛けられるガウスぼかし。sigma が大きいときは縮小してから掛けて戻す。"""
    if sigma <= 0.0:
        return img
    h, w = img.shape[:2]
    g = min(1.0, _BLUR_WORK_SIGMA / sigma)
    if g >= 1.0:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    gw, gh = max(1, int(round(w * g))), max(1, int(round(h * g)))
    small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
    # 縮小後の実際の倍率で sigma を割る (丸めの分だけ x と y の倍率が違う)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma * gw / w, sigmaY=sigma * gh / h,
                             borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _subject_maps(depth_small, ok, d_s, spread, radius):
    """縮小解像度の (edge, halo)。被写体の深度 d_s と同じか手前を 1、奥ほど 0 にした subject を 2 通りにぼかしたもの。

    d_s が決まらないときは None (被写体判定をしない)。
    """
    if d_s is None or not np.isfinite(d_s):
        return None

    delta = max(float(spread), _MIN_SPREAD)
    subject = _smoothstep(d_s - 2.0 * delta, d_s - delta, depth_small)
    # 非有限の深度は被写体扱い (暗くしない)
    subject = np.where(ok, subject, 1.0).astype(np.float32)
    edge = _gaussian(subject, SUBJECT_EDGE_RATIO * radius)
    halo = _gaussian(subject, FEATHER_RATIO * radius)
    return np.clip(edge, 0.0, 1.0), np.clip(halo, 0.0, 1.0)


def build_light_map(height, width, center_px, radius_px, depth=None, d_s=None, spread=None):
    """光マップ (height, width) float32 in [0, 1]。1 が光の当たる所、0 が背景。

    center_px / radius_px は出力 (height, width) 座標系の値 (画素インデックス基準)。
    計算は長辺 MAP_MAX_SIDE 以下の縮小解像度で行い、最後に (width, height) へ拡大する。
    radius_px が 0 以下なら全面 1。
    depth があっても d_s (被写体の深度) と spread (δ) が無ければ被写体判定はしない (estimate_subject() の値を渡す)。
    中心が画像の外 (ズームで映っていない) でも、全体の map の該当部分と同じ値になる。
    """
    height, width = int(height), int(width)
    if radius_px is None or not radius_px > 0.0:
        return np.ones((height, width), dtype=np.float32)

    f = min(1.0, MAP_MAX_SIDE / float(max(height, width)))
    sw, sh = max(1, int(round(width * f))), max(1, int(round(height * f)))
    fx, fy = sw / float(width), sh / float(height)
    # 画素中心基準 (INTER_LINEAR の拡大縮小と同じ) で中心を縮小座標へ写す
    cx = (float(center_px[0]) + 0.5) * fx - 0.5
    cy = (float(center_px[1]) + 0.5) * fy - 0.5
    radius = float(radius_px) * min(fx, fy)

    ys, xs = np.mgrid[:sh, :sw].astype(np.float32)
    dist = np.hypot(xs - np.float32(cx), ys - np.float32(cy))
    focus = 1.0 - _smoothstep(INNER_RATIO * radius, radius, dist)

    light = focus
    if depth is not None:
        depth_small, ok = _resize_depth(_depth_2d(depth), sw, sh)
        maps = _subject_maps(depth_small, ok, d_s, spread if spread is not None else _MIN_SPREAD, radius)
        if maps is not None:
            edge, halo = maps
            wide = 1.0 - _smoothstep(INNER_RATIO * radius * SUBJECT_REACH, radius * SUBJECT_REACH, dist)
            light = np.maximum(edge * wide, halo * focus)
    light = np.clip(light, 0.0, 1.0).astype(np.float32)

    if (sw, sh) != (width, height):
        light = cv2.resize(light, (width, height), interpolation=cv2.INTER_LINEAR)
    return light


def apply_chiaroscuro(rgb, light, falloff_ev):
    """gain = 2^(-falloff * (1 - light)) を rgb に掛ける (スカラー)。falloff が 0 以下なら入力のまま返す。"""
    rgb = np.asarray(rgb, dtype=np.float32)
    if not falloff_ev > 0.0:
        return rgb
    light = np.asarray(light, dtype=np.float32)
    gain = np.exp2(np.float32(-falloff_ev) * (np.float32(1.0) - light)).astype(np.float32, copy=False)
    return (rgb * gain[..., np.newaxis]).astype(np.float32, copy=False)
