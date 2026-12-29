"""RAW デコード処理 (PV3) の定義を1か所にまとめる。

libraw_enhanced は信号だけ (カメラ RGB・ハイライト方式 3 = V10L 復元・倍率色収差まで) を返し、
色収差の後処理 (デフリンジ) とプロファイル段 (カメラ RGB → ProPhoto の行列) を
ShadeWave 側で掛ける。ShadeWave 側のハイライト段 (トーンマップ) は無い。軸上色収差の補正は掛けない。
経緯は docs/decode-pv2-design.md (PV1・PV2 は削除済み)。
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

# postprocess(hot_pixels=) が入った版 (V10L が highlight_mode=3 の既定になったのは 0.16.0)
MIN_LIBRAW_ENHANCED = (0, 19, 0)

HIGHLIGHT_MODE = 3


@dataclass(frozen=True)
class DefringeStage:
    """デフリンジの定数。libraw_enhanced のデコード中の値と必ず同じにすること
    (ずれないように tests/test_decode_profile.py が照合している)。

    edge_threshold / chroma_threshold は postprocess の引数に無く、C++ 側の既定値 (accelerator.h) を使う。
    """
    radius: float = 10.0
    edge_threshold: float = 0.1
    chroma_threshold: float = 0.15
    strength: float = 10.0
    defringe_green: bool = True
    green_strength: float = 0.3
    # 輪郭の固定基準。輪郭は sqrt(G / reference_level) の Sobel の大きさ。値の出どころ:
    # テストセット 18 枚で defringe が実際に使った輪郭の最大値 (max_edge) を測り、その中央値を取った
    # (docs/chroma-correction-v2-design.md §9.2)。
    # libraw_enhanced の kDefringeEdgeReference (core/accelerator.h) と必ず同じ値に保つこと。
    edge_reference: float = 2.169


DEFRINGE_STAGE = DefringeStage()


# postprocess に渡す引数。enum は lre の値に呼び出し時に解決する (ここでは import しない)。
_COMMON_KWARGS = {
    "demosaic_algorithm": ("DemosaicAlgorithm", "AMaZE"),
    "output_color": ("ColorSpace", "Raw"),
    "output_bps": 32,
    "use_camera_wb": True,
    "gamma": (1.0, 1.0),
    "half_size": False,
    "highlight_mode": HIGHLIGHT_MODE,
    "lateral_ca_correction": True,
    # 軸上色収差の補正は掛けない。デフリンジはデコーダーではなく ShadeWave 側で掛ける
    "axial_ca_correction": False,
    "defringe": False,
    "defringe_green": False,
    "use_gpu_acceleration": True,
}


def _resolve(value, lre):
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return getattr(getattr(lre, value[0]), value[1])
    return value


def postprocess_kwargs(lre, *, preprocess=False):
    """raw.postprocess に渡す引数を返す (enum は lre の値に解決済み)。"""
    merged = {**_COMMON_KWARGS, "preprocess": preprocess}
    return {k: _resolve(v, lre) for k, v in merged.items()}


def sensor_saturation_level(raw):
    """デフリンジの正規化の固定基準 (reference_level)。

    センサーの公称の飽和 1.0 と、LibRaw が画像から見つけた実際の飽和 1 / threshold の大きいほう。
    画像の中身にはよらず、カメラ (と撮影条件) だけで決まる。定義は libraw_enhanced が持ち
    (`raw.highlight_stage_saturation_level`)、デコーダー内蔵の基準 (`raw.chroma_reference_level`) と
    同じ関数。raw.postprocess の後に呼ぶこと (その前は threshold が 1.0 になる)。
    """
    return float(raw.highlight_stage_saturation_level(HIGHLIGHT_MODE))


def apply_chroma_stages(raw, img_cam, color_matrix=None):
    """カメラ RGB 上の色収差の後処理 (デフリンジ)。

    デコーダーがデコード中に掛けるのと同じ値・同じ実装・同じ固定の基準 (画面の中の1画素や、
    画面が暗いことに左右されないように。設計書 docs/chroma-correction-v2-design.md §3)。
    color_matrix (3x4) を渡すと、デフリンジの直後に同じ呼び出しの中で掛ける
    (apply_profile_stage との差は 1 ulp 以内、作業用の写しが要らない)。
    """
    d = DEFRINGE_STAGE
    return raw.defringe(
        img_cam,
        radius=d.radius,
        strength=d.strength,
        defringe_green=d.defringe_green,
        edge_threshold=d.edge_threshold,
        chroma_threshold=d.chroma_threshold,
        green_strength=d.green_strength,
        reference_level=sensor_saturation_level(raw),
        edge_reference=d.edge_reference,
        color_matrix=color_matrix,
    )


def apply_profile_stage(img_cam, matrix, *, inplace=False):
    """プロファイル段。カメラ RGB (線形) に 3x4 行列 (カメラ → ProPhoto) を掛ける。

    クリップしない。float32 のまま行列積で処理する。inplace=True は img_cam (float32) を書き換えて返す。
    (H, W, 3) の行列積は行 (W 画素) ごとに別々に計算されるので、行の方向に 256 行ずつ分けても結果は同じ
    (作業用の写しがその分で済む)。(N, 3) に平らにしてから分けると、丸めが変わりうる (export._map_bands)。
    """
    m = np.asarray(matrix, dtype=np.float32)
    img = img_cam.astype(np.float32, copy=False)
    out = img if inplace else np.empty_like(img)
    for y in range(0, len(img), 256):
        part = out[y:y + 256]
        part[...] = np.matmul(img[y:y + 256], m[:, :3].T)
        part += m[:, 3]
    return out


def unrepaired_pixels(raw, rows, cols):
    """decode が修復した画素の周りの、直す前の値の画素 (K, 1, 3)。修復が無ければ None。

    libraw_enhanced が返す小さな切り出しに decode と同じ後処理を掛け、出力の範囲 (rows, cols) の内側だけを返す。
    自動露出の上下端を直す前と同じにするために使う (core.calc_raw_auto_ev)。
    """
    patches = raw.unrepaired_patches
    if patches is None:
        return None
    found = []
    for patch, (y0, x0), (y, x) in zip(patches["rgb"], patches["origins"], patches["pixels"]):
        img = apply_chroma_stages(raw, patch.copy(), color_matrix=raw.color_matrix_prophoto)
        # 修復の影響が及ぶ画素だけ (切り出しの端は後処理の窓が足りない)
        part = img[max(y - y0 - 12, 0):max(min(y - y0 + 13, rows - y0), 0),
                   max(x - x0 - 12, 0):max(min(x - x0 + 13, cols - x0), 0)]
        found.append(part.reshape(-1, 1, 3))
    pixels = np.concatenate(found)
    return pixels if len(pixels) else None


@contextmanager
def without_sun_glow(raw, img):
    """with の間だけ、decode が明るくした太陽のまわりを明るくする前の画素に戻す (img を書き換える)。

    自動露出を太陽の処理の有無によらず同じにするために使う (core.calc_raw_auto_ev は最大値を使う)。
    img は decode の出力と同じ向きの画像 (右と下は切り落としてあってよい)。太陽の処理が無ければ何もしない。
    """
    before = getattr(raw, "pre_sun_glow", None)   # libraw_enhanced 0.20.0 から
    if before is None:
        yield
        return
    y, x = before["origin"]
    # defringe は入力を書き換えることがあるので写しを渡す
    plain = apply_chroma_stages(raw, before["rgb"].copy(), color_matrix=raw.color_matrix_prophoto)
    region = img[y:y + plain.shape[0], x:x + plain.shape[1]]
    lit = region.copy()
    region[...] = plain[:region.shape[0], :region.shape[1]]
    try:
        yield
    finally:
        region[...] = lit


def decode(raw, *, preprocess=False, hot_pixels=None):
    """raw.postprocess を実行し、ProPhoto 線形の float32 を返す (通常経路)。

    preprocess=True (AI デモザイク) のときは、postprocess の結果 (モザイク) をそのまま返す。
    後段は imageset 側で行う。AI 経路にはデフリンジを掛けない。
    hot_pixels は直してよい画素の位置 (cores.hot_pixel_table.lookup)。None なら渡さない。
    """
    import libraw_enhanced as lre
    if tuple(int(p) for p in lre.__version__.split(".")[:3]) < MIN_LIBRAW_ENHANCED:
        raise RuntimeError(
            f"libraw_enhanced が古いです: {lre.__version__} ({lre.__file__})。0.19.0 以上が必要です")
    kwargs = postprocess_kwargs(lre, preprocess=preprocess)
    if hot_pixels is not None:
        kwargs["hot_pixels"] = hot_pixels
    img = raw.postprocess(**kwargs)
    if preprocess:
        return img
    return apply_chroma_stages(raw, img, color_matrix=raw.color_matrix_prophoto)
