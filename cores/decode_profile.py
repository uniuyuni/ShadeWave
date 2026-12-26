"""RAW デコード処理 (PV3) の定義を1か所にまとめる。

libraw_enhanced は信号だけ (カメラ RGB・ハイライト方式 3 = V10L 復元・倍率色収差まで) を返し、
色収差の後処理 (軸上色収差・デフリンジ) とプロファイル段 (カメラ RGB → ProPhoto の行列) を
ShadeWave 側で掛ける。ShadeWave 側のハイライト段 (トーンマップ) は無い。
経緯は docs/decode-pv2-design.md (PV1・PV2 は削除済み)。
"""
from dataclasses import dataclass

import numpy as np

# V10L が highlight_mode=3 の既定になった版。これより古いと旧復元・トーンマップなしの絵になる
MIN_LIBRAW_ENHANCED = (0, 16, 0)

HIGHLIGHT_MODE = 3


@dataclass(frozen=True)
class AxialCaStage:
    """軸上色収差の除去の定数。

    libraw_enhanced の postprocess の既定値と必ず同じにすること。
    ずれないように tests/test_decode_profile.py が照合している。
    """
    radius: int = 6
    epsilon: float = 1e-4
    strength: float = 0.3


@dataclass(frozen=True)
class DefringeStage:
    """デフリンジの定数。libraw_enhanced のデコード中の値と必ず同じにすること (上と同じ照合あり)。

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


AXIAL_CA_STAGE = AxialCaStage()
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
    # 軸上色収差とデフリンジはデコーダーでは掛けない (ShadeWave 側で掛ける)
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
    """軸上色収差の除去とデフリンジの正規化の固定基準 (reference_level)。

    センサーの公称の飽和 1.0 と、LibRaw が画像から見つけた実際の飽和 1 / threshold の大きいほう。
    画像の中身にはよらず、カメラ (と撮影条件) だけで決まる。定義は libraw_enhanced が持ち
    (`raw.highlight_stage_saturation_level`)、デコーダー内蔵の基準 (`raw.chroma_reference_level`) と
    同じ関数。raw.postprocess の後に呼ぶこと (その前は threshold が 1.0 になる)。
    """
    return float(raw.highlight_stage_saturation_level(HIGHLIGHT_MODE))


def apply_chroma_stages(raw, img_cam):
    """カメラ RGB 上の色収差の後処理。軸上色収差の除去 → デフリンジ。

    デコーダーがデコード中に掛けるのと同じ順序・同じ値・同じ実装・同じ固定の基準 (画面の中の1画素や、
    画面が暗いことに左右されないように。設計書 docs/chroma-correction-v2-design.md §3)。
    """
    a = AXIAL_CA_STAGE
    d = DEFRINGE_STAGE
    reference_level = sensor_saturation_level(raw)
    img = raw.ca_axial_cleanup(img_cam, radius=a.radius, epsilon=a.epsilon, strength=a.strength,
                               reference_level=reference_level)
    return raw.defringe(
        img,
        radius=d.radius,
        strength=d.strength,
        defringe_green=d.defringe_green,
        edge_threshold=d.edge_threshold,
        chroma_threshold=d.chroma_threshold,
        green_strength=d.green_strength,
        reference_level=reference_level,
        edge_reference=d.edge_reference,
    )


def apply_profile_stage(img_cam, matrix, *, inplace=False):
    """プロファイル段。カメラ RGB (線形) に 3x4 行列 (カメラ → ProPhoto) を掛ける。

    クリップしない。float32 のまま行列積で処理する。inplace=True は img_cam (float32) を書き換えて返す。
    行列積は行ごとに独立なので、256 行ずつに分けても結果は同じ (作業用の写しがその分で済む)。
    """
    m = np.asarray(matrix, dtype=np.float32)
    img = img_cam.astype(np.float32, copy=False)
    out = img if inplace else np.empty_like(img)
    for y in range(0, len(img), 256):
        part = out[y:y + 256]
        part[...] = np.matmul(img[y:y + 256], m[:, :3].T)
        part += m[:, 3]
    return out


def decode(raw, *, preprocess=False):
    """raw.postprocess を実行し、ProPhoto 線形の float32 を返す (通常経路)。

    preprocess=True (AI デモザイク) のときは、postprocess の結果 (モザイク) をそのまま返す。
    後段は imageset 側で行う。AI 経路には軸上色収差・デフリンジを掛けない。
    """
    import libraw_enhanced as lre
    if tuple(int(p) for p in lre.__version__.split(".")[:3]) < MIN_LIBRAW_ENHANCED:
        raise RuntimeError(
            f"libraw_enhanced が古いです: {lre.__version__} ({lre.__file__})。0.16.0 以上が必要です")
    img = raw.postprocess(**postprocess_kwargs(lre, preprocess=preprocess))
    if preprocess:
        return img
    img = apply_chroma_stages(raw, img)
    return apply_profile_stage(img, raw.color_matrix_prophoto, inplace=True)
