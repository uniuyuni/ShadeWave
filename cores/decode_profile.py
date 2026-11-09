"""RAW デコード処理 (PV1 / PV2) の定義を1か所にまとめる。

設計書 docs/decode-pv2-design.md §3.3 / §4.1。

- PV1: 今までのデコード。libraw_enhanced が ProPhoto 線形まで仕上げて返す (ハイライト方式5)。
- PV2: libraw_enhanced は信号だけ (カメラ RGB・方式3・倍率色収差まで) を返し、ハイライト段、
  色収差の後処理 (軸上色収差・デフリンジ)、プロファイル段 (行列) を ShadeWave 側で掛ける。
  色収差の後処理は、PV1 と同じ「ハイライト段の後」で掛ける。正規化の基準は PV1 も PV2 も同じ
  固定値 (センサーの飽和値をハイライト段に通した値と、輪郭の定数。設計書
  docs/chroma-correction-v2-design.md §3・§6) で、PV1 はデコーダーの中で、PV2 はここで渡す。

処理の識別子 (PV1 / PV2) はそのまま「画像ごとの処理バージョン」として保存できる形にしてある
(§7)。保存する仕組みを入れるときは、プロファイルの id を使うだけで済む。
"""
import logging
from dataclasses import dataclass

import numpy as np

import config

PV1 = "pv1"
PV2 = "pv2"
DEFAULT_PROCESS = PV1
CONFIG_KEY = "decode_process"


@dataclass(frozen=True)
class HighlightStage:
    """ハイライト段 (詳細保持トーンマップ + マスク付きマイクロコントラスト) の定数。

    libraw_enhanced の C++ 側ハイライト方式5が使っている値と同じ。
    PV1 と見た目を合わせるため、C++ 側と必ず同じ値に保つこと (片方だけ変えない)。
    """
    threshold_offset: float = 0.3   # マイクロコントラストの閾値 = 飽和値 + この値
    strength: float = 8.0
    target_contrast: float = 0.04


HIGHLIGHT_STAGE = HighlightStage()


@dataclass(frozen=True)
class AxialCaStage:
    """軸上色収差の除去の定数。

    PV1 でデコード中に掛かる値 (libraw_enhanced の postprocess の既定値) と必ず同じにすること。
    ずれないように tests/test_decode_profile.py が postprocess の既定値と照合している。
    """
    radius: int = 6
    epsilon: float = 1e-4
    strength: float = 0.3


@dataclass(frozen=True)
class DefringeStage:
    """デフリンジの定数。PV1 でデコード中に掛かる値と必ず同じにすること (上と同じ照合あり)。

    defringe_green は _COMMON_KWARGS の値 (PV1 の指定) と同じ。
    edge_threshold / chroma_threshold は postprocess の引数に無く、C++ 側の既定値 (accelerator.h) を使う。
    """
    radius: float = 10.0
    edge_threshold: float = 0.1
    chroma_threshold: float = 0.15
    strength: float = 10.0
    defringe_green: bool = True
    green_strength: float = 0.3
    # 輪郭の固定基準 (PV2 はここから渡し、PV1 のデコーダーは同じ定数を内蔵している)。
    # 輪郭は sqrt(G / reference_level) の Sobel の大きさ。値の出どころ:
    # テストセット 18 枚で、PV1 と同じ入力 (ハイライト段 → 軸上色収差の後) に対して defringe が
    # 実際に使った輪郭の最大値 (max_edge) を測り、その中央値を取った
    # (docs/chroma-correction-v2-design.md §9.2)。
    # PV1 のデコード中も同じ値を使う。libraw_enhanced の kDefringeEdgeReference (core/accelerator.h)
    # と必ず同じ値に保つこと (片方だけ変えない)。
    edge_reference: float = 2.169


# apply_highlight_stage が掛ける処理 (詳細保持トーンマップ + マイクロコントラスト) に当たる
# libraw_enhanced のハイライト方式
_HIGHLIGHT_STAGE_MODE = 5

AXIAL_CA_STAGE = AxialCaStage()
DEFRINGE_STAGE = DefringeStage()


# postprocess に渡す共通の引数。imageset.py の従来の呼び出しと同じ。
# enum は lre の値に呼び出し時に解決する (ここでは import しない)。
_COMMON_KWARGS = {
    "demosaic_algorithm": ("DemosaicAlgorithm", "AMaZE"),
    "output_bps": 32,
    "use_camera_wb": True,
    "gamma": (1.0, 1.0),
    "half_size": False,
    "defringe": True,
    "defringe_green": True,
    "lateral_ca_correction": True,
    "axial_ca_correction": True,
    "use_gpu_acceleration": True,
}


@dataclass(frozen=True)
class DecodeProfile:
    id: str
    # このプロファイル固有の postprocess 引数 (共通引数への上書き・追加)
    kwargs: tuple
    # ShadeWave 側でハイライト段を掛けるか
    highlight_stage: bool
    # ShadeWave 側で軸上色収差とデフリンジを、ハイライト段の後に掛けるか
    chroma_stages: bool
    # ShadeWave 側でプロファイル段 (カメラ RGB → ProPhoto の行列) を掛けるか
    profile_stage: bool


_PROFILES = {
    PV1: DecodeProfile(
        id=PV1,
        kwargs=(
            ("output_color", ("ColorSpace", "ProPhotoRGB")),
            ("highlight_mode", 5),
        ),
        highlight_stage=False,
        chroma_stages=False,
        profile_stage=False,
    ),
    PV2: DecodeProfile(
        id=PV2,
        kwargs=(
            ("output_color", ("ColorSpace", "Raw")),
            ("highlight_mode", 3),
            ("return_highlight_mask", True),
            # 軸上色収差とデフリンジはデコーダーでは掛けない (ハイライト段の後に ShadeWave 側で掛ける)
            ("axial_ca_correction", False),
            ("defringe", False),
            ("defringe_green", False),
        ),
        highlight_stage=True,
        chroma_stages=True,
        profile_stage=True,
    ),
}


def get_profile(process_id):
    try:
        return _PROFILES[process_id]
    except (KeyError, TypeError):
        raise ValueError(f"未知のデコード処理: {process_id!r} (有効: {sorted(_PROFILES)})") from None


def profile_from_config():
    """設定 decode_process のプロファイルを返す。キーが無いときだけ既定。未知の値は例外。"""
    try:
        process_id = config.get_config(CONFIG_KEY)
    except KeyError:
        process_id = DEFAULT_PROCESS
    try:
        return get_profile(process_id)
    except ValueError:
        logging.error(f"設定 {CONFIG_KEY} の値が不正です: {process_id!r}")
        raise


def _resolve(value, lre):
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return getattr(getattr(lre, value[0]), value[1])
    return value


def postprocess_kwargs(profile, lre, *, preprocess=False):
    """raw.postprocess に渡す引数を返す (enum は lre の値に解決済み)。"""
    merged = {**_COMMON_KWARGS, **dict(profile.kwargs), "preprocess": preprocess}
    return {k: _resolve(v, lre) for k, v in merged.items()}


def apply_highlight_stage(raw, img_cam, mask):
    """カメラ RGB 上のハイライト段。詳細保持トーンマップ → マスク付きマイクロコントラスト。

    mask が None のときは、マイクロコントラストが閾値で判定する。
    """
    p = HIGHLIGHT_STAGE
    tonemapped = raw.detail_preserving_tonemap(img_cam)
    return raw.enhance_micro_contrast(
        tonemapped,
        threshold=raw.get_threshold() + p.threshold_offset,
        strength=p.strength,
        target_contrast=p.target_contrast,
        mask=mask,
    )


def sensor_saturation_level_after_highlight_stage(raw):
    """センサーの飽和値が、ハイライト段を通ると何になるか (G チャンネルの値)。

    軸上色収差の除去とデフリンジの正規化の固定基準 (reference_level) に使う。画像の中身には
    よらず、カメラ (と撮影条件) だけで決まる。

    定義は libraw_enhanced が持つ (`raw.highlight_stage_saturation_level`)。デコーダーの内蔵版
    (PV1 のデコード中に使う `raw.chroma_reference_level`) と同じ関数なので、PV1 と PV2 の基準は
    同じ値になる。ここで掛けるハイライト段 (apply_highlight_stage) は、方式 5 の詳細段と同じ処理
    なので、方式 5 を指定する。

    中身: デコーダーは信号を `maximum` で割って出すので、センサーの公称の飽和は 1.0。LibRaw が画像
    から見つけた実際の飽和 (data_maximum) が maximum より大きい (threshold = maximum / data_maximum
    < 1) ときは、飽和した画素がその分だけ 1 を超えた 1 / threshold に載る (実測では G の飽和の平らな
    部分がこの値の 0.85〜0.96 倍の所にあるので、おおよその値)。threshold >= 1 の画像は飽和した
    画素が無く、1 / threshold はその画像の最大値 (画像の中身) にすぎないので使わず、公称の 1.0 に
    する。その値の一様な灰色のパッチにハイライト段を掛けた中央の値を返す。一様なパッチなので、
    詳細保持トーンマップもマイクロコントラストも画像の中身に左右されない。raw.postprocess の後に
    呼ぶこと (その前は threshold が 1.0 になる)。
    """
    return float(raw.highlight_stage_saturation_level(_HIGHLIGHT_STAGE_MODE))


def apply_chroma_stages(raw, img_cam):
    """カメラ RGB 上の色収差の後処理。軸上色収差の除去 → デフリンジ。

    PV1 がデコード中に掛けるのと同じ順序・同じ値・同じ実装・同じ固定の基準 (画面の中の1画素や、
    画面が暗いことに左右されないように。設計書 docs/chroma-correction-v2-design.md §3)。
    """
    a = AXIAL_CA_STAGE
    d = DEFRINGE_STAGE
    reference_level = sensor_saturation_level_after_highlight_stage(raw)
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


def apply_profile_stage(img_cam, matrix):
    """プロファイル段。カメラ RGB (線形) に 3x4 行列 (カメラ → ProPhoto) を掛ける。

    クリップしない。float32 のまま行列積1回で処理する。
    """
    m = np.asarray(matrix, dtype=np.float32)
    out = np.matmul(img_cam.astype(np.float32, copy=False), m[:, :3].T)
    out += m[:, 3]
    return out


def decode(raw, profile, *, preprocess=False):
    """raw.postprocess を実行し、ProPhoto 線形の float32 を返す (通常経路)。

    PV1 は libraw_enhanced の出力そのまま。PV2 はハイライト段、色収差の後処理、プロファイル段を掛ける。
    preprocess=True (AI デモザイク) のときは、ここでは postprocess の結果 (モザイク) を
    そのまま返す。後段は imageset 側で行う (apply_highlight_stage / apply_profile_stage を使う)。
    AI 経路には軸上色収差・デフリンジを掛けない (PV1 の AI 経路も掛けていないので同じ)。
    """
    import libraw_enhanced as lre
    img = raw.postprocess(**postprocess_kwargs(profile, lre, preprocess=preprocess))
    if preprocess:
        return img
    if profile.highlight_stage:
        mask = raw.highlight_mask
        if mask is None:
            # 富士 SuperCCD は出力時に画像が回転するが、マスクは回転前の向きのままで合わない。
            # そのときはマスクを使わず、閾値での判定に切り替える (PV1 と少し差が出うる)。
            logging.warning("highlight_mask が無いため、ハイライト段は閾値判定で行います")
        img = apply_highlight_stage(raw, img, mask)
    if profile.chroma_stages:
        img = apply_chroma_stages(raw, img)
    if profile.profile_stage:
        img = apply_profile_stage(img, raw.color_matrix_prophoto)
    return img
