"""OPF (Optical Preset Filter) プリセットの 3x3 行列を分光モデルから生成する。

TOKYO GRAPHER の OPF は誘電体多層膜(ダイクロイック)で特定波長の透過率を持ち上げ、
残りを反射するフィルタである。実測の透過率カーブは公開されていないため、
公式が明示している強調波長(480/550/650nm)を中心とした「強調帯 + 補色抑制帯」の
ガウス対でモデル化し、CIE 1931 標準観測者で積分して線形 ProPhoto RGB 上の
3x3 行列に当てはめる。

膜の透過帯は入射角 θ で短波長側へずれる:

    λ(θ) ≈ λ0 * sqrt(1 - (sin θ / n_eff)^2)

そのため像高ごとに別の行列が要る。ここでは θ = 0/15/30/45/60 度の 5 点を出力し、
実行時は像高から θ を求めて線形補間する。

    作業空間について
    ----------------
    カメラ RGB から作業空間への変換は固定の線形 3x3 C なので、作業空間で当てはめた
    最適行列は M_work = C * M_cam * C^-1 と共役なだけで、当てはめの残差は変わらない
    (間に非線形処理が挟まらないことが条件で、RAW は gamma=(1.0,1.0) で読まれる)。
    機種依存にならないよう、ここでは CIE 1931 標準観測者で定義してから
    ProPhoto RGB へ移す。

    実行方法
    --------
        pixi run python scripts/generate_opf_presets.py

    effect_backends/opf_presets_data.py を上書きする。numpy 以外の依存は無い。
"""

from __future__ import annotations

import os
import sys
import textwrap

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cores.color import M_RGB_WORKING_SPACES, M_D65_to_D50  # noqa: E402

# --------------------------------------------------------------------------
# 分光データ (CIE 1931 2度標準観測者 / CIE 標準光源 D65, 400-700nm 5nm 刻み)
# --------------------------------------------------------------------------
WAVELENGTHS = np.arange(400.0, 705.0, 5.0, dtype=np.float64)

CMF_X = np.array([
    0.014310, 0.023190, 0.043510, 0.077630, 0.134380, 0.214770,
    0.283900, 0.328500, 0.348280, 0.348060, 0.336200, 0.318700,
    0.290800, 0.251100, 0.195360, 0.142100, 0.095640, 0.057950,
    0.032010, 0.014700, 0.004900, 0.002400, 0.009300, 0.029100,
    0.063270, 0.109600, 0.165500, 0.225750, 0.290400, 0.359700,
    0.433450, 0.512050, 0.594500, 0.678400, 0.762100, 0.842500,
    0.916300, 0.978600, 1.026300, 1.056700, 1.062200, 1.045600,
    1.002600, 0.938400, 0.854450, 0.751400, 0.642400, 0.541900,
    0.447900, 0.360800, 0.283500, 0.218700, 0.164900, 0.121200,
    0.087400, 0.063600, 0.046770, 0.032900, 0.022700, 0.015840,
    0.011359,
])
CMF_Y = np.array([
    0.000396, 0.000640, 0.001210, 0.002180, 0.004000, 0.007300,
    0.011600, 0.016840, 0.023000, 0.029800, 0.038000, 0.048000,
    0.060000, 0.073900, 0.090980, 0.112600, 0.139020, 0.169300,
    0.208020, 0.258600, 0.323000, 0.407300, 0.503000, 0.608200,
    0.710000, 0.793200, 0.862000, 0.914850, 0.954000, 0.980300,
    0.994950, 1.000000, 0.995000, 0.978600, 0.952000, 0.915400,
    0.870000, 0.816300, 0.757000, 0.694900, 0.631000, 0.566800,
    0.503000, 0.441200, 0.381000, 0.321000, 0.265000, 0.217000,
    0.175000, 0.138200, 0.107000, 0.081600, 0.061000, 0.044580,
    0.032000, 0.023200, 0.017000, 0.011920, 0.008210, 0.005723,
    0.004102,
])
CMF_Z = np.array([
    0.067850, 0.110200, 0.207400, 0.371300, 0.645600, 1.039050,
    1.385600, 1.622960, 1.747060, 1.782600, 1.772110, 1.744100,
    1.669200, 1.528100, 1.287640, 1.041900, 0.812950, 0.616200,
    0.465180, 0.353300, 0.272000, 0.212300, 0.158200, 0.111700,
    0.078250, 0.057250, 0.042160, 0.029840, 0.020300, 0.013400,
    0.008750, 0.005750, 0.003900, 0.002750, 0.002100, 0.001800,
    0.001650, 0.001400, 0.001100, 0.001000, 0.000800, 0.000600,
    0.000340, 0.000240, 0.000190, 0.000100, 0.000050, 0.000030,
    0.000020, 0.000010, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000,
])
ILLUMINANT_D65 = np.array([
    0.702432, 0.739487, 0.776542, 0.784800, 0.793058, 0.764413,
    0.735768, 0.812936, 0.890105, 0.941636, 0.993176, 0.996588,
    1.000000, 0.987472, 0.974952, 0.979459, 0.983966, 0.953782,
    0.923599, 0.925899, 0.928208, 0.921621, 0.915034, 0.902251,
    0.889468, 0.901767, 0.914075, 0.900138, 0.886200, 0.884672,
    0.883153, 0.865981, 0.848810, 0.833252, 0.817694, 0.815376,
    0.813058, 0.782915, 0.752772, 0.758377, 0.763982, 0.762253,
    0.760526, 0.752461, 0.744395, 0.725678, 0.706962, 0.708705,
    0.710447, 0.694861, 0.679275, 0.680072, 0.680870, 0.689626,
    0.698382, 0.681433, 0.664484, 0.628142, 0.591801, 0.599813,
    0.607825,
])

CMFS = np.stack([CMF_X, CMF_Y, CMF_Z], axis=1)

# 出力する像高(主光線角)の制御点。実行時はこの間を線形補間する。
THETA_CONTROL_POINTS = (0.0, 15.0, 30.0, 45.0, 60.0)

# 検証時と同じ既定値。実測カーブが手に入ったらここを差し替える。
DEFAULT_FWHM = 60.0
DEFAULT_N_EFF = 1.85


# --------------------------------------------------------------------------
# フィルタモデル
# --------------------------------------------------------------------------
def transmission(lam0, theta_deg, gain, suppression, fwhm=DEFAULT_FWHM, n_eff=DEFAULT_N_EFF):
    """強調帯 + 補色抑制帯のガウス対。入射角で短波長側へシフトする。"""
    shift = np.sqrt(max(1.0 - (np.sin(np.radians(theta_deg)) / n_eff) ** 2, 1.0e-6))
    peak = lam0 * shift
    # 補色側の帯。可視域の反対側(480<->650 相当)を抑える。
    cut = float(np.clip(1130.0 - lam0, 410.0, 690.0)) * shift
    sigma = fwhm / 2.3548
    curve = (
        1.0
        + gain * np.exp(-0.5 * ((WAVELENGTHS - peak) / sigma) ** 2)
        - suppression * np.exp(-0.5 * ((WAVELENGTHS - cut) / (sigma * 1.6)) ** 2)
    )
    return np.clip(curve, 0.02, 1.0)


def smooth_reflectances(count, seed=11):
    """当てはめ用の、滑らかで物理的にありうる反射スペクトル群。

    3本の基底の線形結合になるような生成法(例: Mallett&Yuksel)を使うと当てはめが
    自明に厳密解を持ってしまうため、ガウス混合 + ゆるい単調成分で高次元にする。
    """
    rng = np.random.default_rng(seed)
    out = np.empty((count, len(WAVELENGTHS)))
    for i in range(count):
        curve = np.full(len(WAVELENGTHS), rng.uniform(0.03, 0.9))
        for _ in range(rng.integers(1, 4)):
            centre = rng.uniform(400.0, 700.0)
            width = rng.uniform(25.0, 160.0)
            curve = curve + rng.uniform(-0.8, 0.8) * np.exp(-0.5 * ((WAVELENGTHS - centre) / width) ** 2)
        curve = curve + rng.uniform(-0.5, 0.5) * (WAVELENGTHS - 550.0) / 300.0
        out[i] = np.clip(curve, 0.005, 1.0)
    return out


# --------------------------------------------------------------------------
# 当てはめ
# --------------------------------------------------------------------------
def _xyz_to_working_rgb():
    """XYZ(D65) -> 線形 ProPhoto RGB。アプリ本体と同じ定数を使う。"""
    xyz_to_prophoto = np.asarray(M_RGB_WORKING_SPACES["ProPhoto RGB"]["xyz_to_rgb"], dtype=np.float64)
    return xyz_to_prophoto @ np.asarray(M_D65_to_D50, dtype=np.float64)


def _capture(reflectances, filter_curve=None):
    radiance = ILLUMINANT_D65[None, :] * reflectances
    if filter_curve is not None:
        radiance = radiance * filter_curve[None, :]
    return radiance @ CMFS


def fit_matrix(lam0, theta_deg, gain, suppression, reflectances, exposure_gain):
    """フィルタ無し -> フィルタ有り を線形 ProPhoto RGB 上で当てはめた 3x3 を返す。

    戻り値の慣習は coating_reference と同じ列ベクトル形式(out = image @ M.T)。
    """
    to_rgb = _xyz_to_working_rgb()
    curve = transmission(lam0, theta_deg, gain, suppression)

    src = _capture(reflectances) @ to_rgb.T
    dst = (_capture(reflectances, curve) * exposure_gain) @ to_rgb.T

    # lstsq は src @ L ~= dst を解くので、列ベクトル慣習へは転置して渡す。
    solution, *_ = np.linalg.lstsq(src, dst, rcond=None)
    matrix = solution.T

    residual = float(np.sqrt(np.mean((src @ solution - dst) ** 2)))
    return matrix, residual


def exposure_compensation(lam0, gain, suppression):
    """フィルタによる減光を撮影者が補正する前提の係数(θ=0 の白基準・輝度一定)。"""
    white = np.ones((1, len(WAVELENGTHS)))
    curve = transmission(lam0, 0.0, gain, suppression)
    return float(_capture(white)[0, 1] / _capture(white, curve)[0, 1])


# --------------------------------------------------------------------------
# プリセット定義
# --------------------------------------------------------------------------
# gain / suppression はコーティングの効きの強さ。
# 開発ノートによれば 550-S は 550-L の弱化版ではなくコーティングを再設計した別物で、
# 「黄色再現を調整し彩度を抑制」しているため、S 系は控えめの値を割り当てている。
COATING_L = dict(gain=0.35, suppression=0.30)
COATING_S = dict(gain=0.28, suppression=0.22)

PRESET_SPECS = (
    # (key, 表示名, lam0, 拡散指数, コーティング)
    ("OPF_480_C", "OPF 480-C", 480.0, 0.0, COATING_L),
    ("OPF_550_C", "OPF 550-C", 550.0, 0.0, COATING_L),
    ("OPF_650_C", "OPF 650-C", 650.0, 0.0, COATING_L),
    ("OPF_550_X", "OPF 550-X", 550.0, 0.4, COATING_L),
    ("OPF_480_S", "OPF 480-S", 480.0, 0.7, COATING_S),
    ("OPF_550_S", "OPF 550-S", 550.0, 0.7, COATING_S),
    ("OPF_480_L", "OPF 480-L", 480.0, 1.4, COATING_L),
    ("OPF_550_L", "OPF 550-L", 550.0, 1.4, COATING_L),
    ("OPF_650_L", "OPF 650-L", 650.0, 1.4, COATING_L),
    # CDF は拡散のみ(NanoAR コーティングで色は動かさない)。実装検証の対照群になる。
    ("CDF_L", "CDF-L", None, 1.4, None),
)

HEADER = '''"""OPF プリセットの分光当てはめ結果。

scripts/generate_opf_presets.py が生成する。手で編集しないこと。

matrices: 主光線角 {thetas} 度における 線形 ProPhoto RGB の 3x3。
          適用は out = image @ matrix.T (coating_reference と同じ慣習)。
diffusion: メーカー公称の拡散指数 (Diffusion Glass の括弧内の数値)。
lambda0:   強調する波長 (nm)。None はコーティング無し(CDF)。
"""

from __future__ import annotations

import numpy as np

THETA_CONTROL_POINTS = {thetas_tuple}

PRESETS = {{
'''


def main():
    reflectances = smooth_reflectances(2500)
    thetas = THETA_CONTROL_POINTS

    chunks = []
    worst_residual = 0.0
    for key, name, lam0, diffusion, coating in PRESET_SPECS:
        if lam0 is None:
            matrices = [np.eye(3) for _ in thetas]
            residuals = [0.0 for _ in thetas]
            exposure = 1.0
        else:
            exposure = exposure_compensation(lam0, coating["gain"], coating["suppression"])
            matrices, residuals = [], []
            for theta in thetas:
                matrix, residual = fit_matrix(
                    lam0, theta, coating["gain"], coating["suppression"], reflectances, exposure
                )
                matrices.append(matrix)
                residuals.append(residual)
        worst_residual = max(worst_residual, max(residuals))

        rows = []
        for theta, matrix in zip(thetas, matrices):
            body = ",\n".join(
                "                [" + ", ".join(f"{v: .6f}" for v in row) + "]" for row in matrix
            )
            rows.append(f"            # theta = {theta:g} deg\n            [\n{body},\n            ],")
        matrices_src = "\n".join(rows)

        chunks.append(
            f'    "{key}": {{\n'
            f'        "name": "{name}",\n'
            f'        "lambda0": {"None" if lam0 is None else f"{lam0:g}"},\n'
            f'        "diffusion": {diffusion:g},\n'
            f'        "matrices": np.array([\n{matrices_src}\n        ], dtype=np.float32),\n'
            f'    }},\n'
        )

    text = HEADER.format(
        thetas="/".join(f"{t:g}" for t in thetas),
        thetas_tuple=repr(tuple(float(t) for t in thetas)),
    ) + "".join(chunks) + "}\n"

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "effect_backends",
        "opf_presets_data.py",
    )
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text)

    print(textwrap.dedent(f"""
        wrote {out_path}
          presets        : {len(PRESET_SPECS)}
          theta points   : {thetas}
          worst RMS fit  : {worst_residual:.5f}  (linear ProPhoto RGB)
    """).strip())


if __name__ == "__main__":
    main()
