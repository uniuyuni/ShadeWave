"""白レベル/黒レベルが Lightroom の実測カーブに合っていることのゴール判定テスト。

tests/fixtures/lr_tone_measurements.npz は Lightroom で測った 28 枚のグレーパッチ
(18% 基準 -10〜+3.5EV)の応答で、Lightroom 自身のベースカーブを除いた
「入力 EV の移動量」(dev_<設定>)を持つ。値が NaN のパッチは Lightroom の出力が
黒に潰れた/白に飽和したもの(crushed_<設定> / saturated_<設定>)。

effect_backends/tone_reference.py の WHITE_* / BLACK_* 定数は、この測定に対して
EV -6〜+2 の有限パッチを最小二乗でフィットしたもの(黒の潰しは閾値も合わせる)。
白/黒は点ごとの大域カーブなので、ここでは均一グレーの横長ストリップで確かめる。
"""
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from effect_backends import tone_adapter

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "lr_tone_measurements.npz"
PATCH_PX = 64
TOL_EV = 0.10

SETTINGS = {
    "whitesp100": ("white_level", 100), "whitesp50": ("white_level", 50),
    "whitesm50": ("white_level", -50), "whitesm100": ("white_level", -100),
    "blacksp100": ("black_level", 100), "blacksp50": ("black_level", 50),
    "blacksm50": ("black_level", -50), "blacksm100": ("black_level", -100),
}


def _load():
    d = np.load(FIXTURE)
    return {k: d[k] for k in d.files}


def _strip(patch_ev):
    n = (0.18 * 2.0 ** patch_ev).astype(np.float32)
    row = np.repeat(n, PATCH_PX)
    img = np.repeat(row[None, :, None], 3, axis=2)
    img = np.repeat(img, 8, axis=0)
    return n, np.ascontiguousarray(img)


def _apply(d, key):
    n, img = _strip(d["patch_ev"])
    name, value = SETTINGS[key]
    out = tone_adapter.adjust_tone(img, white_point=float(d["chart_white_point"]), **{name: value})
    # 各パッチの中央の画素
    centers = np.arange(len(n)) * PATCH_PX + PATCH_PX // 2
    return n, out[4, centers, 0].astype(np.float64)


def _shift_ev(n, out):
    return np.log2(np.maximum(out, 1e-30) / n)


class ToneLightroomMatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _load()
        cls.max_err = {}

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.max_err.items():
            print(f"[LR match] {k:11s} max |ours - LR| = {v:.3f} EV")

    def test_matches_lightroom_in_measured_range(self):
        ev = self.d["patch_ev"]
        for key in SETTINGS:
            with self.subTest(setting=key):
                n, out = _apply(self.d, key)
                ours = _shift_ev(n, out)
                lr = self.d["dev_" + key]
                strict = np.isfinite(lr) & (ev >= -6) & (ev <= 2) & (np.abs(lr) <= 1.5)
                self.assertTrue(strict.any(), key)
                err = np.abs(ours - lr)[strict]
                self.__class__.max_err[key] = float(err.max())
                self.assertLessEqual(float(err.max()), TOL_EV,
                                     (key, dict(zip(ev[strict], np.round(err, 3)))))

    def test_crushed_patches_go_to_black(self):
        ev = self.d["patch_ev"]
        for key in SETTINGS:
            crushed = self.d["crushed_" + key]
            if not crushed.any():
                continue
            with self.subTest(setting=key):
                n, out = _apply(self.d, key)
                limit = float(ev[crushed].max()) - 0.5
                deep = ev <= limit
                self.assertTrue(deep.any(), key)
                self.assertLessEqual(float(out[deep].max()), 1e-4, (key, out[deep]))

    def test_strong_shifts_are_at_least_as_strong(self):
        ev = self.d["patch_ev"]
        for key in SETTINGS:
            lr = self.d["dev_" + key]
            big = np.isfinite(lr) & (lr < -1.5)
            if not big.any():
                continue
            with self.subTest(setting=key):
                n, out = _apply(self.d, key)
                ours = _shift_ev(n, out)
                self.assertLessEqual(float(ours[big].max()), -1.0, (key, ev[big], ours[big]))


if __name__ == "__main__":
    unittest.main()
