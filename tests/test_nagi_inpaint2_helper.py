"""AI 消去エンジン (helpers/nagi_inpaint2_helper.py) の検査。

ゴール地点で「こうなっていれば OK」を判定する:

  - **external/nagi_inpaint2 から import している** (v1 や開発機の別パスを見ていない)
  - **重みは checkpoints/nagi_inpaint2 だけを見る**。足りなければ、読込みの前に
    不足ファイル名と取得方法を載せたエラーを出す (無言で何もしない、にならない)
  - **モデルの読込みは 1 回だけ** (2 回目の setup は同じものを返す)
  - **契約**: 同じ配列を返す / マスク外がビット一致 / 担当外の箇所を変えない /
    1.0 を超える HDR 値を潰さない

本物のモデル (常駐 7GB) は読まない。除去コアを偽物に差し替えて構造の性質だけを見る
(品質は nagi_inpaint2 側の盲検評価で測っている)。
"""
from __future__ import annotations

import importlib
import os
import sys
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXTERNAL = ROOT / "external" / "nagi_inpaint2"


@unittest.skipUnless((EXTERNAL / "nagi_inpaint2").is_dir(), "external/nagi_inpaint2 が無い (setup.sh 未実行)")
class NagiInpaint2HelperTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("NAGI_INPAINT2_MODELS", None)
        import helpers.nagi_inpaint2_helper as h
        self.h = importlib.reload(h)
        self.h._pipe = None

    def tearDown(self):
        self.h._pipe = None
        self._env.stop()

    # --- 取得元と重みの場所 ------------------------------------------------
    def test_external_の_nagi_inpaint2_を使っている(self):
        import nagi_inpaint2
        self.assertEqual(Path(nagi_inpaint2.__file__).resolve().parent,
                         (EXTERNAL / "nagi_inpaint2").resolve())

    def test_重みは_checkpoints_nagi_inpaint2_を見る(self):
        self.assertEqual(Path(self.h.WEIGHTS_DIR), ROOT / "checkpoints" / "nagi_inpaint2")
        from nagi_inpaint2 import paths
        self.assertEqual(Path(paths.resolve("models/yoeo/yoeo.pth")),
                         ROOT / "checkpoints" / "nagi_inpaint2" / "yoeo" / "yoeo.pth")

    def test_重みが足りなければ読込み前に分かるエラー(self):
        with mock.patch.object(self.h, "WEIGHTS_DIR", str(ROOT / "tests" / "_no_such_weights")), \
             mock.patch.object(self.h._api, "setup") as api_setup:
            with self.assertRaises(self.h.NagiInpaint2WeightsMissing) as cm:
                self.h.setup()
        api_setup.assert_not_called()                       # 7GB を読みに行っていない
        msg = str(cm.exception)
        self.assertIn(f"{len(self.h._assets.ASSETS)}/{len(self.h._assets.ASSETS)} 件不足", msg)
        self.assertIn("big-lama.pt", msg)                   # どれが足りないかが分かる
        self.assertIn("nagi_inpaint2.fetch", msg)           # どうすれば直るかが分かる

    def test_読込みは1回だけ(self):
        with mock.patch.object(self.h, "_check_weights"), \
             mock.patch.object(self.h._api, "setup",
                               return_value=(mock.Mock(cores=("lama", "yoeo")), "cpu")) as api_setup:
            a = self.h.setup()
            b = self.h.setup()
        self.assertIs(a, b)
        self.assertEqual(api_setup.call_count, 1)

    # --- 契約 ---------------------------------------------------------------
    def _stub_client(self):
        from nagi_inpaint2 import pipeline as P

        class Stub:
            def __init__(self, seed):
                self.rng = np.random.default_rng(seed)

            def __call__(self, sub, sm):            # 穴の外も塗る (合成側が守っていなければ落ちる)
                return self.rng.random(sub.shape, dtype=np.float32)

        with mock.patch.object(P, "build_remover",
                               lambda name, device="mps", **kw: Stub(zlib.crc32(name.encode()))):
            pipe = P.MultiInpainter(cores=("lama", "yoeo"), device="cpu", poisson=False)
        return (pipe, "cpu")

    def _hdr(self, h, w):
        y = np.linspace(0.05, 1.6, h, dtype=np.float32)[:, None, None]   # 1.0 を超えるリニア値
        return np.ascontiguousarray(np.broadcast_to(y, (h, w, 3)).copy())

    def test_契約_同じ配列を返しマスク外とHDRを保つ(self):
        client = self._stub_client()
        img = self._hdr(1200, 1600)
        before = img.copy()
        mask = np.zeros(img.shape[:2], np.float32)
        mask[500:620, 700:780] = 1.0
        out = self.h.predict_helper(client, img, mask, (700, 500, 80, 120))
        self.assertIs(out, img)
        outside = mask <= 0.5
        self.assertTrue((out[outside] == before[outside]).all(), "マスク外が変わった")
        self.assertGreater(float(before[outside].max()), 1.0)
        self.assertEqual(float(out[outside].max()), float(before[outside].max()), "HDR が潰れた")
        self.assertFalse(np.allclose(out[~outside], before[~outside]), "穴が埋まっていない")

    def test_InpaintEffect_の呼び方で担当外の箇所を巻き込まない(self):
        """make_diff と同じく全体マスクを渡して箇所ごとに呼んだとき、1 回目が 2 箇所目を変えない。"""
        client = self._stub_client()
        img = self._hdr(1000, 1000)
        mask = np.zeros(img.shape[:2], np.float32)
        mask[400:460, 400:440] = 1.0          # 1 箇所目
        mask[400:460, 520:560] = 1.0          # 同じクロップに入る 2 箇所目
        before = img.copy()
        self.h.predict_helper(client, img, mask, (400, 400, 40, 60))
        second = np.zeros(img.shape[:2], bool)
        second[400:460, 520:560] = True
        self.assertTrue((img[second] == before[second]).all())


if __name__ == "__main__":
    unittest.main()
