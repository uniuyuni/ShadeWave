"""macOS .app のビルド引数に、AI 消去 (nagi_inpaint2) に必要なものが揃っているか。

ゴール: **ビルドした .app で AI 消去が動くこと。** .app でだけ起きる失敗は開発環境の
テストでは見えないので、ビルド引数そのもの (scripts/build_macos_app_pyinstaller._build_args)
を組み立てて検査する。

実際に起きた失敗 (2026-10-26): diffusers は import 時に requests 等のバージョンを
importlib.metadata で照合するが、PyInstaller が requests の dist-info を同梱しておらず、
.app でだけ「No package metadata was found for requests」で AI 消去が落ちた。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _build_args():
    import build_macos_app_pyinstaller as b
    return b._build_args(ROOT, "Shade Wave", "com.uniuyuni.platypus", None)


@unittest.skipUnless((ROOT / "external" / "nagi_inpaint2").is_dir(), "external/nagi_inpaint2 が無い")
class BuildAIEraseBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.args = _build_args()
        except (FileNotFoundError, ImportError) as e:   # radiance_codec 未ビルド、diffusers 無しなど、別の前提が無い環境
            raise unittest.SkipTest(f"ビルドの前提が揃っていない: {e}")
        cls.pairs = {(cls.args[i], cls.args[i + 1]) for i in range(len(cls.args) - 1)}

    def test_diffusers_が_import_時に照合する依存のメタデータを同梱する(self):
        from diffusers.dependency_versions_check import pkgs_to_check_at_runtime
        for pkg in pkgs_to_check_at_runtime:
            if pkg == "python":
                continue
            with self.subTest(pkg=pkg):
                self.assertIn(("--copy-metadata", pkg), self.pairs)

    def test_nagi_inpaint2_と_helper_が同梱される(self):
        self.assertIn(("--hidden-import", "helpers.nagi_inpaint2_helper"), self.pairs)
        self.assertIn(("--collect-all", "diffusers"), self.pairs)
        self.assertTrue(any(a.startswith("--paths=") and a.endswith("external/nagi_inpaint2")
                            for a in self.args))
        datas = [self.args[i + 1] for i, a in enumerate(self.args[:-1]) if a == "--add-data"]
        self.assertTrue(any(d.endswith(":external/nagi_inpaint2/nagi_inpaint2") for d in datas))
        self.assertTrue(any(d.endswith(":checkpoints/nagi_inpaint2") or "checkpoints/nagi_inpaint2" in d
                            for d in datas), "重み (checkpoints/nagi_inpaint2) が同梱されない")


if __name__ == "__main__":
    unittest.main()
