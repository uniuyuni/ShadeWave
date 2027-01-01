from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


def read_text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class LicenseNoticeFlowTest(unittest.TestCase):
    def test_project_license_and_notices_exist(self):
        license_text = read_text("LICENSE")
        notices = read_text("THIRD_PARTY_NOTICES.md")
        app_distribution_notices = read_text("APP_NOTICES.md")

        self.assertIn("GNU GENERAL PUBLIC LICENSE", license_text)
        self.assertIn("Version 3", license_text)
        for required in ("RawTherapee", "Adobe DNG SDK", "Colour Science", "LibRaw", "Lensfun", "lensfunpy"):
            self.assertIn(required, notices)
        self.assertIn("GPL-3.0-or-later", app_distribution_notices)
        self.assertIn("THIRD_PARTY_NOTICES.md", app_distribution_notices)
        self.assertIn("licenses/DNG_SDK_LICENSE.txt", app_distribution_notices)
        self.assertIn("lensfunpy", app_distribution_notices)

    def test_lensfun_notice_declares_wrapper_and_native_library_terms(self):
        notices = read_text("THIRD_PARTY_NOTICES.md")
        readme = read_text("README.md")
        readme_ja = read_text("README_JA.md")

        self.assertIn("lensfunpy", notices)
        self.assertIn("MIT License", notices)
        self.assertIn("Lensfun", notices)
        self.assertIn("LGPL-3.0-or-later", notices)
        self.assertIn("https://github.com/letmaik/lensfunpy", notices)
        self.assertIn("https://github.com/lensfun/lensfun", notices)
        self.assertIn("Lensfun/lensfunpy", readme)
        self.assertIn("Lensfun/lensfunpy", readme_ja)

    def test_libraw_enhanced_declares_gpl_3_or_later(self):
        pyproject = read_text("external/libraw_enhanced/pyproject.toml")
        readme = read_text("external/libraw_enhanced/README.md")

        self.assertIn('license = {text = "GPL-3.0-or-later"}', pyproject)
        self.assertIn("GPL-3.0-or-later", readme)

    def test_ported_sources_keep_license_attribution(self):
        ported_sources = [
            "external/libraw_enhanced/core/cpu_accelerator.cpp",
            "external/libraw_enhanced/core/metal/demosaic_bayer_amaze.metal",
            "external/libraw_enhanced/core/metal/demosaic_xtrans_1pass.metal",
            "external/libraw_enhanced/core/metal/demosaic_xtrans_3pass.metal",
        ]

        for source in ported_sources:
            text = read_text(source)
            self.assertIn("GPL-3.0", text)
            self.assertIn("RawTherapee", text)

    def test_dng_and_colour_derived_sources_keep_attribution(self):
        dng_license = read_text("licenses/DNG_SDK_LICENSE.txt")

        self.assertIn("Adobe DNG SDK", read_text("cores/dng_temperature.py"))
        self.assertIn("DNG SDK License Agreement", dng_license)
        self.assertIn("BSD-3-Clause", read_text("effect_backends/colour_functions_reference.py"))
        self.assertIn("BSD-3-Clause", read_text("effect_backends/colour_functions_cpu.c"))
        self.assertIn("BSD-3-Clause", read_text("effect_backends/colour_functions_capi.h"))
        self.assertIn("BSD-3-Clause", read_text("effect_backends/colour_functions_pybind.cpp"))


class NonCommercialNoticeTest(unittest.TestCase):
    """ライセンス監査 (2026-10) の結論を、**実際のコードと突き合わせて**守る。

    NOTICES の記述は「コードが今こうなっている」ことを前提にしている。
    コード側が変わって前提が崩れたら、ここが落ちて NOTICES の見直しを促す。
    """

    def setUp(self):
        self.notices = read_text("THIRD_PARTY_NOTICES.md")
        i = self.notices.index("## Non-Commercial Components (Summary)")
        self.summary = self.notices[i:self.notices.index("\n## ", i + 1)]

    def test_使われている非商用の重みが一覧に全部載っている(self):
        facer = read_text("helpers/facer_helper.py")
        # facer が LaPa 学習の顔パーツ分割を使う限り、LaPa は非商用一覧に要る
        if "lapa" in facer:
            self.assertIn("LaPa", self.summary)
        # RetinaFace (WIDER FACE 学習) を使う限り、WIDER FACE も要る
        if "mobilenet0.25" in facer:
            self.assertIn("WIDER FACE", self.summary)
        if (ROOT / "helpers/nagi_denoise_helper.py").exists():
            self.assertIn("nagi_denoise", self.summary)
            self.assertIn("CC BY-NC 4.0", self.summary)

    def test_depth_pro_は商用可の配布経路から読んでいる(self):
        """HF 版 (apple/DepthPro) は apple-amlr = 研究目的のみ。
        CDN 版を読んでいる前提で「非商用ではない」と書いているので、
        読み込み元が HF に変わったら NOTICES を直す必要がある。"""
        helper = read_text("helpers/depth_pro_helper.py")
        self.assertIn('"depth_pro", "checkpoints", "depth_pro.pt"', helper)
        self.assertNotIn("apple/DepthPro", helper)
        self.assertIn("apple-amlr", self.notices)

    def test_gfpgan_はアプリから有効化されていない(self):
        """GFPGAN は NVIDIA の非商用コードと CC BY-NC-SA 由来コードを含む。
        「アプリは有効化していない」と書いているので、有効化されたら落とす。"""
        offenders = []
        skip = (".pixi", ".claude", ".git", "build", "dist", "external", "tests")
        paths = [p for top in ROOT.iterdir() if top.name not in skip
                 for p in (top.rglob("*.py") if top.is_dir() else [top] if top.suffix == ".py" else [])]
        self.assertGreater(len(paths), 100)
        for path in paths:
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="ignore")
            # `__main__` のデモは対象外 (引用符は ' でも " でもよい)
            m = re.search(r"^if __name__ == ['\"]__main__['\"]", text, re.M)
            body = text if m is None else text[:m.start()]
            if "face_enhance=True" in body.replace(" ", ""):
                offenders.append(rel)
        self.assertEqual(offenders, [], "GFPGAN を有効化している。NOTICES の非商用一覧へ追加すること")

    def test_nagi_inpaint2_の構成部品が記載されている(self):
        if (ROOT / "helpers/nagi_inpaint2_helper.py").exists():
            self.assertIn("helpers/nagi_inpaint2_helper.py", self.notices)
            for name in ("YOEO", "CreativeML OpenRAIL-M", "Apache-2.0", "checkpoints/nagi_inpaint2"):
                self.assertIn(name, self.notices)

    def test_重みを同梱するビルドなら_NOTICES_もそう書いている(self):
        """**同梱しない、と書いていたのに実際は同梱していた** (2026-10-26 に発見)。
        ビルドスクリプトが checkpoints/ を .app に入れる限り、NOTICES はそれを明記すること。"""
        build = read_text("scripts/build_macos_app_pyinstaller.py")
        if 'root / "checkpoints", "checkpoints"' in build:
            self.assertNotIn("**not bundled**", self.notices)
            self.assertIn("copies the whole `checkpoints/`", self.notices)

    def test_消した_helper_を参照していない(self):
        for gone in ("ri_helper.py", "ri2_helper.py", "sdxl_helper.py",
                     "runware_object_eraser_helper.py"):
            self.assertFalse((ROOT / "helpers" / gone).exists(), gone)
            self.assertNotIn(f"helpers/{gone}", self.notices, gone)
