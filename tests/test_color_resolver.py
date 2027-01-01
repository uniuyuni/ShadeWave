import sys
import unittest
from unittest import mock

with mock.patch.dict(sys.modules, {"llama_cpp": None}):     # 言語モデルの部品が無くても読み込めること
    sys.modules.pop("cores.color_resolver", None)
    from cores import color_resolver


class ColorResolverTest(unittest.TestCase):
    def test_dictionary_names_modifiers_and_mixes(self):
        # 値は言語モデルを外す前 (3.25.2) の出力
        for text, rgb in {
            "桜色": (242, 230, 230),
            "小豆色": (150, 81, 77),
            "翡翠色": (56, 180, 139),
            "マリンブルー": (7, 106, 136),
            "とても明るいオレンジ": (242, 128, 12),
            "やや暗いグレイッシュな青": (42, 139, 184),
            "くすんだグレー": (124, 118, 118),
            "青10%、赤20%、緑30%を混ぜた色": (108, 114, 109),
            "抹茶と桜色の中間": (225, 220, 175),
        }.items():
            with self.subTest(text=text):
                self.assertEqual(rgb, color_resolver.resolve_color(text))

    def test_unknown_words_return_none(self):
        self.assertFalse(any(k and k in "zzqx" for k in color_resolver.UNIFIED_DB))
        self.assertIsNone(color_resolver.resolve_color("zzqx"))


if __name__ == "__main__":
    unittest.main()
