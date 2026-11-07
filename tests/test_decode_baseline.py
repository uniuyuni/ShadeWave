"""設計書 docs/decode-pv2-design.md §5.1 のゴールテスト。

「既存のデコード方式の出力が、タグ v0.11.13 で作った基準とビット単位で一致すること」を確かめる。

- CompareLogicTest: 照合の判定 (compare) が正しい結論を出すか。デコードしないので常に走る。
- DecodeBaselineTest: 実際に全画像をデコードして基準と比べる。10 分前後かかるので
  環境変数 SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ走る。
  基準は `pixi run decode-baseline --write` で作る。
"""
import json
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _decode_baseline_helper as H


def _variant(sha="aaa"):
    return {"dtype": "float32", "shape": [4, 6, 3], "sha256": sha,
            "stats": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0],
                      "mean": [0.5, 0.5, 0.5], "p999_maxch": 0.9},
            "threshold": 0.0, "color_matrix": None, "color_matrix_sha256": None}


def _state():
    return {
        "meta": {"libraw": {"sha": "libsha"}, "platform": {"machine": "arm64", "metal_support": True}},
        "images": [{"path": "X-T5/a.RAF", "category": "sky_clip", "raw_sha256": "rawsha",
                    "variants": {"pv1": _variant(), "rebuild_raw": _variant("bbb")}}],
    }


class CompareLogicTest(unittest.TestCase):
    def test_identical_is_ok(self):
        self.assertEqual(H.compare(_state(), _state()), [])

    def test_variant_hash_difference_is_reported(self):
        cur = _state()
        cur["images"][0]["variants"]["rebuild_raw"]["sha256"] = "ccc"
        cur["images"][0]["variants"]["rebuild_raw"]["stats"]["max"][0] = 2.0
        problems = H.compare(_state(), cur)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("rebuild_raw", problems[0])
        self.assertIn("X-T5/a.RAF", problems[0])
        self.assertIn("max", problems[0])

    def test_raw_change_skips_variant_problems(self):
        cur = _state()
        cur["images"][0]["raw_sha256"] = "other"
        cur["images"][0]["variants"]["pv1"]["sha256"] = "zzz"
        problems = H.compare(_state(), cur)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("テスト用 RAW の中身が変わった", problems[0])

    def test_missing_image_is_reported(self):
        cur = _state()
        cur["images"] = []
        problems = H.compare(_state(), cur)
        self.assertEqual(len(problems), 1)
        self.assertIn("見つからない", problems[0])

    def test_libraw_change_is_reported(self):
        cur = _state()
        cur["meta"]["libraw"]["sha"] = "newsha"
        problems = H.compare(_state(), cur)
        self.assertEqual(len(problems), 1)
        self.assertIn("LibRaw", problems[0])

    def test_different_machine_is_reported(self):
        base = _state()
        base["meta"]["platform"]["chip"] = "Apple M2 Max"
        cur = _state()
        cur["meta"]["platform"]["chip"] = "Apple M4"
        problems = H.compare(base, cur)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("chip", problems[0])

    def test_all_problems_are_reported_not_only_first(self):
        cur = _state()
        cur["images"][0]["variants"]["pv1"]["sha256"] = "x"
        cur["images"][0]["variants"]["rebuild_raw"]["sha256"] = "y"
        self.assertEqual(len(H.compare(_state(), cur)), 2)


@unittest.skipUnless(os.environ.get("SHADEWAVE_RUN_DECODE_BASELINE") == "1",
                     "重いので SHADEWAVE_RUN_DECODE_BASELINE=1 のときだけ実行する")
class DecodeBaselineTest(unittest.TestCase):
    def test_decode_matches_baseline_bit_for_bit(self):
        if not H.DEFAULT_BASELINE.is_file() or not H.DEFAULT_MANIFEST.is_file():
            self.skipTest("基準か画像一覧が無い。`pixi run decode-baseline --write` で作る")
        with open(H.DEFAULT_BASELINE, encoding="utf-8") as f:
            baseline = json.load(f)
        entries = [{"path": im["path"], "category": im.get("category")} for im in baseline["images"]]
        missing = set(H.missing_files(entries))
        entries = [e for e in entries if e["path"] not in missing]
        current = H.build_current(entries, H.DEFAULT_MANIFEST)
        problems = H.compare(baseline, current)
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
