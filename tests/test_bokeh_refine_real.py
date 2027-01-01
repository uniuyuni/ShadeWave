"""玉ボケ補正の実写 4 枚の回帰。1 枚 1〜7 分かかる。ResearchData に入力が無ければ skip する。

test-full では、このテストが使うコード・入力・環境が前回の合格から変わったときだけ実行する
(tests/test_tiers.json の reuse_by_file)。
"""
import hashlib
import os
import time
import unittest

import numpy as np

from cores import bokeh_refine as br

# ====================================================================== 実写 4 枚の回帰（ユーザーが確かめた見た目を固定する）
REAL_DIR = os.path.expanduser("~/ResearchData/bokeh-rings-20261112/out")
# Texture 100、trust='auto'（refine_bokeh の既定）の出力の sha256 と件数（Prototype の flow と一致を確認済み）。
# 2026-12-16 更新：筋の保護が玉の中心まわりの円に沿う線（年輪）を筋としなくなった（protect._concentric、ユーザー判断）ため sha256 が変わった。件数は同じ
# 2027-01-01 更新：縁の輪の補正 (a5a39c5、3.25.1、ユーザーが採用) で _IGP0136-2 と _IGP0267 の sha256 が変わった。件数は 4 枚とも同じ。
# この変更だけを戻すと、2 枚とも前の sha256 に一致する
# 2027-01-02 更新：3.27.1（玉の外を変えない、丸い文字を玉と間違えない）と 3.27.2（筋の保護が玉の核や縁を筋と間違えない）で 4 枚とも変わった。
# 見た目はユーザーが確認済み。件数は _IMG2338 だけ変わり、葉の上の白い点（半径 8.5 px）を玉としなくなった（keep 1 → 0、gate1 7 → 8）
# 2027-01-02 更新：3.27.3（隣の玉に隠れた玉の補正で、三日月の形の縁ができるときは補正しない）で _IGP0136-2 と _IGP0267 が変わった。
# 見た目はユーザーが確認済み。補正をやめた玉は 5 個と 2 個で、そのうち 4 個と 2 個は輪型の補正に移った（keep と ring_done）
REAL_EXPECTED = {
    "_IGP0164": ("69eeaafcdfff8b437c2119695a80b7cf3ae24e805a9a57b84858469197db9f0c", dict(keep=0, veto=62, gate1=352, ring_done=1)),
    "_IMG2338": ("201bc920b22340ab96aa14e176d1b59bd678751c2265fac29ee3d233e01660a7", dict(keep=0, veto=2, gate1=8, ring_done=26)),
    "_IGP0136-2": ("e2115c70c3368f6d28d4505b18504ff58ff8f102fa7630db2396ac645251b538", dict(keep=1559, veto=29, gate1=108, ring_done=461)),
    "_IGP0267": ("3936ce584f20380bb1c4706391cf4199d4a6cf567e198b3a0fd70a55b9668a0c", dict(keep=1462, veto=17, gate1=119, ring_done=327)),
}


class RealImageRegressionTest(unittest.TestCase):
    def test_real_images(self):
        for tag, (sha, counts) in REAL_EXPECTED.items():
            path = os.path.join(REAL_DIR, f"{tag}_lin.npy")
            with self.subTest(tag=tag):
                if not os.path.exists(path):
                    self.skipTest(f"入力が無い: {path}")
                img = np.ascontiguousarray(np.load(path), dtype=np.float32)
                br.clear_cache()
                t0 = time.perf_counter()
                out, ana = br.refine_bokeh(img, 100.0, return_analysis=True)
                got = hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()
                print(f"[bokeh] REAL tag={tag} sec={time.perf_counter() - t0:.1f}", flush=True)
                self.assertEqual({k: ana.rep.get(k) for k in counts}, counts)
                self.assertEqual(got, sha)
                br.clear_cache()


if __name__ == "__main__":
    unittest.main()
