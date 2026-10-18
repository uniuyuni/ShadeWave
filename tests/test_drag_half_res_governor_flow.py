import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import preview_frame_gate as gate


def run_drag(gov, frame_ms_list, eligible=True):
    """ドラッグ1回分: 各フレームで should→(処理時間)→observe を回し、half使用履歴を返す。"""
    used = []
    for ms in frame_ms_list:
        half = gov.should_use_half_res(eligible)
        used.append(half)
        gov.observe(eligible, half, ms)
    return used


class DragHalfResGovernorFlowTest(unittest.TestCase):
    def make(self):
        return gate.DragHalfResGovernor(lambda: 33.0)

    def test_heavy_drag_switches_to_half_res_and_stays(self):
        gov = self.make()
        gov.begin_drag()
        used = run_drag(gov, [120.0, 10.0, 10.0, 5.0, 5.0])
        self.assertEqual(used, [False, True, True, True, True])

    def test_light_drag_stays_full_res(self):
        gov = self.make()
        gov.begin_drag()
        self.assertEqual(run_drag(gov, [5.0] * 20), [False] * 20)

    def test_new_drag_starts_from_full_res(self):
        gov = self.make()
        gov.begin_drag()
        run_drag(gov, [120.0, 10.0])
        gov.end_drag()
        gov.begin_drag()
        self.assertEqual(run_drag(gov, [5.0, 5.0]), [False, False])

    def test_ineligible_frames_never_half_res(self):
        gov = self.make()
        gov.begin_drag()
        self.assertEqual(run_drag(gov, [500.0] * 5, eligible=False), [False] * 5)
        self.assertFalse(gov.engaged)
        # 後から eligible になっても、不適格フレームの遅さは持ち越さない
        self.assertFalse(gov.should_use_half_res(True))

    def test_budget_zero_means_always_half_res(self):
        gov = gate.DragHalfResGovernor(lambda: 0.0)
        gov.begin_drag()
        self.assertEqual(run_drag(gov, [1.0, 1.0, 1.0]), [True, True, True])

    def test_budget_from_env(self):
        old = os.environ.get("PLATYPUS_DRAG_HALF_RES_BUDGET_MS")
        try:
            os.environ["PLATYPUS_DRAG_HALF_RES_BUDGET_MS"] = "0"
            gov = gate.DragHalfResGovernor()
            gov.begin_drag()
            self.assertTrue(gov.should_use_half_res(True))
            os.environ["PLATYPUS_DRAG_HALF_RES_BUDGET_MS"] = "abc"
            self.assertEqual(gate.drag_half_res_budget_ms(), gate.DEFAULT_DRAG_HALF_RES_BUDGET_MS)
            gov = gate.DragHalfResGovernor()
            gov.begin_drag()
            self.assertFalse(gov.should_use_half_res(True))
            del os.environ["PLATYPUS_DRAG_HALF_RES_BUDGET_MS"]
            self.assertEqual(gate.drag_half_res_budget_ms(), 33.0)
        finally:
            if old is None:
                os.environ.pop("PLATYPUS_DRAG_HALF_RES_BUDGET_MS", None)
            else:
                os.environ["PLATYPUS_DRAG_HALF_RES_BUDGET_MS"] = old


if __name__ == "__main__":
    unittest.main()
