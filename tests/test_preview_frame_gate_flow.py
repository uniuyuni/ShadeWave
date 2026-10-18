import dataclasses
import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import preview_frame_gate as gate


def make_key(**overrides):
    base = dict(
        imgset_id=1, file_path="a.jpg", current_tab="Ed", crop_view_key="crop",
        is_zoomed=False, zoom_ratio=1.0, click=(0, 0), texture_size=(384, 384),
        mask1_full_preview=False, mask2_on=False, view_epoch=0,
        disp_info=(0.0, 0.0, 800.0, 600.0, 0.5),
    )
    base.update(overrides)
    return gate.PreviewViewKey(**base)


def simulate_drag(show_stale, duration_ms=2000, event_interval=16, frame_ms=40):
    """main.py の draw_image ループの離散シミュレーション。
    空いたら最新 version を取得 → frame_ms 処理 → blit 判定。view は全フレーム同じ。"""
    events = list(range(0, duration_ms, event_interval))  # version v は events[v-1] ms に発行
    last_event_time = events[-1]
    last_version = len(events)
    view = make_key()
    displayed = []  # (time, version)
    last_displayed = None
    t = 0
    while True:
        latest = sum(1 for e in events if e <= t)
        if latest == 0:
            t = events[0]
            continue
        version = latest
        t += frame_ms
        current = sum(1 for e in events if e <= t)
        d = gate.decide_display(version, current, last_displayed, False, view, view,
                                show_stale_param_frames=show_stale)
        if d.display:
            displayed.append((t, version))
            last_displayed = version
        if version >= last_version:
            break
    return displayed, last_event_time, last_version


class PreviewFrameGateFlowTest(unittest.TestCase):
    def setUp(self):
        self.old_env = os.environ.get("PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES")

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES", None)
        else:
            os.environ["PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES"] = self.old_env

    def test_continuous_drag_keeps_updating_image(self):
        displayed, last_event_time, last_version = simulate_drag(show_stale=True)
        during = [d for d in displayed if d[0] < last_event_time]
        self.assertGreaterEqual(len(during), 30)
        times = [d[0] for d in displayed]
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertLessEqual(max(gaps), 2 * 40)
        self.assertEqual(displayed[-1][1], last_version)

        # 旧挙動(不具合の再現): ドラッグ中は全フレームが捨てられ 0 枚
        displayed_old, last_event_time, _ = simulate_drag(show_stale=False)
        during_old = [d for d in displayed_old if d[0] < last_event_time]
        self.assertEqual(len(during_old), 0)

    def test_stale_frame_rejected_when_view_changed(self):
        base = make_key()
        changed = {
            "imgset_id": 2, "file_path": "b.jpg", "current_tab": "Ge", "crop_view_key": "full",
            "is_zoomed": True, "zoom_ratio": 2.0, "click": (5, 5), "texture_size": (512, 512),
            "mask1_full_preview": True, "mask2_on": True, "view_epoch": 1,
            "disp_info": (10.0, 0.0, 800.0, 600.0, 0.5),
        }
        d = gate.decide_display(5, 6, None, False, base, dataclasses.replace(base), show_stale_param_frames=True)
        self.assertTrue(d.display)
        for name, value in changed.items():
            with self.subTest(field=name):
                cur = dataclasses.replace(base, **{name: value})
                stale = gate.decide_display(5, 6, None, False, base, cur, show_stale_param_frames=True)
                self.assertFalse(stale.display)
                latest = gate.decide_display(6, 6, None, False, base, cur, show_stale_param_frames=True)
                self.assertTrue(latest.display)

    def test_older_frame_never_overwrites_newer_display(self):
        self.assertFalse(gate.decide_display(9, 12, 10, True, None, None).display)
        self.assertFalse(gate.decide_display(9, 9, 10, False, None, None).display)
        self.assertTrue(gate.decide_display(10, 12, 10, True, None, None).display)

    def test_frame_changed_view_during_render_is_not_shown_stale(self):
        start = make_key()
        end_zoom = dataclasses.replace(start, is_zoomed=True)
        frame_view = gate.frame_view_key(start, end_zoom)
        self.assertIsNone(frame_view)
        self.assertFalse(gate.decide_display(5, 6, None, False, frame_view, end_zoom,
                                             show_stale_param_frames=True).display)

        end_disp = dataclasses.replace(start, disp_info=(1.0, 2.0, 700.0, 500.0, 0.5))
        frame_view = gate.frame_view_key(start, end_disp)
        self.assertEqual(frame_view.disp_info, end_disp.disp_info)
        self.assertTrue(gate.decide_display(5, 6, None, False, frame_view, end_disp,
                                            show_stale_param_frames=True).display)
        # 現在の disp_info が end と違うなら表示不可
        self.assertFalse(gate.decide_display(5, 6, None, False, frame_view, start,
                                             show_stale_param_frames=True).display)

    def test_kill_switch_env(self):
        view = make_key()
        os.environ["PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES"] = "0"
        self.assertFalse(gate.decide_display(5, 6, None, False, view, view).display)
        os.environ["PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES"] = "1"
        self.assertTrue(gate.decide_display(5, 6, None, False, view, view).display)


if __name__ == "__main__":
    unittest.main()
