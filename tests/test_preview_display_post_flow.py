import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _old_zero_wrap(img, param, crop_editing=False):
    """旧 apply_zero_wrap の逐語コピー (np.ones + np.pad + 乗算)。"""
    import numpy as np
    import params
    import cores.core as core
    quad = param.get('_zero_wrap_content_quad')
    if crop_editing:
        if quad is not None:
            out_h, out_w = int(img.shape[0]), int(img.shape[1])
            mask = core.content_quad_mask(out_h, out_w, quad)
            content = int(np.count_nonzero(mask))
            zero_count = out_w * out_h - content
            img = img * mask[..., np.newaxis]
            return (img, zero_count)
    disp_info = params.get_disp_info(param)
    width = int((disp_info[2]) * disp_info[4])
    height = int((disp_info[3]) * disp_info[4])
    width, height = min(width, img.shape[1]), min(height, img.shape[0])
    wrap = np.ones((height, width), dtype=np.float32)
    out_w, out_h = int(img.shape[1]), int(img.shape[0])
    offset_x, offset_y = (out_w - wrap.shape[1]) // 2, (out_h - wrap.shape[0]) // 2
    zero_count = out_w * out_h - wrap.shape[1] * wrap.shape[0]
    wrap = np.pad(
        wrap,
        ((offset_y, out_h - wrap.shape[0] - offset_y), (offset_x, out_w - wrap.shape[1] - offset_x)),
        "constant", constant_values=0.0,
    )
    if not crop_editing:
        img = img * wrap[..., np.newaxis]
    return (img, zero_count)


def _old_display_and_hist(img, param, crop_editing, over, under, D):
    import numpy as np
    import cores.core as core
    d = core.apply_out_of_range_exposure(img, over, under)
    d, _ = _old_zero_wrap(d, param, crop_editing=crop_editing)
    d = np.clip(d, 0, 1)
    h, ex = _old_zero_wrap(img, param, crop_editing=crop_editing)
    if D > 1:
        h = np.ascontiguousarray(h[::D, ::D])
        ex = ex // (D * D)
    return d, h, ex


class DisplayPostFlowTest(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np  # noqa: F401
            import cores.core as core  # noqa: F401
            import params  # noqa: F401
            import preview_display_post  # noqa: F401
        except Exception as exc:
            self.skipTest(f"deps unavailable: {exc}")

    def _img(self, h, w, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        img = rng.uniform(-0.5, 2.0, (h, w, 3)).astype(np.float32)
        # 厳密な境界値も混ぜる
        img[0, 0] = 0.0
        img[0, 1] = 1.0
        img[1, 0] = [1.0, 1.0, 1.0]
        img[1, 1] = [0.001, 0.002, 0.001]
        return img

    def _param(self, orig, disp):
        import params
        p = {'original_img_size': orig}
        params.set_disp_info(p, disp)
        return p

    def _check(self, img, param, crop_editing, over, under, D):
        import numpy as np
        import preview_display_post as pdp
        before = img.copy()
        exp_d, exp_h, exp_ex = _old_display_and_hist(img, param, crop_editing, over, under, D)
        f = pdp.prepare_display_frame(img, param, crop_editing=crop_editing,
                                      overexposure=over, underexposure=under, hist_decimation=D)
        np.testing.assert_array_equal(f.img_draw, exp_d)
        np.testing.assert_array_equal(f.hist_src, exp_h)
        self.assertEqual(f.exclude_count, exp_ex)
        self.assertEqual(f.img_draw.dtype, np.float32)
        self.assertTrue(f.img_draw.flags['C_CONTIGUOUS'])
        self.assertTrue(f.hist_src.flags['C_CONTIGUOUS'])
        np.testing.assert_array_equal(img, before)  # 入力は不変

    def test_letterbox(self):
        side = 150
        img = self._img(side, side)
        param = self._param((6000, 4000), (0, 0, 6000, 4000, side / 6000))
        for D in (1, 2, 3, 4):
            for over in (False, True):
                for under in (False, True):
                    self._check(img, param, False, over, under, D)

    def test_odd_sizes(self):
        img = self._img(101, 77, seed=3)
        for disp in ((0, 0, 70, 51, 1.0), (0, 0, 60, 33, 1.0), (0, 0, 77, 40, 1.0)):
            param = self._param((101, 77), disp)
            for D in (2, 3, 4):
                self._check(img, param, False, True, True, D)
                self._check(img, param, False, False, False, D)

    def test_crop_editing_without_quad(self):
        img = self._img(60, 80, seed=4)
        param = self._param((80, 60), (0, 0, 80, 40, 1.0))
        for D in (1, 2, 3):
            self._check(img, param, True, False, False, D)
            self._check(img, param, True, True, True, D)

    def test_crop_editing_with_quad(self):
        import numpy as np
        import cores.core as core
        h, w = 150, 300
        matrix, size = core.rotation_canvas_matrix((h, w), 12.0)
        quad = core.content_quad_norm((h, w), matrix, size, "affine")
        param = self._param((300, 150), (0, 0, 300, 150, 1.0))
        param['_zero_wrap_content_quad'] = quad.tolist()
        img = self._img(size, size, seed=5) if size < 2000 else self._img(200, 200, seed=5)
        for D in (1, 2, 3, 4):
            self._check(img, param, True, True, False, D)
            self._check(img, param, True, False, False, D)

    def test_clip01_matches_np_clip(self):
        import numpy as np
        import preview_display_post as pdp
        img = self._img(40, 30, seed=7)
        img[2, 2] = [0.0, 1.0, -0.0]
        img[3, 3] = [2.0, -1.0, 0.5]
        np.testing.assert_array_equal(pdp.clip01(img), np.clip(img, 0, 1))
        self.assertIsNot(pdp.clip01(img), img)
        # 非連続
        nc = self._img(40, 60, seed=8)[:, ::2]
        self.assertFalse(nc.flags['C_CONTIGUOUS'])
        np.testing.assert_array_equal(pdp.clip01(nc), np.clip(nc, 0, 1))
        # float64 はフォールバックで float64 のまま
        d64 = img.astype(np.float64)
        out = pdp.clip01(d64)
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_array_equal(out, np.clip(d64, 0, 1))

    def test_histogram_decimation_policy(self):
        import os
        from unittest import mock
        import preview_display_post as pdp
        with mock.patch.dict(os.environ, {"PLATYPUS_DISPLAY_POST_FAST": "1"}):
            self.assertEqual(pdp.histogram_decimation(2, False), 2)
            self.assertEqual(pdp.histogram_decimation(2, True), 4)
        # キルスイッチ OFF ではドラッグ中も従来の間引きのまま
        with mock.patch.dict(os.environ, {"PLATYPUS_DISPLAY_POST_FAST": "0"}):
            self.assertEqual(pdp.histogram_decimation(2, True), 2)

    def test_kill_switch_reproduces_old_processing(self):
        # キルスイッチ OFF でも結果は旧処理と一致し、ON/OFF で表示画像が同じであること
        import os
        from unittest import mock
        import numpy as np
        import preview_display_post as pdp
        img = self._img(101, 77, seed=11)
        param = self._param((101, 77), (0, 0, 70, 51, 1.0))
        with mock.patch.dict(os.environ, {"PLATYPUS_DISPLAY_POST_FAST": "0"}):
            self._check(img, param, False, True, True, 2)
            off = pdp.prepare_display_frame(img, param, crop_editing=False,
                                            overexposure=False, underexposure=False, hist_decimation=2)
        with mock.patch.dict(os.environ, {"PLATYPUS_DISPLAY_POST_FAST": "1"}):
            on = pdp.prepare_display_frame(img, param, crop_editing=False,
                                           overexposure=False, underexposure=False, hist_decimation=2)
        np.testing.assert_array_equal(on.img_draw, off.img_draw)
        np.testing.assert_array_equal(on.hist_src, off.hist_src)
        self.assertEqual(on.exclude_count, off.exclude_count)

    def test_apply_zero_wrap_matches_old(self):
        import numpy as np
        import cores.core as core
        h, w = 150, 300
        matrix, size = core.rotation_canvas_matrix((h, w), 12.0)
        quad = core.content_quad_norm((h, w), matrix, size, "affine")
        pq = self._param((300, 150), (0, 0, 300, 150, 1.0))
        pq['_zero_wrap_content_quad'] = quad.tolist()
        cases = [
            (self._img(150, 150), self._param((6000, 4000), (0, 0, 6000, 4000, 150 / 6000)), False),
            (self._img(101, 77, seed=3), self._param((101, 77), (0, 0, 70, 51, 1.0)), False),
            (self._img(60, 80, seed=4), self._param((80, 60), (0, 0, 80, 40, 1.0)), True),
            (self._img(size, size, seed=5), pq, True),
        ]
        for img, param, crop in cases:
            exp, exp_n = _old_zero_wrap(img, param, crop)
            got, got_n = core.apply_zero_wrap(img, param, crop_editing=crop)
            np.testing.assert_array_equal(got, exp)
            self.assertEqual(got_n, exp_n)


if __name__ == "__main__":
    unittest.main()
