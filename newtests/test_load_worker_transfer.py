"""読み込みワーカーと UI の間の受け渡し (file_cache_system / imageset)。"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

import imageset

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_script(code):
    """code を別プロセスの __main__ として動かし、標準出力を返す。"""
    with tempfile.TemporaryDirectory() as tmp:
        script = pathlib.Path(tmp, "script.py")
        script.write_text(code)
        out = pathlib.Path(tmp, "out.txt")
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        with open(out, "w") as f:       # パイプにすると、残ったワーカーが閉じるまで戻らない
            subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, stdout=f,
                           stderr=subprocess.DEVNULL, timeout=900)     # 負荷が高いと import だけで数分かかる
        return out.read_text()


def transfer(img):
    obj = imageset.ImageSet()
    obj.img = img
    return imageset.file_to_imageset(*imageset.imageset_to_file(obj)).img


# memmap のまま扱う大きさ (32MB) を超える最小限の画像
SHAPE = (1700, 1700, 3)


def large_pixels():
    return np.random.default_rng(1).random(SHAPE, dtype=np.float32)


def worker_payload():
    """ワーカー側。_load_raw_full と同じく、受け渡しの配列に直接書いて渡す。"""
    file, array = imageset.new_transfer_array(SHAPE, np.float32)
    array[...] = large_pixels()
    obj = imageset.ImageSet()
    obj.img = array
    return imageset.imageset_to_file(obj, file)


class LargeImageTest(unittest.TestCase):
    def test_別プロセスが書いた画素を_memmap_で受け取る(self):
        with ProcessPoolExecutor(max_workers=1) as pool:
            got = imageset.file_to_imageset(*pool.submit(worker_payload).result()).img
        self.assertIsInstance(got, np.memmap)
        np.testing.assert_array_equal(got, large_pixels())     # ワーカーが終了した後も読める

    def test_一時ファイルには名前が無い(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, 'tempdir', tmp):
            file, array = imageset.new_transfer_array((4, 4, 3), np.float32)
            with file:
                self.assertEqual(os.listdir(tmp), [])

    def test_受け渡しの配列に直接書いた画像は書き写さない(self):
        obj = imageset.ImageSet()
        obj.file_path = 'a.raf'

        def process(raw, file_path, exif_data, param, allocate):
            obj.img = allocate((4, 4, 3), np.dtype(np.float32))
            obj.img[...] = 0.5
            return file_path, obj, exif_data, param

        with patch.object(obj, '_load_raw_process', process), \
             patch.object(imageset, 'new_transfer_array', wraps=imageset.new_transfer_array) as new, \
             patch.object(tempfile, 'TemporaryFile', wraps=tempfile.TemporaryFile) as temp:
            payload = obj._load_raw_full(None, 'a.raf', {}, {})[1]
        self.assertEqual((new.call_count, temp.call_count), (1, 1))
        np.testing.assert_array_equal(imageset.file_to_imageset(*payload).img, np.full((4, 4, 3), 0.5, np.float32))


class SmallImageTest(unittest.TestCase):
    def test_小さい画像は_memmap_にしない(self):
        img = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
        got = transfer(img)
        self.assertNotIsInstance(got, np.memmap)
        self.assertTrue(got.flags.owndata)
        np.testing.assert_array_equal(got, img)


class KilledParentTest(unittest.TestCase):
    def test_UIが強制終了されたら読み込みワーカーも終わる(self):
        out = run_script(
            "import os, signal\n"
            "from concurrent.futures import ProcessPoolExecutor\n"
            "import file_cache_system\n"
            "if __name__ == '__main__':\n"
            "    pool = ProcessPoolExecutor(max_workers=1, initializer=file_cache_system.exit_with_parent)\n"
            "    print(pool.submit(os.getpid).result(), flush=True)\n"
            "    os.kill(os.getpid(), signal.SIGKILL)\n"
        )
        pid = int(out.split()[-1])
        for _ in range(600):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)
        os.kill(pid, 9)
        self.fail(f"ワーカーが残っている: {pid}")


if __name__ == '__main__':
    unittest.main()
