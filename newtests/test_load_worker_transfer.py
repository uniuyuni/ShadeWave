"""読み込みワーカーと UI の間の受け渡し (file_cache_system / imageset)。"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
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


class SmallImageTest(unittest.TestCase):
    def test_小さい画像は_memmap_にしない(self):
        img = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
        got = transfer(img)
        self.assertNotIsInstance(got, np.memmap)
        self.assertTrue(got.flags.owndata)
        np.testing.assert_array_equal(got, img)


class MemmapImageTest(unittest.TestCase):
    def test_大きい画像は_memmap_で受け取り_一時ファイルは残さない(self):
        obj = imageset.ImageSet()
        obj.img = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
        payload = imageset.imageset_to_file(obj)
        path = payload[1]
        with patch.object(imageset, "MEMMAP_MIN_BYTES", 0):
            got = imageset.file_to_imageset(*payload).img
        self.assertIsInstance(got, np.memmap)
        self.assertFalse(os.path.exists(path))
        np.testing.assert_array_equal(got, obj.img)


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
