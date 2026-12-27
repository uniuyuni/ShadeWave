"""読み込みワーカーと UI の間の受け渡し (file_cache_system / imageset)。"""
import errno
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import numpy as np

import file_cache_system
import imageset
from enums import LoadStage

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


class TransferFailureTest(unittest.TestCase):
    def test_一時ファイルに書けないときは共有メモリで渡す(self):
        obj = imageset.ImageSet()
        obj.img = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)

        def disk_full(fd, mode):
            os.close(fd)
            raise OSError(errno.ENOSPC, "disk full")

        # 書き込みがエラーになる場合と、黙って途中で切れる場合
        for failure in (patch.object(imageset.os, "fdopen", side_effect=disk_full),
                        patch.object(imageset.os.path, "getsize", return_value=0)):
            with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, "tempdir", tmp):
                with failure, self.assertLogs(level="ERROR"):
                    payload = imageset.imageset_to_file(obj)
                self.assertEqual([], os.listdir(tmp))       # 書きかけは残さない
                got = imageset.file_to_imageset(*payload)
            self.assertTrue(got.keep_in_memory)
            np.testing.assert_array_equal(got.img, obj.img)

    def test_受け渡しの失敗は_UI_に知らせる(self):
        failed = Future()
        failed.set_exception(OSError(errno.ENOSPC, "disk full"))
        executor = MagicMock()
        executor.submit.return_value = failed
        imgset = MagicMock()
        imgset.preload.return_value = [MagicMock(), MagicMock()]     # プレビューとフルデコード
        preview = imageset.ImageSet()
        imgset.preview.return_value = ("a.raf", preview, {}, {}, LoadStage.FIRST_PAINTABLE)
        imgset.preload.return_value[0].worker = "preview"
        shared = {"cache": {}, "preload_registry": {}, "active_processes": {"a.raf": 0.0},
                  "executor": executor, "cache_lock": threading.Lock()}
        calls = []
        callbacks = {"a.raf": lambda path, got, *rest: calls.append((got.img, rest[-1]))}
        with self.assertLogs(level="ERROR"):
            file_cache_system._load_file_thread(shared, "a.raf", {}, {}, imgset, callbacks)
        self.assertEqual((None, LoadStage.FULL_DECODE), calls[-1])
        self.assertEqual(2, len(calls))
        self.assertEqual({}, shared["active_processes"])


class StaleTransferFileTest(unittest.TestCase):
    def test_持ち主のいない受け渡しファイルだけ消す(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        removed = [f"shadewave-img-{dead.pid}-abcd1234.raw", "shadewave-img-old_0000.raw"]
        kept = [f"shadewave-img-{os.getpid()}-abcd1234.raw",    # 生きているプロセスのもの
                "shadewave-img-new_0000.raw",                   # PID が無く、新しい
                "shadewave-img-notours.raw", "other-old_0000.raw"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, "tempdir", tmp):
            for name in removed + kept:
                pathlib.Path(tmp, name).touch()
            for name in removed[1:] + kept[2:]:
                os.utime(os.path.join(tmp, name), (0, 0))
            imageset.remove_stale_transfer_files()
            self.assertEqual(sorted(kept), sorted(os.listdir(tmp)))
            # 実際に作る名前も持ち主が分かる形
            obj = imageset.ImageSet()
            obj.img = np.zeros((2, 2, 3), np.float32)
            path = imageset.imageset_to_file(obj)[1]
            self.assertRegex(os.path.basename(path), imageset._TRANSFER_NAME_RE)
            self.assertIn(f"-{os.getpid()}-", path)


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
