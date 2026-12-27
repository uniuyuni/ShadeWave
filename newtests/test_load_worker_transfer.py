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
from enums import ImageFidelity, LoadStage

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
                done = Future()
                done.set_result(("a.raf", payload, {}, {}, LoadStage.FULL_DECODE))
                calls = []
                with patch.object(imageset, "MEMMAP_MIN_BYTES", 0):     # 大きい画像と同じ扱い
                    file_cache_system._task_callback(
                        {"a.raf": lambda path, got, *rest: calls.append(got)},
                        {"cache": {}, "cache_lock": threading.Lock()}, done)
            self.assertNotIsInstance(calls[0].img, np.memmap)
            np.testing.assert_array_equal(calls[0].img, obj.img)

    def load_thread(self, *futures, callbacks, shared=None, fidelity=ImageFidelity.FULL):
        """プレビューの後に futures のフルデコードが続く読み込みスレッドを動かす。"""
        executor = MagicMock()
        executor.submit.side_effect = futures
        imgset = MagicMock()
        imgset.preload.return_value = [MagicMock(worker="preview")] + [MagicMock()] * len(futures)
        preview = imageset.ImageSet()
        preview.fidelity = fidelity
        preview.img = np.zeros((2, 2, 3), np.float32)
        imgset.preview.return_value = ("a.raf", preview, {}, {}, LoadStage.FIRST_PAINTABLE)
        if shared is None:
            shared = {"cache": {}, "preload_registry": {}, "active_processes": {}, "cache_lock": threading.Lock()}
        shared["executor"] = executor
        shared["active_processes"]["a.raf"] = 0.0
        with self.assertLogs(level="ERROR"):
            file_cache_system._load_file_thread(shared, "a.raf", {}, {}, imgset, callbacks)
        self.assertEqual({}, shared["active_processes"])

    def test_受け渡しの失敗は_UI_に知らせる(self):
        worker_error = Future()
        worker_error.set_exception(OSError(errno.ENOSPC, "disk full"))
        missing = Future()      # 受け取れない (共有メモリが無い)
        payload = ("a.raf", "shadewave-no-such-shm", (2, 2, 3), np.float32, "full", None)
        missing.set_result(("a.raf", payload, {}, {}, LoadStage.FULL_DECODE))
        for failed in (worker_error, missing):
            calls = []
            callbacks = {"a.raf": lambda path, got, *rest: calls.append((got.img, rest[-1]))}
            self.load_thread(failed, callbacks=callbacks)
            self.assertEqual(2, len(calls))     # プレビューと失敗の通知
            self.assertEqual((None, LoadStage.FULL_DECODE), calls[-1])

    def test_フルデコードに失敗したらプレビューを捨てて_次の選択で読み直す(self):
        with patch.dict(os.environ, {"PLATYPUS_FORCE_THREAD_LOAD_POOL": "1"}):
            fcs = file_cache_system.FileCacheSystem()
        for fidelity, reload in ((ImageFidelity.PREVIEW, True), (ImageFidelity.FULL, False)):
            with self.subTest(fidelity=fidelity):
                fcs.cache.clear()
                failed = Future()
                failed.set_exception(RuntimeError("decode"))
                self.load_thread(failed, callbacks={}, shared=fcs.shared_resources, fidelity=fidelity)
                with patch.object(fcs, "_start_loading_thread") as start:
                    fcs.register_for_preload("a.raf", {}, None, True)
                    fcs.get_file("a.raf")
                self.assertEqual(reload, start.called)

    def test_捨てたプレビューの履歴は次の読み込みに引き継ぐ(self):
        with patch.dict(os.environ, {"PLATYPUS_FORCE_THREAD_LOAD_POOL": "1"}):
            fcs = file_cache_system.FileCacheSystem()
        history, got = object(), []

        def preview_shown(path, imgset, exif, param, current_history, stage):
            if imgset.img is None:      # 失敗の通知
                return
            got.append(current_history)
            fcs.set_history(path, history)      # UI が履歴を作ってキャッシュに持たせる

        for _ in range(2):
            failed = Future()
            failed.set_exception(RuntimeError("decode"))
            self.load_thread(failed, callbacks={"a.raf": preview_shown}, shared=fcs.shared_resources,
                             fidelity=ImageFidelity.PREVIEW)
        self.assertEqual([None, history], got)
        fcs.delete_file("a.raf")        # ファイルを消したら履歴も持たない
        self.assertEqual({}, fcs.shared_resources["evicted_history"])

    def test_失敗しても残りの受け渡しは受け取る(self):
        failed = Future()
        failed.set_exception(OSError(errno.ENOSPC, "disk full"))
        obj = imageset.ImageSet()
        obj.file_path = "a.raf"
        obj.img = np.zeros((2, 2, 3), np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, "tempdir", tmp):
            ok = Future()
            ok.set_result(("a.raf", imageset.imageset_to_file(obj), {}, {}, LoadStage.FULL_DECODE))
            self.load_thread(failed, ok, callbacks={})
            self.assertEqual([], os.listdir(tmp))

    def test_フルデコードの失敗は原因を持つエラーになる(self):
        obj = imageset.ImageSet()
        with patch.object(imageset.lre, "imread", side_effect=RuntimeError("broken raw")), \
                patch.object(imageset, "imageset_to_file") as to_file, self.assertLogs(level="ERROR"), \
                self.assertRaisesRegex(RuntimeError, "a.raf.*broken raw") as raised:
            obj._load_raw_full(None, "a.raf", {}, {})
        self.assertEqual("broken raw", str(raised.exception.__cause__))
        to_file.assert_not_called()


class StaleTransferFileTest(unittest.TestCase):
    def test_置き場を読めなくても起動は止めない(self):
        with patch.object(imageset.os, "listdir", side_effect=PermissionError), \
                self.assertLogs(level="WARNING"):
            imageset.remove_stale_transfer_files()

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
