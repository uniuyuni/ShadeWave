"""別プロセスから受け取った画素は、表示中でなくなってから memmap にする (file_cache_system / imageset)。

memmap への書き出しが終わる前に「次の写真へ移る」「読み直す」「終了する」をしても、壊れた画像や古い画像が読まれないことと、
強制終了でも共有メモリや一時ファイルが残らないことを確かめる。
"""
import gc
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from multiprocessing import shared_memory
from unittest.mock import patch

import numpy as np

import file_cache_system
import imageset
from enums import LoadStage

ROOT = pathlib.Path(__file__).resolve().parents[1]
# memmap にする大きさ (32MB) を超える最小限の画像
SHAPE = (1700, 1700, 3)


def pixels(seed, shape=SHAPE):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


def worker_result(file_path, img):
    """読み込みワーカーの戻り値 (共有メモリ) を持つ Future。"""
    obj = imageset.ImageSet()
    obj.file_path = file_path
    obj.img = img
    future = Future()
    future.set_result((file_path, imageset.imageset_to_shm(obj), {}, {}, LoadStage.FULL_DECODE))
    return future


class DeferredMemmapFlowTest(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"PLATYPUS_FORCE_THREAD_LOAD_POOL": "1"}):
            self.fcs = file_cache_system.FileCacheSystem()
        self.shared = self.fcs.shared_resources
        self.shown = {}
        self.gate = threading.Event()
        self.addCleanup(self.fcs.shutdown)
        self.addCleanup(self.gate.set)

    def hold_writer(self):
        """書き込みのスレッドを止めて、「書き終わる前」の状態を作る。"""
        self.shared['writer'].submit(self.gate.wait)

    def select(self, file_path):
        """UI が写真を選ぶ (get_file)。読み込みは receive で渡すので、読み込み中の扱いにしてスレッドは起こさない。"""
        self.fcs.preload_registry[file_path] = ({}, {}, None, None)
        self.fcs.active_processes[file_path] = time.time()
        self.fcs.get_file(file_path)

    def receive(self, file_path, img):
        def show(path, imgset, *_):
            self.shown[path] = (imgset, imgset.img)

        file_cache_system._task_callback({file_path: show}, self.shared, worker_result(file_path, img))

    def finish_writes(self):
        self.gate.set()
        self.shared['writer'].submit(lambda: None).result(timeout=30)

    def cached(self, file_path):
        return self.fcs.cache[file_path][0].img

    def test_表示中は差し替えず_次の写真を選んだら同じ画素の_memmap_になる(self):
        img = pixels(1)
        self.select('a')
        self.receive('a', img)
        imgset, held = self.shown['a']
        self.finish_writes()
        self.assertIs(imgset.img, held)     # 表示中に配列が替わると、パイプラインの途中結果が捨てられる
        self.assertNotIsInstance(held, np.memmap)
        self.select('b')
        self.finish_writes()
        self.assertIsInstance(imgset.img, np.memmap)
        np.testing.assert_array_equal(imgset.img, img)
        # 置き換え前の配列を掴んだままの処理 (編集の描画など) も同じ画素を読める
        gc.collect()
        np.testing.assert_array_equal(held, img)

    def test_先読みした写真はすぐ書き出す(self):
        self.select('a')
        self.receive('b', pixels(2))
        self.finish_writes()
        self.assertIsInstance(self.cached('b'), np.memmap)

    def test_書き終わる前に次の写真へ移っても混ざらない(self):
        self.hold_writer()
        a, b = pixels(1), pixels(2)
        self.select('a')
        self.receive('a', a)
        self.select('b')
        self.receive('b', b)
        self.select('a')
        np.testing.assert_array_equal(self.cached('a'), a)
        np.testing.assert_array_equal(self.cached('b'), b)
        self.finish_writes()
        np.testing.assert_array_equal(self.cached('a'), a)
        np.testing.assert_array_equal(self.cached('b'), b)

    def test_書き終わる前に読み直したら古い画像は書かず残らない(self):
        self.hold_writer()
        self.receive('a', pixels(1))
        old = self.shown['a'][0]
        self.fcs.delete_file('a')
        new = pixels(2)
        self.receive('a', new)
        with patch.object(imageset, 'persist_to_memmap', wraps=imageset.persist_to_memmap) as persist:
            self.finish_writes()
        self.assertEqual(persist.call_count, 1)
        self.assertNotIsInstance(old.img, np.memmap)
        np.testing.assert_array_equal(self.cached('a'), new)

    def test_表示中の写真を消したら共有メモリを持ち続けない(self):
        self.select('a')
        self.receive('a', pixels(1))
        self.fcs.delete_file('a')
        self.assertEqual(self.shared['unsaved'], {})

    def test_終了すると書き始めていない分は捨てる(self):
        self.hold_writer()
        self.receive('a', pixels(1))
        imgset = self.shown['a'][0]
        threading.Timer(0.2, self.gate.set).start()
        with patch.object(imageset, 'persist_to_memmap') as persist:
            self.fcs.shutdown()
        persist.assert_not_called()
        np.testing.assert_array_equal(imgset.img, pixels(1))

    def test_書けなかったら共有メモリのまま使う(self):
        with patch.object(imageset, 'persist_to_memmap', side_effect=OSError(28, 'No space left on device')), \
             self.assertLogs(level='ERROR'):
            self.receive('a', pixels(1))
            self.finish_writes()
        np.testing.assert_array_equal(self.cached('a'), pixels(1))

    def test_小さい画像は_memmap_にしない(self):
        img = pixels(1, (64, 64, 3))
        with patch.object(imageset, 'persist_to_memmap') as persist:
            self.receive('a', img)
            self.finish_writes()
        persist.assert_not_called()
        self.assertNotIsInstance(self.cached('a'), np.memmap)
        self.assertTrue(self.cached('a').flags.owndata)
        np.testing.assert_array_equal(self.cached('a'), img)

    def test_一時ファイルは作った時点で名前が無い(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, 'tempdir', tmp):
            mm = imageset.persist_to_memmap(pixels(1))
            self.assertEqual(os.listdir(tmp), [])
            np.testing.assert_array_equal(mm, pixels(1))


class KilledReceiverTest(unittest.TestCase):
    def test_受け取る前に強制終了しても共有メモリは残らない(self):
        code = (
            "import os, signal, sys\n"
            "from concurrent.futures import ProcessPoolExecutor\n"
            "import numpy as np\n"
            "import file_cache_system\n"
            "import imageset\n"
            "def make():\n"
            "    obj = imageset.ImageSet()\n"
            "    obj.img = np.ones((64, 64, 3), np.float32)\n"
            "    return imageset.imageset_to_shm(obj)[1]\n"
            "if __name__ == '__main__':\n"
            "    pool = ProcessPoolExecutor(max_workers=1, initializer=file_cache_system.exit_with_parent)\n"
            "    print(pool.submit(make).result(), flush=True)\n"
            "    os.kill(os.getpid(), signal.SIGKILL)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            script = pathlib.Path(tmp, "killed_receiver.py")
            script.write_text(code)
            env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
            out = pathlib.Path(tmp, "name.txt")
            with open(out, "w") as f:
                subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, stdout=f,
                               stderr=subprocess.DEVNULL, timeout=900)     # 負荷が高いと import だけで数分かかる
            name = out.read_text().split()[-1]
        # resource tracker は、親とワーカーが両方いなくなってから消す
        for _ in range(600):
            try:
                left = shared_memory.SharedMemory(name=name)
            except FileNotFoundError:
                return
            left.close()
            time.sleep(0.2)
        self.fail(f"共有メモリが残っている: {name}")


if __name__ == '__main__':
    unittest.main()
