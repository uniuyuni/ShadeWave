"""読み込みワーカーと UI の間の受け渡し (file_cache_system / imageset)。"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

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
