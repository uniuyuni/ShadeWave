"""scripts/update_lensfun_libraw.py の更新フローと、.app への lensfun DB 同梱の結果状態テスト。

ネットワークは使わない。偽の上流（ローカル git リポジトリ・file:// アーカイブ・偽 DB サーバー）と
一時ディレクトリだけを使い、実際の LibRaw-master / ~/.local/share/lensfun には一切触れない。
"""
import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import update_lensfun_libraw as ul  # noqa: E402
from scripts.build_macos_app_pyinstaller import _bundle_updated_lensfun_db  # noqa: E402

GIT = "/usr/bin/git"
SETUP_SH = PROJECT_ROOT / "setup.sh"


def git(*args, cwd=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(
        [GIT, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {args} failed: {r.stderr}")
    return r.stdout.strip()


def version_h(minor, patch, tail, shlib):
    return (
        "#ifndef __VERSION_H\n#define __VERSION_H\n\n"
        f"#define LIBRAW_MAJOR_VERSION 0\n#define LIBRAW_MINOR_VERSION {minor}\n"
        f"#define LIBRAW_PATCH_VERSION {patch}\n#define LIBRAW_VERSION_TAIL {tail}\n\n"
        f"#define LIBRAW_SHLIB_CURRENT {shlib}\n#define LIBRAW_SHLIB_REVISION 0\n#define LIBRAW_SHLIB_AGE 0\n"
        "#endif\n"
    )


def snapshot(root, skip=(".git",)):
    """ディレクトリ全体の (相対パス -> サイズ, mtime) を返す。"""
    snap = {}
    root = pathlib.Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in dirnames:
            snap[str((pathlib.Path(dirpath) / name).relative_to(root)) + "/"] = None
        for name in filenames:
            p = pathlib.Path(dirpath) / name
            st = p.lstat()
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


def run_cli(argv, env):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.dict(os.environ, env, clear=False), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ul.main(argv)
    return code, out.getvalue(), err.getvalue()


class FakeLibRawUpstream:
    """コミット A(0.22.1 / SHLIB 25) と B(0.23.0-devel / SHLIB 26) を持つ偽の LibRaw 上流。"""

    def __init__(self, base: pathlib.Path):
        self.base = base
        self.repo = base / "repo"
        self.archives = base / "archives"
        self.archives.mkdir(parents=True)
        self.repo.mkdir()
        git("init", "-q", "-b", "master", cwd=self.repo)
        (self.repo / "libraw").mkdir()
        (self.repo / "src").mkdir()
        self._write("libraw/libraw_version.h", version_h(22, 1, "Release", 25))
        self._write("Changelog.txt", "2025.01.01 LibRaw 0.22.1\n- old entry\n")
        self._write("src/x.cpp", "int x() { return 1; }\n")
        git("add", "-A", cwd=self.repo)
        git("commit", "-q", "-m", "A: 0.22.1", cwd=self.repo)
        self.sha_a = git("rev-parse", "HEAD", cwd=self.repo)
        git("tag", "0.22.1", cwd=self.repo)

        self._write("libraw/libraw_version.h", version_h(23, 0, "devel", 26))
        self._write("Changelog.txt", "2026.02.02 LibRaw 0.23.0 BRAND_NEW_FEATURE_LINE\n- new entry\n\n"
                    "2025.01.01 LibRaw 0.22.1\n- old entry\n")
        self._write("src/x.cpp", "int x() { return 2; }\n")
        self._write("src/new_file.cpp", "int y() { return 3; }\n")
        git("add", "-A", cwd=self.repo)
        git("commit", "-q", "-m", "B: 0.23.0 devel", cwd=self.repo)
        self.sha_b = git("rev-parse", "HEAD", cwd=self.repo)

        for sha in (self.sha_a, self.sha_b):
            git("archive", f"--prefix=LibRaw-{sha}/", "-o", str(self.archives / f"{sha}.tar.gz"), sha, cwd=self.repo)
            (self.archives / f"{sha}.version.h").write_text(
                git("show", f"{sha}:libraw/libraw_version.h", cwd=self.repo) + "\n")
        git("archive", "--prefix=LibRaw-0.22.1/", "-o", str(self.archives / "0.22.1.tar.gz"), self.sha_a, cwd=self.repo)

    def _write(self, rel, text):
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def env(self):
        return {
            "SHADEWAVE_LIBRAW_GIT_URL": str(self.repo),
            "SHADEWAVE_LIBRAW_ARCHIVE_URL": f"file://{self.archives}/{{ref}}.tar.gz",
            "SHADEWAVE_LIBRAW_COMPARE_API": "",
            "SHADEWAVE_LIBRAW_HEADER_URL": f"file://{self.archives}/{{ref}}.version.h",
            "SHADEWAVE_LENSFUN_PYPI_URL": "",
        }

    def make_root(self, dest: pathlib.Path, pin=None, dup_pin=False):
        """LibRaw 0.22.1 + ビルド生成物を持つ偽のリポジトリルートを作る。"""
        src = dest / "external" / "libraw_enhanced" / "external" / "LibRaw-master"
        src.parent.mkdir(parents=True)
        tmp_tar = dest / "a.tar"
        git("archive", "--prefix=LibRaw-master/", "-o", str(tmp_tar), self.sha_a, cwd=self.repo)
        with tarfile.open(tmp_tar) as tf:
            tf.extractall(src.parent, filter="data")
        tmp_tar.unlink()
        (src / "src" / "x.o").write_bytes(b"fake object")
        (dest / ".pixi").mkdir()
        text = SETUP_SH.read_text(encoding="utf-8")
        text = re.sub(r'^(\s*local libraw_ref=")[^"]*(")', lambda m: m.group(1) + (pin or self.sha_a) + m.group(2),
                      text, flags=re.M)
        if dup_pin:
            text += '\n    local libraw_ref="deadbeef"\n'
        (dest / "setup.sh").write_text(text, encoding="utf-8")
        (dest / ".gitignore").write_text("external/\n.pixi/\n")
        git("init", "-q", "-b", "main", cwd=dest)
        git("add", "setup.sh", ".gitignore", cwd=dest)
        git("commit", "-q", "-m", "init", cwd=dest)
        return dest


def libraw_src(root):
    return pathlib.Path(root) / "external" / "libraw_enhanced" / "external" / "LibRaw-master"


def setup_pin(root):
    return ul.read_setup_pin(pathlib.Path(root) / "setup.sh")


class LibRawUpdateFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.upstream = FakeLibRawUpstream(pathlib.Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self._root_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._root_tmp.cleanup)
        self.root = self.upstream.make_root(pathlib.Path(self._root_tmp.name) / "root")
        self.env = {**self.upstream.env(), "XDG_DATA_HOME": str(pathlib.Path(self._root_tmp.name) / "xdg")}

    def run_libraw(self, *extra):
        return run_cli(["--only", "libraw", "--root", str(self.root), *extra], self.env)

    def test_real_setup_sh_has_exactly_one_pin_the_updater_can_rewrite(self):
        pin = ul.read_setup_pin(SETUP_SH)
        self.assertRegex(pin, r"^[0-9a-f]{40}$")
        ul.check_setup_pin_writable(SETUP_SH)

    def test_master_update_replaces_source_pin_and_keeps_old_tree(self):
        code, out, err = self.run_libraw("--libraw-ref", "master", "--no-build")

        self.assertEqual(code, 0, out + err)
        src = libraw_src(self.root)
        header = (src / "libraw" / "libraw_version.h").read_text()
        self.assertIn("LIBRAW_MINOR_VERSION 23", header)
        marker = json.loads((src / ".shadewave-libraw.json").read_text())
        self.assertEqual(marker["sha"], self.upstream.sha_b)
        self.assertEqual(marker["ref"], "master")
        self.assertEqual(setup_pin(self.root), self.upstream.sha_b)
        prev = self.root / ".pixi" / "update-backups" / "LibRaw-master.prev"
        self.assertTrue((prev / "src" / "x.o").is_file())
        self.assertIn("LIBRAW_MINOR_VERSION 22", (prev / "libraw" / "libraw_version.h").read_text())
        reports = list((self.root / ".pixi" / "update-reports").iterdir())
        self.assertEqual(len(reports), 1)
        diff = (reports[0] / "libraw-source.diff").read_text()
        self.assertIn("src/x.cpp", diff)
        self.assertIn("src/new_file.cpp", diff)
        self.assertIn("libraw_version.h", (reports[0] / "libraw-headers.diff").read_text())
        self.assertIn("BRAND_NEW_FEATURE_LINE", out)
        self.assertNotIn("2025.01.01 LibRaw 0.22.1", out.split("[Changelog.txt の追加行]")[1].split("[ソース差分")[0])
        self.assertIn("SHLIB_CURRENT: 25 -> 26", out)
        self.assertIn("ABI", out)
        self.assertFalse((self.root / ".pixi" / "update-work").exists())
        self.assertIn("setup.sh", out)  # git status / diff --stat のサマリに出る

    def test_second_run_reports_up_to_date_and_changes_nothing(self):
        self.assertEqual(self.run_libraw("--no-build")[0], 0)
        before = snapshot(self.root)
        setup_before = (self.root / "setup.sh").read_text()

        code, out, err = self.run_libraw("--no-build")

        self.assertEqual(code, 0, out + err)
        self.assertIn("最新です", out)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual((self.root / "setup.sh").read_text(), setup_before)

    def test_check_mode_reports_versions_and_changes_nothing(self):
        before = snapshot(self.root)
        setup_before = (self.root / "setup.sh").read_text()

        code, out, err = self.run_libraw("--check")

        self.assertEqual(code, 0, out + err)
        self.assertIn("0.22.1", out)
        self.assertIn("0.23.0-devel", out)
        self.assertIn(self.upstream.sha_b, out)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual((self.root / "setup.sh").read_text(), setup_before)

    def test_build_failure_rolls_back_source_pin_and_rebuilds_old_version(self):
        setup_before = (self.root / "setup.sh").read_text()
        with mock.patch.object(ul, "run_build", side_effect=[False, True]) as rb, \
                mock.patch.object(ul, "verify_build", return_value=[]):
            code, out, err = self.run_libraw()

        self.assertNotEqual(code, 0)
        self.assertEqual(rb.call_count, 2)  # 新版のビルド失敗 + 旧版の再ビルド
        src = libraw_src(self.root)
        self.assertIn("LIBRAW_MINOR_VERSION 22", (src / "libraw" / "libraw_version.h").read_text())
        self.assertTrue((src / "src" / "x.o").is_file())
        self.assertFalse((src / ".shadewave-libraw.json").exists())
        self.assertEqual((self.root / "setup.sh").read_text(), setup_before)
        self.assertEqual(setup_pin(self.root), self.upstream.sha_a)

    def test_verification_failure_also_rolls_back(self):
        setup_before = (self.root / "setup.sh").read_text()
        with mock.patch.object(ul, "run_build", return_value=True) as rb, \
                mock.patch.object(ul, "verify_build", return_value=["libraw.dylib のバージョンが想定と違います"]):
            code, out, err = self.run_libraw()

        self.assertNotEqual(code, 0)
        self.assertEqual(rb.call_count, 2)
        self.assertIn("LIBRAW_MINOR_VERSION 22", (libraw_src(self.root) / "libraw" / "libraw_version.h").read_text())
        self.assertEqual((self.root / "setup.sh").read_text(), setup_before)

    def test_successful_build_keeps_new_source(self):
        with mock.patch.object(ul, "run_build", return_value=True) as rb, \
                mock.patch.object(ul, "verify_build", return_value=[]) as vb:
            code, out, err = self.run_libraw()

        self.assertEqual(code, 0, out + err)
        self.assertEqual(rb.call_count, 1)
        self.assertEqual(vb.call_args[0][1], "0.23.0")
        self.assertIn("LIBRAW_MINOR_VERSION 23", (libraw_src(self.root) / "libraw" / "libraw_version.h").read_text())
        self.assertEqual(setup_pin(self.root), self.upstream.sha_b)

    def test_ambiguous_setup_pin_fails_before_touching_anything(self):
        root = self.upstream.make_root(pathlib.Path(self._root_tmp.name) / "root2", dup_pin=True)
        before = snapshot(root)

        code, out, err = run_cli(["--only", "libraw", "--no-build", "--root", str(root)], self.env)

        self.assertNotEqual(code, 0)
        self.assertEqual(snapshot(root), before)

    def test_tag_ref_resolves_to_the_tag_commit(self):
        root = self.upstream.make_root(pathlib.Path(self._root_tmp.name) / "root3")
        code, out, err = run_cli(["--only", "libraw", "--no-build", "--libraw-ref", "0.22.1", "--root", str(root)],
                                 self.env)
        self.assertEqual(code, 0, out + err)
        self.assertIn("最新です", out)  # 現在の 0.22.1 と同じコミット


def make_lensfun_xml(cameras=(), lenses=()):
    """lensfun v1 形式の xml。lenses は (model, distortion_a) の列。"""
    body = ""
    for model in cameras:
        body += (f"<camera><maker>Foo</maker><model>{model}</model><mount>Foo X</mount>"
                 "<cropfactor>1.5</cropfactor></camera>")
    for model, a in lenses:
        body += (f"<lens><maker>Foo</maker><model>{model}</model><mount>Foo X</mount>"
                 "<cropfactor>1.5</cropfactor><calibration>"
                 f'<distortion model="ptlens" focal="50" a="{a}" b="0" c="0"/></calibration></lens>')
    return f'<lensdatabase version="1">{body}</lensdatabase>\n'


class LensfunUpdateFlowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = pathlib.Path(self._tmp.name)
        self.root = self.base / "root"
        (self.root / ".pixi").mkdir(parents=True)
        self.xdg = self.base / "xdg"
        self.target = self.xdg / "lensfun" / "updates" / "version_1"
        self.server = self.base / "server"
        self.server.mkdir()
        self.env = {
            "XDG_DATA_HOME": str(self.xdg),
            "SHADEWAVE_LENSFUN_DB_URLS": f"file://{self.server}/",
            "SHADEWAVE_LENSFUN_DB_VERSION": "1",
            "SHADEWAVE_LENSFUN_PYPI_URL": "",
        }
        self.install_old_db()

    def install_old_db(self, ts=1000000000):
        self.target.mkdir(parents=True)
        (self.target / "a.xml").write_text(make_lensfun_xml(
            cameras=["Foo X1"], lenses=[("Foo 50mm f/1.8", "0.01"), ("Foo Old 35mm", "0.03")]))
        (self.target / "timestamp.txt").write_text(f"{ts}\n")

    def publish_server(self, ts, files=None):
        """xml 12 個入りの version_1.tar.bz2 と versions.json を置く。"""
        (self.server / "versions.json").write_text(json.dumps([ts, [1, 2], []]))
        arch_dir = self.base / "archive-src"
        shutil.rmtree(arch_dir, ignore_errors=True)
        arch_dir.mkdir()
        if files is None:
            files = {"n00.xml": make_lensfun_xml(
                cameras=["Foo X1"], lenses=[("Foo 50mm f/1.8", "0.02"), ("Foo New 85mm", "0.04")])}
            for i in range(1, 12):
                files[f"n{i:02d}.xml"] = '<lensdatabase version="1"></lensdatabase>\n'
        for name, text in files.items():
            (arch_dir / name).write_text(text)
        with tarfile.open(self.server / "version_1.tar.bz2", "w:bz2") as tf:
            for name in files:
                tf.add(arch_dir / name, arcname=name)

    def run_lensfun(self, *extra):
        return run_cli(["--only", "lensfun", "--root", str(self.root), *extra], self.env)

    @staticmethod
    def section(out, title):
        return out.split(f"[{title}]")[1].split("\n\n")[0]

    def test_update_installs_new_db_backs_up_old_and_lists_semantic_changes(self):
        self.publish_server(2000000000)

        code, out, err = self.run_lensfun()

        self.assertEqual(code, 0, out + err)
        self.assertEqual((self.target / "timestamp.txt").read_text().strip(), "2000000000")
        self.assertEqual(len(list(self.target.glob("*.xml"))), 12)
        self.assertFalse((self.target / "a.xml").exists())
        prev = self.root / ".pixi" / "update-backups" / "lensfun-version_1.prev"
        self.assertTrue((prev / "a.xml").is_file())
        self.assertEqual((prev / "timestamp.txt").read_text().strip(), "1000000000")
        self.assertIn("Foo New 85mm", self.section(out, "追加されたレンズ"))
        self.assertIn("Foo Old 35mm", self.section(out, "削除されたレンズ"))
        changed = self.section(out, "変更されたレンズ")
        self.assertIn("Foo 50mm f/1.8", changed)
        self.assertNotIn("Foo New 85mm", changed)
        self.assertNotIn("Foo X1", self.section(out, "変更されたカメラ"))
        reports = list((self.root / ".pixi" / "update-reports").iterdir())
        self.assertIn("a.xml", (reports[0] / "lensfun-db.diff").read_text())
        self.assertFalse((self.root / ".pixi" / "update-work").exists())

    def test_new_db_loads_with_real_lensfunpy(self):
        try:
            import lensfunpy
        except ImportError:
            self.skipTest("lensfunpy なし")
        self.publish_server(2000000000)
        self.assertEqual(self.run_lensfun()[0], 0)

        db = lensfunpy.Database(paths=[str(p) for p in self.target.glob("*.xml")],
                                load_common=False, load_bundled=False)
        self.assertEqual([c.model for c in db.cameras], ["Foo X1"])
        self.assertEqual(sorted(l.model for l in db.lenses), ["Foo 50mm f/1.8", "Foo New 85mm"])

    def test_check_mode_prints_both_timestamps_and_changes_nothing(self):
        self.publish_server(2000000000)
        before = snapshot(self.base, skip=(".git", "archive-src"))

        code, out, err = self.run_lensfun("--check")

        self.assertEqual(code, 0, out + err)
        self.assertIn("1000000000", out)
        self.assertIn("2000000000", out)
        self.assertEqual(snapshot(self.base, skip=(".git", "archive-src")), before)

    def test_up_to_date_leaves_files_untouched(self):
        self.publish_server(1000000000)
        before = snapshot(self.xdg)

        code, out, err = self.run_lensfun()

        self.assertEqual(code, 0, out + err)
        self.assertIn("最新です", out)
        self.assertEqual(snapshot(self.xdg), before)
        self.assertFalse((self.root / ".pixi" / "update-backups").exists())

    def test_corrupt_archive_aborts_and_keeps_existing_db(self):
        files = {f"n{i:02d}.xml": '<lensdatabase version="1"></lensdatabase>\n' for i in range(11)}
        files["bad.xml"] = "<lensdatabase version=\"1\"><lens></lensdatabase>"
        self.publish_server(2000000000, files)
        before = snapshot(self.xdg)

        code, out, err = self.run_lensfun()

        self.assertNotEqual(code, 0)
        self.assertEqual(snapshot(self.xdg), before)
        self.assertEqual((self.target / "timestamp.txt").read_text().strip(), "1000000000")
        self.assertFalse((self.root / ".pixi" / "update-backups" / "lensfun-version_1.prev").exists())

    def test_too_few_files_is_rejected(self):
        self.publish_server(2000000000, {"only.xml": make_lensfun_xml(cameras=["Foo X1"], lenses=[("L", "0")])})
        before = snapshot(self.xdg)

        code, out, err = self.run_lensfun()

        self.assertNotEqual(code, 0)
        self.assertEqual(snapshot(self.xdg), before)

    def test_first_install_without_existing_db(self):
        shutil.rmtree(self.xdg)
        self.publish_server(2000000000)

        code, out, err = self.run_lensfun()

        self.assertEqual(code, 0, out + err)
        self.assertIn("初回インストール", out)
        self.assertEqual((self.target / "timestamp.txt").read_text().strip(), "2000000000")


class BundleUpdatedLensfunDbTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = pathlib.Path(self._tmp.name)
        self.app = self.base / "Fake.app"
        res = self.app / "Contents" / "Resources" / "lensfunpy" / "db_files"
        res.mkdir(parents=True)
        (res / "old.xml").write_text("<lensdatabase version=\"1\"></lensdatabase>")
        fw = self.app / "Contents" / "Frameworks" / "lensfunpy"
        fw.mkdir(parents=True)
        (fw / "db_files").symlink_to("../../Resources/lensfunpy/db_files")
        self.res = res
        self.xdg = self.base / "xdg"

    def run_bundle(self):
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.xdg)}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            _bundle_updated_lensfun_db(self.app)
        return err.getvalue()

    def test_updated_db_replaces_wheel_db_in_app(self):
        user = self.xdg / "lensfun" / "updates" / "version_1"
        user.mkdir(parents=True)
        (user / "a.xml").write_text("<lensdatabase version=\"1\"></lensdatabase>")
        (user / "b.xml").write_text("<lensdatabase version=\"1\"></lensdatabase>")
        (user / "timestamp.txt").write_text("1767395736\n")

        self.run_bundle()

        self.assertFalse((self.res / "old.xml").exists())
        for name in ("a.xml", "b.xml", "timestamp.txt"):
            self.assertTrue((self.res / name).is_file(), name)
        via_symlink = self.app / "Contents" / "Frameworks" / "lensfunpy" / "db_files"
        self.assertTrue((via_symlink / "a.xml").is_file())
        self.assertTrue(via_symlink.is_symlink())
        self.assertEqual((self.res / "timestamp.txt").read_text().strip(), "1767395736")

    def test_missing_user_db_leaves_app_db_untouched(self):
        self.xdg.mkdir()
        before = snapshot(self.app)

        warn = self.run_bundle()

        self.assertEqual(snapshot(self.app), before)
        self.assertTrue((self.res / "old.xml").is_file())
        self.assertIn("lensfun DB 更新なし", warn)

    def test_user_db_without_timestamp_is_ignored(self):
        user = self.xdg / "lensfun" / "updates" / "version_1"
        user.mkdir(parents=True)
        (user / "a.xml").write_text("<lensdatabase version=\"1\"></lensdatabase>")
        before = snapshot(self.app)

        self.run_bundle()

        self.assertEqual(snapshot(self.app), before)

    def test_falls_back_to_frameworks_when_resources_missing(self):
        real = self.base / "elsewhere" / "db_files"
        real.parent.mkdir()
        shutil.move(str(self.res), str(real))
        shutil.rmtree(self.app / "Contents" / "Resources")
        link = self.app / "Contents" / "Frameworks" / "lensfunpy" / "db_files"
        link.unlink()
        link.symlink_to(real)
        user = self.xdg / "lensfun" / "updates" / "version_1"
        user.mkdir(parents=True)
        (user / "a.xml").write_text("<lensdatabase version=\"1\"></lensdatabase>")
        (user / "timestamp.txt").write_text("1767395736\n")

        self.run_bundle()

        self.assertTrue((real / "a.xml").is_file())
        self.assertFalse((real / "old.xml").exists())


class BuildScriptOrderTests(unittest.TestCase):
    def test_lensfun_db_is_bundled_before_codesign(self):
        source = (PROJECT_ROOT / "scripts" / "build_macos_app_pyinstaller.py").read_text(encoding="utf-8")
        main_src = source[source.index("def main()"):]

        self.assertIn("_bundle_updated_lensfun_db(app)", main_src)
        self.assertLess(main_src.index("_strip_lensfun_duplicate_dylibs(app)"),
                        main_src.index("_bundle_updated_lensfun_db(app)"))
        self.assertLess(main_src.index("_bundle_updated_lensfun_db(app)"),
                        main_src.index("_ad_hoc_codesign_app(app)"))


if __name__ == "__main__":
    unittest.main()
