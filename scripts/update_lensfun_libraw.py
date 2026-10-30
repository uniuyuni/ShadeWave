#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lensfun DB と LibRaw（libraw_enhanced のビルド元）を上流の最新に更新する。

使い方（リポジトリ直下で）:
  pixi run update-lensfun-libraw --check            # 現状と上流の差を表示するだけ（何も変更しない）
  pixi run update-lensfun-libraw                    # lensfun DB と LibRaw(master) を更新
  pixi run update-lensfun-libraw --only lensfun
  pixi run update-lensfun-libraw --only libraw --libraw-ref 0.22.3
  pixi run update-lensfun-libraw --only libraw --no-build   # ソース差し替えのみ（ビルドは手動）
  pixi run update-lensfun-libraw --verify-raw a.ARW b.RAF   # 更新前後で現像結果を比較

LibRaw:
  external/libraw_enhanced/external/LibRaw-master を上流の指定コミットに差し替え、
  `pixi run build-libraw` と `pixi run install-libraw-enhanced` で再ビルドする。
  - 追従先は既定で master（--libraw-ref で ブランチ名 / タグ / 40桁 sha を指定可）
  - 現在のコミットは LibRaw-master/.shadewave-libraw.json に記録する
  - setup.sh の `local libraw_ref="..."` も同じコミットに書き換える（新規 clone でも同じ版になる）
  - ビルド・検証に失敗したら旧ソースに戻し、旧版を再ビルドする
  - 旧ソースは .pixi/update-backups/LibRaw-master.prev に 1 世代だけ残す

lensfun:
  $XDG_DATA_HOME(既定 ~/.local/share)/lensfun/updates/version_<N> を公式 DB で更新する。
  開発実行の lensfunpy.Database() は起動時にここを読む。.app へは
  `pixi run build-macos-app` が同梱する。旧 DB は .pixi/update-backups/lensfun-version_<N>.prev に残す。

作業ファイル:
  .pixi/update-work/            一時ダウンロード（終了時に削除）
  .pixi/update-backups/         直前の旧版（成分ごとに 1 世代）
  .pixi/update-reports/<日時>/  完全な差分（新しい 5 件だけ保持）

環境変数（主にテスト用）:
  SHADEWAVE_LIBRAW_GIT_URL      LibRaw の git URL（既定 https://github.com/LibRaw/LibRaw.git）
  SHADEWAVE_LIBRAW_ARCHIVE_URL  アーカイブ URL テンプレート（{ref} を置換。既定 GitHub archive）
  SHADEWAVE_LIBRAW_COMPARE_API  compare API テンプレート（{old} {new}。空文字で無効化）
  SHADEWAVE_LIBRAW_HEADER_URL   libraw_version.h の URL テンプレート（{ref}。--check 用。空文字で無効化）
  SHADEWAVE_LENSFUN_DB_URLS     lensfun DB のベース URL（カンマ区切り）
  SHADEWAVE_LENSFUN_DB_VERSION  DB 形式バージョンの強制指定（既定は lensfunpy から自動判定。不可なら 1）
  SHADEWAVE_LENSFUN_PYPI_URL    lensfunpy の PyPI JSON URL（空文字で無効化）

注意:
  GitHub Releases に載らないタグ（0.22.2 など）があるため、バージョン判定に releases API は使わない。
  python.org / pixi の urllib は証明書問題が出やすいため、通信は /usr/bin/curl と /usr/bin/git を使う。
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import difflib
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

GIT = "/usr/bin/git"
CURL = "/usr/bin/curl"

DEFAULT_LIBRAW_GIT_URL = "https://github.com/LibRaw/LibRaw.git"
DEFAULT_LIBRAW_ARCHIVE_URL = "https://github.com/LibRaw/LibRaw/archive/{ref}.tar.gz"
DEFAULT_LIBRAW_COMPARE_API = "https://api.github.com/repos/LibRaw/LibRaw/compare/{old}...{new}"
DEFAULT_LIBRAW_HEADER_URL = "https://raw.githubusercontent.com/LibRaw/LibRaw/{ref}/libraw/libraw_version.h"
DEFAULT_LENSFUN_DB_URLS = "https://lensfun.github.io/db/,https://wilson.bronger.org/lensfun-db/"
DEFAULT_LENSFUN_PYPI_URL = "https://pypi.org/pypi/lensfunpy/json"

MARKER_NAME = ".shadewave-libraw.json"
TAG_RE = re.compile(r"^\d+\.\d+\.\d+[a-z]?$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
KEEP_REPORTS = 5

# 生成物として差分から除外する名前（旧ソースを「現物ディレクトリ」と比較する場合のみ使用）
_BUILD_ARTIFACT_PATTERNS = (
    "*.o", "*.lo", "*.la", "*.a", "*.dylib", "*.so", "*.Plo", "*.Po", ".libs", ".deps",
    "autom4te.cache", "config.log", "config.status", "libtool", "stamp-h1", "Makefile",
    "configure", "aclocal.m4", "compile", "depcomp", "install-sh", "ltmain.sh", "missing",
    "config.guess", "config.sub", "test-driver", ".DS_Store", MARKER_NAME,
)


class UpdateError(Exception):
    """更新処理の失敗（メッセージをそのまま表示して非 0 終了にする）。"""


# ---------------------------------------------------------------------------
# 設定・共通ヘルパー
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _cfg() -> dict:
    """環境変数から設定を読む（テストが環境変数を差し替えられるよう呼び出しごとに評価する）。"""
    e = os.environ
    urls = [u.strip() for u in e.get("SHADEWAVE_LENSFUN_DB_URLS", "").split(",") if u.strip()]
    return {
        "libraw_git_url": e.get("SHADEWAVE_LIBRAW_GIT_URL") or DEFAULT_LIBRAW_GIT_URL,
        "libraw_archive_url": e.get("SHADEWAVE_LIBRAW_ARCHIVE_URL") or DEFAULT_LIBRAW_ARCHIVE_URL,
        "libraw_compare_api": e.get("SHADEWAVE_LIBRAW_COMPARE_API", DEFAULT_LIBRAW_COMPARE_API),
        "libraw_header_url": e.get("SHADEWAVE_LIBRAW_HEADER_URL", DEFAULT_LIBRAW_HEADER_URL),
        "lensfun_db_urls": urls or DEFAULT_LENSFUN_DB_URLS.split(","),
        "lensfun_pypi_url": e.get("SHADEWAVE_LENSFUN_PYPI_URL", DEFAULT_LENSFUN_PYPI_URL),
    }


def _net_env() -> dict:
    """curl / git 用の環境。pixi の証明書設定が混ざると失敗するため外す。"""
    env = os.environ.copy()
    for k in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        env.pop(k, None)
    return env


def _run(cmd: list[str], cwd: Path | None = None, check: bool = False) -> subprocess.CompletedProcess:
    r = subprocess.run(
        cmd, cwd=cwd, env=_net_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace",
    )
    if check and r.returncode != 0:
        raise UpdateError(f"コマンド失敗 ({' '.join(cmd)}): {r.stderr.strip() or r.stdout.strip()}")
    return r


def fetch_text(url: str) -> str:
    r = subprocess.run(
        [CURL, "-fsSL", "--connect-timeout", "20", "--max-time", "120", "--retry", "2", url],
        env=_net_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if r.returncode != 0:
        raise UpdateError(f"取得失敗 {url}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace")


def fetch_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [CURL, "-fSL", "--connect-timeout", "20", "--max-time", "1800", "--retry", "2", "-o", str(dest), url],
        env=_net_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if r.returncode != 0:
        dest.unlink(missing_ok=True)
        raise UpdateError(f"ダウンロード失敗 {url}: {r.stderr.decode('utf-8', 'replace').strip()}")


def extract_archive(archive: Path, dest: Path) -> Path:
    """tar を空ディレクトリへ安全に展開し、唯一のトップディレクトリを返す。"""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")
    entries = [p for p in dest.iterdir() if not p.name.startswith("._")]
    dirs = [p for p in entries if p.is_dir()]
    if len(entries) != 1 or len(dirs) != 1:
        raise UpdateError(f"アーカイブのトップディレクトリが 1 つではありません: {archive.name} -> {[p.name for p in entries]}")
    return dirs[0]


def _ts(epoch: int | None) -> str:
    if epoch is None:
        return "なし"
    return dt.datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def _git_diff_no_index(cwd: Path, a: str, b: str, stat: bool) -> str:
    """`git diff --no-index`。差分ありは終了コード 1 なので正常扱い。"""
    cmd = [GIT, "-c", "core.quotePath=false", "diff", "--no-index", "--no-color"]
    cmd += ["--stat=120"] if stat else []
    cmd += [a, b]
    r = _run(cmd, cwd=cwd)
    if r.returncode not in (0, 1):
        raise UpdateError(f"git diff --no-index に失敗: {r.stderr.strip()}")
    return r.stdout


def _prune_dirs(parent: Path, keep: int) -> None:
    dirs = sorted([p for p in parent.iterdir() if p.is_dir()], key=lambda p: p.name) if parent.is_dir() else []
    for old in dirs[:-keep] if len(dirs) > keep else []:
        shutil.rmtree(old, ignore_errors=True)


class Context:
    """パス類と、レポートディレクトリの遅延作成を持つ。"""

    def __init__(self, root: Path):
        self.root = root
        self.pixi = root / ".pixi"
        self.work = self.pixi / "update-work"
        self.backups = self.pixi / "update-backups"
        self.reports = self.pixi / "update-reports"
        self._report_dir: Path | None = None

    def report_dir(self) -> Path:
        if self._report_dir is None:
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            self._report_dir = self.reports / stamp
            self._report_dir.mkdir(parents=True, exist_ok=True)
            _prune_dirs(self.reports, KEEP_REPORTS)
        return self._report_dir

    @property
    def report_dir_if_any(self) -> Path | None:
        return self._report_dir


# ---------------------------------------------------------------------------
# LibRaw: 上流の状態取得
# ---------------------------------------------------------------------------

def ls_remote(git_url: str) -> dict[str, str]:
    """`git ls-remote` の結果を {ref: sha} にする。tag は peeled（^{}）の sha を優先する。"""
    r = _run([GIT, "ls-remote", git_url])
    if r.returncode != 0:
        raise UpdateError(f"git ls-remote に失敗 ({git_url}): {r.stderr.strip()}")
    refs: dict[str, str] = {}
    peeled: dict[str, str] = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        sha, ref = parts
        if ref.endswith("^{}"):
            peeled[ref[:-3]] = sha
        else:
            refs[ref] = sha
    refs.update(peeled)
    return refs


def resolve_ref(refs: dict[str, str], ref: str) -> str:
    """ブランチ名 / タグ / 40桁 sha を sha に解決する。"""
    if SHA_RE.match(ref):
        return ref
    for cand in (f"refs/heads/{ref}", f"refs/tags/{ref}", ref):
        if cand in refs:
            return refs[cand]
    raise UpdateError(f"LibRaw の ref が見つかりません: {ref}（ブランチ名・タグ・40桁 sha を指定してください）")


def tags_of(refs: dict[str, str]) -> dict[str, str]:
    return {r[len("refs/tags/"):]: s for r, s in refs.items() if r.startswith("refs/tags/")}


def _tag_key(name: str) -> tuple:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)([a-z]?)$", name)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))


def latest_tag(refs: dict[str, str]) -> str | None:
    names = [n for n in tags_of(refs) if TAG_RE.match(n)]
    return max(names, key=_tag_key) if names else None


def parse_libraw_version_h(text: str) -> dict | None:
    def num(name: str) -> int | None:
        m = re.search(rf"^\s*#define\s+{name}\s+(\d+)", text, re.M)
        return int(m.group(1)) if m else None

    major, minor, patch = num("LIBRAW_MAJOR_VERSION"), num("LIBRAW_MINOR_VERSION"), num("LIBRAW_PATCH_VERSION")
    if None in (major, minor, patch):
        return None
    m = re.search(r"^\s*#define\s+LIBRAW_VERSION_TAIL\s+(\S+)", text, re.M)
    tail = m.group(1) if m else "Release"
    base = f"{major}.{minor}.{patch}"
    return {
        "major": major, "minor": minor, "patch": patch, "tail": tail,
        "base": base,
        "version": base if tail == "Release" else f"{base}-{tail}",
        "shlib": num("LIBRAW_SHLIB_CURRENT"),
    }


def read_libraw_header(src: Path) -> dict | None:
    h = src / "libraw" / "libraw_version.h"
    if not h.is_file():
        return None
    return parse_libraw_version_h(h.read_text(encoding="utf-8", errors="replace"))


def read_marker(src: Path) -> dict | None:
    p = src / MARKER_NAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def current_libraw_state(src: Path, tags: dict[str, str]) -> dict | None:
    """現在の LibRaw-master の状態。マーカー優先、無ければヘッダの版からタグ→sha を逆引きする。"""
    if not src.is_dir():
        return None
    header = read_libraw_header(src) or {}
    marker = read_marker(src) or {}
    sha = marker.get("sha") or None
    origin = "マーカー"
    if not sha:
        sha = tags.get(header.get("base", ""))
        origin = "ヘッダのタグから推定" if sha else "不明"
    return {
        "sha": sha,
        "ref": marker.get("ref"),
        "version": header.get("version", "不明"),
        "shlib": header.get("shlib"),
        "origin": origin,
    }


def enhanced_origin_status(enh: Path) -> str:
    """libraw_enhanced 本体が origin より遅れていないかの報告（pull はしない）。"""
    if not (enh / ".git").exists():
        return "git リポジトリではないため確認できません"
    head = _run([GIT, "-C", str(enh), "rev-parse", "HEAD"])
    branch = _run([GIT, "-C", str(enh), "rev-parse", "--abbrev-ref", "HEAD"])
    if head.returncode != 0 or branch.returncode != 0:
        return "HEAD を取得できませんでした"
    name = branch.stdout.strip()
    if name == "HEAD":
        return "detached HEAD のため確認できません"
    r = _run([GIT, "-C", str(enh), "ls-remote", "origin", f"refs/heads/{name}"])
    if r.returncode != 0 or not r.stdout.strip():
        return f"origin/{name} を取得できませんでした: {r.stderr.strip() or '(該当 ref なし)'}"
    remote = r.stdout.split()[0]
    if remote == head.stdout.strip():
        return f"origin/{name} と同じです（{remote[:10]}）"
    return (f"origin/{name} と HEAD が異なります（local {head.stdout.strip()[:10]} / origin {remote[:10]}）。"
            "libraw_enhanced 本体が遅れている可能性があります（自動 pull はしません）")


def fetch_remote_version(cfg: dict, ref: str) -> str | None:
    tmpl = cfg["libraw_header_url"]
    if not tmpl:
        return None
    try:
        info = parse_libraw_version_h(fetch_text(tmpl.replace("{ref}", ref)))
        return info["version"] if info else None
    except UpdateError:
        return None


# ---------------------------------------------------------------------------
# LibRaw: setup.sh のピン留め
# ---------------------------------------------------------------------------

_PIN_RE = re.compile(r'^(\s*local libraw_ref=")[^"]*(")', re.M)


def read_setup_pin(setup_sh: Path) -> str | None:
    m = _PIN_RE.search(setup_sh.read_text(encoding="utf-8"))
    return None if not m else re.search(r'"([^"]*)"', m.group(0)).group(1)


def check_setup_pin_writable(setup_sh: Path) -> None:
    if not setup_sh.is_file():
        raise UpdateError(f"setup.sh が見つかりません: {setup_sh}")
    n = len(_PIN_RE.findall(setup_sh.read_text(encoding="utf-8")))
    if n != 1:
        raise UpdateError(f'setup.sh の `local libraw_ref="..."` が {n} 件見つかりました（ちょうど 1 件が必要）: {setup_sh}')


def write_setup_pin(setup_sh: Path, sha: str) -> None:
    check_setup_pin_writable(setup_sh)
    text = setup_sh.read_text(encoding="utf-8")
    setup_sh.write_text(_PIN_RE.sub(lambda m: m.group(1) + sha + m.group(2), text, count=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# LibRaw: ビルドと検証
# ---------------------------------------------------------------------------

def run_build(root: Path) -> bool:
    """LibRaw を再ビルドして libraw_enhanced を入れ直す。成功なら True。"""
    pixi = shutil.which("pixi")
    if not pixi:
        print("エラー: pixi が見つかりません", file=sys.stderr)
        return False
    for task in ("build-libraw", "install-libraw-enhanced"):
        print(f"\n--- pixi run {task} ---", flush=True)
        r = subprocess.run([pixi, "run", task], cwd=root)
        if r.returncode != 0:
            print(f"エラー: pixi run {task} が失敗しました (exit {r.returncode})", file=sys.stderr)
            return False
    return True


_VERIFY_CODE = r"""
import ctypes, json, sys
import libraw_enhanced
lib = ctypes.CDLL(sys.argv[1])
lib.libraw_version.restype = ctypes.c_char_p
print("VERSION_JSON:" + json.dumps({"version": lib.libraw_version().decode()}))
"""


def verify_build(root: Path, expected_base: str) -> list[str]:
    """ビルド後の検証。問題点のリストを返す（空なら OK）。"""
    problems: list[str] = []
    lib_dir = root / ".pixi" / "libraw-install" / "lib"
    dylib = lib_dir / "libraw.dylib"
    pixi = shutil.which("pixi")
    if not pixi:
        return ["pixi が見つかりません"]
    r = subprocess.run(
        [pixi, "run", "python", "-c", _VERIFY_CODE, str(dylib)],
        cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
    )
    m = re.search(r"VERSION_JSON:(\{.*\})", r.stdout)
    if r.returncode != 0 or not m:
        problems.append(f"libraw_enhanced の import / libraw_version() 取得に失敗: {(r.stderr or r.stdout).strip()[-600:]}")
    else:
        got = json.loads(m.group(1))["version"]
        if not got.startswith(expected_base):
            problems.append(f"libraw.dylib のバージョンが想定と違います: {got}（期待 {expected_base}）")
        else:
            print(f"検証: libraw.dylib のバージョン {got}")

    sos = sorted((root / "external" / "libraw_enhanced" / "libraw_enhanced").glob("_core*.so"))
    if not sos:
        problems.append("libraw_enhanced/_core*.so が見つかりません")
    for so in sos:
        o = subprocess.run(["otool", "-L", str(so)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        refs = re.findall(r"(libraw\.\d+\.dylib)", o.stdout)
        if o.returncode != 0 or not refs:
            problems.append(f"{so.name} が libraw.<N>.dylib を参照していません（otool -L）")
            continue
        for ref in sorted(set(refs)):
            if (lib_dir / ref).exists():
                print(f"検証: {so.name} -> {ref}（存在）")
            else:
                problems.append(f"{so.name} が参照する {ref} が {lib_dir} にありません")
    return problems


# ---------------------------------------------------------------------------
# LibRaw: 現像結果の前後比較（--verify-raw）
# ---------------------------------------------------------------------------

def _jsonable(v):
    """numpy 値・bytes を JSON にできる素の型へ変換する。"""
    if isinstance(v, bytes):
        return v.decode("latin-1")
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _raw_signature_main(out_json: str, files: list[str]) -> int:
    """隠し内部モード。imageset.py と同じ postprocess を行い、結果の署名を JSON/.npy に保存する。"""
    import numpy as np
    import libraw_enhanced as lre

    out = Path(out_json)
    records = []
    for i, path in enumerate(files):
        raw = lre.imread(path)
        try:
            info = raw.sizes
            meta = {n: _jsonable(getattr(info, n)) for n in (
                "cam_mul", "camera_make", "camera_model", "color_desc", "colors", "height",
                "is_xtrans", "pre_mul", "raw_height", "raw_width", "width")}
            cm = raw.color_matrix
            cinfo = raw.camera_info
            raw_image = np.ascontiguousarray(raw.raw_image)
            raw_sha = hashlib.sha256(raw_image.tobytes()).hexdigest()
            del raw_image
            img = raw.postprocess(
                output_color=lre.ColorSpace.ProPhotoRGB,
                demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE,
                output_bps=32,
                use_camera_wb=True,
                gamma=(1.0, 1.0),
                half_size=False,
                highlight_mode=5,
                defringe=True,
                defringe_green=True,
                lateral_ca_correction=True,
                axial_ca_correction=True,
                use_gpu_acceleration=True,
                preprocess=False,
            )
            img = np.ascontiguousarray(img)
            sub = np.ascontiguousarray(img[::4, ::4], dtype=np.float32)
            flat = sub.reshape(-1, sub.shape[-1]) if sub.ndim == 3 else sub.reshape(-1, 1)
            stats = {
                "min": [float(img[..., c].min()) for c in range(flat.shape[1])] if img.ndim == 3 else [float(img.min())],
                "max": [float(img[..., c].max()) for c in range(flat.shape[1])] if img.ndim == 3 else [float(img.max())],
                "mean": [float(img[..., c].mean(dtype=np.float64)) for c in range(flat.shape[1])] if img.ndim == 3 else [float(img.mean(dtype=np.float64))],
                "p0.1": [float(np.percentile(flat[:, c], 0.1)) for c in range(flat.shape[1])],
                "p99.9": [float(np.percentile(flat[:, c], 99.9)) for c in range(flat.shape[1])],
            }
            npy = out.with_name(f"{out.stem}.{i}.npy")
            np.save(npy, sub)
            records.append({
                "file": path,
                "camera": {"make": cinfo.get("make"), "model": cinfo.get("model")},
                "image_info": meta,
                "raw_sha256": raw_sha,
                "color_matrix": None if cm is None else _jsonable(np.asarray(cm)),
                "output_shape": list(img.shape),
                "output_dtype": str(img.dtype),
                "output_stats": stats,
                "output_sha256": hashlib.sha256(img.tobytes()).hexdigest(),
                "subsample_npy": str(npy),
            })
            del img, sub, flat
        finally:
            with contextlib.suppress(Exception):
                raw.close()
            gc.collect()
    out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def compute_raw_signatures(root: Path, files: list[str], out_dir: Path, label: str) -> list[dict]:
    """ファイルごとに別プロセスで署名を取得する（メモリ解放とクラッシュ隔離のため）。"""
    pixi = shutil.which("pixi")
    if not pixi:
        raise UpdateError("pixi が見つかりません")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, f in enumerate(files):
        out = out_dir / f"{label}-{i}.json"
        print(f"RAW 署名取得 ({label}): {f}", flush=True)
        r = subprocess.run(
            [pixi, "run", "python", str(Path(__file__).resolve()), "--_raw-signature", str(out), f],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        if r.returncode != 0 or not out.is_file():
            results.append({"file": f, "error": r.stdout[-800:]})
            print(f"  警告: 署名の取得に失敗しました: {f}", file=sys.stderr)
            continue
        results.append(json.loads(out.read_text(encoding="utf-8"))[0])
    return results


def compare_raw_signatures(before: list[dict], after: list[dict]) -> None:
    _section("RAW 現像結果の更新前後比較")
    try:
        import numpy as np
    except ImportError:
        np = None
    for b, a in zip(before, after):
        print(f"\n[{Path(b['file']).name}]")
        if "error" in b or "error" in a:
            # 片側だけ失敗した場合は「読めなくなった / 読めるようになった」という変化そのものを示す
            def last_line(rec):
                lines = [ln for ln in rec["error"].splitlines() if ln.strip()]
                return lines[-1].strip() if lines else "(出力なし)"
            print(f"  更新前: {'失敗 - ' + last_line(b) if 'error' in b else '成功'}")
            print(f"  更新後: {'失敗 - ' + last_line(a) if 'error' in a else '成功'}")
            if ("error" in b) != ("error" in a):
                print("  !!! 読み込み可否が変わりました")
            continue
        print(f"  カメラ: {a['camera']['make']} {a['camera']['model']}")
        print(f"  RAW データ(raw_image)一致: {'はい' if b['raw_sha256'] == a['raw_sha256'] else 'いいえ（デコード結果が変化）'}")
        changed = [(k, b["image_info"].get(k), a["image_info"].get(k))
                   for k in sorted(set(b["image_info"]) | set(a["image_info"]))
                   if b["image_info"].get(k) != a["image_info"].get(k)]
        if b["camera"] != a["camera"]:
            changed.append(("camera", b["camera"], a["camera"]))
        if b["color_matrix"] != a["color_matrix"]:
            changed.append(("color_matrix", b["color_matrix"], a["color_matrix"]))
        if changed:
            print("  メタデータの変化:")
            for k, o, n in changed:
                print(f"    {k}: {o} -> {n}")
        else:
            print("  メタデータの変化: なし")
        same = b["output_sha256"] == a["output_sha256"] and b["output_shape"] == a["output_shape"]
        print(f"  現像出力一致: {'はい（ビット単位で同一）' if same else 'いいえ'}")
        if same:
            continue
        if b["output_shape"] != a["output_shape"]:
            print(f"    shape: {b['output_shape']} -> {a['output_shape']}")
        elif np is not None:
            x = np.load(b["subsample_npy"])
            y = np.load(a["subsample_npy"])
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            print(f"    1/4 間引き比較: max|diff|={d.max():.6g}  mean|diff|={d.mean():.6g}")
        for stat in ("min", "max", "mean", "p0.1", "p99.9"):
            if b["output_stats"][stat] != a["output_stats"][stat]:
                fmt = lambda v: "[" + ", ".join(f"{t:.6g}" for t in v) + "]"
                print(f"    {stat}: {fmt(b['output_stats'][stat])} -> {fmt(a['output_stats'][stat])}")


# ---------------------------------------------------------------------------
# LibRaw: 差分レポート
# ---------------------------------------------------------------------------

def _copy_without_artifacts(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(*_BUILD_ARTIFACT_PATTERNS))


def fetch_compare_commits(cfg: dict, old: str | None, new: str) -> list[str]:
    tmpl = cfg["libraw_compare_api"]
    if not tmpl:
        return ["（compare API は無効化されています）"]
    if not old:
        return ["（旧コミットが不明なため上流コミット一覧は取得できません）"]
    url = tmpl.replace("{old}", old).replace("{new}", new)
    try:
        data = json.loads(fetch_text(url))
        commits = data.get("commits", [])
    except (UpdateError, ValueError) as e:
        return [f"（上流コミット一覧を取得できませんでした: {e}）"]
    lines = [f"status={data.get('status')} ahead_by={data.get('ahead_by')} 取得={len(commits)} 件"]
    for c in commits:
        info = c.get("commit", {})
        date = (info.get("author") or {}).get("date", "")[:10]
        title = (info.get("message") or "").splitlines()[0] if info.get("message") else ""
        lines.append(f"  {date} {c.get('sha', '')[:9]} {title}")
    ahead = data.get("ahead_by") or 0
    if ahead > len(commits):
        lines.append(f"  ... ほか {ahead - len(commits)} 件（compare API は最大 250 件）")
    return lines


def build_libraw_report(cfg: dict, ctx: Context, old: dict | None, new_info: dict, new_sha: str,
                        old_tree: Path, new_tree: Path, diff_cwd: Path, old_label: str) -> list[str]:
    """レポート本文を作り、完全な差分を report dir に保存する。"""
    out: list[str] = []
    old_ver = old["version"] if old else "なし"
    old_sha = (old or {}).get("sha")
    out.append(f"LibRaw {old_ver} ({(old_sha or '不明')[:10]}) -> {new_info['version']} ({new_sha[:10]})")
    old_shlib = (old or {}).get("shlib")
    out.append(f"SHLIB_CURRENT: {old_shlib} -> {new_info['shlib']}")
    if old_shlib is not None and old_shlib != new_info["shlib"]:
        out.append("!!! 警告: LIBRAW_SHLIB_CURRENT が変わりました（ABI 変更）。libraw_enhanced は再ビルドされます。"
                   " .app のビルド（libraw.<N>.dylib の同梱）も確認してください。")
    if old and old.get("version", "不明") != "不明":
        om = re.match(r"(\d+)\.(\d+)\.(\d+)", old["version"])
        if om and tuple(map(int, om.groups())) > (new_info["major"], new_info["minor"], new_info["patch"]):
            out.append(f"!!! 警告: ヘッダの版番号が下がります（{old['version']} -> {new_info['version']}）。"
                       "master は次期版の開発ブランチで、版番号が未更新のことがあります（タグ 0.22.x は 0.22-stable 側）。"
                       " 内容が旧版の上位とは限りません。")
    out.append("")
    out.append("[上流コミット一覧]")
    out += fetch_compare_commits(cfg, old_sha, new_sha)
    out.append("")
    out.append("[Changelog.txt の追加行]")
    old_cl = old_tree / "Changelog.txt"
    new_cl = new_tree / "Changelog.txt"
    if new_cl.is_file():
        a = old_cl.read_text(encoding="utf-8", errors="replace").splitlines() if old_cl.is_file() else []
        b = new_cl.read_text(encoding="utf-8", errors="replace").splitlines()
        added = [ln[1:] for ln in difflib.unified_diff(a, b, lineterm="", n=0)
                 if ln.startswith("+") and not ln.startswith("+++")]
        out += added or ["（追加行なし）"]
    else:
        out.append("（Changelog.txt なし）")
    out.append("")
    out.append(f"[ソース差分 stat] ({old_label} -> 新)")
    rep = ctx.report_dir()
    stat = _git_diff_no_index(diff_cwd, old_tree.name, new_tree.name, stat=True)
    out.append(stat.rstrip() or "（差分なし）")
    (rep / "libraw-source.diff").write_text(
        _git_diff_no_index(diff_cwd, old_tree.name, new_tree.name, stat=False), encoding="utf-8")
    out.append("")
    out.append("[公開ヘッダ libraw/ の差分 stat]（libraw_enhanced が使う API）")
    hstat = _git_diff_no_index(diff_cwd, f"{old_tree.name}/libraw", f"{new_tree.name}/libraw", stat=True)
    out.append(hstat.rstrip() or "（差分なし）")
    (rep / "libraw-headers.diff").write_text(
        _git_diff_no_index(diff_cwd, f"{old_tree.name}/libraw", f"{new_tree.name}/libraw", stat=False), encoding="utf-8")
    out.append("")
    out.append(f"完全な差分: {rep / 'libraw-source.diff'}")
    out.append(f"           {rep / 'libraw-headers.diff'}")
    return out


# ---------------------------------------------------------------------------
# LibRaw: 更新フロー
# ---------------------------------------------------------------------------

def update_libraw(args, ctx: Context) -> str:
    """戻り値: 'updated' / 'latest' / 'failed' / 'checked'"""
    cfg = _cfg()
    _section("LibRaw")
    enh = ctx.root / "external" / "libraw_enhanced"
    src = enh / "external" / "LibRaw-master"
    setup_sh = ctx.root / "setup.sh"

    try:
        refs = ls_remote(cfg["libraw_git_url"])
        new_sha = resolve_ref(refs, args.libraw_ref)
    except UpdateError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return "failed"
    tags = tags_of(refs)
    cur = current_libraw_state(src, tags)

    print(f"現在     : " + (f"{cur['version']} / sha {(cur['sha'] or '不明')} / SHLIB {cur['shlib']}（sha の出所: {cur['origin']}）"
                            if cur else "LibRaw-master なし"))
    remote_ver = fetch_remote_version(cfg, new_sha)
    print(f"上流     : {args.libraw_ref} -> {new_sha}" + (f"（{remote_ver}）" if remote_ver else ""))
    lt = latest_tag(refs)
    print(f"最新タグ : {lt or '不明'}" + (f"（{tags[lt][:10]}）" if lt else ""))
    print(f"libraw_enhanced 本体: {enhanced_origin_status(enh)}")

    if cur and remote_ver:
        cm, rm = re.match(r"(\d+)\.(\d+)\.(\d+)", cur["version"]), re.match(r"(\d+)\.(\d+)\.(\d+)", remote_ver)
        if cm and rm and tuple(map(int, rm.groups())) < tuple(map(int, cm.groups())):
            print(f"注意: 上流 {args.libraw_ref} のヘッダ版番号（{remote_ver}）は現在（{cur['version']}）より小さい値です。"
                  "master は開発ブランチで版番号が未更新のことがあり、タグ版（0.22-stable 系）とは別系統です。")

    up_to_date = bool(cur and cur["sha"] and cur["sha"] == new_sha)
    if up_to_date and not args.force:
        print("最新です（LibRaw は更新不要）")
        return "latest"
    if args.check:
        print("更新あり" if not up_to_date else "（--force 指定だが --check のため何もしません）")
        return "checked"

    # --- ここから実更新 ---
    try:
        check_setup_pin_writable(setup_sh)
    except UpdateError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return "failed"

    work = ctx.work / "libraw"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    old_sha = cur["sha"] if cur else None
    try:
        print("\n新ソースを取得中...", flush=True)
        new_archive = work / "new.tar.gz"
        fetch_file(cfg["libraw_archive_url"].replace("{ref}", new_sha), new_archive)
        new_top = extract_archive(new_archive, work / "new-extract")
        new_tree = work / "new"
        new_top.rename(new_tree)
        new_info = read_libraw_header(new_tree)
        if not new_info:
            raise UpdateError("新ソースに libraw/libraw_version.h が見つからない、または読めません")

        old_tree = None
        old_label = "旧(現物ディレクトリ・生成物除外の近似)"
        if cur is not None:
            if old_sha:
                try:
                    old_archive = work / "old.tar.gz"
                    fetch_file(cfg["libraw_archive_url"].replace("{ref}", old_sha), old_archive)
                    old_top = extract_archive(old_archive, work / "old-extract")
                    old_tree = work / "old"
                    old_top.rename(old_tree)
                    old_label = f"旧 pristine {old_sha[:10]}"
                except UpdateError as e:
                    print(f"警告: 旧ソースのアーカイブを取得できません（{e}）。現物ディレクトリと比較します", file=sys.stderr)
            if old_tree is None:
                old_tree = work / "old"
                _copy_without_artifacts(src, old_tree)
        else:
            old_tree = work / "old"
            old_tree.mkdir()
            old_label = "旧なし"

        report = build_libraw_report(cfg, ctx, cur, new_info, new_sha, old_tree, new_tree, work, old_label)

        # 更新前の現像結果を、現在インストール済みのビルドで取得する
        sigs_before = None
        if args.verify_raw and not args.no_build:
            sigs_before = compute_raw_signatures(ctx.root, args.verify_raw, work / "raw", "before")
        elif args.verify_raw and args.no_build:
            print("注意: --no-build のため --verify-raw はスキップします")

        # --- 入れ替え ---
        old_setup_text = setup_sh.read_text(encoding="utf-8")
        prev = ctx.backups / "LibRaw-master.prev"
        swapped_old = False
        ctx.backups.mkdir(parents=True, exist_ok=True)
        if src.exists():
            if prev.exists():
                shutil.rmtree(prev)
            shutil.move(str(src), str(prev))
            swapped_old = True
        try:
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(new_tree), str(src))
            marker = {
                "ref": args.libraw_ref, "sha": new_sha, "version": new_info["version"],
                "shlib": new_info["shlib"],
                "installed_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            (src / MARKER_NAME).write_text(json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            write_setup_pin(setup_sh, new_sha)
        except Exception:
            _rollback_libraw(src, prev if swapped_old else None, setup_sh, old_setup_text)
            raise
        print(f"\nLibRaw ソースを入れ替えました: {src}")
        if swapped_old:
            print(f"旧ソースの退避先: {prev}")
        print(f"setup.sh の libraw_ref を {new_sha} に更新しました")

        print()
        for line in report:
            print(line)

        if args.no_build:
            print("\n--no-build: ビルドは行いません。次を実行してください:")
            print("  pixi run build-libraw")
            print("  pixi run install-libraw-enhanced")
            return "updated"

        ok = run_build(ctx.root)
        problems: list[str] = []
        if ok:
            problems = verify_build(ctx.root, new_info["base"])
            for p in problems:
                print(f"検証エラー: {p}", file=sys.stderr)
        if not ok or problems:
            print("\nエラー: ビルドまたは検証に失敗しました。旧ソースへ戻します", file=sys.stderr)
            _rollback_libraw(src, prev if swapped_old else None, setup_sh, old_setup_text)
            if swapped_old:
                print("旧ソースを再ビルドします...")
                if run_build(ctx.root):
                    print("旧版の再ビルドに成功しました")
                else:
                    print("警告: 旧版の再ビルドにも失敗しました。手動で pixi run build-libraw を確認してください", file=sys.stderr)
            return "failed"

        print("\nビルドと検証に成功しました")
        if sigs_before is not None:
            sigs_after = compute_raw_signatures(ctx.root, args.verify_raw, work / "raw", "after")
            compare_raw_signatures(sigs_before, sigs_after)
        return "updated"
    except UpdateError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return "failed"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _rollback_libraw(src: Path, prev: Path | None, setup_sh: Path, old_setup_text: str) -> None:
    """src を旧ソースに戻し、setup.sh を元の内容に戻す。"""
    if prev is not None:
        if src.exists():
            shutil.rmtree(src)
        shutil.move(str(prev), str(src))
    setup_sh.write_text(old_setup_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# lensfun
# ---------------------------------------------------------------------------

def lensfun_data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))


def lensfun_db_version() -> int:
    """liblensfun < 0.3.95 は DB 形式 1、それ以降は 2。"""
    forced = os.environ.get("SHADEWAVE_LENSFUN_DB_VERSION", "").strip()
    if forced:
        return int(forced)
    try:
        import lensfunpy
        return 2 if tuple(lensfunpy.lensfun_version[:3]) >= (0, 3, 95) else 1
    except Exception:
        return 1


def lensfun_user_dir(n: int) -> Path:
    return lensfun_data_home() / "lensfun" / "updates" / f"version_{n}"


def read_local_timestamp(d: Path) -> int | None:
    try:
        return int((d / "timestamp.txt").read_text().strip())
    except Exception:
        return None


def _join_url(base: str, name: str) -> str:
    return base.rstrip("/") + "/" + name


def find_remote_lensfun(cfg: dict, n: int) -> list[tuple[str, int]]:
    """N を配布しているベース URL を (base, timestamp) で優先順に返す。"""
    found = []
    errors = []
    for base in cfg["lensfun_db_urls"]:
        try:
            data = json.loads(fetch_text(_join_url(base, "versions.json")))
            if n in data[1]:
                found.append((base, int(data[0])))
        except (UpdateError, ValueError, IndexError, TypeError) as e:
            errors.append(f"{base}: {e}")
    if not found:
        raise UpdateError(f"lensfun DB version_{n} を配布するサーバーが見つかりません: " + " / ".join(errors))
    return found


def _version_tuple(s: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", s)[:4])


def report_lensfunpy_versions(cfg: dict) -> None:
    try:
        import lensfunpy
        installed = f"{getattr(lensfunpy, '__version__', '?')}（liblensfun {'.'.join(map(str, lensfunpy.lensfun_version))}）"
        installed_v = getattr(lensfunpy, "__version__", "")
    except Exception:
        installed, installed_v = "未インストール", ""
    print(f"lensfunpy: {installed}")
    url = cfg["lensfun_pypi_url"]
    if not url:
        return
    try:
        latest = json.loads(fetch_text(url))["info"]["version"]
    except Exception as e:
        print(f"警告: PyPI の lensfunpy 最新版を取得できませんでした: {e}", file=sys.stderr)
        return
    print(f"PyPI 最新 lensfunpy: {latest}")
    try:
        if installed_v and _version_tuple(latest) > _version_tuple(installed_v):
            print("  新しい lensfunpy があります。同梱 DB / liblensfun も更新されます:")
            print("    pixi run python -m pip install -U lensfunpy")
    except Exception:
        pass


def validate_lensfun_dir(d: Path) -> list[Path]:
    xmls = sorted(d.glob("*.xml"))
    if len(xmls) < 10:
        raise UpdateError(f"検証失敗: xml が少なすぎます ({len(xmls)} 個 < 10)")
    for x in xmls:
        try:
            ET.parse(x)
        except ET.ParseError as e:
            raise UpdateError(f"検証失敗: {x.name} が XML として不正です: {e}")
    try:
        import lensfunpy
    except Exception:
        print("注意: lensfunpy が import できないため Database 読み込み検証はスキップします")
        return xmls
    try:
        db = lensfunpy.Database(paths=[str(x) for x in xmls], load_common=False, load_bundled=False)
        n_cam, n_lens = len(db.cameras), len(db.lenses)
    except Exception as e:
        raise UpdateError(f"検証失敗: lensfunpy.Database で読み込めません: {e}")
    if n_cam <= 0 or n_lens <= 0:
        raise UpdateError(f"検証失敗: カメラ {n_cam} / レンズ {n_lens}（0 件）")
    print(f"検証: lensfunpy で読み込み成功（カメラ {n_cam} / レンズ {n_lens}）")
    return xmls


def _plain(elem: ET.Element) -> ET.Element:
    """空白テキストを除去した複製を返す（正規化した比較のため）。"""
    c = ET.fromstring(ET.tostring(elem))
    for e in c.iter():
        e.text = (e.text or "").strip() or None
        e.tail = None
    return c


def _canon(elem: ET.Element) -> bytes:
    return ET.tostring(_plain(elem))


def _untranslated(elem: ET.Element, tag: str) -> str:
    for c in elem.findall(tag):
        if "lang" not in c.attrib:
            return (c.text or "").strip()
    return ""


def load_lensfun_items(d: Path) -> tuple[dict, dict]:
    cams: dict = {}
    lenses: dict = {}
    for x in sorted(d.glob("*.xml")):
        try:
            root = ET.parse(x).getroot()
        except ET.ParseError:
            continue
        for cam in root.iter("camera"):
            key = (_untranslated(cam, "maker"), _untranslated(cam, "model"), _untranslated(cam, "variant"))
            cams[key] = cam
        for lens in root.iter("lens"):
            mounts = tuple((m.text or "").strip() for m in lens.findall("mount"))
            lenses[(_untranslated(lens, "maker"), _untranslated(lens, "model"), mounts)] = lens
    return cams, lenses


def _cam_name(k: tuple) -> str:
    return f"{k[0]} {k[1]}" + (f" [{k[2]}]" if k[2] else "")


def _lens_name(k: tuple) -> str:
    return f"{k[0]} {k[1]} ({', '.join(k[2])})"


def _changed_tags(a: ET.Element, b: ET.Element) -> list[str]:
    def group(e):
        g: dict = {}
        for c in e:
            g.setdefault(c.tag, []).append(_canon(c))
        return g
    ga, gb = group(a), group(b)
    return sorted(t for t in set(ga) | set(gb) if sorted(ga.get(t, [])) != sorted(gb.get(t, [])))


def lensfun_semantic_diff(old_dir: Path | None, new_dir: Path) -> list[str]:
    nc, nl = load_lensfun_items(new_dir)
    out: list[str] = []
    if old_dir is None or not old_dir.is_dir():
        out.append("初回インストール")
        out.append(f"カメラ: {len(nc)} / レンズ: {len(nl)}")
        return out
    oc, ol = load_lensfun_items(old_dir)
    out.append(f"カメラ: {len(oc)} -> {len(nc)} / レンズ: {len(ol)} -> {len(nl)}")

    def section(title, keys, namer, extra=None):
        out.append("")
        out.append(f"[{title}] {len(keys)} 件")
        for k in sorted(keys):
            out.append(f"  {namer(k)}" + (f"  ({extra(k)})" if extra else ""))

    section("追加されたカメラ", nc.keys() - oc.keys(), _cam_name)
    section("追加されたレンズ", nl.keys() - ol.keys(), _lens_name)
    section("削除されたカメラ", oc.keys() - nc.keys(), _cam_name)
    section("削除されたレンズ", ol.keys() - nl.keys(), _lens_name)
    cc = [k for k in oc.keys() & nc.keys() if _canon(oc[k]) != _canon(nc[k])]
    lc = [k for k in ol.keys() & nl.keys() if _canon(ol[k]) != _canon(nl[k])]
    section("変更されたカメラ", cc, _cam_name, lambda k: "変更要素: " + ", ".join(_changed_tags(oc[k], nc[k])))
    section("変更されたレンズ", lc, _lens_name, lambda k: "変更要素: " + ", ".join(_changed_tags(ol[k], nl[k])))
    return out


def update_lensfun(args, ctx: Context) -> str:
    cfg = _cfg()
    _section("lensfun DB")
    n = lensfun_db_version()
    target = lensfun_user_dir(n)
    local_ts = read_local_timestamp(target)
    print(f"DB 形式バージョン: {n}")
    print(f"ユーザー DB      : {target}")
    report_lensfunpy_versions(cfg)

    try:
        remotes = find_remote_lensfun(cfg, n)
    except UpdateError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return "failed"
    remote_ts = remotes[0][1]
    print(f"ローカル DB 日時 : {_ts(local_ts)}" + (f"（{local_ts}）" if local_ts is not None else ""))
    print(f"上流 DB 日時     : {_ts(remote_ts)}（{remote_ts}） from {remotes[0][0]}")

    up_to_date = local_ts is not None and remote_ts <= local_ts
    if up_to_date and not args.force:
        print("最新です（lensfun DB は更新不要）")
        return "latest"
    if args.check:
        print("更新あり" if not up_to_date else "（--force 指定だが --check のため何もしません）")
        return "checked"

    work = ctx.work / "lensfun"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        # ダウンロード → 展開 → 検証（既存 DB には触れない）
        new_dir = None
        last_err = None
        for base, ts in remotes:
            try:
                print(f"\nDB を取得中: {_join_url(base, f'version_{n}.tar.bz2')}", flush=True)
                archive = work / f"version_{n}.tar.bz2"
                fetch_file(_join_url(base, f"version_{n}.tar.bz2"), archive)
                top = work / "extract"
                extract_archive_flat(archive, top)
                new_dir = work / "new"
                new_dir.mkdir()
                for x in top.glob("*.xml"):
                    shutil.copy2(x, new_dir / x.name)
                validate_lensfun_dir(new_dir)
                remote_ts = ts
                break
            except UpdateError as e:
                last_err = e
                new_dir = None
                print(f"警告: {base} からの取得・検証に失敗: {e}", file=sys.stderr)
        if new_dir is None:
            raise last_err or UpdateError("lensfun DB を取得できませんでした")
        (new_dir / "timestamp.txt").write_text(f"{remote_ts}\n", encoding="utf-8")

        # 差分レポート用に旧 DB を作業ディレクトリへ複製（git diff の相対パス用）
        old_copy = work / "old"
        has_old = target.is_dir()
        if has_old:
            shutil.copytree(target, old_copy)
        rep = ctx.report_dir()
        report = lensfun_semantic_diff(old_copy if has_old else None, new_dir)
        if has_old:
            stat = _git_diff_no_index(work, "old", "new", stat=True)
            report += ["", "[ファイル単位の差分 stat]", stat.rstrip() or "（差分なし）"]
            (rep / "lensfun-db.diff").write_text(_git_diff_no_index(work, "old", "new", stat=False), encoding="utf-8")
            report += ["", f"完全な差分: {rep / 'lensfun-db.diff'}"]

        # 入れ替え
        prev = ctx.backups / f"lensfun-version_{n}.prev"
        ctx.backups.mkdir(parents=True, exist_ok=True)
        moved_old = False
        if target.exists():
            if prev.exists():
                shutil.rmtree(prev)
            shutil.move(str(target), str(prev))
            moved_old = True
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(new_dir), str(target))
        except Exception:
            if moved_old:
                if target.exists():
                    shutil.rmtree(target)
                shutil.move(str(prev), str(target))
            raise
        print(f"\nlensfun DB を更新しました: {target}（{_ts(remote_ts)}）")
        if moved_old:
            print(f"旧 DB の退避先: {prev}")
        print()
        for line in report:
            print(line)
        print()
        print("開発実行（pixi run python main.py など）は次回起動時にこの DB を自動で読みます。")
        print(".app へは次の `pixi run build-macos-app` で同梱されます。")
        return "updated"
    except UpdateError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return "failed"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def extract_archive_flat(archive: Path, dest: Path) -> None:
    """tar.bz2 を展開する。xml が直下に無く単一サブディレクトリ内にある場合はそこを dest に引き上げる。"""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")
    if not list(dest.glob("*.xml")):
        subdirs = [p for p in dest.iterdir() if p.is_dir()]
        if len(subdirs) == 1:
            inner = subdirs[0]
            for p in inner.iterdir():
                shutil.move(str(p), str(dest / p.name))
            inner.rmdir()


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="lensfun DB と LibRaw を上流の最新に更新する")
    p.add_argument("--only", choices=("lensfun", "libraw"), help="片方だけ処理する（既定は両方）")
    p.add_argument("--check", action="store_true", help="現状と上流を表示するだけで何も変更しない")
    p.add_argument("--libraw-ref", default="master", help="LibRaw の追従先（ブランチ / タグ / 40桁 sha。既定 master）")
    p.add_argument("--force", action="store_true", help="最新でも入れ直す")
    p.add_argument("--no-build", action="store_true", help="LibRaw のソース差し替えのみでビルド・検証を行わない")
    p.add_argument("--verify-raw", nargs="+", metavar="FILE", help="更新前後で現像結果を比較する RAW ファイル")
    p.add_argument("--root", default=str(_repo_root()), help="リポジトリルート（既定: scripts/ の親）")
    p.add_argument("--_raw-signature", dest="raw_signature", metavar="OUT_JSON", help=argparse.SUPPRESS)
    p.add_argument("raw_files", nargs="*", help=argparse.SUPPRESS)
    return p


def _git_summary(root: Path) -> None:
    if not (root / ".git").exists():
        return
    for title, cmd in (("git status --short", ["status", "--short"]), ("git diff --stat", ["diff", "--stat"])):
        r = _run([GIT, "-C", str(root), *cmd])
        print(f"$ {title}")
        print(r.stdout.rstrip() or "（変更なし）")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.raw_signature:
        return _raw_signature_main(args.raw_signature, args.raw_files)
    if args.raw_files:
        print("エラー: 不明な引数: " + " ".join(args.raw_files), file=sys.stderr)
        return 2

    root = Path(args.root).resolve()
    ctx = Context(root)
    results: dict[str, str] = {}
    try:
        if args.only in (None, "lensfun"):
            results["lensfun DB"] = update_lensfun(args, ctx)
        if args.only in (None, "libraw"):
            results["LibRaw"] = update_libraw(args, ctx)
    finally:
        shutil.rmtree(ctx.work, ignore_errors=True)

    label = {"updated": "更新した", "latest": "最新", "failed": "失敗", "checked": "確認のみ（--check）"}
    _section("サマリ")
    for name, st in results.items():
        print(f"  {name}: {label.get(st, st)}")
    if ctx.report_dir_if_any:
        print(f"レポート: {ctx.report_dir_if_any}")
    _git_summary(root)
    return 1 if "failed" in results.values() else 0


if __name__ == "__main__":
    sys.exit(main())
