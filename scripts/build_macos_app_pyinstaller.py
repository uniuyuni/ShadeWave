#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
現在アクティブな Python（pixi / venv を問わず `python` で解決される環境）を使い、
PyInstaller で macOS 用 .app をビルドする。

前提:
  pip install pyinstaller

使い方:
  cd /path/to/platypus
  pixi run python scripts/build_macos_app_pyinstaller.py
  # または
  python scripts/build_macos_app_pyinstaller.py

出力:
  dist/Shade Wave.app

注意:
  - これは「依存を可能な限り取り込む」第一歩です。libvips・libomp・Torch 周辺など、
    ネイティブライブラリは環境によって追加の --add-binary / フックが必要になることがあります。
  - 署名・公証は別作業です。
  - config.json などのユーザー編集設定は起動時に ~/Pictures/Shade Wave へコピーされます。
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import os
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _app_version(root: Path) -> str | None:
    """define.py の VERSION を読み取る（重い依存を避けるため正規表現で抽出）。"""
    define_py = root / "define.py"
    try:
        text = define_py.read_text(encoding="utf-8")
    except Exception as e:
        print(f"警告: define.py を読めませんでした: {e}", file=sys.stderr)
        return None
    m = re.search(r"""^VERSION\s*=\s*["']([^"']+)["']""", text, re.MULTILINE)
    if not m:
        print("警告: define.py に VERSION が見つかりませんでした", file=sys.stderr)
        return None
    return m.group(1)


def _set_bundle_version(app_path: Path, version: str) -> None:
    """Info.plist の CFBundleShortVersionString / CFBundleVersion を define.VERSION に同期する。

    macOS 標準の About <App> ダイアログはこの値を表示する。署名前に実行すること。
    """
    plist_path = app_path / "Contents" / "Info.plist"
    if not plist_path.is_file():
        print("警告: Info.plist が見つかりません:", plist_path, file=sys.stderr)
        return
    try:
        with open(plist_path, "rb") as f:
            pl = plistlib.load(f)
        pl["CFBundleShortVersionString"] = version
        pl["CFBundleVersion"] = version
        with open(plist_path, "wb") as f:
            plistlib.dump(pl, f)
        print(f"Info.plist のバージョンを {version} に設定しました")
    except Exception as e:
        print(f"警告: Info.plist のバージョン設定に失敗しました: {e}", file=sys.stderr)


def _build_icns_with_pillow(png: Path, icns: Path) -> Path | None:
    try:
        from PIL import Image
    except Exception as e:
        print(f"警告: Pillow での .icns 生成を利用できません: {e}", file=sys.stderr)
        return None

    try:
        with Image.open(png) as image:
            image.save(
                icns,
                format="ICNS",
                sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)],
            )
    except Exception as e:
        print(f"警告: Pillow での .icns 生成に失敗: {e}", file=sys.stderr)
        return None

    print(f"アイコン生成(Pillow): {icns}", file=sys.stderr)
    return icns


def _build_icns_from_png(png: Path, out_dir: Path, base_name: str = "Shade Wave") -> Path | None:
    """指定された PNG から .icns を生成して返す。失敗時は None。"""
    if not png.is_file():
        print(f"警告: アイコン PNG が見つかりません: {png}", file=sys.stderr)
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    icns = out_dir / f"{base_name}.icns"
    if not shutil.which("sips") or not shutil.which("iconutil"):
        print("警告: sips/iconutil が見つからないため .icns を生成しません。", file=sys.stderr)
        return _build_icns_with_pillow(png, icns)

    iconset = out_dir / f"{base_name}.iconset"
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir()

    # (px, filename) — Apple 推奨 iconset の全エントリ
    entries = [
        (16, "icon_16x16.png"),
        (32, "icon_16x16@2x.png"),
        (32, "icon_32x32.png"),
        (64, "icon_32x32@2x.png"),
        (128, "icon_128x128.png"),
        (256, "icon_128x128@2x.png"),
        (256, "icon_256x256.png"),
        (512, "icon_256x256@2x.png"),
        (512, "icon_512x512.png"),
        (1024, "icon_512x512@2x.png"),
    ]
    for size, name in entries:
        dst = iconset / name
        try:
            subprocess.run(
                ["sips", "-z", str(size), str(size), str(png), "--out", str(dst)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as e:
            print(f"警告: sips でのリサイズに失敗 ({size}x{size}): {e}", file=sys.stderr)
            return None

    try:
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(icns)],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"警告: iconutil 失敗: {e}", file=sys.stderr)
        return _build_icns_with_pillow(png, icns)

    print(f"アイコン生成: {icns}", file=sys.stderr)
    return icns


def _strip_lensfun_duplicate_dylibs(app_path: Path) -> None:
    """
    lensfunpy が同梱する gettext/glib が opencv(gnutls) / libvips とバージョン衝突するため、
    conda lib/ に一本化するために重複ファイルを削除する。
    """
    dot = app_path / "Contents" / "Frameworks" / "lensfunpy" / "__dot__dylibs"
    if not dot.is_dir():
        return
    for name in (
        "libintl.8.dylib",
        "libglib-2.0.0.dylib",
        "libgobject-2.0.0.dylib",
        "libgio-2.0.0.dylib",
        "libgmodule-2.0.0.dylib",
    ):
        p = dot / name
        if p.is_file():
            p.unlink()
            print("lensfunpy 重複除去:", p, file=sys.stderr)


def _lensfun_user_db_dir() -> Path:
    """update_lensfun_libraw.py が更新するユーザー lensfun DB（$XDG_DATA_HOME/lensfun/updates/version_N）。

    N は liblensfun < 0.3.95 なら 1、以降は 2（更新スクリプトと同じ規則。互いに import せず独立させている）。
    """
    data_home = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    try:
        import lensfunpy

        n = 2 if tuple(lensfunpy.lensfun_version[:3]) >= (0, 3, 95) else 1
    except Exception:
        n = 1
    return data_home / "lensfun" / "updates" / f"version_{n}"


def _bundle_updated_lensfun_db(app_path: Path) -> None:
    """更新済みのユーザー lensfun DB を .app 内の lensfunpy/db_files へ上書き同梱する。

    wheel 同梱の DB は古い（lensfunpy 1.18.0 は 2023 年 7 月時点）。開発実行は起動時にユーザー DB を
    読むが .app は読まないため、ビルド時に同梱 DB を差し替える。署名前に実行すること。
    """
    src = _lensfun_user_db_dir()
    xmls = sorted(src.glob("*.xml")) if src.is_dir() else []
    stamp = src / "timestamp.txt"
    if not xmls or not stamp.is_file():
        print(
            "lensfun DB 更新なし: wheel 同梱の DB を使います（pixi run update-lensfun-libraw で更新できます）",
            file=sys.stderr,
        )
        return
    target = app_path / "Contents" / "Resources" / "lensfunpy" / "db_files"
    if not target.is_dir():
        # Frameworks 側は Resources への symlink なので実体を解決して書き込む
        target = (app_path / "Contents" / "Frameworks" / "lensfunpy" / "db_files").resolve()
    if not target.is_dir():
        print("警告: .app 内に lensfunpy/db_files が見つからないため lensfun DB を同梱できません", file=sys.stderr)
        return
    for old in target.glob("*.xml"):
        old.unlink()
    for x in xmls:
        shutil.copy2(x, target / x.name)
    shutil.copy2(stamp, target / "timestamp.txt")
    try:
        ts_text = datetime.datetime.fromtimestamp(int(stamp.read_text().strip())).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        ts_text = "不明"
    print(f"lensfun DB を同梱しました: {len(xmls)} ファイル（DB 日時 {ts_text}）-> {target}")


def _create_framework_lib_symlinks(app_path: Path) -> None:
    """
    Frameworks/lib/*.dylib への参照を期待する拡張向けに、ルート直下へ symlink を作成する。
    lensfunpy 重複除去後などに壊れた symlink が残ると codesign/Finder が app を壊れた
    bundle と扱うため、dangling symlink は必ず張り替える。
    """
    fw = app_path / "Contents" / "Frameworks"
    resources = app_path / "Contents" / "Resources"
    libdir = fw / "lib"
    if not libdir.is_dir():
        return

    def ensure_link(link: Path, target: Path) -> None:
        if link.is_symlink() and not link.exists():
            link.unlink()
        if link.exists() or link.is_symlink():
            return
        try:
            link.symlink_to(target)
        except OSError:
            pass

    for dylib in sorted(libdir.glob("*.dylib")):
        ensure_link(fw / dylib.name, Path("lib") / dylib.name)
        if resources.is_dir():
            ensure_link(resources / dylib.name, Path("../Frameworks/lib") / dylib.name)


def _replace_pil_harfbuzz(app_path: Path) -> None:
    """PIL 同梱 harfbuzz を conda 版で置換し、pango/cairo とのシンボル不整合を回避する。"""
    src = Path(sys.prefix) / "lib" / "libharfbuzz.0.dylib"
    dst = app_path / "Contents" / "Frameworks" / "PIL" / "__dot__dylibs" / "libharfbuzz.0.dylib"
    if src.is_file() and dst.parent.is_dir():
        try:
            import shutil
            shutil.copy2(src, dst)
            print("PIL harfbuzz 置換:", dst, file=sys.stderr)
        except OSError as e:
            print(f"警告: PIL harfbuzz 置換失敗: {e}", file=sys.stderr)


def _patch_cv2_iconv_to_system(app_path: Path) -> None:
    """
    cv2/ffmpeg 系は _iconv を要求し、conda libiconv(gnu) だと失敗する場合がある。
    cv2 由来バイナリのみ /usr/lib/libiconv.2.dylib に書き換える。
    """
    fw = app_path / "Contents" / "Frameworks"
    rs = app_path / "Contents" / "Resources"

    targets: list[Path] = []
    if (fw / "cv2").is_dir():
        targets.extend((fw / "cv2").rglob("*.dylib"))
        targets.extend((fw / "cv2").rglob("*.so"))
    if (rs / "cv2").is_dir():
        targets.extend((rs / "cv2").rglob("*.dylib"))
        targets.extend((rs / "cv2").rglob("*.so"))

    # cv2 の ffmpeg 依存が root Resources に展開されるケースを拾う
    for pat in ("libav*.dylib", "libsw*.dylib", "libpostproc*.dylib"):
        targets.extend(rs.glob(pat))

    seen: set[Path] = set()
    for t in targets:
        if t in seen or not t.is_file():
            continue
        seen.add(t)
        try:
            out = subprocess.check_output(["otool", "-L", str(t)], text=True, stderr=subprocess.STDOUT)
        except Exception:
            continue
        if "@rpath/libiconv.2.dylib" in out:
            try:
                subprocess.run(
                    [
                        "install_name_tool",
                        "-change",
                        "@rpath/libiconv.2.dylib",
                        "/usr/lib/libiconv.2.dylib",
                        str(t),
                    ],
                    check=True,
                )
                print("cv2 iconv 参照書換:", t, file=sys.stderr)
            except Exception as e:
                print(f"警告: cv2 iconv 書換失敗 {t}: {e}", file=sys.stderr)


def _ad_hoc_codesign_app(app_path: Path) -> None:
    """
    PyInstaller 後の dylib 差し替え・install_name_tool・symlink 修復後に署名を作り直す。
    署名が古いままだと Finder が禁止マーク付きの壊れた app として扱う場合がある。
    """
    if not shutil.which("codesign"):
        print("警告: codesign が見つからないため再署名をスキップします。", file=sys.stderr)
        return
    try:
        subprocess.run(
            ["codesign", "--force", "--deep", "--sign", "-", str(app_path)],
            check=True,
        )
        subprocess.run(
            ["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app_path)],
            check=True,
        )
        print("ad-hoc 再署名完了:", app_path, file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"警告: ad-hoc 再署名/検証に失敗: {e}", file=sys.stderr)


def _conda_lib_dylib_bundle_args() -> list[str]:
    """
    pixi/conda の lib/*.dylib をバンドル内 lib/ にコピー（pyvips / libvips 依存用）。
    全体で数百 MB になるが、@rpath 解決のためまとめて同梱する。
    """
    out: list[str] = []
    libdir = Path(sys.prefix) / "lib"
    if not libdir.is_dir():
        print("警告: sys.prefix/lib がありません:", libdir, file=sys.stderr)
        return out
    for p in sorted(libdir.glob("*.dylib")):
        out.extend(["--add-binary", _add_data_mac(p, "lib")])
    return out


def _add_tree_files(datas: list[str], root: Path, source: Path, dest_root: str) -> None:
    if not source.is_dir():
        print(f"注意: {source} が見つからないため同梱しません。", file=sys.stderr)
        return
    for f in sorted(source.rglob("*")):
        if f.is_file():
            rel = f.relative_to(source)
            dest = str(Path(dest_root) / rel.parent) if rel.parent != Path(".") else dest_root
            datas.append(_add_data_mac(f, dest))


def _ensure_pyinstaller() -> None:
    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "PyInstaller が見つかりません。現在の環境で次を実行してください:\n"
            "  pip install pyinstaller",
            file=sys.stderr,
        )
        sys.exit(1)


def _add_data_mac(src: Path, dest_in_bundle: str) -> str:
    """macOS の --add-data は 'src:dest'（dest はバンドル内の相対パス）。"""
    return f"{src}:{dest_in_bundle}"


_KV_IMPORT_RE = re.compile(r"^\s*#:\s*import\s+\S+\s+([A-Za-z_][\w.]*)\s*$")


def _resolve_local_module(root: Path, import_target: str) -> str | None:
    parts = import_target.split(".")
    for end in range(len(parts), 0, -1):
        candidate = root.joinpath(*parts[:end])
        if candidate.with_suffix(".py").is_file() or (candidate / "__init__.py").is_file():
            return ".".join(parts[:end])
    return None


def _kv_hidden_imports(root: Path) -> list[str]:
    """KV-only local imports are invisible to PyInstaller's static analysis."""
    kv_files = [root / "main.kv"]
    widgets_dir = root / "widgets"
    if widgets_dir.is_dir():
        kv_files.extend(sorted(widgets_dir.rglob("*.kv")))

    hidden: set[str] = set()
    for kv in kv_files:
        if not kv.is_file():
            continue
        for line in kv.read_text(encoding="utf-8").splitlines():
            match = _KV_IMPORT_RE.match(line)
            if not match:
                continue
            module = _resolve_local_module(root, match.group(1))
            if module is not None:
                hidden.add(module)

    return sorted(hidden)


def _kivy_pyinstaller_flags() -> list[str]:
    """
    Kivy 公式 pyinstaller_hooks を使う（--collect-all kivy は kivy.garden で失敗するため使わない）。
    注: Kivy 既定フックは tkinter を除外する。処理中 HUD は macOS では PyObjC（processing_dialog → macos.MacOSProcessingOverlay）。frozen 時も assets/spinner.gif と pyobjc を同梱すれば利用可。
    """
    from kivy.tools.packaging import pyinstaller_hooks as kh

    extra: list[str] = []
    extra.extend(["--additional-hooks-dir", str(kh.hookspath()[0])])
    for rh in kh.runtime_hooks():
        extra.extend(["--runtime-hook", rh])
    # 動画/音声/GStreamer は不要なら除外してバンドル縮小
    deps = kh.get_deps_minimal(video=None, audio=None)
    for mod in deps["hiddenimports"]:
        extra.extend(["--hidden-import", mod])
    for ex in deps.get("excludes", []):
        extra.extend(["--exclude-module", ex])
    return extra


def _diffusers_runtime_checked_packages() -> list[str]:
    """diffusers が import 時にバージョンを照合する依存パッケージ名 ("python" は除く)。"""
    from diffusers.dependency_versions_check import pkgs_to_check_at_runtime

    return [p for p in pkgs_to_check_at_runtime if p != "python"]


def _radiance_codec_binary_args(root: Path) -> list[str]:
    lib = root / "external" / "radiance_codec" / "codec" / "build" / "libradiance_codec.dylib"
    if not lib.is_file():
        raise FileNotFoundError(
            "radiance_codec dylib がありません。先に 'pixi run install-radiance-codec' を実行してください: "
            f"{lib}"
        )
    return ["--add-binary", f"{lib}:."]


def _build_args(root: Path, name: str, bundle_id: str, icon: Path | None) -> list[str]:
    datas: list[str] = []

    # ルートの KV / JSON（実行時は main.py 側で sys._MEIPASS に chdir）
    for rel in (
        "main.kv",
        "export_presets.json",
        "config.json",
    ):
        p = root / rel
        if p.is_file():
            datas.append(_add_data_mac(p, "."))
        else:
            print(f"警告: 見つかりません（スキップ）: {p}", file=sys.stderr)

    presets_dir = root / "presets"
    if presets_dir.is_dir():
        for preset in sorted(presets_dir.rglob("*")):
            if preset.is_file():
                dest_dir = str(preset.parent.relative_to(root))
                datas.append(_add_data_mac(preset, dest_dir))

    widgets_dir = root / "widgets"
    if widgets_dir.is_dir():
        for kv in sorted(widgets_dir.rglob("*.kv")):
            # バンドル内はリポジトリと同じ相対パス（例: widgets/foo.kv, widgets/sub/bar.kv）
            dest_dir = str(kv.parent.relative_to(root))
            datas.append(_add_data_mac(kv, dest_dir))

    # libraw_enhanced の Metal シェーダー（GPUパス）
    metal_dir = root / "metal"
    if not metal_dir.is_dir():
        alt_metal = root / "external" / "libraw_enhanced" / "core" / "metal"
        if alt_metal.is_dir():
            metal_dir = alt_metal
    if metal_dir.is_dir():
        for f in sorted(metal_dir.rglob("*")):
            if f.is_file():
                rel = f.relative_to(metal_dir)
                dest = str(Path("metal") / rel.parent) if rel.parent != Path(".") else "metal"
                datas.append(_add_data_mac(f, dest))
    else:
        print("注意: metal/ が見つからないため GPU シェーダーを同梱しません。", file=sys.stderr)

    assets_dir = root / "assets"
    if assets_dir.is_dir():
        for f in sorted(assets_dir.rglob("*")):
            if f.is_file():
                rel = f.relative_to(assets_dir)
                dest = str(Path("assets") / rel.parent) if rel.parent != Path(".") else "assets"
                datas.append(_add_data_mac(f, dest))
    else:
        print(
            "注意: assets/ がありません。processing_dialog の GIF 等は同梱されません。",
            file=sys.stderr,
        )

    # Runtime resources referenced through relative paths after main.py chdirs to sys._MEIPASS.
    _add_tree_files(datas, root, root / "icc", "icc")
    _add_tree_files(datas, root, root / "checkpoints", "checkpoints")
    _add_tree_files(
        datas,
        root,
        root / "external" / "depth_pro" / "checkpoints",
        "external/depth_pro/checkpoints",
    )
    # AI ノイズ除去（helpers/nagi_denoise_helper.py）は external/nagi_denoise を
    # sys.path に足して import する。重み自体は checkpoints/nagi_denoise/ 側。
    _add_tree_files(
        datas,
        root,
        root / "external" / "nagi_denoise" / "nagi_denoise",
        "external/nagi_denoise/nagi_denoise",
    )
    # AI 消去（helpers/nagi_inpaint2_helper.py）も同じく external/nagi_inpaint2 を
    # sys.path に足して import する。重み (約 4.5GB) は checkpoints/nagi_inpaint2/ 側で、
    # 上の checkpoints/ 一括同梱に含まれる。
    _add_tree_files(
        datas,
        root,
        root / "external" / "nagi_inpaint2" / "nagi_inpaint2",
        "external/nagi_inpaint2/nagi_inpaint2",
    )

    # 重複除去（同一ファイルの複数指定を防ぐ）
    seen: set[str] = set()
    uniq_datas: list[str] = []
    for d in datas:
        if d not in seen:
            seen.add(d)
            uniq_datas.append(d)

    hidden = [
        "PIL",
        "PIL._imagingtk",
        "kivy.core.window.window_sdl2",
        "kivy.core.window._window_sdl2",
        "mediapipe.python.solutions.face_mesh",
        "radiance_denoise.native",
    ]

    rth_dir = root / "scripts" / "pyinstaller"
    rth_libintl = rth_dir / "rth_darwin_libintl.py"
    rth_radiance_codec = rth_dir / "rth_radiance_codec.py"
    rth_torch_mps = rth_dir / "rth_torch_mps_fallback.py"
    if not rth_libintl.is_file():
        print("警告: rth_darwin_libintl がありません:", rth_libintl, file=sys.stderr)
    if not rth_radiance_codec.is_file():
        print("警告: rth_radiance_codec がありません:", rth_radiance_codec, file=sys.stderr)
    if not rth_torch_mps.is_file():
        print("警告: rth_torch_mps_fallback がありません:", rth_torch_mps, file=sys.stderr)

    args: list[str] = [
        str(root / "main.py"),
        "--name",
        name,
        "--windowed",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--log-level=WARN",
        "--osx-bundle-identifier",
        bundle_id,
        f"--paths={root}",
        f"--paths={root / 'external' / 'radiance_codec'}",
        f"--paths={root / 'external' / 'radiance_denoise'}",
        f"--paths={root / 'external' / 'libraw_enhanced'}",
        f"--paths={root / 'external' / 'depth_pro' / 'src'}",
        f"--paths={root / 'external' / 'nagi_denoise'}",
        f"--paths={root / 'external' / 'nagi_inpaint2'}",
        "--noupx",
    ]

    if icon is not None:
        args.extend(["--icon", str(icon)])

    # cv2 / lensfunpy の libintl 競合対策（main より前に実行）
    if rth_libintl.is_file():
        args.extend(["--runtime-hook", str(rth_libintl)])
    if rth_radiance_codec.is_file():
        args.extend(["--runtime-hook", str(rth_radiance_codec)])
    # Some PyTorch models can hit MPS-unsupported ops and need CPU fallback.
    if rth_torch_mps.is_file():
        args.extend(["--runtime-hook", str(rth_torch_mps)])

    print("conda lib の .dylib を同梱しています（サイズ増のため数分かかることがあります）…", file=sys.stderr)
    args.extend(_conda_lib_dylib_bundle_args())

    # Kivy: 公式フック + hiddenimports（collect-all は使用しない）
    args.extend(_kivy_pyinstaller_flags())
    args.extend(_radiance_codec_binary_args(root))

    for h in hidden:
        args.extend(["--hidden-import", h])
    for h in _kv_hidden_imports(root):
        args.extend(["--hidden-import", h])

    # pyvips（C 拡張 _libvips とバイナリ）
    args.extend(["--collect-all", "pyvips"])
    args.extend(["--hidden-import", "_libvips"])

    # OpenEXR: .EXR export uses the official Python bindings directly.
    args.extend(["--collect-all", "OpenEXR"])
    args.extend(["--hidden-import", "OpenEXR"])

    # External ML/native packages used through dynamic imports or editable installs.
    args.extend(["--collect-data", "mediapipe"])
    args.extend(["--collect-submodules", "mediapipe.python.solutions"])
    args.extend(["--hidden-import", "radiance_codec"])
    for package in ("libraw_enhanced", "radiance_denoise", "depth_pro", "nagi_denoise", "coremltools"):
        args.extend(["--collect-all", package])

    # AI 消去 (nagi_inpaint2)。helper は effects の関数内で import され、nagi_inpaint2 は
    # sys.path 経由で読まれるので、静的解析が確実に辿れるよう明示する。
    # diffusers は中身を _LazyModule で遅延 import するため、静的解析では
    # スケジューラや AutoencoderKL の実体が漏れる。丸ごと (メタデータ込み) 集める。
    for mod in ("helpers.nagi_inpaint2_helper", "nagi_inpaint2.api", "nagi_inpaint2.pipeline",
                "nagi_inpaint2.removers", "nagi_inpaint2.lama", "nagi_inpaint2.stage_d",
                "nagi_inpaint2.assets", "nagi_inpaint2.paths", "nagi_inpaint2.perceptual_space"):
        args.extend(["--hidden-import", mod])
    args.extend(["--collect-all", "diffusers"])
    # diffusers は import 時に一部の依存のバージョンを importlib.metadata で照合する
    # (dependency_versions_check.pkgs_to_check_at_runtime)。PyInstaller はコードは同梱しても
    # dist-info を同梱しないことがあり、.app でだけ「No package metadata was found for requests」
    # で AI 消去が落ちた (2026-10-26 に実機で発見)。一覧は diffusers 自身から読むので、
    # diffusers を上げて照合対象が増えても追従する。
    for pkg in _diffusers_runtime_checked_packages():
        args.extend(["--copy-metadata", pkg])

    # SAM 3.1 は MLX で推論する。mlx は Metal シェーダライブラリ(.metallib)を
    # パッケージ内に持ち、mlx_vlm はモデル実装を動的 import するので collect-all が要る。
    for package in ("mlx", "mlx_vlm"):
        args.extend(["--collect-all", package])

    for d in uniq_datas:
        args.extend(["--add-data", d])

    return args


def main() -> None:
    parser = argparse.ArgumentParser(description="PyInstaller で Shade Wave.app をビルドする")
    parser.add_argument(
        "--name",
        default="Shade Wave",
        help=".app の製品名（dist/<name>.app）",
    )
    parser.add_argument(
        "--bundle-id",
        default="com.uniuyuni.platypus",
        help="CFBundleIdentifier に使う文字列（既定は内部互換のため platypus のまま）",
    )
    parser.add_argument(
        "--icon-png",
        type=Path,
        default=None,
        help="アプリアイコン元 PNG（既定: assets/Shade Wave icon.png）",
    )
    parser.add_argument(
        "--distpath",
        type=Path,
        default=None,
        help="出力 dist ディレクトリ（既定: リポジトリ直下の dist）",
    )
    parser.add_argument(
        "--workpath",
        type=Path,
        default=None,
        help="作業用 build ディレクトリ（既定: リポジトリ直下の build）",
    )
    args = parser.parse_args()

    root = _repo_root()
    os.chdir(root)
    kivy_home = root / "build" / "kivy_home"
    kivy_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KIVY_HOME", str(kivy_home))

    _ensure_pyinstaller()

    # 前回ビルドの .spec が残っていると PyInstaller がそれを優先し、古い設定のままになる
    spec = root / f"{args.name}.spec"
    if spec.is_file():
        spec.unlink()
        print("既存の spec を削除:", spec)

    distpath = args.distpath or (root / "dist")
    workpath = args.workpath or (root / "build")
    pyinstaller_config_dir = workpath / "pyinstaller_config"
    pyinstaller_config_dir.mkdir(parents=True, exist_ok=True)

    icon_png = args.icon_png or (root / "assets" / "Shade Wave icon.png")
    if not icon_png.is_absolute():
        icon_png = root / icon_png
    if not icon_png.is_file():
        fallback_icon = root / "assets" / "icon.png"
        print(f"警告: 指定アイコンが見つからないため旧アイコンを使用します: {fallback_icon}", file=sys.stderr)
        icon_png = fallback_icon
    icon_path = _build_icns_from_png(icon_png, workpath, args.name)

    pyi_args = _build_args(root, args.name, args.bundle_id, icon_path)
    pyi_args.extend(
        [
            f"--distpath={distpath}",
            f"--workpath={workpath}",
        ]
    )

    print("使用 Python:", sys.executable)
    print("リポジトリ:", root)
    print("PyInstaller へ渡す引数（要約）: main.py --windowed --onedir ...")
    print()

    # python -m PyInstaller として実行（現在の環境の site-packages を確実に使う）
    cmd = [sys.executable, "-m", "PyInstaller", *pyi_args]
    env = os.environ.copy()
    env["PYINSTALLER_CONFIG_DIR"] = str(pyinstaller_config_dir)
    env.setdefault("KIVY_DPI", "160")
    env.setdefault("KIVY_METRICS_DENSITY", "1")
    env.setdefault("KIVY_METRICS_FONTSCALE", "1")
    result = subprocess.run(cmd, cwd=root, env=env)
    if result.returncode != 0:
        sys.exit(result.returncode)

    app = distpath / f"{args.name}.app"
    if app.is_dir():
        _strip_lensfun_duplicate_dylibs(app)
        _bundle_updated_lensfun_db(app)
        _replace_pil_harfbuzz(app)
        _patch_cv2_iconv_to_system(app)
        _create_framework_lib_symlinks(app)
        version = _app_version(root)
        if version:
            _set_bundle_version(app, version)  # 署名前に Info.plist を更新する
        _ad_hoc_codesign_app(app)
        print()
        print("ビルド完了:", app)
    else:
        print("警告: 想定パスに .app が見つかりません:", app, file=sys.stderr)


if __name__ == "__main__":
    main()
