#!/usr/bin/env python3
"""RAW デコーダー (libraw_enhanced) の出力を基準として固定し、あとから照合する。

設計書 docs/decode-pv2-design.md §5.1 用。

    pixi run decode-baseline --write   # 基準を作る (libraw_enhanced がタグ v0.11.13 の状態で)
    pixi run decode-baseline --check   # 現在の出力が基準とビット単位で一致するか調べる

画像一覧は tests/fixtures/local/decode_testset.json (git 管理外)。
写真のルートは環境変数 SHADEWAVE_PHOTO_ROOT (既定 ~/Pictures/Photos)。
全画像を数分〜十数分かけてデコードする。--only で絞って試せる。
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _decode_baseline_helper as H


def _progress(i, n, path, sec):
    print(f"[{i}/{n}] {path}  {sec:.1f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="基準を作成 (上書き)")
    mode.add_argument("--check", action="store_true", help="基準と比べて報告 (違いがあれば終了コード 1)")
    ap.add_argument("--manifest", default=str(H.DEFAULT_MANIFEST), help="画像一覧 JSON")
    ap.add_argument("--baseline", default=str(H.DEFAULT_BASELINE), help="基準 JSON")
    ap.add_argument("--only", default=None, help="パスにこの文字列を含む画像だけ処理する")
    ap.add_argument("--allow-dirty", action="store_true", help="libraw_enhanced に未コミットの変更があっても --write する")
    args = ap.parse_args(argv)

    manifest = pathlib.Path(args.manifest)
    baseline_path = pathlib.Path(args.baseline)
    if not manifest.is_file():
        print(f"画像一覧が無い: {manifest}", file=sys.stderr)
        return 2

    if args.write:
        images = H.filter_images(H.load_manifest(manifest), args.only)
        if not images:
            print("対象の画像が 0 枚", file=sys.stderr)
            return 2
        missing = H.missing_files(images)
        if missing:
            print("テスト用 RAW が見つからないので中止する:", file=sys.stderr)
            for m in missing:
                print(f"  {m}", file=sys.stderr)
            return 2
        state = H.libraw_enhanced_git_state()
        if state["git_dirty"] and not args.allow_dirty:
            print("libraw_enhanced に未コミットの変更がある。基準はタグの状態で作るべきなので中止する "
                  "(承知の上なら --allow-dirty)", file=sys.stderr)
            return 2
        current = H.build_current(images, manifest, _progress)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
        print(f"基準を書き出した: {baseline_path} ({len(images)} 枚)")
        return 0

    if not baseline_path.is_file():
        print(f"基準が無い。先に --write で作ること: {baseline_path}", file=sys.stderr)
        return 2
    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)
    baseline["images"] = H.filter_images(baseline["images"], args.only)
    if not baseline["images"]:
        print("対象の画像が 0 枚", file=sys.stderr)
        return 2
    entries = [{"path": im["path"], "category": im.get("category")} for im in baseline["images"]]
    missing = H.missing_files(entries)
    # 見つからないものはデコードから外し、compare に「見つからない」と報告させる
    entries = [e for e in entries if e["path"] not in missing]
    current = H.build_current(entries, manifest, _progress)
    problems = H.compare(baseline, current)
    if problems:
        print(f"NG: {len(problems)} 件の問題")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OK: {len(baseline['images'])} 枚 x {len(H.variant_definitions())} 変種すべて基準と一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
