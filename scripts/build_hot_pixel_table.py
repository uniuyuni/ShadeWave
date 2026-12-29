#!/usr/bin/env python3
"""同じ本体の複数の写真から、いつも光る位置の表を作る (アプリの「Hot Px」と同じ処理)。写真は読むだけ。

使い方: python scripts/build_hot_pixel_table.py <写しのフォルダかファイル>... [--out DIR] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cores import hot_pixel_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", help="RAW の写しのフォルダかファイル")
    parser.add_argument("--out", type=Path, help="表を置くフォルダ (省略で Shade Wave の設定フォルダ)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result, _ = hot_pixel_table.update_from_sources(
        args.sources, args.out, dry_run=args.dry_run,
        progress=lambda done, total, path: print(f"{done}/{total} {path.name}", flush=True))
    for table in result.tables:
        print(f"{table['model']} serial={table['serial_source']}: frames={table['frames_used']} "
              f"positions={len(table['positions'])}")
    for what, reason in result.skipped:
        print(f"skip {what}: {reason}")


if __name__ == "__main__":
    main()
