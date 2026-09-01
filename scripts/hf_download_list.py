#!/usr/bin/env python3
"""Hugging Face リポジトリの取得対象ファイルを `URL<TAB>リポジトリ内相対パス` で列挙する。

setup.sh がこの出力を読み、1 行ずつ `download_file`（aria2c）に渡す。
huggingface_hub の `snapshot_download` を使わず aria2c に任せることで、
数GBの重みでも分割接続とレジュームが効くようにしている。

使い方:
    python scripts/hf_download_list.py <repo_id> <保存先ディレクトリ> [<glob パターン> ...]

パターンを省略するとリポジトリ内の全ファイルが対象。既にローカルへ存在し、
サイズがリポジトリ側と一致するファイルは出力しない（再実行時に無駄がない）。

対象はいずれもゲート無しの公開リポジトリなので、アクセストークンは使わない。
"""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2

    repo_id = sys.argv[1]
    dest_dir = Path(sys.argv[2])
    patterns = sys.argv[3:]

    info = HfApi().model_info(repo_id, files_metadata=True)

    for sibling in info.siblings:
        name = sibling.rfilename
        if patterns and not any(fnmatch.fnmatch(name, pat) for pat in patterns):
            continue

        local = dest_dir / name
        size = sibling.size
        if local.is_file() and size is not None and local.stat().st_size == size:
            continue

        url = f"https://huggingface.co/{repo_id}/resolve/main/{name}"
        print(f"{url}\t{name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
