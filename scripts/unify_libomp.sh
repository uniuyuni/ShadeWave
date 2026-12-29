#!/usr/bin/env bash
# OpenMP ランタイムを 1 本にする。torch 2.13 以降の wheel は自分の libomp を @loader_path で読むため、
# effect_backends が使う pixi 環境の libomp と二重になり、"OMP: Error #15" で落ちる。
# torch を入れ直すと元に戻るので、その後にもう一度実行する。何度実行してもよい。
set -euo pipefail
env_lib="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.pixi/envs/default/lib"
# 環境の python に聞く (lib には python3.1 のような別名があり、ワイルドカードだと複数当たる)
torch_lib="$("$env_lib/../bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/torch/lib"
[ -f "$env_lib/libomp.dylib" ] && [ -d "$torch_lib" ] || { echo "libomp または torch がありません: $env_lib" >&2; exit 1; }
if [ ! -L "$torch_lib/libomp.dylib" ]; then
  mv "$torch_lib/libomp.dylib" "$torch_lib/libomp.dylib.orig"
fi
ln -sfn ../../../../libomp.dylib "$torch_lib/libomp.dylib"
echo "torch の libomp を環境の libomp にまとめました"
