#!/usr/bin/env bash
# pixi の activation で読み込み: ローカルビルド LibRaw を参照（システム libraw に依存しない）
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# use .pixi/libraw-install as the local LibRaw install prefix
export LIBRAW_LOCAL_PREFIX="${_ROOT}/.pixi/libraw-install"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PKG_CONFIG_PATH="${LIBRAW_LOCAL_PREFIX}/lib/pkgconfig:${CONDA_PREFIX}/lib/pkgconfig:${CONDA_PREFIX}/share/pkgconfig:${PKG_CONFIG_PATH:-}"
else
  export PKG_CONFIG_PATH="${LIBRAW_LOCAL_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
fi
# 実行時にローカル libraw / libomp を解決（rpath でも足りない環境向け）
if [[ "$(uname -s)" == "Darwin" ]]; then
  export DYLD_FALLBACK_LIBRARY_PATH="${LIBRAW_LOCAL_PREFIX}/lib:${CONDA_PREFIX:+$CONDA_PREFIX/lib}:${DYLD_FALLBACK_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="${LIBRAW_LOCAL_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
# 試験用の写真 (tests/fixtures/local/*.json の相対パスの根)。外部ドライブへ移した元の写真の代わりに、
# 作業場所へ写したものを使う。環境変数が既に設定されていればそれを優先する。
_PROTO_PHOTOS="$HOME/ProjectData/shadewave_test_photos"
if [[ -z "${SHADEWAVE_PHOTO_ROOT:-}" && -d "${_PROTO_PHOTOS}" ]]; then
  export SHADEWAVE_PHOTO_ROOT="${_PROTO_PHOTOS}"
fi
