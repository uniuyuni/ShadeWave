#!/usr/bin/env bash
# effect_backends/_bokeh_refine_cpu (玉ボケ補正の C++ 版) が使う OpenCV の core と imgproc を静的ライブラリとして作り、
# .pixi/opencv-install に入れる。
#
# 静的にするのは、pip の cv2 が OpenCV を中に隠していてリンクできず、共有ライブラリを足すと 2 つ目の OpenCV と
# その依存 (ffmpeg、OpenVINO など) が配布版に入るため。版と設定を cv2 に合わせ、Python 版と同じ値になるようにする。
# cv2 を更新したら、これと install-effect-backends をやり直す。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI_ENV="${ROOT_DIR}/.pixi/envs/default"
PYTHON="${PIXI_ENV}/bin/python"
VERSION="$("${PYTHON}" -c 'import cv2; print(cv2.__version__)')"
SRC="${ROOT_DIR}/.pixi/opencv-src-${VERSION}"
PREFIX="${ROOT_DIR}/.pixi/opencv-install"

if [[ ! -f "${SRC}/CMakeLists.txt" ]]; then
  /usr/bin/git clone --depth 1 --branch "${VERSION}" https://github.com/opencv/opencv.git "${SRC}"
fi

# 拡張モジュールと同じ macOS の版から動くようにする
export MACOSX_DEPLOYMENT_TARGET="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET") or "11.0")')"

# conda のコンパイラの設定を混ぜず、cv2 と同じ Apple の clang で作る
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_ARGS CMAKE_PREFIX_PATH
"${PIXI_ENV}/bin/cmake" -G Ninja -S "${SRC}" -B "${SRC}/build" \
  -DCMAKE_MAKE_PROGRAM="${PIXI_ENV}/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_IGNORE_PREFIX_PATH="${PIXI_ENV};/opt/homebrew;/usr/local" \
  -DCMAKE_INSTALL_PREFIX="${PREFIX}" -DBUILD_LIST=core,imgproc -DBUILD_SHARED_LIBS=OFF -DBUILD_ZLIB=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_PROTOBUF=OFF \
  -DWITH_FFMPEG=OFF -DWITH_AVFOUNDATION=OFF -DWITH_OPENEXR=OFF -DWITH_EIGEN=OFF
"${PIXI_ENV}/bin/cmake" --build "${SRC}/build" --parallel "${OPENCV_BUILD_JOBS:-$(sysctl -n hw.ncpu)}"
"${PIXI_ENV}/bin/cmake" --install "${SRC}/build"

echo "完了: ${PREFIX} (OpenCV ${VERSION})"
echo "次: pixi run install-effect-backends"
