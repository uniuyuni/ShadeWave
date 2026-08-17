#!/usr/bin/env bash

set -euo pipefail

if ! command -v pixi >/dev/null 2>&1; then
  echo "エラー: pixi が見つかりません。https://pixi.sh/latest/#installation を参照してインストールしてください。" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
EXTERNAL_DIR="$ROOT_DIR/external"
mkdir -p "$EXTERNAL_DIR"

# 古い clone / pixi 環境の証明書パスが残っていると curl/wget/requests が
# 別ディレクトリの cacert.pem を見に行って失敗する。
unset SSL_CERT_FILE CURL_CA_BUNDLE REQUESTS_CA_BUNDLE

# pixi 環境の conda git は git-remote-https を欠き、HTTPS clone が
#   "remote helper 'https' aborted session"
# で失敗する。pip が内部で git clone https を呼ぶ場合も同じ。
# GIT_EXEC_PATH を system git のヘルパーディレクトリに向けることで
# pixi git / pip 内部 git を含むすべての git 呼び出しを一括で修正する。
_sys_git_exec="$(/usr/bin/git --exec-path 2>/dev/null)"
if [ -n "$_sys_git_exec" ] && [ -f "$_sys_git_exec/git-remote-https" ]; then
  export GIT_EXEC_PATH="$_sys_git_exec"
  echo "GIT_EXEC_PATH → $_sys_git_exec (git-remote-https available)"
else
  echo "警告: /usr/bin/git に git-remote-https が見つかりません。HTTPS clone が失敗する可能性があります。" >&2
fi
unset _sys_git_exec

retry() {
  local attempt=1
  local max_attempts="${SETUP_RETRY_ATTEMPTS:-3}"
  local delay="${SETUP_RETRY_DELAY_SECONDS:-5}"

  while true; do
    if "$@"; then
      return 0
    fi
    if [ "$attempt" -ge "$max_attempts" ]; then
      echo "エラー: $attempt 回試しましたが失敗しました: $*" >&2
      return 1
    fi
    echo "警告: 失敗しました。${delay}秒後に再試行します ($attempt/$max_attempts): $*" >&2
    sleep "$delay"
    attempt=$((attempt + 1))
  done
}

clone_if_missing() {
  local repo_url="$1"
  local target_dir="$2"

  if [ ! -d "$target_dir" ]; then
    retry git clone --depth 1 "$repo_url" "$target_dir"
  fi
}

download_file() {
  local url="$1"
  local output="$2"
  shift 2

  retry env -u SSL_CERT_FILE -u CURL_CA_BUNDLE -u REQUESTS_CA_BUNDLE \
    /usr/bin/curl -fSL "$@" "$url" -o "$output"
}

valid_icc_profiles() {
  pixi run python - <<'PY'
from pathlib import Path
import sys

from PIL import ImageCms

expected = [
    "ACES2065-1.icc",
    "ACEScg.icc",
    "Adobe RGB (1998).icc",
    "Display P3.icc",
    "ITU-R BT.2020.icc",
    "ITU-R BT.709.icc",
    "ProPhoto RGB.icc",
    "WideGamut RGB.icc",
    "XYZD65.icc",
    "sRGB IEC61966-2.1.icc",
]

icc_dir = Path("icc")
if not icc_dir.is_dir():
    sys.exit(1)

for name in expected:
    path = icc_dir / name
    if not path.is_file() or path.stat().st_size <= 0:
        sys.exit(1)
    try:
        ImageCms.ImageCmsProfile(str(path))
    except Exception:
        sys.exit(1)

sys.exit(0)
PY
}

ensure_libraw_enhanced() {
  local repo_dir="$EXTERNAL_DIR/libraw_enhanced"
  clone_if_missing https://github.com/uniuyuni/libraw_enhanced.git "$repo_dir"

  local marker="$repo_dir/external/LibRaw-master/src/metadata/identify.cpp"
  if [ ! -f "$marker" ]; then
    mkdir -p "$repo_dir/external"
    local ver="0.22.1"
    local t
    t="$(mktemp)"
    download_file "https://github.com/LibRaw/LibRaw/archive/refs/tags/${ver}.tar.gz" "$t"
    tar -xzf "$t" -C "$repo_dir/external"
    rm -f "$t"
    rm -rf "$repo_dir/external/LibRaw-master"
    mv "$repo_dir/external/LibRaw-${ver}" "$repo_dir/external/LibRaw-master"
  fi

  local metal_src="$repo_dir/core/metal"
  if [ ! -d "$metal_src" ]; then
    echo "エラー: Metal shader ディレクトリが見つかりません: $metal_src" >&2
    exit 1
  fi
  if [ -L "metal" ] && [ ! -d "metal" ]; then
    rm -f "metal"
  fi
  if [ -e "metal" ] && [ ! -d "metal" ]; then
    echo "エラー: metal は存在しますがディレクトリではありません。退避してから再実行してください。" >&2
    exit 1
  fi
  if [ ! -e "metal" ]; then
    ln -sfn "$metal_src" "metal"
  fi
}

# 公式 facebookresearch/sam3 を pin コミットで clone し、macOS(MPS/CPU) 用
# パッチ(patches/sam3-macos.patch)を適用する。詳細は patches/README.md 参照。
ensure_sam3() {
  local pin="8e451d5eb43c817b64ae7577fb7b9ae223db88a9"
  local patch="$ROOT_DIR/patches/sam3-macos.patch"
  local repo_dir="$EXTERNAL_DIR/SAM3"

  if [ ! -d "$repo_dir" ]; then
    retry git clone https://github.com/facebookresearch/sam3.git "$repo_dir"
    git -C "$repo_dir" checkout --quiet "$pin"
  elif [ ! -d "$repo_dir/.git" ]; then
    echo "エラー: $repo_dir は存在しますが Git リポジトリではありません。" >&2
    exit 1
  fi

  git -C "$repo_dir" checkout --quiet "$pin"
  git -C "$repo_dir" reset --hard --quiet "$pin"
  git -C "$repo_dir" apply "$patch"
  echo "SAM3: macOS パッチを適用しました ($patch)"
}

ensure_external_repos() {
  clone_if_missing https://github.com/uniuyuni/radiance_codec.git "$EXTERNAL_DIR/radiance_codec"
  clone_if_missing https://github.com/uniuyuni/radiance_denoise.git "$EXTERNAL_DIR/radiance_denoise"
  clone_if_missing https://github.com/gfacciol/demosaicnet_torch.git "$EXTERNAL_DIR/demosaicnet_torch"
  clone_if_missing https://github.com/uniuyuni/nagi_denoise.git "$EXTERNAL_DIR/nagi_denoise"
}

ensure_depth_pro() {
  clone_if_missing https://github.com/apple/ml-depth-pro.git "$EXTERNAL_DIR/depth_pro"
}

# AI ノイズ除去（nagi_denoise / NagiV2-L）の重みを Hugging Face から
# checkpoints/nagi_denoise/ に取得する。CoreML fp16 パッケージは .mlpackage
# ディレクトリなので snapshot_download でフォルダごと落とす。ファイル名は
# external/nagi_denoise 側の定義を読むのでハードコードとずれない。
ensure_nagi_denoise_weights() {
  pixi run python - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "external/nagi_denoise")

from nagi_denoise import assets

dest = Path("checkpoints/nagi_denoise")
weights = dest / assets.WEIGHTS_FILENAME
manifest = dest / assets.COREML_FP16_PACKAGE / "Manifest.json"

if weights.is_file() and manifest.is_file():
    print(f"nagi_denoise の重みは取得済みです: {dest}")
    raise SystemExit(0)

from huggingface_hub import snapshot_download

dest.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id=assets.HF_REPO_ID,
    allow_patterns=[
        assets.WEIGHTS_FILENAME,
        f"{assets.COREML_FP16_PACKAGE}/*",
        f"{assets.COREML_FP16_PACKAGE}/**",
    ],
    local_dir=str(dest),
)

missing = [str(p) for p in (weights, manifest) if not p.is_file()]
if missing:
    raise SystemExit("ダウンロード後もファイルが見つかりません: " + ", ".join(missing))
print(f"nagi_denoise の重みを配置しました: {dest}")
PY
}

mkdir -p checkpoints

pixi install

ensure_libraw_enhanced

ensure_sam3

ensure_external_repos

ensure_depth_pro

pixi run python -m pip install --upgrade pip "setuptools>=70,<82" wheel
# requirements.txt を pip 依存の正本にする。libraw_enhanced は Apple clang と
# --no-build-isolation、depth_pro と mediapipe は NumPy 2 系を維持するため
# --no-deps で入れるので、それぞれ専用コマンドに分ける。
REQ_NO_LOCAL="$(mktemp)"
cleanup_requirements_tmp() {
  rm -f "$REQ_NO_LOCAL"
}
trap cleanup_requirements_tmp EXIT
grep -v -E '^[[:space:]]*-e[[:space:]].*external/(libraw_enhanced|radiance_codec|depth_pro)' requirements.txt >"$REQ_NO_LOCAL"
pixi run python -m pip install -r "$REQ_NO_LOCAL"
cleanup_requirements_tmp
trap - EXIT
pixi run python -m pip install -e ./external/depth_pro --no-deps
pixi run python -m pip install "mediapipe==0.10.15" --force-reinstall --no-deps

# libraw_enhanced は pixi 内でビルドした LibRaw（third_party/libraw-install）にリンクする（システム LibRaw 不要）
echo "LibRaw を third_party/libraw-install にビルドしています..."
pixi run build-libraw

# pixi の conda clang (arm64-apple-darwin20.0.0-clang++) は新しい macOS SDK (26.x)
# と組み合わせると "could not build module 'Darwin'" および pixi ncurses ヘッダと
# macOS SDK curses.h の "conflicting types for 'unctrl'" でビルドが失敗する。
# system clang (Apple Clang) は SDK を完全に認識するためこれらの問題が起きない。
CC=/usr/bin/clang CXX=/usr/bin/clang++ \
  pixi run python -m pip install -e ./external/libraw_enhanced --no-build-isolation --force-reinstall --no-deps --no-cache-dir

pixi run install-radiance-codec
pixi run build-denoise-native
pixi run install-effect-backends

if valid_icc_profiles; then
  echo "ICC profiles are already valid; skipping download."
else
  retry pixi run python -m gdown --folder --remaining-ok "https://drive.google.com/drive/folders/1dWrL7ciw5DWlk9zFEBf63Gz9uKsWjJ_W?usp=sharing"
  if ! valid_icc_profiles; then
    echo "エラー: ICC profile の取得または検証に失敗しました。" >&2
    exit 1
  fi
fi

retry ensure_nagi_denoise_weights

if [ ! -f "checkpoints/sam3.1_multiplex.pt" ]; then
  if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGINGFACE_HUB_TOKEN:-}" ]; then
    cat >&2 <<'EOF'
sam3.1_multiplex.pt を Hugging Face から取得するにはアクセストークンが必要です。

  1. トークンをまだお持ちでない場合は、次のページで作成できます（Read で可）。
     https://huggingface.co/settings/tokens

  2. ゲート付きモデルの場合は、利用規約に同意してアクセスを有効にしてください。
     https://huggingface.co/facebook/sam3.1

続けてトークンを入力すると、このシェルに HF_TOKEN が設定され、ダウンロードが実行されます（入力は画面に表示されません）。
EOF
    if [ ! -t 0 ]; then
      echo "エラー: 対話入力できません。事前に export HF_TOKEN=... してから実行してください。" >&2
      exit 1
    fi
    HF_TOKEN_INPUT=""
    while [ -z "${HF_TOKEN_INPUT}" ]; do
      read -r -s -p "アクセストークンを入力してください: " HF_TOKEN_INPUT
      echo "" >&2
      if [ -z "${HF_TOKEN_INPUT}" ]; then
        echo "トークンが空です。もう一度入力してください。" >&2
      fi
    done
    export HF_TOKEN="${HF_TOKEN_INPUT}"
    unset HF_TOKEN_INPUT
  fi
  if ! retry pixi run python -c 'from huggingface_hub import hf_hub_download; hf_hub_download(repo_id="facebook/sam3.1", filename="sam3.1_multiplex.pt", local_dir="checkpoints")'; then
    echo '警告: sam3.1_multiplex.pt を取得できませんでした。モデルページでアクセス権を確認し、トークンを再確認してください。' >&2
  fi
fi

if [ ! -f "external/depth_pro/checkpoints/depth_pro.pt" ]; then
  (
    cd "external/depth_pro"
    retry env -u SSL_CERT_FILE -u CURL_CA_BUNDLE -u REQUESTS_CA_BUNDLE pixi run bash get_pretrained_models.sh
  )
fi

if [ ! -f "checkpoints/qwen2.5-1.5b-instruct-q4_k_m.gguf" ]; then
  download_file 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf?download=true' 'checkpoints/qwen2.5-1.5b-instruct-q4_k_m.gguf' -C -
fi

# facer の顔検出・顔パーツ分割モデルを事前ダウンロードしておく（実行時に
# GitHub から取得する facer 標準動作を避け、checkpoints/facer/ から読み込む。
# helpers/facer_helper.py 側で model_path として直接参照している）。
mkdir -p checkpoints/facer
if [ ! -f "checkpoints/facer/mobilenet0.25_Final.pth" ]; then
  download_file 'https://github.com/elliottzheng/face-detection/releases/download/0.0.1/mobilenet0.25_Final.pth' 'checkpoints/facer/mobilenet0.25_Final.pth' -C -
fi
if [ ! -f "checkpoints/facer/face_parsing.farl.lapa.main_ema_136500_jit191.pt" ]; then
  download_file 'https://github.com/FacePerceiver/facer/releases/download/models-v1/face_parsing.farl.lapa.main_ema_136500_jit191.pt' 'checkpoints/facer/face_parsing.farl.lapa.main_ema_136500_jit191.pt' -C -
fi
