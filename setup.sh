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

# 大きな重みファイル向け。aria2c は分割接続とレジュームが効くので、
# 数GBのモデルを取得する途中で切断されても再実行で続きから落とせる。
# pixi 環境に aria2 を入れてあるが、pixi 外から実行された場合に備えて
# curl フォールバックも残す。
ARIA2_OPTS=(
  --continue=true
  --max-connection-per-server=8
  --split=8
  --min-split-size=8M
  --max-tries=5
  --retry-wait=5
  --timeout=60
  --auto-file-renaming=false
  # 途中まで残っているファイルは --continue が優先されてレジュームする。
  # --allow-overwrite は「制御ファイルが無く継続もできない」壊れた残骸を
  # 最初から取り直すための保険。
  --allow-overwrite=true
  --console-log-level=warn
  --summary-interval=15
)

aria2_bin() {
  if [ -x "$ROOT_DIR/.pixi/envs/default/bin/aria2c" ]; then
    echo "$ROOT_DIR/.pixi/envs/default/bin/aria2c"
    return 0
  fi
  if command -v aria2c >/dev/null 2>&1; then
    command -v aria2c
    return 0
  fi
  return 1
}

download_file() {
  local url="$1"
  local output="$2"
  local dir base aria2c_bin
  dir="$(dirname "$output")"
  base="$(basename "$output")"
  mkdir -p "$dir"

  if aria2c_bin="$(aria2_bin)"; then
    retry env -u SSL_CERT_FILE -u CURL_CA_BUNDLE -u REQUESTS_CA_BUNDLE \
      "$aria2c_bin" "${ARIA2_OPTS[@]}" --dir="$dir" --out="$base" "$url"
    return
  fi

  echo "警告: aria2c が見つかりません。curl にフォールバックします。" >&2
  retry env -u SSL_CERT_FILE -u CURL_CA_BUNDLE -u REQUESTS_CA_BUNDLE \
    /usr/bin/curl -fSL -C - "$url" -o "$output"
}

# Hugging Face リポジトリのファイルを aria2c で取得する。
#   hf_download_repo <repo_id> <保存先ディレクトリ> [<glob パターン> ...]
# 取得対象の列挙は scripts/hf_download_list.py が行い（サイズ一致でスキップ）、
# 実ダウンロードは download_file 経由で aria2c が行う。リポジトリ内の
# ディレクトリ構造はそのまま保存先へ再現する（CoreML .mlpackage 用）。
hf_download_repo() {
  local repo_id="$1"
  local dest_dir="$2"
  shift 2

  local list_file
  list_file="$(mktemp)"
  if ! pixi run python scripts/hf_download_list.py "$repo_id" "$dest_dir" "$@" >"$list_file"; then
    rm -f "$list_file"
    echo "エラー: $repo_id のファイル一覧を取得できませんでした。" >&2
    return 1
  fi

  if [ ! -s "$list_file" ]; then
    rm -f "$list_file"
    echo "$repo_id: 取得済みのためスキップします。"
    return 0
  fi

  mkdir -p "$dest_dir"
  local url rel
  while IFS="$(printf '\t')" read -r url rel; do
    [ -n "$url" ] || continue
    echo "$repo_id: $rel を取得しています..."
    download_file "$url" "$dest_dir/$rel"
  done <"$list_file"
  rm -f "$list_file"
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
    # LibRaw は scripts/update_lensfun_libraw.py が更新するコミットに固定する（tag 名でも可）。
    local libraw_ref="2caab57e269cc7fce17c3189e4d4d7e3e5861875"
    local t
    t="$(mktemp)"
    download_file "https://github.com/LibRaw/LibRaw/archive/${libraw_ref}.tar.gz" "$t"
    tar -xzf "$t" -C "$repo_dir/external"
    rm -f "$t"
    rm -rf "$repo_dir/external/LibRaw-master"
    mv "$repo_dir/external/LibRaw-${libraw_ref}" "$repo_dir/external/LibRaw-master"
    # 更新スクリプトが現在のコミットを判別できるようマーカーを書く（40桁 hex のときのみ sha を記録）
    local libraw_sha=""
    if [[ "$libraw_ref" =~ ^[0-9a-f]{40}$ ]]; then
      libraw_sha="$libraw_ref"
    fi
    printf '{"ref": "%s", "sha": "%s"}\n' "$libraw_ref" "$libraw_sha" \
      > "$repo_dir/external/LibRaw-master/.shadewave-libraw.json"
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

ensure_external_repos() {
  clone_if_missing https://github.com/uniuyuni/radiance_codec.git "$EXTERNAL_DIR/radiance_codec"
  clone_if_missing https://github.com/uniuyuni/radiance_denoise.git "$EXTERNAL_DIR/radiance_denoise"
  clone_if_missing https://github.com/gfacciol/demosaicnet_torch.git "$EXTERNAL_DIR/demosaicnet_torch"
  clone_if_missing https://github.com/uniuyuni/nagi_denoise.git "$EXTERNAL_DIR/nagi_denoise"
  clone_if_missing https://github.com/uniuyuni/nagi_inpaint2.git "$EXTERNAL_DIR/nagi_inpaint2"
}

ensure_depth_pro() {
  clone_if_missing https://github.com/apple/ml-depth-pro.git "$EXTERNAL_DIR/depth_pro"
}

# AI ノイズ除去（nagi_denoise / NagiV2-L）の重みを Hugging Face から
# checkpoints/nagi_denoise/ に取得する。アプリが使うのは Core ML fp16 パッケージ
# （helpers/nagi_denoise_helper.py の既定 backend は coreml、coremltools は
# requirements.txt で入る）だけなので、それだけを落とす。.mlpackage はディレクトリ
# なので中のファイルをパターンで選ぶ。PyTorch の .pt は coremltools が無いときの
# 予備で、その場合は nagi_denoise 自身が初回に Hugging Face のキャッシュへ取得する。
# パッケージ名は external/nagi_denoise 側の定義を読むのでハードコードとずれない。
ensure_nagi_denoise_weights() {
  local dest="checkpoints/nagi_denoise"
  local coreml_name
  coreml_name="$(pixi run python - <<'PY'
import sys

sys.path.insert(0, "external/nagi_denoise")

from nagi_denoise import assets

print(assets.COREML_FP16_PACKAGE)
PY
)"
  if [ -z "$coreml_name" ]; then
    echo "エラー: nagi_denoise の資産名を取得できませんでした。" >&2
    return 1
  fi

  hf_download_repo uniuyuni/nagi_denoise "$dest" "$coreml_name/*" "$coreml_name/**"

  if [ ! -f "$dest/$coreml_name/Manifest.json" ]; then
    echo "エラー: ダウンロード後も nagi_denoise の重みが揃っていません: $dest" >&2
    return 1
  fi
  echo "nagi_denoise の重みを配置しました: $dest"
}

# AI 消去（nagi_inpaint2）の重み 14 件（約 4.5GB）を checkpoints/nagi_inpaint2/ に取得する。
# 一覧（リビジョン固定・sha256）は external/nagi_inpaint2/nagi_inpaint2/assets.py が持つので、
# ここにはファイル名も URL も書かない（nagi_denoise と同じ流儀）。取得したものは sha256 で検証し、
# 揃っていれば何もしない。Hugging Face からの取得は中断しても続きから再開する。
ensure_nagi_inpaint2_weights() {
  local dest="checkpoints/nagi_inpaint2"
  PYTHONPATH="$EXTERNAL_DIR/nagi_inpaint2${PYTHONPATH:+:$PYTHONPATH}" \
    pixi run python -m nagi_inpaint2.fetch --dest "$dest" || return 1
  echo "nagi_inpaint2 の重みを配置しました: $dest"
}

# SAM 3.1 の重み（MLX 版）を checkpoints/sam3.1-mlx/ に取得する。
# mlx-community/sam3.1-bf16 は公式 facebook/sam3.1 と違いゲートされていないので
# Hugging Face のアクセストークンは不要。
ensure_sam3_mlx_weights() {
  local dest="checkpoints/sam3.1-mlx"

  hf_download_repo mlx-community/sam3.1-bf16 "$dest" model.safetensors config.json

  if [ ! -f "$dest/model.safetensors" ] || [ ! -f "$dest/config.json" ]; then
    echo "エラー: ダウンロード後も SAM 3.1 (MLX) の重みが揃っていません: $dest" >&2
    return 1
  fi
  echo "SAM 3.1 (MLX) の重みを配置しました: $dest"

  # mlx_vlm の Sam3Processor は CLIP トークナイザを実行時に Hugging Face から
  # 取りに行く。オフライン起動と .app 配布のため重みと同じ場所へ保存しておく
  # (helpers/sam3_helper.py の _attach_local_tokenizer が読む)。小さいので
  # transformers 経由でそのまま保存する。
  pixi run python - <<'PY'
from pathlib import Path

dest = Path("checkpoints/sam3.1-mlx")
if (dest / "tokenizer_config.json").is_file():
    print(f"SAM 3.1 (MLX) のトークナイザは取得済みです: {dest}")
    raise SystemExit(0)

from transformers import CLIPTokenizer

CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32").save_pretrained(str(dest))
if not (dest / "tokenizer_config.json").is_file():
    raise SystemExit(f"トークナイザの保存に失敗しました: {dest}")
print(f"SAM 3.1 (MLX) のトークナイザを配置しました: {dest}")
PY
}

mkdir -p checkpoints

pixi install

ensure_libraw_enhanced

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

# torch が同梱する libomp を環境の libomp へのリンクにする (2 本あると SAM3 の実行で落ちる)
bash scripts/unify_libomp.sh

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

retry ensure_nagi_inpaint2_weights

retry ensure_sam3_mlx_weights

# 上流の get_pretrained_models.sh は wget 前提かつレジューム不可なので、
# 同じ URL を aria2c で取得する（約1.9GB）。
if [ ! -f "external/depth_pro/checkpoints/depth_pro.pt" ]; then
  download_file 'https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt' 'external/depth_pro/checkpoints/depth_pro.pt'
fi

if [ ! -f "checkpoints/qwen2.5-1.5b-instruct-q4_k_m.gguf" ]; then
  download_file 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf?download=true' 'checkpoints/qwen2.5-1.5b-instruct-q4_k_m.gguf'
fi

# facer の顔検出・顔パーツ分割モデルを事前ダウンロードしておく（実行時に
# GitHub から取得する facer 標準動作を避け、checkpoints/facer/ から読み込む。
# helpers/facer_helper.py 側で model_path として直接参照している）。
mkdir -p checkpoints/facer
if [ ! -f "checkpoints/facer/mobilenet0.25_Final.pth" ]; then
  download_file 'https://github.com/elliottzheng/face-detection/releases/download/0.0.1/mobilenet0.25_Final.pth' 'checkpoints/facer/mobilenet0.25_Final.pth'
fi
if [ ! -f "checkpoints/facer/face_parsing.farl.lapa.main_ema_136500_jit191.pt" ]; then
  download_file 'https://github.com/FacePerceiver/facer/releases/download/models-v1/face_parsing.farl.lapa.main_ema_136500_jit191.pt' 'checkpoints/facer/face_parsing.farl.lapa.main_ema_136500_jit191.pt'
fi
