#!/usr/bin/env python3
"""色収差の補正が危ない画像を、ライブラリ全体から選ぶ。

仕様: ~/Prototype/ShadeWave/chroma_safety/chroma_safety_spec.md §1。RAW はデコードせず、埋め込みのプレビュー
(RAF は exiftool の PreviewImage (無ければ JpgFromRaw)、PEF は横の .JPG (無ければ JpgFromRaw)) を
長辺 PREVIEW_SIZE px に縮めて採点する。

    pixi run python scripts/chroma_safety_screen.py            # 採点 → 選別 → 一覧の作成
    pixi run python scripts/chroma_safety_screen.py --reuse    # screen.csv があれば採点を飛ばして選別だけやり直す

出力 (どれも個人の写真なので git 管理外):
  tests/results/chroma_safety/screen.csv           全画像の点数
  tests/results/chroma_safety/screen_contact.jpg   選んだ画像の縮小版の一覧 (名前と点数入り)
  tests/fixtures/local/chroma_safety_set.json      選んだ画像 (decode_testset.json と同じ形)
写真のルートは環境変数 SHADEWAVE_PHOTO_ROOT (既定 ~/Pictures/Photos)。
"""
import argparse
import csv
import io
import json
import multiprocessing
import os
import pathlib
import re
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _decode_baseline_helper as H
import chroma_safety_metrics as M

OUT_DIR = ROOT / "tests" / "results" / "chroma_safety"
SCREEN_CSV = OUT_DIR / "screen.csv"
CONTACT_JPG = OUT_DIR / "screen_contact.jpg"
SET_JSON = ROOT / "tests" / "fixtures" / "local" / "chroma_safety_set.json"
THUMB_DIR = pathlib.Path.home() / "Prototype" / "ShadeWave" / "chroma_safety" / "thumbs"

PREVIEW_SIZE = 1024         # 採点するプレビューの長辺 (px)
THUMB_SIZE = 360            # 一覧画像の1枚の長辺 (px)
CONTACT_COLUMNS = 5
WORKERS = 6

RAW_EXTENSIONS = {".raf": "RAF", ".pef": "PEF"}
CAMERAS = ("X-T5", "X-Pro2", "K-70")       # misc は RAW が無いので対象外
PRIMARY_CAMERA_FOR_EVERY_SCORE = "K-70"     # 各点数で最低 1 枚入れるカメラ (テストセットに 1 枚も無い)

PER_SCORE_PICKS = 4
SET_SIZE_RANGE = (25, 35)
BURST_MAX_GAP = 3           # 同じフォルダで番号がこれ以内の画像は連写の重複として 1 枚にまとめる

# ---- 点数の定義 (OKLab。色相の範囲は sRGB の代表色で確認: 青 264°、青紫 294°、紫・マゼンタ 328°、ピンク 351°、
#      橙 58°、肌 47°、黄緑 127°、緑 143°) ------------------------------------------------
PURPLE_HUE = (275.0, 345.0)
GREEN_HUE = (110.0, 170.0)
SKIN_HUE = (30.0, 70.0)
SKIN_CHROMA = (0.04, 0.12)
SKIN_L = (0.4, 0.95)
VIVID_CHROMA_MIN = 0.10     # 「彩度が高い」= OKLab の C がこれ以上
VIVID_L_MIN = 0.25          # 暗すぎる画素 (ノイズ) は除く
PURPLE_EDGE_DIST = 3        # purple_real: 輝度の輪郭からこの距離 (px) 以内
GREEN_BRIGHT_NEAR = 5       # green_real: 明るい画素がこの距離 (px) 以内にある
BRIGHT_TOP_FRACTION = 0.05  # 「明るい」= 輝度の上位この割合 ...
BRIGHT_ABS_MIN = 0.3        # ... かつ線形の輝度がこれ以上 (全体が暗い画像の「上位 5%」を除く)
DARK_Y = 0.02               # colored_lights: 暗い画素 = 線形の輝度がこれ未満
DARK_FRACTION_MIN = 0.7     # 画面のこの割合以上が暗い
LIGHT_MAX_CHANNEL_MIN = 0.5  # 光源 = 最大のチャネルがこれ (線形) 以上で彩度が高い
TEXTURE_SATURATED_MIN_FRACTION = 0.02   # color_texture: 彩度の高い画素が画面のこの割合に満たなければ 0 (ノイズで高得点にならないように)
TEXTURE_LAPLACIAN_MIN = 0.05            # |Laplacian(a)| + |Laplacian(b)| がこれ以上なら「色の高周波が強い」
CLIP_U8 = 250               # bright_edge_color: 白飛び = どれかのチャネルが 250/255 以上
CLIP_NEAR = 4               # ... その白飛びからこの距離 (px) 以内
SKIN_EDGE_DIST = 5          # skin_highlight: 明るい輪郭からこの距離 (px) 以内
SKIN_EDGE_RATIO = 3.0       # 明るい輪郭 = この輝度比以上の輪郭で、近傍に明るい画素 (上の定義) を含むもの

SCORE_NAMES = ("purple_real", "green_real", "colored_lights", "color_texture", "bright_edge_color", "skin_highlight")


# ---- プレビューの取り出し ---------------------------------------------------------

class ExifToolStream:
    """exiftool を -stay_open で1回だけ起動し、バイナリのタグを取り出す。"""
    _READY = b"{ready}\n"

    def __init__(self):
        self.p = subprocess.Popen(["exiftool", "-stay_open", "True", "-@", "-"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def binary(self, tag, path):
        self.p.stdin.write(f"-b\n-{tag}\n{path}\n-execute\n".encode())
        self.p.stdin.flush()
        buf = bytearray()
        fd = self.p.stdout.fileno()
        while not buf.endswith(self._READY):
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                raise RuntimeError("exiftool が終了した")
            buf += chunk
        return bytes(buf[:-len(self._READY)])

    def close(self):
        try:
            self.p.stdin.write(b"-stay_open\nFalse\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def preview_source(raw_path):
    """プレビューの元。(横の JPEG のパス, None) か (None, 取り出すタグ名の順) を返す。"""
    if raw_path.suffix.lower() == ".pef":
        for ext in (".JPG", ".jpg"):
            side = raw_path.with_suffix(ext)
            if side.is_file():
                return side, None
        return None, ("JpgFromRaw", "PreviewImage")
    return None, ("PreviewImage", "JpgFromRaw")


def load_preview(raw_path, et):
    """プレビューを長辺 PREVIEW_SIZE px の sRGB 8bit (H, W, 3) で返す。(画像, 元の種類)。"""
    side, tags = preview_source(raw_path)
    if side is not None:
        data, kind = side.read_bytes(), "side_jpg"
    else:
        data, kind = b"", ""
        for tag in tags:
            data = et.binary(tag, str(raw_path))
            kind = tag
            if len(data) > 10000:
                break
    im = Image.open(io.BytesIO(data))
    im.draft("RGB", (PREVIEW_SIZE, PREVIEW_SIZE))       # JPEG の縮小復号 (速い)
    im = im.convert("RGB")
    scale = PREVIEW_SIZE / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
    return np.asarray(im), kind


# ---- 採点 -------------------------------------------------------------------

def _srgb_to_linear(u8):
    c = u8.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _in_range(x, lo_hi):
    return (x >= lo_hi[0]) & (x <= lo_hi[1])


def score_preview(rgb_u8):
    """プレビュー (sRGB 8bit) の6つの点数 (辞書、どれも 0〜1 の割合)。仕様の表 (§1) に対応する。"""
    lin = _srgb_to_linear(rgb_u8)
    L, a, b = M.to_oklab(lin, M.SRGB)
    C, hue = np.hypot(a, b), M.hue_deg(a, b)
    y = M.luminance(lin, M.SRGB)
    floor = M.luminance_floor(lin, M.SRGB)
    vivid = (C >= VIVID_CHROMA_MIN) & (L >= VIVID_L_MIN)
    bright = (y >= np.percentile(y, 100 * (1 - BRIGHT_TOP_FRACTION))) & (y >= BRIGHT_ABS_MIN)

    scores = {}
    edge = M.edge_mask(y, M.GENERAL_EDGE_RATIO, floor)
    scores["purple_real"] = float((vivid & _in_range(hue, PURPLE_HUE) & (M.distance_to(edge) <= PURPLE_EDGE_DIST)).mean())
    scores["green_real"] = float((vivid & _in_range(hue, GREEN_HUE) & (M.distance_to(bright) <= GREEN_BRIGHT_NEAR)).mean())

    dark = float((y < DARK_Y).mean())
    lights = (lin.max(axis=-1) >= LIGHT_MAX_CHANNEL_MIN) & (C >= VIVID_CHROMA_MIN)
    scores["colored_lights"] = float(lights.mean()) if dark >= DARK_FRACTION_MIN else 0.0

    n_vivid = int(vivid.sum())
    if n_vivid >= TEXTURE_SATURATED_MIN_FRACTION * vivid.size:
        lap = np.abs(cv2.Laplacian(a, cv2.CV_32F)) + np.abs(cv2.Laplacian(b, cv2.CV_32F))
        scores["color_texture"] = float(((lap >= TEXTURE_LAPLACIAN_MIN) & vivid).sum() / n_vivid)
    else:
        scores["color_texture"] = 0.0

    clip = (rgb_u8 >= CLIP_U8).any(axis=-1)
    scores["bright_edge_color"] = float((vivid & ~clip & (M.distance_to(clip) <= CLIP_NEAR)).mean())

    skin = _in_range(hue, SKIN_HUE) & _in_range(C, SKIN_CHROMA) & _in_range(L, SKIN_L)
    near_bright = cv2.dilate(bright.astype(np.uint8), np.ones((M.EDGE_WINDOW, M.EDGE_WINDOW), np.uint8)) > 0
    bright_edge = (M.edge_mask(y, SKIN_EDGE_RATIO, floor) & near_bright) | clip
    scores["skin_highlight"] = float((skin & (M.distance_to(bright_edge) <= SKIN_EDGE_DIST)).mean())
    return scores


_ET = None


def _worker_init():
    global _ET
    _ET = ExifToolStream()


def _score_one(item):
    """1枚の採点 (ワーカー)。(相対パス, 点数, 元の種類, 縮小版の JPEG バイト列) か、失敗なら (相対パス, エラー)。"""
    rel, root = item
    try:
        rgb, kind = load_preview(pathlib.Path(root) / rel, _ET)
        scores = score_preview(rgb)
        scale = THUMB_SIZE / max(rgb.shape[:2])
        thumb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return rel, scores, kind, buf.tobytes()
    except Exception as exc:
        return rel, f"{type(exc).__name__}: {exc}"


def list_raw_files(root):
    out = []
    for cam in CAMERAS:
        for p in sorted((root / cam).rglob("*")):
            if p.suffix.lower() in RAW_EXTENSIONS:
                out.append(p.relative_to(root).as_posix())
    return out


def score_all(root):
    files = list_raw_files(root)
    print(f"{len(files)} 枚を採点する (プレビュー長辺 {PREVIEW_SIZE}px、{WORKERS} 並列)", flush=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    rows, failures, t0 = [], [], time.time()
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(WORKERS, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_score_one, [(f, str(root)) for f in files], chunksize=8), 1):
            if len(res) == 2:
                failures.append(res)
            else:
                rel, scores, kind, thumb = res
                rows.append({"path": rel, "camera": rel.split("/")[0], "source": kind, **scores})
                (THUMB_DIR / (rel.replace("/", "__") + ".jpg")).write_bytes(thumb)
            if i % 500 == 0:
                print(f"  {i}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["path"])
    print(f"採点 {len(rows)} 枚、失敗 {len(failures)} 枚、{time.time() - t0:.0f}s")
    for rel, err in failures[:10]:
        print("  失敗:", rel, err)
    return rows


def write_csv(rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCREEN_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "camera", "source", *SCORE_NAMES])
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{k: f"{r[k]:.6f}" for k in SCORE_NAMES}})


def read_csv():
    with open(SCREEN_CSV, encoding="utf-8") as f:
        return [{**r, **{k: float(r[k]) for k in SCORE_NAMES}} for r in csv.DictReader(f)]


# ---- 選別 -------------------------------------------------------------------

def burst_key(rel):
    """(フォルダ, 番号)。番号が取れないときは番号 None。"""
    p = pathlib.PurePosixPath(rel)
    m = re.search(r"(\d+)$", p.stem)
    return str(p.parent), int(m.group(1)) if m else None


def is_burst_duplicate(rel, chosen):
    folder, num = burst_key(rel)
    if num is None:
        return False
    return any(f == folder and n is not None and abs(n - num) <= BURST_MAX_GAP for f, n in map(burst_key, chosen))


def select_images(rows, exclude):
    """各点数の上位 PER_SCORE_PICKS 枚 (重複・連写の重複・テストセットを除く) + 各点数で K-70 を少なくとも 1 枚。

    返り値: [{"path", "picks": [(点数名, 値, 理由)]}] (選んだ順)。
    """
    chosen = {}     # path -> picks

    def usable(r):
        return r["path"] not in exclude and r["path"] not in chosen and not is_burst_duplicate(r["path"], chosen)

    def take(r, name, reason):
        chosen[r["path"]] = [(name, r[name], reason)]

    for name in SCORE_NAMES:
        ranked = sorted((r for r in rows if r[name] > 0), key=lambda r: -r[name])
        picked = []
        for r in ranked:
            if len(picked) == PER_SCORE_PICKS:
                break
            if usable(r):
                take(r, name, f"{name} 上位")
                picked.append(r)
        if not any(r["camera"] == PRIMARY_CAMERA_FOR_EVERY_SCORE for r in picked):
            for r in ranked:
                if r["camera"] == PRIMARY_CAMERA_FOR_EVERY_SCORE and usable(r):
                    take(r, name, f"{name} の {PRIMARY_CAMERA_FOR_EVERY_SCORE} 最上位 (カメラの偏りを避ける)")
                    break
    by_path = {r["path"]: r for r in rows}
    # 選ばれた画像が、ほかの点数でも上位に入っていた場合に備え、全点数の値を note に残す
    return [{"path": p, "picks": picks, "scores": {k: by_path[p][k] for k in SCORE_NAMES}} for p, picks in chosen.items()]


def write_set(selected):
    images = []
    for s in selected:
        name, value, reason = s["picks"][0]
        others = ", ".join(f"{k}={v:.4f}" for k, v in s["scores"].items() if v > 0 and k != name)
        images.append({"path": s["path"], "category": name,
                       "note": f"{name}={value:.4f} ({reason})" + (f"。ほかの点数: {others}" if others else "")})
    SET_JSON.parent.mkdir(parents=True, exist_ok=True)
    SET_JSON.write_text(json.dumps({
        "_comment": "色収差の安全性の確認 (scripts/chroma_safety_check.py) 用の画像一覧。scripts/chroma_safety_screen.py が作る。"
                    "写真のパスは SHADEWAVE_PHOTO_ROOT からの相対パス。git 管理外。",
        "images": images}, ensure_ascii=False, indent=2), encoding="utf-8")


def write_contact(selected):
    cells = []
    text_h = 44
    cell_h = THUMB_SIZE + text_h
    for s in selected:
        im = cv2.imread(str(THUMB_DIR / (s["path"].replace("/", "__") + ".jpg")))
        canvas = np.full((cell_h, THUMB_SIZE, 3), 255, np.uint8)
        if im is not None:
            canvas[:im.shape[0], :im.shape[1]] = im
        name, value, _ = s["picks"][0]
        base = pathlib.PurePosixPath(s["path"]).name
        y0 = THUMB_SIZE + 2
        cv2.putText(canvas, f"{s['path'].split('/')[0]} {base}", (3, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.putText(canvas, f"{name} {value:.4f}", (3, y0 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1)
        cv2.putText(canvas, f"others: " + " ".join(f"{k[:6]}={v:.3f}" for k, v in s["scores"].items() if v > 0 and k != name)[:60],
                    (3, y0 + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 80), 1)
        cells.append(canvas)
    while len(cells) % CONTACT_COLUMNS:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.concatenate(cells[i:i + CONTACT_COLUMNS], axis=1) for i in range(0, len(cells), CONTACT_COLUMNS)]
    cv2.imwrite(str(CONTACT_JPG), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse", action="store_true", help="screen.csv があれば採点を飛ばす")
    args = ap.parse_args(argv)

    root = H.photo_root()
    if args.reuse and SCREEN_CSV.is_file():
        rows = read_csv()
    else:
        rows = score_all(root)
        write_csv(rows)
    exclude = {im["path"] for im in H.load_manifest()}
    selected = select_images(rows, exclude)
    n = len(selected)
    print(f"選んだ画像: {n} 枚 (目安 {SET_SIZE_RANGE[0]}〜{SET_SIZE_RANGE[1]})")
    for s in selected:
        name, value, reason = s["picks"][0]
        print(f"  {s['path']:<70} {name}={value:.4f}  {reason}")
    write_set(selected)
    write_contact(selected)
    print(f"-> {SET_JSON}\n-> {CONTACT_JPG}\n-> {SCREEN_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
