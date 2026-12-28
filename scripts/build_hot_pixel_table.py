#!/usr/bin/env python3
"""同じ本体の複数の写真で、いつも光る位置だけを集めた表を作る。写真は読むだけ。

使い方: python scripts/build_hot_pixel_table.py <写しのフォルダかファイル>... [--out DIR] [--dry-run]

1 枚ごとの候補は、同色 ±2 の最大の 2 倍を超え、超過が白黒幅の 2% を超え、隣の 8 画素が
持ち上がっていない (超過の 0.2 未満) 画素。撮影時刻の違う 5 枚以上かつ 2 日以上で出た位置を表にする。
"""
import argparse
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cores import hot_pixel_table  # noqa: E402
from utils import paths  # noqa: E402
from utils.exiftool_safe import safe_get_metadata  # noqa: E402

RAW_SUFFIXES = {".raf", ".pef", ".dng", ".arw", ".nef", ".cr2", ".cr3", ".orf", ".rw2"}
MIN_FRAMES, MIN_DAYS = 5, 2
RATIO, MIN_EXCESS, MAX_ADJACENT = 2.0, 0.02, 0.2
MAX_POSITIONS = 200
# 参考に数える厳しい条件: 10 分以内の続き撮りを 1 場面にして 5 場面以上
SCENE_GAP = datetime.timedelta(minutes=10)


def load_mosaic(raw):
    """可視域の黒引き CFA、色番号 (G2 は G)、白 - 黒、(top, left)。"""
    metadata = raw.sensor_metadata
    g, sensor = metadata["geometry"], metadata["sensor"]
    image = np.asarray(raw.raw_image).reshape(g["raw_height"], g["raw_width"])
    top, left, height, width = g["top_margin"], g["left_margin"], g["active_height"], g["active_width"]
    black = sensor["black_base"] + sensor["black_cblack_full"][6 if sensor["black_repeat_rows"] else 0]
    cfa = image[top:top + height, left:left + width].astype(np.float32) - np.float32(black)
    pattern = np.array(g["active_origin_pattern"], np.uint8)
    pattern[pattern == 3] = 1
    color = np.tile(pattern, (height // pattern.shape[0] + 1, width // pattern.shape[1] + 1))[:height, :width]
    return cfa, color, float(sensor["maximum"] - black), (top, left)


def neighbor_max(cfa, color):
    """各画素の、±2 の窓にある同色画素の最大。"""
    result = np.full(cfa.shape, -np.inf, np.float32)
    h, w = cfa.shape
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            a = (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)))
            b = (slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0)))
            np.maximum(result[b], np.where(color[a] == color[b], cfa[a], -np.inf).astype(np.float32),
                       out=result[b])
    return result


def adjacent_ratio(cfa, color, r, c, excess):
    """隣の 8 画素の持ち上がり (色ごとの周りの中央値との差) の最大 / 中心の超過。"""
    r0, c0 = max(r - 6, 0), max(c - 6, 0)
    window, kind = cfa[r0:r + 7, c0:c + 7], color[r0:r + 7, c0:c + 7]
    ring = np.ones(window.shape, bool)
    ring[max(r - r0 - 2, 0):r - r0 + 3, max(c - c0 - 2, 0):c - c0 + 3] = False
    background = {i: float(np.median(window[ring & (kind == i)])) for i in (0, 1, 2) if (ring & (kind == i)).any()}
    lifted = [float(cfa[y, x]) - background.get(int(color[y, x]), 0.0)
              for y in range(max(r - 1, 0), min(r + 2, cfa.shape[0]))
              for x in range(max(c - 1, 0), min(c + 2, cfa.shape[1])) if (y, x) != (r, c)]
    return max(lifted) / excess


def detect(path):
    """1 枚の候補 {(行, 列): 色} (raw_image の全体枠) と、枠の情報。"""
    import libraw_enhanced as lre
    with lre.imread(str(path)) as raw:
        frame = hot_pixel_table.frame_of(raw)
        cfa, color, value_range, (top, left) = load_mosaic(raw)
    nearby = neighbor_max(cfa, color)
    rows, cols = np.nonzero((cfa > RATIO * np.maximum(nearby, 0)) & (cfa - nearby > MIN_EXCESS * value_range))
    found = {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        if adjacent_ratio(cfa, color, r, c, float(cfa[r, c] - nearby[r, c])) < MAX_ADJACENT:
            found[(r + top, c + left)] = "RGB"[color[r, c]]
    return found, frame


def scene_count(times):
    count, previous = 0, None
    for t in sorted(times):
        count += previous is None or t - previous > SCENE_GAP
        previous = t
    return count


def list_files(sources):
    for source in sources:
        source = Path(source)
        files = [source] if source.is_file() else sorted(source.rglob("*"))
        yield from (f for f in files if f.suffix.lower() in RAW_SUFFIXES)


def build(sources, out, dry_run=False):
    files = list(list_files(sources))
    # アプリと同じ引数で読む (シリアルの文字列が一致する必要がある)
    tags = safe_get_metadata([str(f) for f in files], common_args=["-b", "-s", "-a", "-G1", "-x", "IFD1:PreviewTIFF",
                                                                  "-x", "SubIFD1:PreviewTIFF"])
    bodies = defaultdict(dict)  # (機種, シリアル, タグ) -> {撮影時刻: (候補, 枠)}
    for path, exif in zip(files, tags):
        taken = str(exif.get("DateTimeOriginal") or "").strip()
        if not taken or not exif.get("Model"):
            print(f"skip (撮影時刻か機種が無い): {path}")
            continue
        time = datetime.datetime.strptime(taken[:19], "%Y:%m:%d %H:%M:%S")
        found, frame = detect(path)
        previous = bodies[hot_pixel_table.camera_key(exif)].get(time)
        if previous:  # 同じ時刻の写しは 1 枚に数える
            found = {**previous[0], **found}
        bodies[hot_pixel_table.camera_key(exif)][time] = (found, frame)
        print(f"read {path.name}: {len(found)}", flush=True)

    for (model, serial, serial_source), frames in bodies.items():
        frame = json.loads(Counter(json.dumps(f) for _, f in frames.values()).most_common(1)[0][0])
        seen, color = defaultdict(list), {}
        for time, (found, photo_frame) in frames.items():
            if photo_frame != frame:
                print(f"skip (枠が違う): {model} {time}")
                continue
            for position, kind in found.items():
                seen[position].append(time)
                color[position] = kind
        positions = [
            {"row": r, "col": c, "color": color[r, c], "frames": len(times),
             "days": len({t.date() for t in times})}
            for (r, c), times in sorted(seen.items())
            if len(times) >= MIN_FRAMES and len({t.date() for t in times}) >= MIN_DAYS
        ]
        strict = sum(scene_count(times) >= MIN_FRAMES and len({t.date() for t in times}) >= MIN_DAYS
                     for times in seen.values())
        path = hot_pixel_table.table_path(out, model, serial)
        print(f"{model} serial={serial_source}: frames={len(frames)} positions={len(positions)} "
              f"(10 分以内を 1 場面にすると {strict}) -> {path.name}")
        if len(positions) > MAX_POSITIONS:
            print(f"  {MAX_POSITIONS} 個を超えるので書きません")
            continue
        if dry_run or not positions:
            continue
        table = {"version": 1, "model": model, "serial": serial, "serial_source": serial_source, "frame": frame,
                 "rule": {"min_frames": MIN_FRAMES, "min_days": MIN_DAYS, "k": RATIO, "a": MIN_EXCESS,
                          "t": MAX_ADJACENT},
                 "frames_used": len(frames), "built": datetime.date.today().isoformat(), "positions": positions}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", help="RAW の写しのフォルダかファイル")
    parser.add_argument("--out", type=Path, help="表を置くフォルダ (省略で Shade Wave の設定フォルダ)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build(args.sources, args.out or paths.user_data_path("hot_pixels"), args.dry_run)


if __name__ == "__main__":
    main()
