"""本体ごとのホットピクセルの位置の表を引く。

表は scripts/build_hot_pixel_table.py が作る (座標は raw_image の全体枠の (行, 列))。
表にある位置でも、直すのはその写真で周りから飛び出している画素だけ (libraw_enhanced が判定する)。
表が無ければ None で、現像は表を使わない場合と変わらない。
"""
import json
import logging
import os
import re
from pathlib import Path

import numpy as np

from utils import paths

# 試験用。指定がなければ通常の場所 (~/Pictures/Shade Wave/hot_pixels)。
DIR_ENV = "SHADEWAVE_HOT_PIXEL_DIR"
SERIAL_TAGS = ("SerialNumber", "InternalSerialNumber")


def table_dir():
    # user_data_path はフォルダを作るので、引くだけの時は使わない
    return Path(os.environ.get(DIR_ENV) or paths.user_data_dir() / "hot_pixels")


def camera_key(exif_data):
    """(機種, 本体のシリアル, シリアルを読んだタグ)。シリアルが無ければ ("noserial" の表を引く)。"""
    model = str(exif_data.get("Model") or "").strip()
    for tag in SERIAL_TAGS:
        serial = str(exif_data.get(tag) or "").strip()
        if serial:
            return model, serial, tag
    return model, "", "none"


def table_path(directory, model, serial):
    name = f"{model}__{serial or 'noserial'}"
    return Path(directory) / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}.json"


def frame_of(raw):
    """座標の意味が同じかを確かめる項目。"""
    geometry = raw.sensor_metadata["geometry"]
    return {
        "raw_width": int(geometry["raw_width"]),
        "raw_height": int(geometry["raw_height"]),
        "pattern": [[int(v) for v in row] for row in geometry["raw_origin_pattern"] or []],
    }


def lookup(exif_data, raw):
    """この写真の本体の表の位置 (N, 2) int32。表が無い・合わないときは None。"""
    model, serial, _ = camera_key(exif_data)
    path = table_path(table_dir(), model, serial)
    if not path.is_file():
        return None
    try:
        table = json.loads(path.read_text())
        if table["model"] != model or table["serial"] != serial:
            return None
        if table["frame"] != frame_of(raw):
            logging.warning("hot pixel table ignored (raw frame differs): %s", path)
            return None
        positions = [(p["row"], p["col"]) for p in table["positions"]]
    except (OSError, ValueError, KeyError, TypeError) as error:
        logging.warning("hot pixel table unreadable: %s (%s)", path, error)
        return None
    return np.array(positions, np.int32) if positions else None
