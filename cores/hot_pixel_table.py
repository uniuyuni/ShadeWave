"""本体ごとのホットピクセルの位置の表: 引く・作る・保存する。

検出と表の規則は libraw_enhanced.hot_pixel_table にある。ここは本体の識別 (アプリと同じ exiftool の値)、
置き場 (~/Pictures/Shade Wave/hot_pixels)、壊れた表の扱いだけを持つ。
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
from utils.exiftool_safe import safe_get_metadata

# 試験用。指定がなければ通常の場所 (~/Pictures/Shade Wave/hot_pixels)。
DIR_ENV = "SHADEWAVE_HOT_PIXEL_DIR"
SERIAL_TAGS = ("SerialNumber", "InternalSerialNumber")
# アプリと同じ引数で読む (シリアルの文字列が一致する必要がある)
EXIF_ARGS = ["-b", "-s", "-a", "-G1", "-x", "IFD1:PreviewTIFF", "-x", "SubIFD1:PreviewTIFF"]

_notified = set()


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


def read_table(path):
    """表を読む。読めない・形が違うときは ValueError。"""
    try:
        table = json.loads(Path(path).read_text())
        str(table["model"]), str(table["serial"]), table["frame"]["raw_width"]
        [(int(p["row"]), int(p["col"])) for p in table["positions"]]
        dict(table.get("photos", {}))
    except (OSError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{type(error).__name__}: {error}") from error
    return table


def _notice(path, reason):
    """使えない表を知らせる (ログに毎回、通知センターには 1 回)。"""
    logging.warning("hot pixel table ignored (%s): %s", reason, path)
    if path not in _notified:
        _notified.add(path)
        try:
            import macos
            macos.notify(f"{path.name}: {reason}", title="Hot pixel table ignored", sound="")
        except Exception:
            logging.debug("notification failed", exc_info=True)


def lookup(exif_data, raw):
    """この写真の本体の表の位置 (N, 2) int32。表が無い・合わないときは None。"""
    model, serial, _ = camera_key(exif_data)
    path = table_path(table_dir(), model, serial)
    if not path.is_file():
        return None
    try:
        table = read_table(path)
    except ValueError as error:
        _notice(path, f"unreadable: {error}")
        return None
    if table["model"] != model or table["serial"] != serial:
        _notice(path, "made for another camera body")
        return None
    from libraw_enhanced.hot_pixel_table import frame_of
    if table["frame"] != frame_of(raw.sensor_metadata):
        _notice(path, "made for another raw frame size")
        return None
    positions = [(p["row"], p["col"]) for p in table["positions"]]
    return np.array(positions, np.int32) if positions else None


def identify(files):
    """libraw_enhanced の表作りに渡す、本体と撮影時刻 (lookup と同じ exiftool の値)。"""
    found = []
    for exif in safe_get_metadata([str(f) for f in files], common_args=EXIF_ARGS):
        model, serial, source = camera_key(exif)
        found.append({"model": model, "serial": serial, "serial_source": source,
                      "time": str(exif.get("DateTimeOriginal") or "").strip()[:19]})
    return found


def load_tables(directory):
    """(読めた表の一覧, 読めなかったファイルの一覧)。"""
    tables, broken = [], []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            tables.append(read_table(path))
        except ValueError:
            broken.append(path)
    return tables, broken


def save_tables(directory, tables):
    """表を書く。書き先に読めないファイルがあれば .broken に名前を変えて残す。"""
    saved = []
    for table in tables:
        path = table_path(directory, table["model"], table["serial"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            try:
                read_table(path)
            except ValueError:
                os.replace(path, path.with_suffix(".json.broken"))
        temporary = path.with_suffix(f".json.{os.getpid()}.tmp")  # 画面とスクリプトが同時に書いても混ざらない
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(table, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        saved.append(path)
    return saved


def update_from_sources(sources, directory=None, *, progress=None, cancel=None, dry_run=False):
    """写真 (フォルダかファイル) から表を作る・育てる。(BuildResult, 書いたパス)。写真は読むだけ。"""
    from libraw_enhanced import hot_pixel_table as lre_table
    directory = Path(directory or table_dir())
    existing, _ = load_tables(directory)
    result = lre_table.build_tables(sources, existing=existing, identify=identify,
                                    progress=progress, cancel=cancel)
    return result, [] if dry_run else save_tables(directory, result.tables)


def add_dark_frame(path, directory=None):
    """レンズキャップの 1 枚を表に足す。(表, 書いたパス)。暗くなければ NotDarkFrame (ValueError)。"""
    from libraw_enhanced import hot_pixel_table as lre_table
    directory = Path(directory or table_dir())
    existing, _ = load_tables(directory)
    table = lre_table.build_table_from_dark_frame(path, existing=existing, identify=identify)
    return table, save_tables(directory, [table])[0]


def summary(directory=None):
    """今ある表の一覧 (画面に出す文)。"""
    directory = Path(directory or table_dir())
    tables, broken = load_tables(directory)
    lines = [f"{t['model']}: {len(t['positions'])} positions ({t.get('frames_used', '?')} photos)" for t in tables]
    lines += [f"unreadable, ignored: {path.name}" for path in broken]
    return "\n".join(lines) or "No hot pixel tables yet."


def run_action(action, path, directory=None, *, progress=None, cancel=None):
    """画面の操作 1 つ (action = "folder" か "dark") を実行し、結果の文を返す。例外は出さない。"""
    from libraw_enhanced import hot_pixel_table as lre_table
    directory = Path(directory or table_dir())
    try:
        if action == "dark":
            table, _ = add_dark_frame(path, directory)
            return f"{table['model']}: {len(table['positions'])} positions saved."
        result, _ = update_from_sources(path, directory, progress=progress, cancel=cancel)
    except lre_table.Cancelled:
        return "Cancelled. Nothing was saved."
    except Exception as error:
        logging.exception("hot pixel table build failed: %s", path)
        return f"Failed: {error}"
    lines = [f"{t['model']}: {len(t['positions'])} positions ({t['frames_used']} photos)" for t in result.tables]
    if result.skipped:
        lines.append(f"{len(result.skipped)} skipped (see the log)")
        for what, reason in result.skipped:
            logging.warning("hot pixel table: skipped %s: %s", what, reason)
    return "\n".join(lines) or "No RAW photos found."
