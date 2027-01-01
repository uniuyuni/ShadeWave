"""解析結果のキャッシュ。

メモリに 1 件（強さだけを動かしたときは描き直しだけ再実行するため）と、ディスクに数件。
解析は写真 1 枚で数分かかる。書き出しはプレビューのワーカーと別のプロセスで動き、ワーカーも計算中に値を変えると作り直されるので、
メモリだけでは同じ写真を何度も解析してしまう。
"""
import functools
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

_cache = {"key": None, "analysis": None}

_DISK_DIR = Path(tempfile.gettempdir()) / "shadewave_bokeh_refine"
_DISK_FILES = 4                        # 変わった画素だけを持つ。16MP で玉が 2000 個の写真で約 30 MB


def image_fingerprint(img):
    sub = np.ascontiguousarray(img[::53, ::47])
    h = hashlib.blake2b(sub.tobytes(), digest_size=16).hexdigest()
    return (tuple(img.shape), str(img.dtype), h)


def cache_key(img, clip_levels, config):
    """画像の指紋 + 白飛びレベルの指定 + 設定。設定は frozen dataclass なのでそのままキーにできる。"""
    return (image_fingerprint(img), None if clip_levels is None else tuple(clip_levels), config)


def cache_get(key):
    if _cache["key"] == key and _cache["analysis"] is not None:
        return _cache["analysis"]
    return None


def cache_put(key, analysis):
    _cache["key"], _cache["analysis"] = key, analysis


def cached_analysis():
    return _cache["analysis"]


def clear_cache():
    """メモリとディスクの両方を消す。"""
    _cache["key"] = None
    _cache["analysis"] = None
    for path in _DISK_DIR.glob("*.npz"):
        path.unlink(missing_ok=True)


# ---- ディスク。Texture 100 の結果のうち、入力と違う画素の位置と値を持つ

@functools.lru_cache(maxsize=None)
def _code_tag():
    """計算を変えたら古い結果を使わないよう、このパッケージのソースと C++ の部品から作る印。配布版でソースが読めなければアプリの版。"""
    h = hashlib.blake2b(digest_size=8)
    try:
        from . import native
        files = sorted(Path(__file__).parent.glob("*.py")) + ([Path(native._module.__file__)] if native._module else [])
        for f in files:
            h.update(f.read_bytes())
    except OSError:
        import define
        h.update(define.VERSION.encode())
    return h.hexdigest()


def _disk_file(key):
    (shape, dtype, digest), clip, config = key
    tag = hashlib.blake2b(repr((dtype, clip, config, _code_tag())).encode(), digest_size=8).hexdigest()
    return _DISK_DIR / f"{shape[1]}x{shape[0]}_{digest}_{tag}.npz"


def disk_name(key):
    """ディスクの 1 件の名前。.pmck には、この名前と中身の組で入れる (read_entry / write_entry)。"""
    return _disk_file(key).name


def _entry_path(name):
    if Path(name).name != name or not name.endswith(".npz"):     # .pmck から来る名前。フォルダの外を指させない
        raise ValueError(f"bad analysis name: {name!r}")
    return _DISK_DIR / name


def has_entry(name):
    return _entry_path(name).exists()


def read_entry(name):
    """戻り値は (変わった画素の位置を詰めたバイト列, 値 (N, 3) float32, rep の JSON)。無ければ None。"""
    path = _entry_path(name)
    try:
        with np.load(path) as z:
            entry = z["changed"].tobytes(), z["values"], str(z["rep"])
        os.utime(path)                 # 最近使ったものから残す
        return entry
    except FileNotFoundError:
        return None
    except Exception:
        logging.warning("bokeh_refine: 解析キャッシュを読めないため計算し直します: %s", path, exc_info=True)
        return None


def write_entry(name, changed, values, rep):
    """読み込み中のプロセスに書きかけを見せないよう、別名で書いてから置き換える。"""
    path = _entry_path(name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        with open(part, "wb") as f:
            np.savez(f, changed=np.frombuffer(changed, np.uint8), values=np.asarray(values, np.float32).reshape(-1, 3), rep=rep)
        os.replace(part, path)
        files = sorted(path.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[_DISK_FILES:]:
            old.unlink(missing_ok=True)
    except OSError:
        logging.warning("bokeh_refine: 解析キャッシュを保存できません", exc_info=True)


def disk_get(key, img):
    """戻り値は (Texture 100 の出力, rep)。無ければ None。"""
    entry = read_entry(disk_name(key))
    if entry is None:
        return None
    try:
        changed = np.unpackbits(np.frombuffer(entry[0], np.uint8), count=img.shape[0] * img.shape[1]).reshape(img.shape[:2]).astype(bool)
        out = np.array(img, dtype=np.float32, copy=True)
        out[changed] = entry[1]
        return out, json.loads(entry[2])
    except Exception:
        logging.warning("bokeh_refine: 解析キャッシュを読めないため計算し直します: %s", disk_name(key), exc_info=True)
        return None


def disk_put(key, img, out, rep):
    changed = np.any(out != img, axis=-1)
    write_entry(disk_name(key), np.packbits(changed).tobytes(), out[changed], json.dumps(rep, default=str))
