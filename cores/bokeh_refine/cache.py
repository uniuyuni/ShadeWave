"""解析結果の 1 件キャッシュ（強さだけを動かしたときは描き直しだけ再実行するため）。"""
import hashlib

import numpy as np

_cache = {"key": None, "analysis": None}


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
    _cache["key"] = None
    _cache["analysis"] = None
