# -*- coding: utf-8 -*-
import json
import unicodedata
import re
import colorsys
import os
import logging
import webcolors
from difflib import get_close_matches

# ─────────────────────────────────────────────────────────────
# 📦 1. 設定 & データロード
# ─────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "color_data.json")
try:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r',(\s*[}\]])', r'\1', text)  # trailing-comma tolerance
    RAW = json.loads(text)
except FileNotFoundError:
    logging.error("色辞書ファイルが見つかりません: %s", DATA_PATH)
    raise
except json.JSONDecodeError as e:
    logging.error("JSONのパース失敗: %s", e)
    raise RuntimeError(f"色辞書ファイルのパースに失敗しました: {DATA_PATH}") from e


def _norm(t):
    return unicodedata.normalize("NFKC", re.sub(r'\s+', '', str(t))).lower()


def _get_raw_db(key):
    target = _norm(key)
    for k, v in RAW.items():
        if _norm(k) == target:
            return v
    return {}


COLOR_DB = {_norm(k): tuple(v) for k, v in _get_raw_db("COLOR_DB").items()}
MODIFIER_DB = {_norm(k): tuple(v) for k, v in _get_raw_db("MODIFIER_DB").items()}
DEGREE_SCALE_RAW = {_norm(k): v for k, v in _get_raw_db("DEGREE_SCALE").items()}
METAPHOR_DB = {_norm(k): _norm(v) for k, v in _get_raw_db("METAPHOR_DB").items()}

# 長い順にソートして最長一致を保証
_DEGREE_SORTED = sorted(DEGREE_SCALE_RAW.items(), key=lambda kv: -len(kv[0]))
_MODIFIER_SORTED = sorted(MODIFIER_DB.items(), key=lambda kv: -len(kv[0]))


def _build_unified():
    """METAPHOR_DB を起動時に RGB へ解決し COLOR_DB と統合した dict を返す。
    リンク切れがあれば stderr に警告。"""
    u = dict(COLOR_DB)
    broken = []
    for k, color_name in METAPHOR_DB.items():
        rgb = COLOR_DB.get(color_name)
        if rgb is None:
            broken.append((k, color_name))
            continue
        if k not in u:
            u[k] = rgb
    if broken:
        logging.warning("%s unresolved metaphors (first 5): %s", len(broken), broken[:5])
    return u


UNIFIED_DB = _build_unified()
_UNIFIED_KEYS_SORTED = sorted(UNIFIED_DB.keys(), key=len, reverse=True)

logging.info(
    "DB Load: COLOR=%s, META=%s, UNIFIED=%s, MOD=%s",
    len(COLOR_DB),
    len(METAPHOR_DB),
    len(UNIFIED_DB),
    len(MODIFIER_DB),
)


# ─────────────────────────────────────────────────────────────
# 🛠️ 2. ヘルパー & 抽出ロジック
# ─────────────────────────────────────────────────────────────
def _longest_match_in(text, sorted_keys):
    for k in sorted_keys:
        if k and k in text:
            return k
    return None


def _strip_modifier_phrases(norm_text):
    """色名探索の前に MODIFIER/DEGREE 由来の語句を抜く。
    例: "やや暗いグレイッシュな青" → "  な青" にして、
    色名抽出時に "グレイ"(=MODIFIER "グレイッシュ" の頭) が
    "青" に勝ってしまう問題を防ぐ。"""
    s = norm_text
    for kw, _ in _MODIFIER_SORTED:
        if kw and kw in s:
            s = s.replace(kw, " ")
    for kw, _ in _DEGREE_SORTED:
        if kw and kw in s:
            s = s.replace(kw, " ")
    return s


def _longest_match(text, candidates):
    for k in sorted(candidates.keys(), key=len, reverse=True):
        if k and k in text:
            return k
    return None


def _resolve_color_name(name):
    norm = _norm(name)
    if not norm:
        return (128, 128, 128)
    if norm in COLOR_DB:
        return COLOR_DB[norm]
    if norm in UNIFIED_DB:
        return UNIFIED_DB[norm]
    m = get_close_matches(norm, COLOR_DB.keys(), n=1, cutoff=0.75)
    if m:
        return COLOR_DB[m[0]]
    try:
        return tuple(webcolors.hex_to_rgb(webcolors.name_to_hex(norm)))
    except (ValueError, AttributeError):
        return (128, 128, 128)


def parse_weighted_mix(text):
    norm_text = _norm(text)
    matches = re.findall(
        r'([一-龥a-zA-Zぁ-んァ-ヶー・]+?)\s*(\d+)\s*%',
        norm_text,
    )
    if not matches:
        return None
    ws, tw = [0, 0, 0], 0
    for name, w_str in matches:
        w = int(w_str)
        rgb = _resolve_color_name(name)
        if rgb == (128, 128, 128):
            continue
        for i in range(3):
            ws[i] += rgb[i] * w
        tw += w
    return tuple(int(round(v / tw)) for v in ws) if tw > 0 else None


def parse_multi_mix(norm_text):
    """3 色以上の "AとBとCの中間/を混ぜた/のブレンド" にも対応。"""
    if not any(tail in norm_text for tail in
               ("の中間", "を混ぜた", "のミックス", "のブレンド", "をブレンド")):
        return None
    tail_match = re.search(
        r'([一-龥a-zA-Zぁ-んァ-ヶー・]+?)'
        r'(?:の中間|を混ぜた|のミックス|のブレンド|をブレンド)',
        norm_text,
    )
    if not tail_match:
        return None
    head = norm_text[:tail_match.start(1) + len(tail_match.group(1))]
    raw_parts = re.split(r'(?:と|＆|&|＋|\+|、|,)', head)
    rgbs = []
    for p in raw_parts:
        p = p.strip("のな ")
        if not p:
            continue
        rgb = _resolve_color_name(p)
        if rgb != (128, 128, 128):
            rgbs.append(rgb)
    if len(rgbs) < 2:
        return None
    return tuple(sum(c) // len(rgbs) for c in zip(*rgbs))


def apply_modifiers(rgb, text):
    r, g, b = [c / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    norm_text = _norm(text)

    deg = 1.0
    for kw, sc in _DEGREE_SORTED:
        if kw and kw in norm_text:
            deg = sc
            break

    sa, va, hs = 0.0, 0.0, 0.0
    for kw, vals in _MODIFIER_SORTED:
        if kw and kw in norm_text:
            sa += vals[0]
            va += vals[1]
            hs += vals[2] if len(vals) > 2 else 0.0

    sa = max(-0.6, min(0.6, sa))
    va = max(-0.6, min(0.6, va))
    hs = max(-0.2, min(0.2, hs))

    s = max(0.05, min(0.95, s + sa * deg))
    v = max(0.15, min(0.95, v + va * deg))
    h = (h + hs * deg) % 1.0

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return tuple(int(round(c * 255)) for c in (r, g, b))


# ─────────────────────────────────────────────────────────────
# 🎨 3. 色解決エンジン
# ─────────────────────────────────────────────────────────────
def resolve_color(text):
    """色を表す言葉を RGB (0-255) にする。辞書にも英語の色名にも無ければ None。"""
    norm = _norm(text)

    mix = parse_weighted_mix(text)
    if mix:
        return apply_modifiers(mix, text)

    multi = parse_multi_mix(norm)
    if multi:
        return apply_modifiers(multi, text)

    # 修飾語を抜いた文字列で色名探索（MODIFIER 頭が COLOR 名と衝突するのを回避）
    stripped = _strip_modifier_phrases(norm)
    kw = _longest_match_in(stripped, _UNIFIED_KEYS_SORTED)
    if kw is None:
        # 修飾語剥ぎで色名が消えた場合は元文でフォールバック
        kw = _longest_match_in(norm, _UNIFIED_KEYS_SORTED)
    if kw:
        return apply_modifiers(UNIFIED_DB[kw], text)

    try:
        rgb = tuple(webcolors.hex_to_rgb(webcolors.name_to_hex(norm)))
        return apply_modifiers(rgb, text)
    except (ValueError, AttributeError):
        pass

    return None
