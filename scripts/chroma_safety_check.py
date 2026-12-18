#!/usr/bin/env python3
"""色収差の3つの補正 (倍率・軸上・デフリンジ) が、補正なしより画像を悪くしていないかを実写で確かめる。

仕様: ~/Prototype/ShadeWave/chroma_safety/chroma_safety_spec.md §2。補正のコードは変えない (確認だけ)。指標と判定は
scripts/chroma_safety_metrics.py、判定そのもののテストは tests/test_chroma_safety_metrics.py。

    pixi run python scripts/chroma_safety_check.py --set both          # 全部 (時間がかかる)
    pixi run python scripts/chroma_safety_check.py --set chroma --only IMGP1993
    pixi run python scripts/chroma_safety_check.py --set decode --chains pv1

各画像で、補正の連鎖の各段を「その入力」と比べる。
  PV1 (デコーダーの中): P0 = すべて off、P1 = lateral のみ、P2 = + axial、P3 = + defringe (+green) = 今の PV1
  PV2 (段階 d): ハイライト段の後に ca_axial_cleanup → defringe を 1 段ずつ掛ける。
                Q0 = lateral なし、Q1 = lateral あり、Q2 = + axial、Q3 = + defringe。Q は ProPhoto 線形に揃えて比べる
  段: lateral = P1 vs P0、axial = P2 vs P1、defringe = P3 vs P2、overall = P3 vs P0
倍率色収差 (指標 5) は effect_backends/lateral_ca_reference.py の residual_misalignment で、補正後に残ったずれが
補正なし + LATERAL_TOLERANCE_PX 以下か (補正をスキップ・失敗した画像は補正前後がビット単位で同じか) を見る。

出力: tests/results/chroma_safety/<set>/summary.json、<set>/<画像>/result.json と切り抜き (<chain>_<段>_tileNN.png)。
画像ごとの result.json があれば飛ばす (途中から再開できる)。やり直すときは --force。
"""
import argparse
import gc
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _decode_baseline_helper as H
import chroma_safety_metrics as M
from effect_backends import lateral_ca_reference as lca

OUT_DIR = ROOT / "tests" / "results" / "chroma_safety"
SET_PATHS = {"chroma": ROOT / "tests" / "fixtures" / "local" / "chroma_safety_set.json",
             "decode": H.DEFAULT_MANIFEST}

LATERAL_TOLERANCE_PX = 0.005    # 指標 5: 補正後に残ったずれ <= 補正なし + これ (lca2_evaluate.py と同じ)
CROP_SIZE = 160                 # 切り抜きの一辺 (px)
CROP_ZOOM = 3                   # 表示の拡大率 (最近傍)
DIFF_GAIN = 8                   # 差の画像の増幅率
DISPLAY_PERCENTILE = 99.5       # 表示の露出: 画像全体の G のこの百分位を DISPLAY_TARGET に合わせる (補正前後で同じ係数)
DISPLAY_TARGET = 0.8
TOP_SUSPICIOUS_TILES = 4        # 疑わしい画素 (1+2+4) が多いタイル
TOP_CHANGED_TILES = 2           # 変わった画素が多いタイル
TOP_RESIDUAL_TILES = 4          # lateral: 補正後に残ったずれが大きいセル
STAGES = ("lateral", "axial", "defringe")
CROP_STAGES = STAGES            # overall は数値だけ (切り抜きは出さない)
# 切り抜きの図の見出し・印に使う色 (BGR)
_RED = (0, 0, 255)

# ProPhoto 線形 → sRGB 線形の簡易変換 (目視用。scripts/lca2_evaluate.py と同じ)
_PROPHOTO_TO_SRGB = np.array([[2.0365, -0.7376, -0.2993], [-0.2257, 1.2232, 0.0027],
                              [-0.0105, -0.1349, 1.1452]], np.float32)


# ---- デコード ---------------------------------------------------------------

def _pv1_kwargs(lre, dp, **flags):
    return {**dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre), **flags}


def decode_pv1(lre, dp, path, **flags):
    """PV1 でデコードする。(ProPhoto 線形、センサー飽和値のハイライト段後の値)。"""
    with H.suppress_native_output(), lre.imread(str(path)) as raw:
        img = np.ascontiguousarray(raw.postprocess(**_pv1_kwargs(lre, dp, **flags)))
        return img, dp.sensor_saturation_level_after_highlight_stage(raw)


PV1_STEPS = {
    "P0": dict(lateral_ca_correction=False, axial_ca_correction=False, defringe=False, defringe_green=False),
    "P1": dict(lateral_ca_correction=True, axial_ca_correction=False, defringe=False, defringe_green=False),
    "P2": dict(lateral_ca_correction=True, axial_ca_correction=True, defringe=False, defringe_green=False),
    "P3": dict(lateral_ca_correction=True, axial_ca_correction=True, defringe=True, defringe_green=True),
}


def axial_stage(dp, raw, img_cam, level):
    """dp.apply_chroma_stages の前半 (軸上色収差の除去) だけ。引数は同じ。"""
    a = dp.AXIAL_CA_STAGE
    return raw.ca_axial_cleanup(img_cam, radius=a.radius, epsilon=a.epsilon, strength=a.strength, reference_level=level)


def defringe_stage(dp, raw, img_cam, level):
    """dp.apply_chroma_stages の後半 (デフリンジ) だけ。引数は同じ。"""
    d = dp.DEFRINGE_STAGE
    return raw.defringe(img_cam, radius=d.radius, strength=d.strength, defringe_green=d.defringe_green,
                        edge_threshold=d.edge_threshold, chroma_threshold=d.chroma_threshold,
                        green_strength=d.green_strength, reference_level=level, edge_reference=d.edge_reference)


def decode_pv2_chain(lre, dp, path, lateral):
    """PV2 を lateral あり/なしで1回デコードし、段ごとの ProPhoto 線形を返す。

    lateral=False: {"Q0": ...}。lateral=True: {"Q1", "Q2", "Q3"}。
    返り値: (段の辞書, 推定に使う信号 (ハイライト段の前、カメラ RGB)、ハイライトの mask、センサー飽和値)
    """
    profile = dp.get_profile(dp.PV2)
    kwargs = {**dp.postprocess_kwargs(profile, lre), "lateral_ca_correction": lateral}
    with H.suppress_native_output(), lre.imread(str(path)) as raw:
        signal = np.ascontiguousarray(raw.postprocess(**kwargs))
        mask = raw.highlight_mask
        matrix = raw.color_matrix_prophoto
        level = dp.sensor_saturation_level_after_highlight_stage(raw)
        hl = dp.apply_highlight_stage(raw, signal, mask)
        stages = {}
        if not lateral:
            stages["Q0"] = dp.apply_profile_stage(hl, matrix)
        else:
            stages["Q1"] = dp.apply_profile_stage(hl, matrix)
            hl = axial_stage(dp, raw, hl, level)
            stages["Q2"] = dp.apply_profile_stage(hl, matrix)
            hl = defringe_stage(dp, raw, hl, level)
            stages["Q3"] = dp.apply_profile_stage(hl, matrix)
        return stages, signal, mask, level


# ---- 切り抜き ---------------------------------------------------------------

def display_scale(img):
    """表示の露出係数。画像全体の G の DISPLAY_PERCENTILE を DISPLAY_TARGET に合わせる (自動露出は使わない)。"""
    g = img[::4, ::4, 1]
    return DISPLAY_TARGET / max(float(np.percentile(g, DISPLAY_PERCENTILE)), 1e-6)


def to_display(tile, scale):
    """線形 ProPhoto の切り抜き → sRGB 8bit。1 を超える所は切る (切り抜きの表示だけ)。"""
    lin = np.clip(np.clip(tile * scale, 0, 1) @ _PROPHOTO_TO_SRGB.T, 0, 1)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (enc * 255 + 0.5).astype(np.uint8)


def crop_origin(center_y, center_x, shape):
    h, w = shape[:2]
    return (int(np.clip(center_y - CROP_SIZE // 2, 0, max(h - CROP_SIZE, 0))),
            int(np.clip(center_x - CROP_SIZE // 2, 0, max(w - CROP_SIZE, 0))))


def render_crop(before, after, y0, x0, scale, level, y_floor, label):
    """補正前 | 補正後 | 差 ×DIFF_GAIN を横に並べた図 (BGR)。疑わしい画素は差の画像の上に赤い点で示す。"""
    hh, ww = min(CROP_SIZE, before.shape[0] - y0), min(CROP_SIZE, before.shape[1] - x0)
    sy, sx = slice(y0, y0 + hh), slice(x0, x0 + ww)
    db, da = to_display(before[sy, sx], scale), to_display(after[sy, sx], scale)
    diff = np.clip(np.abs(da.astype(np.int16) - db.astype(np.int16)) * DIFF_GAIN, 0, 255).astype(np.uint8)
    # 疑わしい画素は、余白つきで判定し直して切り抜く
    lo_y, hi_y = max(y0 - M.HALO, 0), min(y0 + hh + M.HALO, before.shape[0])
    lo_x, hi_x = max(x0 - M.HALO, 0), min(x0 + ww + M.HALO, before.shape[1])
    masks = M.pixel_masks(before[lo_y:hi_y, lo_x:hi_x], after[lo_y:hi_y, lo_x:hi_x], level, y_floor)
    inner = (slice(y0 - lo_y, y0 - lo_y + hh), slice(x0 - lo_x, x0 - lo_x + ww))
    sus = (masks["added"] | masks["turned"] | masks["bleached"])[inner]
    panels = []
    for k, im in enumerate((db, da, diff)):
        z = cv2.resize(im, None, fx=CROP_ZOOM, fy=CROP_ZOOM, interpolation=cv2.INTER_NEAREST)
        if k == 2:
            for yy, xx in zip(*np.nonzero(sus)):
                cy, cx = yy * CROP_ZOOM + CROP_ZOOM // 2, xx * CROP_ZOOM + CROP_ZOOM // 2
                z[cy:cy + 2, cx:cx + 2] = (255, 0, 0)
        panels.append(np.pad(z, ((0, 0), (0, 6), (0, 0)), constant_values=255))
    row = np.concatenate(panels, axis=1)
    bar = np.full((24, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return cv2.cvtColor(np.concatenate([bar, row], axis=0), cv2.COLOR_RGB2BGR), int(sus.sum())


def _top_tiles(tiles, n):
    """タイルの配列から、値が大きい順に (ty, tx, 値) を n 個 (値が 0 のものは除く)。"""
    flat = np.argsort(tiles, axis=None)[::-1][:n]
    out = []
    for idx in flat:
        ty, tx = np.unravel_index(idx, tiles.shape)
        if tiles[ty, tx] > 0:
            out.append((int(ty), int(tx), int(tiles[ty, tx])))
    return out


def save_stage_crops(out_dir, chain, stage, before, after, m, level, y_floor, residual_cells=None):
    """1段の切り抜きを保存し、どのタイルを何として切ったかの一覧を返す。"""
    scale = display_scale(before)
    sus = m.tiles_added + m.tiles_turned + m.tiles_bleached
    picks = [("suspicious", ty, tx, f"suspicious={n}") for ty, tx, n in _top_tiles(sus, TOP_SUSPICIOUS_TILES)]
    picks += [("changed", ty, tx, f"changed={n}") for ty, tx, n in _top_tiles(m.tiles_changed, TOP_CHANGED_TILES)]
    centers = [(ty * M.TILE_SIZE + M.TILE_SIZE // 2, tx * M.TILE_SIZE + M.TILE_SIZE // 2, kind, info)
               for kind, ty, tx, info in picks]
    for cy, cx, mis in (residual_cells or []):
        centers.append((cy, cx, "residual", f"residual shift={mis:.2f}px"))
    saved = []
    for i, (cy, cx, kind, info) in enumerate(centers, 1):
        y0, x0 = crop_origin(cy, cx, before.shape)
        name = f"{chain}_{stage}_tile{i:02d}.png"
        label = f"{chain} {stage} {kind} {info} y0={y0} x0={x0}  before | after | diff x{DIFF_GAIN}"
        img, n_sus = render_crop(before, after, y0, x0, scale, level, y_floor, label)
        cv2.imwrite(str(out_dir / name), img)
        saved.append({"file": name, "kind": kind, "info": info, "y0": y0, "x0": x0, "suspicious_in_crop": n_sus})
    return saved


# ---- 倍率色収差の残ったずれ (指標 5) -------------------------------------------

def lateral_residual(img_off, img_on, valid):
    """補正なし・ありの画像から、外側のセルに残ったずれ (R, B) を測り直す。セルごとのずれも返す (切り抜きの場所選び用)。"""
    h, w = img_off.shape[:2]
    cells_off = lca.estimate_cells(img_off, valid)
    cells_on = lca.estimate_cells(img_on, valid)
    return (lca.residual_misalignment(cells_off, w, h), lca.residual_misalignment(cells_on, w, h), cells_on)


def worst_cells(cells, w, h, n):
    """補正後のずれが大きい外側のセル n 個の (中心 y, 中心 x, ずれの大きさ)。"""
    hd = np.hypot(w / 2, h / 2)
    rn = np.hypot(cells.x - w / 2, cells.y - h / 2) / hd
    best = np.zeros(len(cells.x))
    for name in ("r", "b"):
        dx, dy, wt = cells.channel(name)
        mag = np.where((wt > 0) & (rn > 0.5), np.hypot(dx, dy), 0.0)
        best = np.maximum(best, mag)
    order = np.argsort(best)[::-1][:n]
    return [(int(cells.y[i]), int(cells.x[i]), float(best[i])) for i in order if best[i] > 0]


# ---- 1 枚の確認 -------------------------------------------------------------

def _stage_record(m, level):
    verdict = M.judge(m)
    return {**m.summary(), "identical": m.identical, "ok": verdict["ok"], "reasons": verdict["reasons"]}


def check_chain(chain, steps, level, out_dir, residual_cells):
    """段の辞書 steps (キー: before/after の名前) から、4 つの段を解析して記録を返す。

    steps: {"p0": 画像, "p1": 画像, "p2": 画像, "p3": 画像} (PV1 は P、PV2 は Q の順)
    """
    names = list(steps)
    pairs = {"lateral": (names[0], names[1]), "axial": (names[1], names[2]),
             "defringe": (names[2], names[3]), "overall": (names[0], names[3])}
    y_floor = M.luminance_floor(steps[names[0]])
    stage_records = {}
    for stage, (b, a) in pairs.items():
        t0 = time.time()
        m = M.analyze_stage(steps[b], steps[a], level, y_floor=y_floor)
        rec = _stage_record(m, level)
        if stage in CROP_STAGES:
            rec["crops"] = save_stage_crops(out_dir, chain, stage, steps[b], steps[a], m, level, y_floor,
                                            residual_cells if stage == "lateral" else None)
        rec["seconds"] = time.time() - t0
        stage_records[stage] = rec
    return stage_records


def check_image(lre, dp, entry, out_dir, chains):
    """1 枚を確認して記録 (辞書) を返す。"""
    path = H.photo_root() / entry["path"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = {"path": entry["path"], "category": entry.get("category"), "note": entry.get("note"), "chains": {}}

    # PV2 の2回のデコード。倍率色収差の残ったずれ (指標 5) の測定も、ここの信号 (ハイライト段の前) で行う
    q_off, sig_off, mask, level = decode_pv2_chain(lre, dp, path, lateral=False)
    h, w = sig_off.shape[:2]
    valid = lca.make_valid_mask(mask, sig_off.shape)
    q_on, sig_on, _, _ = decode_pv2_chain(lre, dp, path, lateral=True)
    lat_equal = bool(np.array_equal(sig_off, sig_on))
    mis_off, mis_on, cells_on = lateral_residual(sig_off, sig_on, valid)
    del sig_off, sig_on
    worst = worst_cells(cells_on, w, h, TOP_RESIDUAL_TILES)
    rec["lateral_residual"] = {"off": list(mis_off), "on": list(mis_on), "skipped_bit_identical": lat_equal,
                               "ok": bool(lat_equal or all(n <= o + LATERAL_TOLERANCE_PX
                                                           for n, o in zip(mis_on, mis_off))),
                               "measured_on": "PV2 信号 (カメラ RGB、ハイライト段の前、lateral なし/あり)"}
    rec["image_shape"] = [h, w]
    rec["saturation_level"] = level

    if "pv2" in chains:
        steps = {"Q0": q_off["Q0"], **q_on}
        rec["chains"]["pv2"] = check_chain("pv2", steps, level, out_dir, worst)
        rec["chains"]["pv2"]["lateral"]["bit_identical_lateral_off_on"] = bool(np.array_equal(steps["Q0"], steps["Q1"]))
    del q_off, q_on
    gc.collect()

    if "pv1" in chains:
        steps = {}
        level1 = None
        for name, flags in PV1_STEPS.items():
            steps[name], level1 = decode_pv1(lre, dp, path, **flags)
        pv1_rec = check_chain("pv1", steps, level1, out_dir, worst)
        # PV1 の倍率色収差: ProPhoto 線形の P0 / P1 でも、外側のセルのずれが増えていないか見る (指標 5)
        m_off, m_on, _ = lateral_residual(steps["P0"], steps["P1"], valid)
        pv1_rec["lateral"]["residual_prophoto"] = {
            "off": list(m_off), "on": list(m_on),
            "bit_identical_lateral_off_on": bool(np.array_equal(steps["P0"], steps["P1"])),
            "ok": bool(np.array_equal(steps["P0"], steps["P1"]) or all(n <= o + LATERAL_TOLERANCE_PX
                                                                     for n, o in zip(m_on, m_off)))}
        pv1_rec["saturation_level"] = level1
        rec["chains"]["pv1"] = pv1_rec
        del steps
    gc.collect()
    rec["seconds"] = time.time() - t0
    return rec


# ---- 集計 -------------------------------------------------------------------

def stage_ok(rec, chain, stage):
    """段の合否。lateral は指標 5 (残ったずれ) も満たすこと。"""
    s = rec["chains"][chain][stage]
    ok = s["ok"]
    if stage == "lateral":
        ok = ok and rec["lateral_residual"]["ok"]
        if chain == "pv1":
            ok = ok and s["residual_prophoto"]["ok"]
    return ok


def format_table(records, chains):
    cols = (f"{'image':<14}{'chain':<5}{'stage':<9}{'chg%':>7}{'add':>7}{'turn':>7}{'bleach':>8}"
            f"{'worst a/t/b':>14}{'int%':>8}{'':>2}{'resid R/B (off->on)':>24}  judge")
    lines = [cols, "-" * len(cols)]
    for r in records:
        name = pathlib.Path(r["path"]).stem
        lr = r["lateral_residual"]
        for chain in chains:
            if chain not in r["chains"]:
                continue
            for stage in (*STAGES, "overall"):
                s = r["chains"][chain][stage]
                resid = ""
                if stage == "lateral":
                    resid = (f"{lr['off'][0]:.3f}/{lr['off'][1]:.3f}->{lr['on'][0]:.3f}/{lr['on'][1]:.3f}"
                             + (" =" if lr["skipped_bit_identical"] else ""))
                ok = "OK" if (stage == "overall" and s["ok"]) or (stage != "overall" and stage_ok(r, chain, stage)) else "NG"
                lines.append(f"{name:<14}{chain:<5}{stage:<9}{s['changed_pct']:7.3f}{s['added']:7d}{s['turned']:7d}"
                             f"{s['bleached']:8d}{s['worst_tile_added']:>5d}/{s['worst_tile_turned']:>3d}/{s['worst_tile_bleached']:>3d}"
                             f"{s['interior_changed_fraction'] * 100:8.4f}  {resid:>24}  {ok}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=("chroma", "decode", "both"), default="both",
                    help="chroma = 選別した画像、decode = テストセット 18 枚")
    ap.add_argument("--only", default=None, help="パスにこの文字列を含む画像だけ処理する")
    ap.add_argument("--chains", default="pv1,pv2", help="pv1,pv2 のどちらか、または両方")
    ap.add_argument("--out", default=str(OUT_DIR), help="出力先")
    ap.add_argument("--force", action="store_true", help="結果が残っている画像もやり直す")
    args = ap.parse_args(argv)
    chains = [c for c in args.chains.split(",") if c]

    import libraw_enhanced as lre
    from cores import decode_profile as dp

    sets = ("chroma", "decode") if args.set == "both" else (args.set,)
    exit_code = 0
    for set_name in sets:
        images = H.filter_images(H.load_manifest(SET_PATHS[set_name]), args.only)
        missing = H.missing_files(images)
        if missing:
            print("見つからない RAW:", *missing, sep="\n  ")
            return 2
        set_dir = pathlib.Path(args.out) / set_name
        records, t_set = [], time.time()
        for i, entry in enumerate(images, 1):
            stem = pathlib.Path(entry["path"]).stem
            img_dir = set_dir / stem
            result_json = img_dir / "result.json"
            if result_json.is_file() and not args.force:
                records.append(json.loads(result_json.read_text()))
                print(f"[{set_name} {i}/{len(images)}] {entry['path']}  (結果あり、飛ばす)", flush=True)
                continue
            print(f"[{set_name} {i}/{len(images)}] {entry['path']}", flush=True)
            rec = check_image(lre, dp, entry, img_dir, chains)
            result_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            records.append(rec)
            print(f"    {rec['seconds']:.0f}s  {rec['image_shape']}", flush=True)
        (set_dir).mkdir(parents=True, exist_ok=True)
        ng = [(pathlib.Path(r["path"]).stem, c, s) for r in records for c in chains if c in r["chains"]
              for s in STAGES if not stage_ok(r, c, s)]
        (set_dir / "summary.json").write_text(json.dumps({
            "set": set_name, "chains": chains, "seconds_total": time.time() - t_set,
            "ng_stages": [{"image": a, "chain": b, "stage": c} for a, b, c in ng], "images": records},
            ensure_ascii=False, indent=1))
        print(f"\n=== {set_name} ===")
        print(format_table(records, chains))
        print(f"\nNG の段: {len(ng)} 件", *[f"  {a} {b} {c}" for a, b, c in ng], sep="\n")
        print(f"時間: {time.time() - t_set:.0f}s / {len(records)} 枚")
        exit_code = exit_code or (1 if ng else 0)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
