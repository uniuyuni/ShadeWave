#!/usr/bin/env python3
"""倍率色収差の新しい推定 (LCA2) を、テストセットの実写で評価する。

設計書 docs/chroma-correction-v2-design.md §2.4 / §5 / §7 の段階 a・b。段階 b で、libraw_enhanced (C++) の推定が
LCA2 に置き換わった。「libraw」の列がその C++ 版、「ref」の列が Python の参照実装 (effect_backends/lateral_ca_reference.py)。

    pixi run lca2-evaluate                 # 全画像 (数分)
    pixi run lca2-evaluate --only _DSF6694 # 絞る

画像ごとに RAW を 3 通りにデコードする (出力は Raw、軸上色収差・デフリンジなし)。
  signal  : ハイライト方式 3、倍率色収差の補正なし。参照実装が推定に使う信号と、ハイライトのマスク
  off     : ハイライト方式 5、倍率色収差の補正なし
  libraw  : ハイライト方式 5 (PV1)、libraw_enhanced の倍率色収差の補正 (C++ 版 LCA2) あり
signal から参照実装のモデルを作って off に適用したものが ref。off / libraw / ref の 3 つを、同じ方法で測り直した
「外側のセルに残ったずれ」(residual_misalignment) と、C++ 版の診断値を表にする。
段階 a の旧推定 (今は無い) の値は、tests/results/lca2/summary_old_estimator.json があれば「old」の列に出す。
切り抜き (off | libraw | ref を並べたもの) は out/crops_<画像名>.jpg に、集計は out/summary.json に出す。
写真のルートは環境変数 SHADEWAVE_PHOTO_ROOT (既定 ~/Pictures/Photos)、画像一覧は tests/fixtures/local/decode_testset.json。
"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2
import numpy as np

import _decode_baseline_helper as H
from effect_backends import lateral_ca_reference as lca

DEFAULT_OUT = ROOT / "tests" / "results" / "lca2"
TILE = 160              # 切り抜きの一辺 (px)
TILE_ZOOM = 3           # 表示の拡大率 (最近傍)
PICK_BLOCK = 700        # 隅・端の切り抜きを選ぶとき、輪郭が最も強い場所を探す範囲 (px)
PICK_BLUR = 160
EDGE_MID_STEMS = ("_DSF6694", "_DSF6101")   # 四隅に加えて右端の中ほども見る画像
OLD_SUMMARY = DEFAULT_OUT / "summary_old_estimator.json"
# 段階 a で旧推定が偽の色の縁を作っていた (または大きく動かしていた) 場所の切り抜きの左上 (y0, x0)。旧推定の補正場から選んだ位置を固定したもの
FIXED_TILES = {
    "_DSF6349": [("old-fringe cloud 1", (1502, 5040)), ("old-fringe cloud 2", (1310, 7241)), ("old-fringe cloud 3", (639, 7145))],
    "_DSF0425": [("old-shift cell 1", (3868, 159)), ("old-shift cell 2", (3708, 0)), ("old-shift cell 3", (3516, 5872))],
}

# P3 ではなく sRGB 表示用の簡易変換 (ProPhoto 線形 → sRGB)。目視のための表示で、色の厳密さは求めない
_PROPHOTO_TO_SRGB = np.array([[2.0365, -0.7376, -0.2993], [-0.2257, 1.2232, 0.0027],
                              [-0.0105, -0.1349, 1.1452]], np.float32)


def _read_metadata_text(path):
    try:
        import test_headless_real_pipeline_flow as T
        md = T.read_metadata(path)
        lens = md.get('LensModel') or md.get('LensID') or md.get('LensInfo') or md.get('Model') or '?'
        return f"{lens} {md.get('FocalLength') or ''}".strip()
    except Exception as exc:   # exiftool が無い等。評価そのものは続ける
        return f"? ({type(exc).__name__})"


def _decode(lre, dp, path, **override):
    """Raw 出力 (カメラ RGB)、軸上色収差・デフリンジなしでデコードする。(画像, raw に残る情報の辞書) を返す。"""
    kwargs = dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre)
    kwargs.update(output_color=lre.ColorSpace.Raw, axial_ca_correction=False, defringe=False, defringe_green=False)
    kwargs.update(override)
    with H.suppress_native_output(), lre.imread(str(path)) as raw:
        img = np.ascontiguousarray(raw.postprocess(**kwargs))
        extra = {"mask": raw.highlight_mask if override.get("return_highlight_mask") else None,
                 "matrix": raw.color_matrix_prophoto, "field": raw.lateral_ca_field}
    return img, extra


def _display(dp, tile, matrix, scale):
    """カメラ RGB の切り抜きを sRGB の 8bit にする (簡易)。"""
    lin = np.clip(np.clip(dp.apply_profile_stage(tile, matrix) * scale, 0, 1) @ _PROPHOTO_TO_SRGB.T, 0, 1)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (enc * 255).astype(np.uint8)


def _strongest_edge_tile(green, ry, rx):
    """画像の隅 (ry, rx は 0/1、端の中ほどは 0.5) の PICK_BLOCK 四方で、輪郭が最も強い場所の切り抜きの左上 (y0, x0)。"""
    h, w = green.shape
    strength = cv2.blur(np.abs(cv2.Sobel(np.log(green + 1e-3), cv2.CV_32F, 1, 1, ksize=3)), (PICK_BLUR, PICK_BLUR))
    y_lo, x_lo = int(ry * (h - PICK_BLOCK)), int(rx * (w - PICK_BLOCK))
    sub = strength[y_lo:y_lo + PICK_BLOCK, x_lo:x_lo + PICK_BLOCK]
    yy, xx = np.unravel_index(int(sub.argmax()), sub.shape)
    return (int(np.clip(y_lo + yy - TILE // 2, 0, h - TILE)), int(np.clip(x_lo + xx - TILE // 2, 0, w - TILE)))


def _tiles_for(stem, off):
    """(ラベル, (y0, x0)) の一覧。固定の指定 + 四隅 (+ 右端の中ほど)。"""
    h, w = off.shape[:2]
    green = off[..., 1]
    tiles = []
    if stem == "_DSF4215":
        tiles.append(("top edge", (0, min(6722, w - TILE))))
    tiles += FIXED_TILES.get(stem, [])
    for name, (ry, rx) in (("top-left", (0, 0)), ("top-right", (0, 1)), ("bottom-left", (1, 0)), ("bottom-right", (1, 1))):
        tiles.append((name, _strongest_edge_tile(green, ry, rx)))
    if any(s in stem for s in EDGE_MID_STEMS):
        tiles.append(("right-middle", _strongest_edge_tile(green, 0.5, 1)))
    return tiles


def _crops_image(dp, stem, off, cur, new, matrix):
    scale = 0.85 / max(float(np.percentile(off[..., 1], 99.5)), 1e-6)
    rows = []
    for label, (y0, x0) in _tiles_for(stem, off):
        tiles = [cv2.resize(_display(dp, a[y0:y0 + TILE, x0:x0 + TILE], matrix, scale), None, fx=TILE_ZOOM, fy=TILE_ZOOM,
                            interpolation=cv2.INTER_NEAREST) for a in (off, cur, new)]
        row = np.concatenate([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles], 1)
        bar = np.full((28, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{stem} {label} y0={y0} x0={x0}   off | libraw | ref", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1)
        rows.append(np.concatenate([bar, row], 0))
    return cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)


def evaluate_image(lre, dp, path, out_dir):
    """1 枚を評価して記録 (辞書) を返す。切り抜きの JPEG も出す。"""
    t0 = time.time()
    signal, extra = _decode(lre, dp, path, highlight_mode=3, lateral_ca_correction=False, return_highlight_mask=True)
    h, w = signal.shape[:2]
    valid = lca.make_valid_mask(extra["mask"], signal.shape)
    cells = lca.estimate_cells(signal, valid)
    model = lca.fit_model(cells, w, h)
    del signal

    off, _ = _decode(lre, dp, path, lateral_ca_correction=False)
    cur, cur_extra = _decode(lre, dp, path)
    ref = lca.apply(off, model)
    field = cur_extra["field"]

    mis = {name: lca.residual_misalignment(lca.estimate_cells(img, valid), w, h)
           for name, img in (("off", off), ("libraw", cur), ("ref", ref))}
    stem = path.stem
    cv2.imwrite(str(out_dir / f"crops_{stem}.jpg"), _crops_image(dp, stem, off, cur, ref, cur_extra["matrix"]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {
        "image": stem, "status": field["status"], "reason": field["reason"], "ref_status": model.status.split(":")[0],
        "n_cells": field["n_cells"],
        "shift_r": list(field["shift_r"]), "shift_b": list(field["shift_b"]), "edge_shift_rb": list(field["edge_shift"]),
        "coef_r": list(field["coef_r"]), "coef_b": list(field["coef_b"]),
        "tangential_residual": field["tangential_residual"], "robust_residual": field["robust_residual"],
        "reduction": list(field["reduction"]),
        "libraw_equals_off": bool(np.array_equal(cur, off)),
        "misalignment": {k: list(v) for k, v in mis.items()}, "seconds": time.time() - t0,
    }


def format_row(rec, lens, old=None):
    m = rec["misalignment"]
    o = f"{old[0]:5.2f}/{old[1]:5.2f}" if old else "    -/-    "
    return (f"{rec['image']:<10} {lens[:34]:<34} {rec['status']:<7} {rec['n_cells']:>4} "
            f"{rec['reduction'][0]:+5.2f}/{rec['reduction'][1]:+5.2f} {np.hypot(*rec['shift_r']):5.3f} {np.hypot(*rec['shift_b']):5.3f} {rec['edge_shift_rb'][0]:+6.2f} {rec['edge_shift_rb'][1]:+6.2f} "
            f"{rec['tangential_residual']:6.3f} {rec['robust_residual']:6.3f} "
            f"{m['off'][0]:5.2f}/{m['off'][1]:5.2f} {o:<11} {m['libraw'][0]:5.2f}/{m['libraw'][1]:5.2f} {m['ref'][0]:5.2f}/{m['ref'][1]:5.2f} "
            f"{rec['seconds']:5.0f}s")


HEADER = (f"{'image':<10} {'lens / focal':<34} {'status':<7} {'cells':>4} {'red R/B':<11} {'|t|R':>5} {'|t|B':>5} {'R edge':>6} {'B edge':>6} "
          f"{'tan':>6} {'rob':>6} {'off R/B':<11} {'old R/B':<11} {'libraw R/B':<11} {'ref R/B':<11} {'time':>6}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="パスにこの文字列を含む画像だけ処理する")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="出力先 (既定 tests/results/lca2/)")
    ap.add_argument("--manifest", default=str(H.DEFAULT_MANIFEST), help="画像一覧 JSON")
    args = ap.parse_args(argv)

    images = H.filter_images(H.load_manifest(pathlib.Path(args.manifest)), args.only)
    if not images:
        print("対象の画像が 0 枚", file=sys.stderr)
        return 2
    missing = H.missing_files(images)
    if missing:
        print("テスト用 RAW が見つからないので中止する:", *missing, sep="\n  ", file=sys.stderr)
        return 2
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import libraw_enhanced as lre
    from cores import decode_profile as dp

    old = {}
    if OLD_SUMMARY.is_file():
        old = {r["image"]: r["misalignment"]["current"] for r in json.loads(OLD_SUMMARY.read_text())["images"]}

    print(HEADER, flush=True)
    records, failures = [], []
    for entry in images:
        path = H.photo_root() / entry["path"]
        rec = evaluate_image(lre, dp, path, out_dir)
        rec["lens"] = _read_metadata_text(path)
        records.append(rec)
        print(format_row(rec, rec["lens"], old.get(rec["image"])), flush=True)

    # 合格条件 (設計書 §5)。C++ 版 (libraw) について: ok の画像は、補正後の残りのずれが補正なし + 0.005px 以下 (再測定の浮動小数のゆれ
    # ぶん) で、接線方向の残差が 0.25px 未満。skipped / failed の画像は補正しないので、補正後の画像が補正なしと完全に同じ。
    # 参照実装と状態が違う画像は、閾値の近くの値が原因かどうかを人が見られるよう警告に出す
    for rec in records:
        kind = rec["status"]
        if kind == "ok":
            if rec["tangential_residual"] >= 0.25:
                failures.append(f"{rec['image']}: 接線方向の残差 {rec['tangential_residual']:.3f}px >= 0.25px")
            mo, mn = rec["misalignment"]["off"], rec["misalignment"]["libraw"]
            if not all(n <= o + 0.005 for n, o in zip(mn, mo)):
                failures.append(f"{rec['image']}: 補正後の残りのずれ {mn} が補正なし {mo} + 0.005 を超える")
        elif not rec["libraw_equals_off"]:
            failures.append(f"{rec['image']}: {kind} なのに補正後の画像が補正なしと違う")
        if rec["status"] != rec["ref_status"]:
            print(f"  [注意] {rec['image']}: C++ は {rec['status']}、参照実装は {rec['ref_status']}")
    (out_dir / "summary.json").write_text(json.dumps({"images": records, "failures": failures}, ensure_ascii=False, indent=1))
    print("\n合格条件:", "すべて満たす" if not failures else "")
    for f in failures:
        print("  NG", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
