#!/usr/bin/env python3
"""倍率色収差の推定 (LCA2) の C++ 版 (libraw_enhanced) が、Python の参照実装と同じ結果になるかを照合する。

設計書 docs/chroma-correction-v2-design.md §4 / §7 の段階 b。

    pixi run python scripts/lca2_parity.py                 # 全画像 (十数分)
    pixi run python scripts/lca2_parity.py --only _DSF6694 # 絞る

画像ごとに同じ信号 (ハイライト方式 3、倍率色収差の補正なし、Raw 出力) とハイライトのマスクを取り出し、
  - Python の参照実装 (make_valid_mask → estimate_cells → fit_model) の結果
  - C++ 版の結果 (ハイライト方式 3 でデコードしたときの lateral_ca_field)
を比べる。比べるもの:
  status         : ok / skipped / failed が一致するか
  dense shift    : C++ の補正場を参照実装と同じ双線形補間で全面に広げたものと、参照実装のモデルが作るずれの差 (px)。
                   画像全体を 4px おきに調べた最大値。合格は 0.03px 未満
  cells          : セルごとの測定 (位置が同じセル) の差。使えるセルの数、ずれの差の中央値・最大値
  PV1 == mode3   : ハイライト方式 5 (PV1) の補正場が、方式 3 の補正場とビット単位で同じか
status が違うときは、閾値の 10% 以内に入った値が原因かどうかも表示する。
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np

import _decode_baseline_helper as H
from effect_backends import lateral_ca_reference as lca

DENSE_TOLERANCE = 0.03   # px
DENSE_STEP = 4


def _decode(lre, dp, path, **override):
    kwargs = dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre)
    kwargs.update(output_color=lre.ColorSpace.Raw, axial_ca_correction=False, defringe=False, defringe_green=False)
    kwargs.update(override)
    with H.suppress_native_output(), lre.imread(str(path)) as raw:
        img = np.ascontiguousarray(raw.postprocess(**kwargs))
        extra = {"mask": raw.highlight_mask if override.get("return_highlight_mask") else None,
                 "field": raw.lateral_ca_field}
    return img, extra


def field_shift_at(field, x, y):
    """C++ の補正場を、参照実装 (_bilinear_grid) と同じ補間で位置 (x, y) について評価する。(dx_r, dy_r, dx_b, dy_b)。"""
    w, h = field["map_w"], field["map_h"]
    out = []
    for key in ("dx_r", "dy_r", "dx_b", "dy_b"):
        grid = np.asarray(field[key], np.float64).reshape(h, w, 1)
        out.append(lca._bilinear_grid(grid, x, y, field["width"], field["height"])[..., 0])
    return tuple(out)


def _cell_dict(field_cells):
    return {(round(float(x)), round(float(y))): i for i, (x, y) in enumerate(zip(field_cells["x"], field_cells["y"]))}


def compare_cells(cells_py, cells_cpp):
    """同じ位置のセルについて、R・B それぞれ両方で使えるセルのずれの差を返す。"""
    idx = _cell_dict(cells_cpp)
    out = {"py_cells": len(cells_py.x), "cpp_cells": len(cells_cpp["x"])}
    # C++ が返すのは生の重みなので、参照実装と同じ「使えるセル」の判定 (重みの下限など) を通してから比べる
    cpp = lca.CellShifts(*(np.asarray(cells_cpp[k], np.float64)
                           for k in ("x", "y", "dx_r", "dy_r", "w_r", "dx_b", "dy_b", "w_b")))
    for name in ("r", "b"):
        dx_p, dy_p, w_p = cells_py.channel(name)
        dx_c, dy_c, w_c = cpp.channel(name)
        diffs, both, only_py, only_cpp = [], 0, 0, 0
        for i in range(len(cells_py.x)):
            j = idx.get((round(float(cells_py.x[i])), round(float(cells_py.y[i]))))
            usable_p = w_p[i] > 0
            usable_c = j is not None and w_c[j] > 0
            if usable_p and usable_c:
                both += 1
                diffs.append(float(np.hypot(dx_p[i] - dx_c[j], dy_p[i] - dy_c[j])))
            elif usable_p:
                only_py += 1
            elif usable_c:
                only_cpp += 1
        d = np.array(diffs) if diffs else np.zeros(1)
        out[name] = {"both": both, "only_py": only_py, "only_cpp": only_cpp,
                     "median": float(np.median(d)), "p99": float(np.percentile(d, 99)), "max": float(d.max())}
    return out


def near_threshold(model, field):
    """status が違う原因になりうる値が、閾値の 10% 以内にあるか。理由の文字列を返す (無ければ空)。"""
    notes = []
    rr = model.robust_residual
    if np.isfinite(rr) and abs(rr - lca.MAX_ROBUST_RESIDUAL) <= 0.1 * lca.MAX_ROBUST_RESIDUAL:
        notes.append(f"python の頑健な残差 {rr:.3f} が閾値 {lca.MAX_ROBUST_RESIDUAL} の 10% 以内")
    rc = field.get("robust_residual", float("nan"))
    if np.isfinite(rc) and abs(rc - lca.MAX_ROBUST_RESIDUAL) <= 0.1 * lca.MAX_ROBUST_RESIDUAL:
        notes.append(f"C++ の頑健な残差 {rc:.3f} が閾値 {lca.MAX_ROBUST_RESIDUAL} の 10% 以内")
    for who, red in (("python", model.diagnostics.get("reduction")), ("C++", field.get("reduction"))):
        if red is not None and any(abs(r - lca.MIN_USEFUL_REDUCTION) <= 0.1 * lca.MIN_USEFUL_REDUCTION for r in red):
            notes.append(f"{who} の補正の効果 {tuple(round(float(r), 3) for r in red)} が閾値 {lca.MIN_USEFUL_REDUCTION} の 10% 以内")
    return "; ".join(notes)


def evaluate(lre, dp, path):
    signal, extra = _decode(lre, dp, path, highlight_mode=3, lateral_ca_correction=False, return_highlight_mask=True)
    h, w = signal.shape[:2]
    valid = lca.make_valid_mask(extra["mask"], signal.shape)
    cells = lca.estimate_cells(signal, valid)
    model = lca.fit_model(cells, w, h)
    del signal
    _, ex3 = _decode(lre, dp, path, highlight_mode=3, lateral_ca_correction=True)
    _, ex5 = _decode(lre, dp, path, lateral_ca_correction=True)
    f3, f5 = ex3["field"], ex5["field"]

    rec = {"image": path.stem, "py_status": model.status.split(":")[0], "cpp_status": f3["status"]}
    rec["status_match"] = rec["py_status"] == rec["cpp_status"]
    ys, xs = np.mgrid[0:h:DENSE_STEP, 0:w:DENSE_STEP]
    x, y = xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5
    py = lca.shift_at(model, x, y)
    cpp = field_shift_at(f3, x, y) if f3["status"] == "ok" else tuple(np.zeros_like(x) for _ in range(4))
    rec["dense_max"] = float(max(np.abs(a - b).max() for a, b in zip(py, cpp)))
    rec["dense_p999"] = float(max(np.percentile(np.abs(a - b), 99.9) for a, b in zip(py, cpp)))
    rec["cells"] = compare_cells(cells, f3["cells"])
    rec["robust"] = (model.robust_residual, f3["robust_residual"])
    rec["reduction"] = (list(model.diagnostics.get("reduction", [float("nan")] * 2)), list(f3["reduction"]))
    rec["pv1_equals_mode3"] = all(np.array_equal(f3[k], f5[k]) for k in ("dx_r", "dy_r", "dx_b", "dy_b")) and f3["status"] == f5["status"]
    rec["near"] = near_threshold(model, f3) if not rec["status_match"] else ""
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="パスにこの文字列を含む画像だけ処理する")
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

    import libraw_enhanced as lre
    from cores import decode_profile as dp

    print(f"{'image':<10} {'py':<8} {'c++':<8} {'dense max':>9} {'p99.9':>7} {'cells py/c++':>12} "
          f"{'R both/only py/c++':>20} {'R med/max':>11} {'B med/max':>11} {'PV1==3':>6}")
    problems, notes = [], []
    for entry in images:
        rec = evaluate(lre, dp, H.photo_root() / entry["path"])
        c = rec["cells"]
        print(f"{rec['image']:<10} {rec['py_status']:<8} {rec['cpp_status']:<8} {rec['dense_max']:9.4f} {rec['dense_p999']:7.4f} "
              f"{c['py_cells']:>5}/{c['cpp_cells']:<6} {c['r']['both']:>6}/{c['r']['only_py']}/{c['r']['only_cpp']:<10} "
              f"{c['r']['median']:5.3f}/{c['r']['max']:5.2f} {c['b']['median']:5.3f}/{c['b']['max']:5.2f} {str(rec['pv1_equals_mode3']):>6}",
              flush=True)
        if not rec["status_match"]:
            msg = f"{rec['image']}: status が違う (python {rec['py_status']}, C++ {rec['cpp_status']}). 残差 {rec['robust']}, 効果 {rec['reduction']}"
            (notes if rec["near"] else problems).append(msg + (f"  → {rec['near']}" if rec["near"] else ""))
        elif rec["dense_max"] >= DENSE_TOLERANCE:
            problems.append(f"{rec['image']}: dense shift の差の最大 {rec['dense_max']:.4f}px >= {DENSE_TOLERANCE}px")
        if not rec["pv1_equals_mode3"]:
            problems.append(f"{rec['image']}: PV1 と方式 3 の補正場が一致しない")
    print()
    for n in notes:
        print("  [閾値の近く]", n)
    for p in problems:
        print("  NG", p)
    print("照合:", "合格" if not problems else f"{len(problems)} 件の問題")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
