"""デフリンジの寄せ先 (設計書 §10.3、v2: 明るさで決める混ざりの色) の実写の確認。テストにはしない (個人の写真が要る)。

変更前のライブラリで作った出力 (OLD_DIR) と、変更後 (NEW_DIR) を比べる。どちらも
`~/Prototype/ShadeWave/defringe_target/save_stage.py` が、PV2 のデコード → ハイライト段 → 軸上色収差 (ax) →
デフリンジ (df) の 2 段を npy に保存したもの。数え方は試作 (`proto_mixture_v2_keep.py` の stats / left) と同じ。

  点:     まわりから離れて 1 画素だけ色が抜けた画素の数 (旧の作りの点と同じ数え方)
  色足し: 相対彩度が 0.05 以上増え、かつ色相が 60° 以上回った画素 (黄緑・水色の斑点)
  紫の残り: 旧が変えた画素のうち、元が紫〜赤紫の画素の、補正後も紫〜赤紫のままの彩度 / 補正前の彩度
合格の目安 (試作の値との比較。PROTO の画像): 色足し <= 試作、点 <= 試作 x 1.3 + 5、紫の残り <= 試作 + 0.02。
切り抜き (補正前 | 旧 | 新、旧と新の差が大きい所 3 つ) を tests/results/defringe_target/v2/ に出す。

使い方: pixi run python scripts/defringe_target_check.py [--old DIR] [--new DIR] [--out DIR] [名前...]
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chroma_safety_check as C
import chroma_safety_metrics as M
from cores import decode_profile as dp

PROTO_DIR = pathlib.Path.home() / "Prototype" / "ShadeWave" / "defringe_target"
OUT_DIR = ROOT / "tests" / "results" / "defringe_target" / "v2"

# 試作 (設定 FINAL_CAP=0 PERCH=1、紫の分岐 + 緑の分岐) の値: 名前 -> (点, 色足し, 紫の残り)
PROTO = {
    "_DSF4223": (6, 0, 0.863), "_DSF4215": (15, 0, 0.856), "_DSF4164": (0, 0, 0.904), "_DSF4124": (5, 0, 0.906),
    "_DSF6748": (27376, 2, 0.639), "IMGP1583": (2226, 0, 0.692), "IMGP1581": (7578, 0, 0.664),
    "X-T5 Sankeien": (0, 0, 0.840),
    "_DSF4741": (316, 0, 0.797), "_DSF6694": (61, 0, 0.529), "_DSF4146": (1888, 0, 0.421), "_DSF5550": (123, 0, 0.707),
    "_DSF4229": (2, 0, 0.877), "_DSF6018": (0, 0, 0.855), "_DSF6067": (414, 0, 0.299), "IMGP2023": (2079, 0, 0.640),
    "_DSF5984": (2, 0, 0.706),
}
IMAGES = ("_DSF4223", "_DSF4215", "_DSF4164", "_DSF4124", "_DSF6748", "IMGP1583", "IMGP1581", "X-T5 Sankeien",
          "_DSF4741", "_DSF6694", "_DSF4146", "_DSF5550", "_DSF4229", "_DSF6018", "_DSF6067", "IMGP2023", "_DSF5984")
POINT_SLACK = (1.3, 5)      # 点 <= 試作 x 1.3 + 5
LEFT_SLACK = 0.02           # 紫の残り <= 試作 + 0.02

DARK_L = 0.05               # OKLab の L がこれ以下の画素は数えない
DECISIVE_CHANGE = 0.05      # 点: OKLab の (a, b) の変化 / L がこれを超える
NEIGHBOR_RATIO = 0.40       # 点: 3x3 のまわりの変化の平均が、その画素の変化のこの割合未満
DESAT_FLOOR = 0.15          # 点: 補正前の相対彩度がこれ以上
DESAT_RATIO = 0.5           # 点: 補正後の相対彩度が補正前のこの割合未満
ADDED_SAT = 0.05            # 色足し: 相対彩度の増加
ADDED_HUE = 60.0            # 色足し: 色相の回転 (度)
CHANGE_MIN = 0.02           # 旧が変えた画素 S: OKLab の (a, b) の変化 / L
PURPLE_SAT_MIN = 0.06       # 紫の残り: 補正前の相対彩度
TILE = 60                   # 切り抜きの一辺 (px)
CROP_TILES = 3
CROP_ZOOM = 6


def load(dirpath, name):
    d = pathlib.Path(dirpath)
    meta = json.load(open(d / f"{name}_meta.json"))
    return (np.load(d / f"{name}_ax.npy"), np.load(d / f"{name}_df.npy"),
            np.load(d / f"{name}_mat.npy"), meta["level"])


def _hue(a, b):
    return np.degrees(np.arctan2(b, a)) % 360


def stats(before, after):
    """(点, 色足し)。試作の stats と同じ。"""
    L0, a0, b0 = M.to_oklab(before)
    L1, a1, b1 = M.to_oklab(after)
    ok = L0 > DARK_L
    dd = np.where(ok, np.hypot(a1 - a0, b1 - b0) / np.maximum(L0, 1e-6), 0).astype(np.float32)
    s0 = np.where(ok, np.hypot(a0, b0) / np.maximum(L0, 1e-6), 0)
    s1 = np.where(ok, np.hypot(a1, b1) / np.maximum(L1, 1e-6), 0)
    nb = (cv2.blur(dd, (3, 3)) * 9 - dd) / 8
    speck = int(((dd > DECISIVE_CHANGE) & (nb < NEIGHBOR_RATIO * dd) & (s0 >= DESAT_FLOOR) & (s1 < DESAT_RATIO * s0)).sum())
    dh = np.abs((_hue(a1, b1) - _hue(a0, b0) + 180) % 360 - 180)
    added = int((ok & (s1 > s0 + ADDED_SAT) & (dh > ADDED_HUE)).sum())
    return speck, added


def purple_left(before, old, new):
    """紫の残り (旧が変えた画素のうち、元が紫〜赤紫の画素。試作の left と同じ)。(旧, 新, 画素数)"""
    L0, a0, b0 = M.to_oklab(before)
    ok = L0 > DARK_L
    s0 = np.where(ok, np.hypot(a0, b0) / np.maximum(L0, 1e-6), 0)
    Lo, ao, bo = M.to_oklab(old)
    S = ok & (np.hypot(ao - a0, bo - b0) / np.maximum(L0, 1e-6) > CHANGE_MIN)
    h0 = _hue(a0, b0)
    PS = S & (s0 >= PURPLE_SAT_MIN) & ((h0 >= 290) | (h0 < 10))

    def left(img):
        L1, a1, b1 = M.to_oklab(img)
        h1 = _hue(a1, b1)
        s1 = np.hypot(a1, b1) / np.maximum(L1, 1e-6)
        return float(np.where((h1 >= 290) | (h1 < 10), s1, 0)[PS].sum() / max(s0[PS].sum(), 1e-9))
    return left(old), left(new), int(PS.sum())


def crops(name, P, out_dir):
    """補正前 | 旧 | 新 を、旧と新の差が大きい 3 か所 (試作の proto_mixture_lost.py と同じ作り)。"""
    Lo, ao, bo = M.to_oklab(P["old"])
    Ln, an, bn = M.to_oklab(P["new"])
    dd = np.where(Lo > DARK_L, np.hypot(ao - an, bo - bn) / np.maximum(Lo, 1e-6), 0).astype(np.float32)
    h, w = dd.shape
    tiles = dd[:h // TILE * TILE, :w // TILE * TILE].reshape(h // TILE, TILE, w // TILE, TILE).sum((1, 3))
    scale = C.display_scale(P["before"])
    rows = []
    for idx in np.argsort(tiles, axis=None)[::-1][:CROP_TILES]:
        ty, tx = np.unravel_index(idx, tiles.shape)
        y0, x0 = int(ty) * TILE, int(tx) * TILE
        ts = [cv2.resize(C.to_display(P[k][y0:y0 + TILE, x0:x0 + TILE], scale), None, fx=CROP_ZOOM, fy=CROP_ZOOM,
                         interpolation=cv2.INTER_NEAREST) for k in ("before", "old", "new")]
        row = np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in ts])
        label = np.full((24, row.shape[1], 3), 255, np.uint8)
        cv2.putText(label, f"{name} y{y0} x{x0}  before | old | new", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(np.vstack([label, row]))
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{name}.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=str(PROTO_DIR / "old"))
    ap.add_argument("--new", default=str(PROTO_DIR / "new_v2"))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("names", nargs="*", default=list(IMAGES))
    args = ap.parse_args(argv)
    ok_all = True
    print("name  old(点 色足し) new(点 色足し)  紫の残り old new (紫系の画素数)  | 試作(点 色足し 紫の残り) 判定")
    for name in args.names:
        ax, old_df, mat, _ = load(args.old, name)
        _, new_df, _, _ = load(args.new, name)
        P = {"before": dp.apply_profile_stage(ax, mat), "old": dp.apply_profile_stage(old_df, mat),
             "new": dp.apply_profile_stage(new_df, mat)}
        n_old, a_old = stats(P["before"], P["old"])
        n_new, a_new = stats(P["before"], P["new"])
        l_old, l_new, npur = purple_left(P["before"], P["old"], P["new"])
        line = f"{name}  old({n_old} {a_old}) new({n_new} {a_new})  left {l_old:.3f} {l_new:.3f} ({npur})"
        if name in PROTO:
            p_pts, p_add, p_left = PROTO[name]
            ok = a_new <= p_add and n_new <= p_pts * POINT_SLACK[0] + POINT_SLACK[1] and l_new <= p_left + LEFT_SLACK
            ok_all &= ok
            line += f"  | proto({p_pts} {p_add} {p_left})  [{'OK' if ok else 'NG'}]"
        print(line, flush=True)
        crops(name, P, pathlib.Path(args.out))
    print("ALL OK" if ok_all else "SOME NG")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
