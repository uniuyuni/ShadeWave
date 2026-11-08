#!/usr/bin/env python3
"""同じ RAW を PV1 と PV2 で読み込み、書き出し (sRGB 8bit) まで描画して差を調べる。

設計書 docs/decode-pv2-design.md §5.2 用。

    pixi run compare-decode-process                 # テストセット全部
    pixi run compare-decode-process --only _DSF6101 # パスに文字列を含む画像だけ

アプリの読み込み (ImageSet._load_raw_process) と書き出し (export_pipeline → 色変換 → 8bit 化)
を、編集なし (既定パラメータ) で通す。保存済みの編集 (.pmck) は読まない。
出力 (PV1/PV2 の JPEG と差のヒートマップ、summary.json) は個人の写真なので git 管理外に置く。

1枚ごとに3回描画する: PV1 / PV2 (PV2 自身の自動露出。実際の PV2 の絵) / PV2 (自動露出を PV1 に揃えたもの)。
判定 (§5.2) は、自動露出を揃えた組で、PV1 の輝度が 0.8 以下 (暗部・中間調) の画素だけを厳密に見る:
99.9% 以上が ±1 以内、最大差 ≤ 4。1枚でも NG なら終了コード 1。
明部 (PV1 の輝度 > 0.8) と自動露出の差は記録するだけで判定しない。理由は設計書 §5.2。
"""
import argparse
import gc
import json
import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _decode_baseline_helper as H

DEFAULT_OUT = ROOT / "tests" / "results" / "decode_compare"

# §5.2 の判定値 (PV1 の輝度が STRICT_MAX_LUMA 以下の画素だけに適用する)
MIN_WITHIN1_FRACTION = 0.999
MAX_ABS_DIFF = 4
STRICT_MAX_LUMA = 0.8

# 差の場所を調べるときの PV1 の輝度の区切り (8bit を 0〜1 にしたもの)
_DARK_LEVEL = 0.1
_BRIGHT_LEVEL = STRICT_MAX_LUMA


def _luma(img_u8):
    """sRGB 8bit の簡易輝度 (0〜1)。差の場所の目安にするだけ。"""
    f = img_u8.astype(np.float32) / 255.0
    return f[..., 0] * 0.2126 + f[..., 1] * 0.7152 + f[..., 2] * 0.0722


def _diff_stats(d, sel):
    """差 d (H,W) のうち、選んだ画素 sel の指標 (±1 以内の割合、最大差、差が4を超える数、画素数)。"""
    n = int(sel.sum())
    if n == 0:
        return {"within1_fraction": 1.0, "max_abs_diff": 0, "count_gt4": 0, "count": 0}
    ds = d[sel]
    return {
        "within1_fraction": float(1.0 - (ds > 1).sum() / n),
        "max_abs_diff": int(ds.max()),
        "count_gt4": int((ds > MAX_ABS_DIFF).sum()),
        "count": n,
    }


def judge(pv1_u8, pv2m_u8, ae1, ae2):
    """PV1 と、自動露出を PV1 に揃えた PV2 の最終出力 (H,W,3 uint8) を比べて、指標と判定を返す。

    ae1, ae2 は PV1 と PV2 (自身の自動露出) の自動露出 EV。記録するだけで判定しない。
    厳密に判定するのは PV1 の輝度が STRICT_MAX_LUMA 以下の画素 (暗部と中間調)。
    それより明るい画素は指標だけを記録する (strict_* / bright_* のキー)。
    """
    if pv1_u8.shape != pv2m_u8.shape:
        return {"ok": False, "reasons": [f"画像の形が違う {pv1_u8.shape} vs {pv2m_u8.shape}"]}
    d = np.abs(pv1_u8.astype(np.int16) - pv2m_u8.astype(np.int16)).max(axis=-1)
    luma = _luma(pv1_u8)
    strict = luma <= STRICT_MAX_LUMA
    res = {}
    for prefix, sel in (("strict", strict), ("bright", ~strict)):
        for k, v in _diff_stats(d, sel).items():
            res[f"{prefix}_{k}"] = v
    res["ae_pv1"] = float(ae1)
    res["ae_pv2"] = float(ae2)
    res["ae_diff_ev"] = float(ae2) - float(ae1)
    # 差が1を超える画素が、PV1 のどの明るさにあるか (全画素の割合と並べて見る)
    n_gt1 = int((d > 1).sum())
    bins = {
        "dark": luma < _DARK_LEVEL,
        "mid": (luma >= _DARK_LEVEL) & (luma <= _BRIGHT_LEVEL),
        "bright": luma > _BRIGHT_LEVEL,
    }
    big = d > 1
    for name, sel in bins.items():
        res[f"loc_{name}_of_all"] = float(sel.mean())
        res[f"loc_{name}_of_gt1"] = float((big & sel).sum() / n_gt1) if n_gt1 else 0.0
    reasons = []
    if res["strict_within1_fraction"] < MIN_WITHIN1_FRACTION:
        reasons.append(f"暗部・中間調で ±1 以内の画素が {res['strict_within1_fraction'] * 100:.3f}% "
                       f"(必要 {MIN_WITHIN1_FRACTION * 100:.1f}%)")
    if res["strict_max_abs_diff"] > MAX_ABS_DIFF:
        reasons.append(f"暗部・中間調の最大差 {res['strict_max_abs_diff']} (許容 {MAX_ABS_DIFF})")
    res["ok"] = not reasons
    res["reasons"] = reasons
    return res


def diff_heatmap(pv1_u8, pv2_u8, full_scale=16):
    """差 (最大チャンネル) を 0〜full_scale で色付けした RGB 画像。差 0 は黒。"""
    import cv2
    d = np.abs(pv1_u8.astype(np.int16) - pv2_u8.astype(np.int16)).max(axis=-1)
    g = np.clip(d * (255.0 / full_scale), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    bgr[d == 0] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---- アプリの経路で描画する -------------------------------------------------

def _install_config(process_id):
    """tests/test_headless_real_pipeline_flow.py と同じヘッドレス設定。自動露出と書き出し側の設定はアプリの既定に合わせる。"""
    import config
    from test_headless_real_pipeline_flow import install_headless_config
    install_headless_config()
    config._config.update({
        "raw_auto_exposure": True,
        "decode_process": process_id,
        # config.py の既定値 (書き出しの色変換とハイライト肩)
        "export_hue_preserving_clip": True,
        "display_hue_preserving_clip": True,
        "highlight_shoulder": True,
        "highlight_shoulder_knee_ev": 0.17,
        "highlight_shoulder_white_ev": 4.09,
        "highlight_shoulder_shape": 1.2,
    })


def read_exif(path):
    from test_headless_real_pipeline_flow import read_metadata
    return read_metadata(path)


def render_final(path, exif, process_id, *, fixed_ev=None, info=None):
    """RAW を指定の処理で読み込み、既定パラメータで書き出し相当まで描画する。

    返り値: (sRGB 8bit の画像, 自動露出 EV)

    fixed_ev: 調査用。自動露出の元の値 (0.75 を掛ける前の EV) を指定の値に差し替える。
              自動露出の差を除いたときの絵の差を見るために使う。
    info: 渡すと info["raw_ev"] に、自動露出が計算した元の EV を入れる。
    """
    import config
    import effects
    import export
    import params
    import pipeline
    from cores import highlight_shoulder
    from cores.mask2 import Mask2HeadlessPipeline
    from enums import ImageFidelity
    from imageset import ImageSet

    import cores.core as core

    old = config._config
    orig_calc = core.calc_ev_from_image

    def calc_ev(img, *a, **k):
        ev, rest = orig_calc(img, *a, **k)
        if info is not None:
            info["raw_ev"] = float(ev)
        return (ev if fixed_ev is None else fixed_ev), rest

    try:
        core.calc_ev_from_image = calc_ev
        _install_config(process_id)
        param = {}
        imgset = ImageSet()
        # 読み込みはアプリと同じ入口 (_load_raw_full が呼ぶ本体)
        _, _, _, param = imgset._load_raw_process(None, str(path), dict(exif), param)
        if imgset.img is None:
            raise RuntimeError(f"読み込みに失敗: {path}")
        ae = float(param["auto_exposure"])

        # export.ExportFile.write_to_file と同じ手順 (保存済みの編集 .pmck は読まない)
        params.apply_original_geometry_if_missing(param, imgset.img)
        me = Mask2HeadlessPipeline()
        me.set_texture_size(imgset.img.shape[1], imgset.img.shape[0])
        me.set_primary_param(param, params.get_disp_info(param))
        me.set_ref_image(imgset.img, imgset.img)
        param["_source_file_path"] = str(path)
        param["image_fidelity"] = ImageFidelity.FULL.value

        img = pipeline.export_pipeline(imgset.img, effects.create_effects(), param, me)
        del imgset
        gc.collect()
        img = export._convert_export_color(
            img, ".JPG", "sRGB IEC61966-2.1",
            scene_referred=highlight_shoulder.source_is_scene_referred(param))
        return export._quantize_export_image(img, ".JPG", False), ae
    finally:
        core.calc_ev_from_image = orig_calc
        config._config = old


def _save_rgb_jpeg(path, rgb_u8, quality=95):
    import cv2
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])


def compare_one(entry, out_dir):
    path = H.photo_root() / entry["path"]
    stem = pathlib.Path(entry["path"]).stem
    exif = read_exif(path)
    with H.suppress_native_output():
        info = {}
        pv1, ae1 = render_final(path, exif, "pv1", info=info)
        # PV2 自身の自動露出で描いたもの (実際の PV2 の絵)
        pv2, ae2 = render_final(path, exif, "pv2")
        # PV2 の自動露出を PV1 と同じ値にしたもの (自動露出の違いを除いた、絵の差を見る)
        pv2m, _ = render_final(path, exif, "pv2", fixed_ev=info["raw_ev"])
    res = judge(pv1, pv2m, ae1, ae2)
    res["path"] = entry["path"]
    if "strict_within1_fraction" in res:
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_rgb_jpeg(out_dir / f"{stem}_pv1.jpg", pv1)
        _save_rgb_jpeg(out_dir / f"{stem}_pv2.jpg", pv2)
        _save_rgb_jpeg(out_dir / f"{stem}_diff.jpg", diff_heatmap(pv1, pv2m))
    return res


def format_table(results):
    head = (f"{'image':<22}{'dark+mid <=1 [%]':>18}{'max':>5}{'>4':>7}"
            f"{'| bright <=1 [%]':>18}{'max':>5}{'>4':>9}"
            f"{'| AE pv1':>10}{'pv2':>8}{'diff':>8}  judge")
    lines = [head, "-" * len(head)]
    for r in results:
        name = pathlib.Path(r["path"]).name
        if "strict_within1_fraction" not in r:
            lines.append(f"{name:<22}NG  {'; '.join(r['reasons'])}")
            continue
        lines.append(f"{name:<22}{r['strict_within1_fraction'] * 100:18.4f}{r['strict_max_abs_diff']:5d}"
                     f"{r['strict_count_gt4']:7d}"
                     f"{'| ' + format(r['bright_within1_fraction'] * 100, '.4f'):>18}{r['bright_max_abs_diff']:5d}"
                     f"{r['bright_count_gt4']:9d}"
                     f"{'| ' + format(r['ae_pv1'], '+.3f'):>10}{r['ae_pv2']:+8.3f}{r['ae_diff_ev']:+8.3f}"
                     f"  {'OK' if r['ok'] else 'NG'}")
        for reason in r["reasons"]:
            lines.append(f"{'':<22}- {reason}")
    lines.append("(明部は PV1 の輝度 > 0.8。明部と AE は記録のみで判定しない)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(H.DEFAULT_MANIFEST), help="画像一覧 JSON")
    ap.add_argument("--only", default=None, help="パスにこの文字列を含む画像だけ処理する")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="出力先ディレクトリ")
    args = ap.parse_args(argv)

    images = H.filter_images(H.load_manifest(args.manifest), args.only)
    if not images:
        print("対象の画像がありません")
        return 2
    missing = H.missing_files(images)
    if missing:
        print("見つからない RAW:\n  " + "\n  ".join(missing))
        return 2

    out_dir = pathlib.Path(args.out)
    results = []
    for i, entry in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {entry['path']}", flush=True)
        try:
            results.append(compare_one(entry, out_dir))
        except unittest.SkipTest as e:
            results.append({"path": entry["path"], "ok": False, "reasons": [f"メタデータを読めない: {e}"]})
        gc.collect()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"thresholds": {"within1": MIN_WITHIN1_FRACTION, "max_abs_diff": MAX_ABS_DIFF,
                                  "strict_max_luma": STRICT_MAX_LUMA}, "results": results},
                  f, ensure_ascii=False, indent=2)
    print()
    print(format_table(results))
    ng = [r for r in results if not r["ok"]]
    print(f"\n{len(results) - len(ng)}/{len(results)} OK  (出力: {out_dir})")
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
