# 機能の取捨選択のための計測 (2027-01-01)

計画書「ShadeWave 機能の取捨選択・改善計画書」の根拠にした計測。CPU の参照実装だけを呼ぶ (Metal 不使用)。
プロジェクトのルートで `pixi run --no-install python scripts/feature_triage/<名前>.py`。

| スクリプト | 測るもの | 所要 |
|---|---|---|
| (measure_subpixel_fusion.py) | Subpixel shift と Exposure fusion。機能と一緒に 3.26.0 で削除。結果は `status/機能の取捨選択.md` | — |
| measure_sharpen_bands.py | シャープ・局所コントラスト 7 設定の周波数ごとの増幅率 | 約 1 分 |
| measure_saturation_family.py | 彩度系 7 設定の彩度の増え方と相関 | 約 1 分 |
| fit_saturation_family.py | ある設定を別のスライダーで再現したときの残差 (Saturation を使う組) | 約 5 分 |
| fit_density_family.py | 同上 (Color Density・Subtractive Sat・Lens Character Density の組) | 約 3 分 |

写真は `~/Prototype/ShadeWave/photos/` の JPEG 5 枚を読むだけ (書き込みなし)。sRGB から線形 ProPhoto へは近似行列で変換している。
