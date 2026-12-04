# R67 再実行(2026-12-02)

回収した R67 のコード(`../../chat-archive/color-structure/recovered-2026-11-30/ShadeWave_ColorCouncil_R67/`)を**無改変で**動かし、報告済みの `metrics67.json` と照合した手順。画像・RAW・計測 JSON は Git に入れない。

## 手順
1. 作業ディレクトリ `W` を作り、R67 の `run63.py`・`run67.py`・`deps/` を `W/R67/` に置く(`root = R67 の親`)。
2. RAW を `W/r56/`・`W/r62/` へ 2048px の線形画像として再デコード: `python decode_rawpy.py <RAWのフォルダ> W`
   - 原本 `deps/decode.py` は libraw.so.23 を ctypes で直接呼んでいた。ここでは rawpy(LibRaw 0.22.2)で同じ設定(16bit、sRGB 原色、ガンマ1、自動明るさなし、LibRaw 既定の WB とデモザイク)にした。
3. `cd W/R67 && python run67.py IMGP1241 IMGP1239 IMGP1322 IMGP1508 IMGP1620 IMGP2139 IMGP2166 _IMG2338`
4. `python compare_metrics.py metrics67.json W/R67`

依存: numpy, scipy, opencv-python-headless, scikit-image, scikit-learn, pillow, rawpy。8枚で約1分(クラウドの4コア)。

## 結果
- 8枚とも endpoint 成功が報告どおり。
- 全指標の差は相対 0.011% 以下、白画素数・作業域超過画素数の差は最大 5 画素(IMGP1620)。差はデコーダの版の違いと考えられる。
- 黄葉 `_DSF9281`、赤 `IMGP1299`、ガラス `_DSF9353` は入力が無いため未実行。R67 の要点である「黄葉の旧T との MAE」と「ガラスの白画素数」はこの3枚でしか測れない。
- 出力(crop PNG と JSON)はユーザーの `ResearchData/ShadeWave/runs/r67-rerun-2026-12-02/` に置いた。
