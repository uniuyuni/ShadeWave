# R22 局所適応合成

R21 pilotの17正スポイト方式を再利用。35学習、14検証、28同族独立評価、20未知色・形状、4局所意図反例。ExtraTreesによる各方式の絶対誤差推定、softmax重み、1px Gaussian平滑化。直接回帰対照。温度は検証集合だけで決定。guard_union=adaptive_smooth*(1-(1-P0_axis)*(1-R8_density_metric))、guard_base=min(adaptive_smooth,base)。保護方式は初回実写結果を見た後の探索的追加で独立検証ではない。

実行: 同梱ディレクトリ構成で OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python color_council_r22/fusion.py。numpy/scipy/scikit-learn/Pillowが必要。実写部分は既存color_council_r8/{yellow,red,glass}_original.pngが必要（非同梱）。合成結果は実写処理前にも保存。run.logは初回、run_guard.logは保護追加後。results.jsonは追加後の完全結果。

評価は合成alphaおよび成分別変位に対する直接編集誤差。実写は160px既存画像、中心強度をPYM後に整合、ROIとHFは診断値のみ。正解・境界の自然さ・同じ選択総量の対照・RAW/ProPhoto/M1未検証。モデルは再学習する設計。第20回識別器と正負群の合成は未接続。本体未変更。部分的成功は試験部品として保全する。
