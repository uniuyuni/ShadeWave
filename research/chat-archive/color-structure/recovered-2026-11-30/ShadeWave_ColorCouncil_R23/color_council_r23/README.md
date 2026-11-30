# R23 学習分布距離ルーティング・成分別変位
R22正1スポイト17方式を再利用。35学習（R22と同じ）、14通常+12変則の調整、28通常+20変則の新乱数評価、4局所意図、20追加形状（stripe/three/pure_gradient/thin_near）。変則評価は調整と同族であり、追加形状は調整に含まない。各特徴の画像内10/50/90%点を標準化（std floor .01）、学習画像への最小RMS距離で局所合成からR3幾何へsmoothstep切り替え。26調整画像で閾値/フォールバックを選択。距離は校正済み信頼確率ではない。
R20に着想を得た成分別補正: 方向テンソル法線3/7/12pxの色と選択重みをサンプルし、線分残差/コントラスト/中間比/重み差でゲート、変位差を連続重み平均。混色分類器は未接続。保護前後の順序を対照。3色fixtureは同一PSFによる非負寄与率に修正して最終再計測。純素材勾配の全選択は研究上の編集意図。実写は既出160x107画像、PYM後のcore強度を揃える。自然さや実写真値は未証明。RAW/ProPhoto/M1/正負群/本体統合未実施。
実行: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python color_council_r23/run.py。依存はnumpy/scipy/scikit-learn/Pillow。実写には color_council_r8/{yellow,red,glass}_original.png が必要（非同梱）。results.jsonとrun.logは最終修正版、initial.py/initial_results.json/initial.logは追加形状・後段保護以前の記録。写真は含まない。
