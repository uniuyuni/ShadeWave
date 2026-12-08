# ShadeWave 第35回：モザイクと境界復元
単一モデル役割別の探索的実験。R34既存モデルを変更せず再利用。新しい合成24枚（6族×seed4–7、88×144）、既存JPEG3枚（320×214）。線形sRGB float64、正スポイト1点。SLICはscikit-image、局所線形RGB復元は独自実装（box r=4/8/6, eps=1e-5）。SLICはOKLab特徴、compactness=.15、約64px/領域、領域平均のモザイクから既存幾何パレット抽出、元RGBで所属重み推定。格子平均からの同一パレット抽出を追加対照。全36実写出力でcore変位normを整合。低解像のスポイトは対応ブロックに丸めるため元アンカーと異なる場合がある。多尺度不一致はヒューリスティックで信頼確率ではない。結果の平均・各画像・各方式はJSON。高周波変位は自然さの指標ではない。既存写真に対する回帰で独立検証なし。本体未変更。RAW/ProPhoto/M1未試験。
## 再実行
展開後、color_council_r24_33 内で train_models.py → mosaic35.py → real35.py。Python numpy scipy scikit-learn scikit-image Pillow joblib が必要。real35.py は /mnt/data の既存3 JPEGを要求。出力先 /mnt/data/color_council_r35。写真、モデルは同梱しない。実行済み依存コードはR34から保存。モデルは train_models.py で再構築可（ライブラリ差による差は未確認）。
環境: Python 3.13.5, numpy 2.3.5, scipy 1.17.0, sklearn 1.8.0, skimage 0.26.0.
