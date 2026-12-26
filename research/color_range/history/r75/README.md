# R75 範囲を計算する位置の比較(2026-12-02、Mac で実行)

研究のみ。本体のコードは読むだけで変更していない。写真・npy・JPEG はリポジトリに入れない(出力は ResearchData/ShadeWave/runs/r75-placement/)。

## 段階
- a: LibRaw 既定(デイライト WB)リニア ProPhoto(R68〜R74 の位置)
- b: LibRaw カメラ WB、輝度の中央値を 0.18 に合わせる
- c: ShadeWave 本体の現像(pv1、既定パラメータ、アプリの自動露出、保存済み編集なし)を、HLS ブロック(rgb2hls2)の直前で取り出したもの。`capture_shadewave.py` を本体リポジトリで `pixi run` して作る(デコードは Metal を使う)。注: `capture_shadewave.py` が使う `scripts/compare_decode_process.py` は PV1/PV2 の廃止で削除したので、今のコードでは動かない(当時の記録)。
11 枚とも ShadeWave の保存済み編集(.pmck)は無かった(.xmp/.acr は 2 枚にあるが別ソフト)。

範囲(F = spot_full、G = F + 明度)と補正(色相+30°、彩度×0.44、明度+1、x + m(T(x)−x))は各段階の画像で計算し、表示は同じ表示変換。基準点は画面に対する同じ割合(user_spots.json と SPOTS)。

## 実行
`python research/color_range/history/r75/run_r75.py <RAW dir> <c の npy dir> <out dir> research/color_range/history/r70/user_spots.json`(11 枚 × 3 段階で約 3 分)。c の取り出しは 11 枚で約 1 分 40 秒。
