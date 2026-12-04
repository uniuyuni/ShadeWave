# シミュレーターの確認用スクリプト(研究用)

`engine.js` を変えた時の照合と計測に使ったもの。実行には simulator/ に `meta.json` と `data/<key>.dat.wasm`(写真の 16bit データ)が必要。写真データは GitHub に置かないので、artifact から取得する。

- `eq2.js`: 古い engine(engine.vNN.js)と今の engine の出力差(段)と時間を比べる。高速化で結果が変わっていないことの確認に使った。
- `fast.js`: `setFast` の低解像度化の誤差と時間。
- `tp.js`: 縁の補正の内訳の時間(engine.tp.js = 計測用に区間タイマーを入れた写し)。
- `chk6.js` `chk7.js` `chk8.js`: Playwright で画面を操作し、マスク方式・色の調整・拡大とドラッグを確かめる。scratchpad 構成(`sim/` の隣に置く)前提。
