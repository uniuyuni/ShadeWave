# スポイト補正シミュレーター (研究用、本体には組み込まない)

- engine.js: 決定済み方式のブラウザ版(範囲 L.25 + 影側スライダー、色ガイドのガイデッドフィルタ、色相/彩度/明度(露出型)、R67 radial 表示)。
- index.html: 合意 UI (docs/color-wheel-three-anchor-design.md): 色相ホイールの点 A/B/C、点ごとの彩度/明度切替カーブ、影側スライダー。区間編集は入れていない。
- export_data.py: RAW から入力データ(長辺 1024、ProPhoto リニアを log2 で 16bit 化、data/<key>.dat.wasm)と Python 参照を書き出す。写真由来のデータはリポジトリに入れない。
- test.js: Python 参照との一致確認(範囲 IoU 0.996 以上、表示の平均差 0.02 階調以下。無彩色の点で影側>0 は意図的に別式)。

公開版: https://claude.ai/artifact/4JKdZZ6GJWsq5AyoXvc55A
