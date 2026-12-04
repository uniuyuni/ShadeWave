# research/ の地図(2026-12-04)

研究用のフォルダ。本体からは import しない。写真・RAW・出力画像はリポジトリに入れず、`ResearchData/ShadeWave/runs/<ラウンド>/` に置く。

## 最初に読むもの

| 知りたいこと | 読む場所 |
|---|---|
| スポイト色範囲を本体へ統合するときの方針・式・定数 | [../docs/color-range-mask-integration.md](../docs/color-range-mask-integration.md) と [color_range/INTEGRATION_SPEC.md](color_range/INTEGRATION_SPEC.md)(同じ決定をまとめた 2 本。式の最終的な正は `color_range/simulator/engine.js`) |
| 決まった仕様を触って確かめる | `color_range/simulator/`(index.html + engine.js、公開版 v23 と同じ) |
| 3 点色彩編集の UI 合意 | [../docs/color-wheel-three-anchor-design.md](../docs/color-wheel-three-anchor-design.md) |
| 色範囲研究の計画と決定事項 | [color_range/PLAN.md](color_range/PLAN.md) |
| 縁の補正(R89〜R91)の経緯と数値 | [color_range/r89/NOTES.md](color_range/r89/NOTES.md) |

## フォルダ

| フォルダ | 中身 |
|---|---|
| `color_range/` | **スポイト色範囲の研究(主な作業場所)**。ラウンドごとのフォルダ(下表)、計画 `PLAN.md`、層の定義 `LAYERS.md` |
| `color_range/simulator/` | ブラウザ版シミュレーター(v23、公開版と同じ)。`tools/` は照合・計測スクリプト |
| `color_common/` | 研究コード共通の色変換(OKLab など) |
| `color_harmony/` | Color Harmony(Lab v8)の計算を Python に移したもの |
| `acm-lab/` | ACM Lab(ブラウザ版の色編集ラボ、旧研究) |
| `chat-archive/` | Chat 時代の研究資料の回収(参照のみ。入口は `chat-archive/README.md`) |

## color_range/ のラウンド

| フォルダ | 内容 | 結果の要点 |
|---|---|---|
| `rerun_r67/` | R67 の旧コードを無改変で再実行・照合 | 基準の再現 |
| `r68/` | 4 層(範囲・混色・配分・出力)への分割、ProPhoto float32 化 | 基盤 |
| `r69/` | 正解付き合成データ | 評価用データ |
| `r70/` | 範囲の方式の比較、ユーザー判定(`JUDGMENT.md`)、スポイト位置 `user_spots.json` | 範囲の方式を選定 |
| `r71/`, `r72/` | 混色推定×配分、出力制約(sRGB への写像)の比較 | 層 2〜4 の基準構成 |
| `r73a/` | 範囲の方式を 1 つに固定 | spot_full |
| `r74/` | 評議会: 色の「筋」に沿う範囲 | README 参照 |
| `r75/`, `r76/`, `r77/` | 範囲を計算する位置、WB による範囲の変化、WB 変更時の扱い | README・NOTES 参照 |
| `r78/` | 明度の許容幅スライダーと 2 点スポイト | NOTES 参照 |
| `r79_r87/` | R73b〜R88: 明るさの重み .25、色ガイドのガイデッドフィルター、影側スライダーなど(`NOTES.md`) | シミュレーターの範囲の式 |
| `r89/` | R89〜R91: 混合(ぼけ)エッジの縁の補正(wgf・isos・olip・境目)、灯籠の青いにじみ(`NOTES.md`) | olip + isos 調整版 + 境目、低彩度側を含める重み |

各ラウンドの詳細はそのフォルダの `README.md` か `NOTES.md`。

ブランチ: クラウド側 `claude/project-thread-pq2tox` と Mac 側 `claude/project-thread-mxey42`。2026-12-04 に mxey42 を pq2tox へマージ済みで、pq2tox に両方そろっている。
