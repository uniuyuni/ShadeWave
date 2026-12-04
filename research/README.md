# research/ の地図(2026-12-04)

本体には組み込まない研究コードと資料の置き場。写真・RAW・生成画像は入れない(置き場はユーザーの Mac の ResearchData/ShadeWave/)。

## まず読むもの

| 知りたいこと | ファイル |
| --- | --- |
| スポイト色補正を本体へ入れる時の仕様(最新) | color_range/INTEGRATION_SPEC.md(原本は Claude Doc。計算の正は simulator/engine.js) |
| 同じ内容の方針書(Mac 側で作成) | ../docs/color-range-mask-integration.md |
| 研究の計画と決定の経緯 | color_range/PLAN.md |
| 触って確かめるシミュレーター | color_range/simulator/(index.html + engine.js) |

## フォルダ

| フォルダ | 中身 |
| --- | --- |
| color_range/ | スポイトの範囲と補正の研究(R67〜R91)。下の表 |
| color_common/ | OKLab など共通の色計算 |
| color_harmony/ | Color Harmony の計算(合意済み v8 の移植) |
| acm-lab/ | ACM(Adaptive Color Mixer)の Web 試験場。本体とは独立 |
| chat-archive/ | 以前のチャット研究の回収記録(ACM・Harmony など)。README → RECOVERY_HANDOFF.md から読む |

## color_range/ の中(ラウンド順)

| フォルダ | 何を調べたか | 結論の要点 |
| --- | --- | --- |
| rerun_r67/ | R67 を RAW で再実行して数値の再現を確認 | 一致 |
| r68/ | R67 を 4 層(選択・混色・配分・出力制約)に分割 | 元と同一 |
| r69/ | 正解付きの合成データを作る | R71 の評価に使用 |
| r70/ | 範囲の方式の比較と目視判定ページ | 判定記録 JUDGMENT.md |
| r71/ | 混色推定と配分の組み合わせ | 重み E が効く、混色処理の上積みは小さい |
| r72/ | 表示(sRGB への寄せ方)の比較 | 今の表示(放射状)を採用 |
| r73a/ | 範囲の方式を 1 つに固定 | 明るさ重み .25 |
| r74/ | 色の「筋」に沿う範囲 | 不採用 |
| r75/ | 範囲を計算する位置 | WB・露出後のリニア画像 |
| r76/ | WB を変えた時の範囲と自動指標 | 見えている色で選び直す |
| r77/ | WB のブラインド比較ページ | 同上 |
| r78/ | 2 点目スポイト vs スライダー | 2 点は任意の追加機能 |
| r79_r87/ | 明るさの性質、表示、範囲の広さ、つながった面、影側 | 露出型、影側スライダー(R88) |
| r89/ | 縁の補正(暗い帯・輪・境目)と R90・R91 | olip+isos 調整版+境目、R91 薄い側も含める。NOTES.md に経緯 |
| simulator/ | 決まった仕様を触れるシミュレーター(v23)と tools/(照合スクリプト) | — |

ブランチ: クラウド側 claude/project-thread-pq2tox と Mac 側 claude/project-thread-mxey42。2026-12-04 に mxey42 を pq2tox へマージ済み(pq2tox に両方そろっている)。
