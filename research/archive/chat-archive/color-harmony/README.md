# Color Harmony 独立実装引継ぎ
正本: [確定設計](../../../../docs/color-harmony-design.md)、[P0統合仕様](../../../../docs/color-editing-integration-p0.md)。
Correction（残留色偏差の候補提示）とLookを別状態で扱い、既存WBを暗黙変更しない。clean_highlight後、look_lut前が第一候補。旧HLS維持、未設定厳密no-op。2アイコン、見比べと色彩マップを既存プレビューに独立オーバーレイ。背景透明、ぼかしなし、通常25%・拡大60%幅、プレビュー位置不変。全体移動・回転・伸縮・代表点操作、Undo、候補と編集状態を共有。最終UI判断は設計書のLab08。ここにある初版/v2/v3は履歴資料であり最終版ではない。HTMLのブラウザRGB/8bit処理を製品へ直接移植しない。
実装時: 共通変換、候補計算、Correction/Look、連続変形、UI、履歴・sidecar、ICC、preview/export、M1性能、OFF回帰を確認。ACM/R56/ATR完成を依存条件にしない。

## 最終合意版の回収
[Harmony 08 HTML](prototypes/shadewave_color_harmony_lab_v8.html) は再添付ZIP原本から復元しGit blob SHA一致確認済み。初版/v2/v3は履歴資料。実装演算と製品向け設計の差は [TECHNICAL_DIGEST.md](../TECHNICAL_DIGEST.md) を参照。今回の保存時には再実行していない。
