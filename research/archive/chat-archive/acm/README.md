# ACM P0 独立実装引継ぎ
正本: [P0統合仕様](../../../../docs/color-editing-integration-p0.md)、[混色境界P0](../../../../docs/acm-mixed-boundary-p0-final.md)、[ACM Lab](../../acm-lab/README.md)、[研究引継ぎ](../../../../docs/color-research-handoff.md)。
既存Labと実験コードは research/archive/acm-lab/ に保持。重複コピーしない。通常ACMを既定、混色試験はopt-in。旧HLSを保持。固定色名と分布適応、L/C/h編集、既存粗マスク、出力色域の制約を分離。色名スコアは物理alphaではない。緑への漏れ、強彩度の停止、低クロマ、複合編集、全解像度、現行HLSとの等強度比較が課題。
[一般化候補](../../acm-lab/experiments/acm_generalized.py) と [依存](../../acm-lab/experiments/acm_mixture_candidate.py) を確認。旧候補のbounds=(0,1)に注意。製品中間でSDR clampしない。色名実測の生JSON、辞典、初期ZIPは未回収。辞典ライセンス確認。CloudflareやR2への製品依存を導入しない。

## 回収資料（2026-11-30）
[初期詳細設計](design/adaptive-color-mixer-design.md) は原本とGit blob SHA一致。[高密度技術資料](../TECHNICAL_DIGEST.md) に初期設計・Lab・後期演算の差とevidence集計を収録。recovered-2026-11-29/ に実験コードと計測の一部を保存。ACM evidence原本は再回収済み・非公開・ローカル転送未実施。初期設計は歴史資料であり、最新P0と採否判断を優先する。
