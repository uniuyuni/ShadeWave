# research/ — 研究フォルダ

本体からは import しない。写真・RAW・出力画像はリポジトリに入れない(`ResearchData/ShadeWave/runs/` に置く)。

## 読むのはこの二つ

1. [../docs/color-range-mask-integration.md](../docs/color-range-mask-integration.md) — スポイト色範囲マスクの統合方針(最新の決定・式・定数・未決事項)
2. [color_range/README.md](color_range/README.md) — 色範囲研究の結論と中身の案内

## フォルダ

| フォルダ | 内容 |
|---|---|
| `color_range/` | スポイト色範囲の研究(結論・シミュレーター・各ラウンド・評議会の記録) |
| `common/` | 研究コード共通の色変換(OKLab など) |
| `archive/` | 旧研究: `chat-archive/`(Chat 時代の資料の回収)、`acm-lab/`(ACM Lab)、`color_harmony/`(Color Harmony の計算) |

関連する設計書は `docs/` にある(3 点色彩編集の UI 合意: [../docs/color-wheel-three-anchor-design.md](../docs/color-wheel-three-anchor-design.md))。
