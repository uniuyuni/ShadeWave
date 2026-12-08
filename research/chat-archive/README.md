# ShadeWave Chat research archive — 2026-11-30
[最新回収・R67引継ぎ](RECOVERY_HANDOFF.md) を先に読む。

Chatからローカル開発への引継ぎ入口。既存docsを移動・削除しない。製品本体未変更。研究完了ではない。
## 独立した実装・研究トラック
- [Color Harmony](color-harmony/README.md): 独立実装可能。R56研究の完成を待たない。
- [ACM](acm/README.md): 既存HSL互換を維持したP0。混色方式はopt-in。
- [Color Structure](color-structure/README.md): R56から研究再開。製品統合を急がない。
- [ATR](atr/README.md): 独立した階調応答研究。
- [共通契約](shared/README.md)
- [資産台帳](ASSET_MANIFEST.md) / [ラウンド台帳](color-structure/rounds.json)
- [ローカルデータ管理](shared/data-storage.md) / [共通スキル候補](shared/skills/research-data/SKILL.md)
## 実装順
各トラックを独立チケットにする。現HEADとローカル差分を確認、既存テストを基準化。共有色変換・ICC・no-opを先に確立。Harmonyは独立Effectとして実装可能。ACMは固定型→適応型→境界の比較→UI。色彩構造のR67以降とATRは研究ブランチで進め、実装済みP0を待たせない。既存仕様の変更は明示的に判断する。
## 完了の定義
コード、入力、結果、マスク、正解データ、設定、依存、計測、主観評価、採否が対応し、第三者が再実行できること。未回収は未回収と記録。画像とRAWはローカル research: に置く。GitHubには秘密や写真を追加しない。今回のHTMLはLibraryから抽出したテキストで、原本ハッシュ未照合。実行テスト未実施。

## 高密度技術資料（v2）
[TECHNICAL_DIGEST.md](TECHNICAL_DIGEST.md) を通常の開発再開時の第一読解資料とする。回収済みHarmony 08、ACM初期設計・実験コード・計測JSON・evidenceの照合内容を収録。既存詳細資料は正本として維持する。研究仮説と確定仕様を区別し、未回収原本が必要な実験は資産台帳を確認する。

