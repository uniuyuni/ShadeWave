# ShadeWave 共通ステータス

更新：2026-11-14。RAWハイライト復元の引継ぎ時に、既知情報とREADME・バージョン定義だけから作成。全体スキャンはしていない。他作業の進捗を代表するものではない。

## 概要・環境

- macOS／Apple Silicon向けのRAW・RGB写真編集アプリ。Python 3.11、Kivy、LibRaw系C++拡張、CPU／Metal。
- コマンドは `pixi run ...`。HDRの線形信号、階調、色空間を保持する。試験表示のSDRクリップを元データへ戻さない。
- 共通規約：[~/AGENTS.md](~/AGENTS.md)。再開プロンプト：Codex は [~/.codex/prompts/next.md](~/.codex/prompts/next.md)（`/prompts:next <名前>`）、Claude は [~/.claude/commands/next.md](~/.claude/commands/next.md)（`/next <名前>`）。

## バージョンの確認先

| 対象 | 確認値 | 正本 |
|---|---|---|
| ShadeWaveアプリ | 3.27.1 | `define.py` の `VERSION` |
| libraw_enhanced | 0.20.0 | `external/libraw_enhanced/libraw_enhanced/_version.py` |
| pixi workspace | 0.1.0 | `pixi.toml`。アプリ版とは別 |

3.23.0 で RAW デコードを PV3 だけにした (必要な libraw_enhanced の最低版は `cores/decode_profile.py` の `MIN_LIBRAW_ENHANCED`。それより古いと現像はエラー)。RAW読込時のセンサー情報取得・保持を追加。ハイライト復元の画像処理候補は引き続き試作段階。詳細は個別statusへ記載。

## 2026-12-29 引っ越し後の不具合 2 件 (ブランチ claude/project-thread-vlw604)

- SAM3 で落ちる: 新しい環境の torch 2.16.0 が同梱 libomp を別に読み、環境の libomp と二重になって `OMP: Error #15` で abort (旧環境は torch 2.12.1 で 1 本)。`scripts/unify_libomp.sh` を追加し setup.sh から呼ぶ。2026-12-29 に今の環境へ適用し (元は libomp.dylib.orig)、SAM3 の bbox / text 推論が落ちずに動くことを確認した (アプリの画面からの操作は未確認)。`KMP_DUPLICATE_LIB_OK=TRUE` は結果が壊れうるので不採用。
- レンズ補正: EXIF「Carl Zeiss」と lensfun DB「Zeiss」の不一致でレンズ不明になりチェックが全部外れていた (引っ越し前からの挙動)。型名で探し直す。実効値の表示をユーザー指定として保存しないよう修正。
- 新環境には pytest が無い (`PYTHONPATH=.:tests pixi run python -m unittest <module>` で実行)。

## 個別作業

- [レンズの味の色補正](status/レンズの味の色補正.md)：vsカーブの再設計。設計済み、実装は未着手。具体的な次の1タスクは個別statusへ記載。
- [RAWハイライト復元](status/RAWハイライト復元.md)：試作・検証中、本番未統合。具体的な次の1タスクは個別statusへ記載。
- [玉ボケの年輪とレモン型補正](~/Prototype/bokeh-rings-20261112/STATUS.md)（2026-12-03 に試作・元データとともに Prototype へ移動）：年輪除去は試作（flat15）をユーザーが採用、本番未統合。レモン型は未着手。具体的な次の1タスクは個別statusへ記載。
- [ボケ質](status/ボケ質.md)：試作を 3.24.0 で本体へ組み込み (ボケ・玉ボケの柔らかく / 硬く)。輪の処理は 3.24.1 で Bokeh refine に統合。環境を作り直したら `pixi run build-opencv-static` のあと `pixi run install-effect-backends` で、Metal と C++ の部品をビルドする。
- [nagi_NR改善](~/Projects/nagi_denoise/STATUS.md)（nagi_denoise リポジトリへ移動済み。本体から切り離して開発）：最終画質の仕様書 v2 (軽量版、spec/QUALITY_SPEC.md) を作成。AI グループでの検証体制は 11/20 までに決める。本番の重みは未変更。

## 共通の引継ぎ方針

- 個別作業は共通statusと該当statusを読み、「次にやること」の先頭未完了1項目だけ実行する。関連する詳細資料は必要になってから開く。
- 原本写真は変更しない。実写作業データは `~/Documents/Codex/2026-11-14/raw/`。コードとデータの場所を混同しない。
- 2026-12-07、iCloud 同期の負荷を減らすため 11-12・11-13 の旧データを `~/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/`・`codex-2026-11-13/` へ移し、scripts・docs・tests/results と ~/Prototype の参照を書き換えた。11-14/raw は稼働中の検証が読むため据え置き（後で同じ場所の `codex-2026-11-14/` へ移す予定）。
- 並行作業の変更が混在する。対象外の変更を巻き戻さず、タスク対象の差分だけを扱う。
- 計画・レビューは Opus／Sol、実装・計測は Sonnet／Terra、高度な再計画は Fable／Astra。委譲後も Opus／Sol が結果をレビューする。

- 2026-11-14、履歴を渡さない別エージェントによる個別statusの読取り確認を実施。次タスク・制約・入力・基準を正しく把握でき、着手を妨げる欠落はなかった。再開の通常文と確認範囲は個別status末尾に記載。
