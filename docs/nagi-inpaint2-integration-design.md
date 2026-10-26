# nagi_inpaint2 組み込み設計書

作成日: 2026-10-26
対象: lv0 エフェクト `lv0['inpaint']`（`effects.InpaintEffect`）の消去エンジン
状態: **フェーズ A を実装済み（v3.8.0）**。フェーズ B（2 案を選ばせる UI）は未着手。

## 1. 目的

`InpaintEffect`（AI 消去）の消去エンジンを、ローカルで動く **nagi_inpaint2** に差し替える。
nagi_inpaint2 は他の自作モジュール（nagi_denoise など）と同じく `external/` に置く。

nagi_inpaint2 の実測（実在の人物 60 件、本人による絶対評価。nagi_inpaint2 の `eval/RESULTS.md`）:

| | 採用率 | 95%信頼区間 | 秒/箇所 |
|---|---|---|---|
| LaMa 単独 | 63.3% | [50.7%, 74.4%] | 0.63 |
| YOEO+L5 単独 | 75.0% | [62.8%, 84.2%] | 5.3 |
| **2 案を出してユーザが選ぶ** | **88.3%** | **[77.8%, 94.2%]** | 5.9 |

- マスク外は 1 ビットも変わらない（テストで担保）
- 費用はマスクの面積だけに依存する（40MP・3 箇所で 7.9 秒/箇所を実測）
- 非商用の部品を含まない（LaMa / YOEO は Apache-2.0、SD1.5 は OpenRAIL-M）

## 2. 現状の調査結果（2026-10-26）

### 2.1 消去まわりのエフェクトは 2 つある

| エフェクト | UI 名 | エンジン | 実行 |
|---|---|---|---|
| `InpaintEffect` (`lv0['inpaint']`) | AI 消去 | **Runware のクラウド API**（`helpers/runware_object_eraser_helper.py`、有料・要 API キー） | 非同期ワーカー（別プロセス）、タイムアウト 600 秒 |
| `PatchmatchInpaintEffect` (`lv0['patchmatch_inpaint']`) | Content-Aware Fill | `cores/content_aware_fill.py`（PatchMatch + ラプラス勾配補完、ローカル） | 同期（processing dialog 配下のスレッド） |

**差し替え対象は `InpaintEffect` だけ。** Content-Aware Fill は手法が別物（実画素のコピー）で、
用途も重なりきらないので触らない。

### 2.2 helper の現状

| ファイル | 中身 | 参照元 |
|---|---|---|
| `helpers/runware_object_eraser_helper.py` | Runware API 版。**現在の本番経路** | `effects.py:1376`、テスト 2 本 |
| `helpers/sdxl_helper.py` | SD1.5-inpainting をローカルで回す旧版 | `effects.py:1377`（**コメントアウト**） |
| `helpers/ri_helper.py` | **v1 の nagi_inpaint**（`../../nagi_inpaint` を sys.path に足す） | **どこからも参照されていない** |
| `helpers/ri2_helper.py` | nagi_inpaint2 版（2026-08-30 に追加、コミット済み） | どこからも参照されていない。NOTICES テストが存在を見る |

v1（nagi_inpaint）は盲検 A/B で 0勝16敗だった。`ri_helper.py` は使われておらず、
v1 プロジェクトのパス（`~/PythonProjects/nagi_inpaint`）に依存している。

### 2.3 helper の契約（全 helper 共通）

`effects.InpaintEffect.make_diff` が次の形で呼ぶ:

```python
client = helper.setup()
img_work = img.copy()
for inpaint_mask in self.inpaint_mask_list:          # 塗った箇所ごと (get_multiple_mask_bbox で分割済み)
    proc_x, proc_y, proc_w, proc_h = inpaint_mask.disp_info
    img_work = helper.predict_helper(client, img_work, mask, (proc_x, proc_y, proc_w, proc_h))
self._set_diff_list_from_result(img_work)            # 箇所ごとに矩形を切り出して InpaintDiff に保存
```

- `img`: lv0 の入力 = リニアの float32 RGB、1.0 超あり（nagi_denoise と同じ段）
- `mask`: 画像全体のマスク（全箇所を含む）。`bbox` が担当箇所
- `predict_helper` は in-place 更新して同じ配列を返す

nagi_inpaint2 の `api.predict_helper` はこの契約にそのまま合わせてある（bbox を尊重し、
担当外の箇所を巻き込まない）。**effects.py 側の呼び出し形は変えずに差し替えられる。**

### 2.4 非同期ワーカー

- `AsyncWorker` は **常駐する別プロセス**（`multiprocessing.Process`、daemon）。
  `InpaintEffect.make_diff` はワーカー側で実行される
- キャンセル時はワーカーごと再起動する（`cancel_effect` → `restart`）
- したがって **モデルをモジュール変数にキャッシュすれば 2 回目以降は読込み不要**。
  ただしキャンセル後は読み直しになる

### 2.5 依存関係の互換性（実測）

| | ShadeWave の環境 | nagi_inpaint2 の検証環境 |
|---|---|---|
| torch | 2.12.1 | 2.12.1 |
| diffusers | 0.39.0 | 0.39.0 |
| transformers | **5.15.0** | 4.57.6 |
| huggingface_hub | **1.22.0** | 0.36.2 |

transformers と huggingface_hub はメジャーバージョンが違うが、**ShadeWave の環境で
nagi_inpaint2 を実際に動かし、出力が検証環境と完全に一致することを確認した**
（実在の人物 1 件、LaMa / YOEO とも差の最大値 0、マスク外ビット一致、NaN なし）。
**ShadeWave 側の依存は変更不要。**

nagi_inpaint2 の `pyproject.toml` は `transformers<5` に固定しているが、これは予防的な
固定で実測の裏付けが無かった。今回の一致を根拠に上限を緩める（6 章）。

## 3. 配置

```
ShadeWave/
  external/nagi_inpaint2/            ← setup.sh が clone (他の自作モジュールと同じ)
  checkpoints/nagi_inpaint2/         ← 重み (setup.sh が取得、.app には同梱しない)
    big-lama.pt                         196MB  Apache-2.0
    yoeo/yoeo.pth                       3.2GB  Apache-2.0
    sd15-inpaint/                       1.5GB  OpenRAIL-M (UNet は不要。YOEO が置き換える)
      model_index.json, scheduler/, text_encoder/, tokenizer/, vae/, feature_extractor/
  helpers/nagi_inpaint2_helper.py    ← ri2_helper.py を改名・改修
```

- **import 方式**: nagi_denoise と同じく pip install せず、`external_path("nagi_inpaint2")` を
  `sys.path` の**末尾**に足す（ShadeWave 側の同名パッケージを優先させるため）
- **重みの場所**: nagi_inpaint2 は `$NAGI_INPAINT2_MODELS` を見る（`nagi_inpaint2/paths.py`）。
  helper が import 前にこれを `checkpoints/nagi_inpaint2` に設定する
- `checkpoints/big-lama.pt`（v1 用）は v1 プロジェクトへのリンクだったので破棄した（8 章）

## 4. helper の整理

| ファイル | 処置 |
|---|---|
| `helpers/ri_helper.py` | **ゴミ箱へ**（v1、未使用、v1 プロジェクトのパスに依存） |
| `helpers/ri2_helper.py` | **`helpers/nagi_inpaint2_helper.py` に改名**して改修（下記） |
| `helpers/sdxl_helper.py` | 8 章の判断次第（YOEO が同じ SD1.5 系で上位互換なので、残す理由は薄い） |
| `helpers/runware_object_eraser_helper.py` | 8 章の判断次第（クラウド版を選択肢として残すか） |

`nagi_inpaint2_helper.py` の改修点:

1. 取得元を `external_path("nagi_inpaint2")` に変える（いまは `~/LibraryProjects` などを探索している）
2. `NAGI_INPAINT2_MODELS` を `checkpoints/nagi_inpaint2` に設定してから import する
3. **パイプラインをモジュール変数にキャッシュ**する。`setup()` は毎回呼ばれるが、
   読込み（実測 31〜76 秒、常駐 7GB）は初回だけにする
4. 読込み中・処理中の進捗を waitinfo に出す（「AI 消去を準備中…」「AI 消去 2/3」）

## 5. effects.py の変更

### 5.1 フェーズ A: 1 案で差し替え（UI 変更なし）

```python
import helpers.nagi_inpaint2_helper as helper
```

1 行の差し替えで動く。返すのは採用率の高い YOEO の 1 案（75.0%）。

### 5.2 フェーズ B: 2 案を出して選ばせる（UI 変更あり）

88.3% を得るにはこちらが要る。設計の骨子:

- helper に `predict_candidates()` がある（パッチだけ返し、画像は書き換えない）
- `InpaintDiff` に候補を持たせる: `alternatives: dict[str, ndarray]` と `selected: str`
- 適用時は `selected` の候補を貼る。UI に「A / B」の切替を出す
- 履歴（undo/redo）: `InpaintDiff.__eq__` / `image_key()` に `selected` を含める。
  候補の切替を 1 つの操作として積む
- 保存（`params._inpaint_dump` / `_inpaint_load`）: 候補を両方保存するか、選んだ方だけにするか。
  **選んだ方だけ保存**を推奨（サイドカーの肥大を避ける。後から選び直すことは稀）
- 費用: 1 箇所 +0.63 秒（LaMa は軽い）。メモリは LaMa 分（約 200MB）増えるだけ

フェーズ B は main.kv・params・履歴にまたがるので、**フェーズ A を出して感触を見てから**着手する。

## 6. nagi_inpaint2 側の変更

| 変更 | 理由 |
|---|---|
| `transformers<5` の上限を緩める | ShadeWave の 5.15 で出力一致を実測した（2.5） |
| 重みの取得手段を追加（`nagi_inpaint2/assets.py` + `python -m nagi_inpaint2.fetch`） | nagi_denoise と同じく、**ファイル名や URL を setup.sh に直書きしない**ため |
| README に ShadeWave での使い方を追記 | |

## 7. setup.sh の変更

```sh
ensure_external_repos() {
  ...
  clone_if_missing https://github.com/uniuyuni/nagi_inpaint2.git "$EXTERNAL_DIR/nagi_inpaint2"
}

ensure_nagi_inpaint2_weights() {
  # 一覧は external/nagi_inpaint2 側の定義を読む (nagi_denoise と同じ流儀)
  PYTHONPATH="$EXTERNAL_DIR/nagi_inpaint2${PYTHONPATH:+:$PYTHONPATH}" \
    pixi run python -m nagi_inpaint2.fetch --dest checkpoints/nagi_inpaint2
}
retry ensure_nagi_inpaint2_weights
```

重みの合計は約 5GB。初回のみ。

## 8. 判断（2026-10-26 決定）

| 事項 | 決定 | 実施 |
|---|---|---|
| Runware（クラウド）版 | **破棄** | helper とテストをゴミ箱へ。README / 環境変数ドキュメントから `RUNWARE_*` を削除 |
| `sdxl_helper.py` | **破棄** | ゴミ箱へ |
| v1 プロジェクト `~/PythonProjects/nagi_inpaint` | **破棄** | ゴミ箱へ（41GB。**リモートが無かった**のでゴミ箱を空にすると履歴ごと消える） |
| `ri_helper.py` | 破棄 | ゴミ箱へ |
| `ri2_helper.py` | `nagi_inpaint2_helper.py` に改名・改修 | 済 |
| フェーズ B | 保留 | — |

### 実装時に見つけたこと

- **`checkpoints/` は .app に丸ごと同梱されていた**（`_add_tree_files(datas, root, root / "checkpoints", ...)`）。
  NOTICES に「重みは同梱しない」と書いていたのは誤りだったので訂正し、テストで縛った。
  nagi_inpaint2 の重み 4.47GB も .app に入る（同梱される checkpoints は 8.7GB → 約 13GB）
- **`checkpoints/big-lama.pt` は v1 プロジェクトへのシンボリックリンク**だった（setup.sh は取得していない）。
  v1 を破棄した時点でリンク切れになったのでゴミ箱へ。nagi_inpaint2 は自分の重みを
  `checkpoints/nagi_inpaint2/big-lama.pt` に持つ
- 既存の .app（8 月のビルド）には transformers は入っていたが **diffusers は入っていなかった**。
  diffusers は中身を遅延 import するので、ビルドスクリプトで丸ごと集める
- **.app でだけ AI 消去が落ちた**: `PackageNotFoundError: No package metadata was found for requests`。
  diffusers は import 時に requests / filelock / numpy のバージョンを dist-info で照合するが、
  PyInstaller は requests のコードだけ同梱して dist-info を入れていなかった。
  ビルドスクリプトが照合対象の一覧を diffusers 自身から読んで `--copy-metadata` するように直し、
  `tests/test_build_ai_erase_bundle.py` で縛った（修正を外すと落ちることを確認済み）
- **実機確認 (2026-10-26)**: 再ビルドした .app で、実画像の人物 2 人をブラシで塗って Erase。
  モデル読込み 32 秒、消去完了。欄干の X 字の桟が穴の中で繋がった

## 9. テスト

ゴール地点で「こうなっていれば OK」を判定するテストにする。

| テスト | OK の条件 |
|---|---|
| helper 契約 | `predict_helper` が同じ配列を返す。マスク外がビット一致。担当外の箇所を変えない |
| 取得元 | helper が `external/nagi_inpaint2` から import している（v1 や `~/LibraryProjects` を見ていない） |
| 重みの場所 | `checkpoints/nagi_inpaint2` に無ければ、**黙って別の場所を探さず**分かるエラーを出す |
| モデルのキャッシュ | `setup()` を 2 回呼んでも読込みは 1 回 |
| 既存テストの更新 | `test_inpaint_effect_uses_runware_helper` を nagi_inpaint2 版に書き換える（8 章 1 次第） |
| NOTICES | `helpers/nagi_inpaint2_helper.py` があれば、構成部品とライセンスが記載されている |
| 実機の通し | 40MP・複数箇所で、マスク外ビット一致・HDR 値（1.0 超）が保たれる |

モデルを読むテストは重いので、契約と幾何のテストは偽コアで回す（nagi_inpaint2 の
`tests/test_api.py` と同じ方式）。

## 10. バージョン

- ShadeWave: 大きな機能追加なのでマイナーを上げる（3.7.1 → 3.8.0）
- nagi_inpaint2: 依存の緩和と取得手段の追加でマイナーを上げる（0.1.1 → 0.2.0）
