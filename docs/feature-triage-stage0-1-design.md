# 機能の取捨選択 段階 0・段階 1 設計書

作成：2027-01-01。状態：**第 2 版 (レビューの指摘を反映済み)。§7 の 3 点にうにさんが回答済み (2027-01-01 12:25 JST)。段階 0 を実装中。段階 1 は段階 0 の報告のあとに始める。**

- 元の計画書：https://claude.ai/artifact/KcA85uV9rUEGnoh5qBpvXq (提案の番号 A1 などはこの計画書のもの)
- 引継ぎ：`status/機能の取捨選択.md`
- 対象の版：3.24.2 (`define.py`)。段階 1 の完了で 3.26.0 にする (3.25.0 はボケの処理の統合が使った)。
- レビュー：EGM のレビュアー 4 名 (コード照合・設計・過剰設計・実装の準備) による指摘 15 件。採否は §9。

## 1. 目的と範囲

計画書でうにさんが「採用」にした提案のうち、最初に行う 4 件を実装できる形に決める。

| 番号 | 内容 | 段階 |
| --- | --- | --- |
| C9 | テストを 2 段 (`test-fast`・`test-full`) で回せるようにし、機能を削っても他が変わらないことを確かめる基準を作る。文書の版表記を直す | 0 |
| A1 | Subpixel shift を削除する | 1 |
| A2 | Exposure fusion を削除する | 1 |
| A9 | カラーピッカーの色名解釈から言語モデルを外し、辞書だけにする | 1 |

範囲外：

- A10 (使われていないコードの削除) は判断が未定なので含めない。A9 で外すのは言語モデルに関わる部分だけ。
- 要相談の A4・A5・B4、未定の 8 件、段階 2 以降。
- ハイライト復元 (V10L 改良版が現行)、Depth Pro。どちらも触らない。
- 過去の設計記録 (`docs/psf-restoration-design.md`・`docs/lens-character-design.md`・`docs/app-wide-code-review.md`) にある
  この 2 機能の記述。当時の記録として触らない。

段階 0 を段階 1 より先に作る理由：採用済みの提案がこのあと 12 件続き、同じ足場を使うため。

## 2. 前提と制約

- 環境 (pixi の依存、pip のパッケージ) を変える作業は、うにさんの明示の指示を得てから行う。
  この設計で環境に触るのは A9 の「llama-cpp-python を外す」だけ (§4.3)。pixi のタスクを足すことは依存を変えないので、環境の変更に当たらない。
- 計測と検証は Mac 上で行う。クラウドは使わない。
- 作業ツリーには他の作業 (ボケ質) の変更が並行して入る。`effect_backends/setup.py` と `docs/environment-variables.md` は
  並行作業の未コミットの変更があり、A1 も同じファイルを編集する。**実装は、並行作業の変更がコミットされた後の状態から始め、自分の行だけを編集する。**
- コミットは C9・A1・A2・A9 を別々にする (1 件ずつ戻せるように)。

## 3. 段階 0：足場

### 3.1 テストの 2 段実行

**現状。** テストは `tests/test_*.py` (約 220 ファイル、並行作業で増減する) と `newtests/test_*.py` (3 ファイル)。
pixi のテスト用タスクは `test-hls-color-adjust` (1 ファイルだけ実行) しか無く、pytest も環境に無い。
前回の全実行は 4 並列で約 40 分 (`status/ボケ質.md`)。ファイルごとの所要時間の記録は無い。

**作るもの。** `scripts/run_tests.py` を 1 本と、pixi のタスクを 2 つ。既存の `test-hls-color-adjust` は残す。

```toml
test-fast = { cmd = "python scripts/run_tests.py --tier fast" }
test-full = { cmd = "python scripts/run_tests.py --tier full" }
```

**実行の形。**

- 単位はテストファイル。1 ファイルを 1 つの子プロセスで動かす。cwd はプロジェクトのルート、`PYTHONPATH=<root>:<root>/tests`、
  テストは拡張子なしのモジュール名で読み込む (テスト同士がモジュール名で import しているため)。既定は 4 並列 (`--jobs`)。
- 子プロセスは unittest のローダーとランナーを使い、最後に結果を JSON 1 行で出す：実行数、失敗・エラー・skip それぞれのテスト ID。
- 上限時間は 10 分。`slow` に登録したファイルは 30 分。超えたら子のプロセスグループごと止め、失敗として数える。
- **1 件も実行しなかったファイルは不合格にする。** unittest は 0 件でも終了コード 0 を返すため
  (`tests/test_capture_sharpening.py` は pytest の書き方で、今は 1 件も実行されていない)。

**記録。** `.test_cache/results.json` (`.gitignore` に追加)。ファイルごとに
`{合否, 実行数, 失敗 ID, skip ID, 所要秒, 全体の鍵, ファイル別の鍵}` を持つ。書くのは親プロセスだけで、
「読み直す → 自分の結果を併合 → 一時ファイルに書いて `os.replace`」とする (full と fast が同時に動いても壊れない)。
テストファイルが消えたら、その記録も消す。

**鍵は 2 種類。**

| 鍵 | 中身 | 使い道 |
| --- | --- | --- |
| 全体の鍵 | git が追跡中のファイルと、未追跡で無視対象でないファイルすべての内容 (`status/` と `.test_cache/` を除く) ＋ 環境の指紋 | full での再利用 |
| ファイル別の鍵 | そのテストファイル ＋ ast で import を辿って届くリポジトリ内の `.py` ＋ 本文の文字列に名前が出るリポジトリ内のファイル ＋ 環境の指紋 | fast での選択 |

環境の指紋 = Python の版、`importlib.metadata` で得られる全パッケージの版、`external/<名前>` ごとの git HEAD と未コミットの有無
(`tests/_decode_baseline_helper.py` と同じ方式)、`effect_backends/*.so` の内容、
`PLATYPUS_`・`SHADEWAVE_`・`QS_`・`NAGI_` で始まる環境変数の値、`scripts/run_tests.py` 自身。

**full。** 全ファイルが対象。「前回合格・skip なし・全体の鍵が同じ」ファイルだけ実行を省く。
ソースを 1 行でも変えれば全体の鍵が変わり、全テストを実行する (約 40 分)。規約「対象のコードが変わったら結果を再利用しない」を確実に守るため、
full ではファイル別の依存を信用しない。full は段階の区切りでだけ回す。

**fast。** 「ファイル別の鍵が、最後に合格したときと違うファイル」と「記録の無いファイル」を実行する。`slow` のファイルは外す。
git の差分は使わない (未追跡のファイルや並行作業の変更でも正しく選べる)。
依存を静的に求められないテスト (動的 import、`glob`、組み立てたパスを ast で検出) は、毎回選ぶ。
選び漏れは full が拾う。始める前に「実行する本数と、記録からの見込み時間」を表示する。数分に収まらなくても黙って外さない。

**時短の変更 (2027-01-01、うにさんの承認後に追加)。** 速度だけを見るテストは `tests/_perf.py` の `@perf` を付けて `test-perf` に分けた (合否は記録しない)。
`tests/test_tiers.json` の `reuse_by_file` にあるテスト (今は `test_bokeh_refine_real.py` だけ) は、full でも、前回の実行で実際に読み込んだコード・
入力・環境の指紋が同じなら再利用する。子プロセスを使わず、コード以外のファイルを読まないテストに限る。

**遅いテスト。** 5 分を超えたファイルは `tests/test_tiers.json` の `slow` に `{"ファイル名": "理由"}` の形で登録する。
理由の無い 5 分超は full の報告で警告する。

**報告。** 最後に「段・所要時間・実行数・再利用数・失敗と skip のテスト ID・外したファイル」を出す。失敗があれば終了コード 1。

**そのほか。** `newtests/` の 3 ファイルは `tests/` へ移す (同名のファイルが `tests/` に無いことを確認済み)。

### 3.2 前回の全実行で通らなかったファイルの扱い

| 分類 | ファイル | 扱い |
| --- | --- | --- |
| 部品が無い | `test_capture_sharpening_backend.py` (pytest を import) | unittest の書き方に直す (`subTest` と `skipTest`)。内容と許容差は変えない |
| 実行されていない | `test_capture_sharpening.py` (pytest の書き方で、unittest では 0 件) | 同上。unittest の `TestCase` に直す |
| 部品が無い | `test_build_ai_erase_bundle.py` (diffusers) | `setUpClass` が呼ぶビルド引数の組み立てが diffusers を import する。`setUpClass` で `ImportError` も `SkipTest` にし、クラスの 2 件を skip にする |
| 時間の上限 | 3 ファイル (名前の記録が無い) | 最初の full で特定し、`slow` に理由つきで登録して完走させる |
| 失敗 | `test_watercolor_backend.py` 1 件 | 原因を調べて報告する。直すのは C6 の範囲 |
| 失敗 | `test_bokeh_refine.py` 6 件 | ボケ質の作業が更新中。最初の full で現状を確かめる |

段階 0 の終わりに、残った失敗を「ファイル・テスト ID・エラーの 1 行目・分類・担当」の表で `status/機能の取捨選択.md` に書き、
そのときの記録を `.test_cache/stage0_results.json` として別に残す。うにさんが表を確認してから段階 1 に進む。
失敗を消すためにテストの精度・階調・色の条件を緩めない。

### 3.3 エフェクトの基準 (削っても他が変わらないことの確認)

**作るもの。** `scripts/effect_baseline.py` と pixi のタスク。`scripts/decode_baseline.py` と同じ使い方にする。

```toml
effect-baseline = { cmd = "python scripts/effect_baseline.py" }
```

```bash
pixi run effect-baseline --write   # 基準を作る (段階 1 の変更を入れる前に 1 回)
pixi run effect-baseline --check   # 現在の出力を基準と比べる
```

**通し方。** 本番の書き出しと同じ `pipeline.export_pipeline` を使う (lv0 → クロップ → lv1 → lv2 → lv3 → last、同期実行)。
マスクの編集画面は `tests/test_headless_real_pipeline_flow.py` の `MaskEditorStub` で代える。
記録するのは最後まで通した出力。削除する 2 つは lv0 なので、lv0 を通らない `tests/_hdr_pipeline_helper.run_pipeline` は使わない。
スタブだけで `export_pipeline` が通るかは未実行で、段階 0 の最初に確かめる。通らない場合は `pipeline_lv0` を直接呼び
(`efconfig.stable_upstream_hash` を初期化し、`processor=None`)、続けて `run_pipeline` と同じ手順で lv1 以降を通す。

**入力画像は 2 枚** (どちらも幅 384 × 高さ 256、float32、線形 ProPhoto)。

1. 合成画像：0〜8.0 の輝度の勾配、彩度の高い色票、負の値を含む帯、細い線と点光源 (種を固定して生成)。HDR と負値の確認を受け持つ。
2. 実写：`tests/fixtures/edge_refine_snow_600.png` (幅 600 × 高さ 400、8 bit) を sRGB の逆変換で線形化し、中央の 384×256 を切り出す。
   絵柄から推定する処理 (白点、ピボット、大気光など) の確認を受け持つ。段階 2 以降の基準にも使う。

**ケース。** `create_effects()` の各エフェクトにつき 1 つ以上。設定 (鍵と値) はスクリプト内の表で持つ。加えて次の 2 つ。

- 何も動かさないケース。
- 同時に動かすケース：`exposure=0.7, contrast=30, highlight=-40, shadow=40, clarity=30, texture=30, dehaze=20, saturation=20, vibrance=20, vignette_intensity=-30`。

`--write` は、各ケースの出力が「何も動かさないケース」と違うことを確かめ、同じだったケースを「効いていない」として一覧に出し、終了コード 1 にする。

**基準に入れないもの (理由つき)。** `--write` の最後にこの一覧を出す。

| エフェクト | 理由 |
| --- | --- |
| Scratch、Frosted Glass | 乱数の種が無く、毎回結果が変わる (計画書 C3) |
| Cross Filter の Random | CPU 版と参照実装に種が無い。ケースは `cross_filter_random=0` にして入れる |
| AI ノイズ除去、Inpaint、Fill、Face、深度を使う分岐 | モデルや入力のマスクが要る |
| Diffraction、Lens Modifier | EXIF (絞り、画素ピッチ、レンズ名) が要る。無いと何もしない |
| Color Match、LUT | 参照画像、LUT のファイルが要る |
| Lens Ghost、Light Rays、Distortion、Mask2、Mask Geometry、Geometry、Crop | 画面での操作の結果が要る |

**記録。** ケースごとに出力の SHA-256・平均・最大・最小と、出力そのもの (`.npz`、可逆圧縮)。名前は `<入力>__<ケース>.npz`。
置き場所は `tests/fixtures/local/effect_baseline/` (git 管理外。`decode-baseline` と同じ場所の考え方)。約 130 出力で 100〜150 MB の見込み。
基準の先頭に、各アダプターの `backend_status()`、§3.1 の環境の指紋、git HEAD、未コミットのファイル一覧を書く。

**照合。** 実行経路 (バックエンドの状態) が基準と違えば「比較できない」として終了コード 2。
同じなら SHA-256 を比べ、違ったケースは `.npz` との最大の差 (線形値と EV) と差のある画素の割合を出す。
基準と今とでケースの有無が違えば名前つきで出し、予定した削除 (§4) 以外は不合格。

**ビット一致を条件にできるかを、段階 0 で測る。** 黙った切り替えを止めるため `*_METAL_STRICT=1` で動かし、
解析のキャッシュ (`cores/bokeh_character` が一時フォルダに残すもの) は実行ごとに空の場所を使う。そのうえで、

1. `--write` のあと、別プロセスで `--check` を 3 回。
2. ソースを変えずに `pixi run install-effect-backends` をしたあと、`--check` を 1 回 (段階 1 の A1 で `.so` を入れ直すため)。

全ケースが一致すれば、段階 1 の条件は「削除した 2 ケース以外はビット一致」とする。
揺れるケースが見つかったら、そのケース名と揺れの大きさを報告し、扱い (参照実装に固定するか、実測の揺れを上限にした許容差にするか) をうにさんに確認する。
揺れないケースはビット一致のままにする。

**上書きの歯止め。** `--write` は、基準が既にあれば `--force` なしで止まる。段階 1 の途中で基準を書き直さない。

### 3.4 文書の修正

- `README.md:250`・`README_JA.md:249` の `Shade Wave 2.131.0` を、`define.py` を見る書き方に直す (数字を書かない)。
- テストの実行方法 (`README.md:96,241`、`README_JA.md:96,240` の 2 か所ずつ) を `pixi run test-fast`・`pixi run test-full` に直す。
- `STATUS.md` の版の表 (アプリ 3.24.1、libraw_enhanced 0.14.5) と「0.16.0 以上が必要」を実際の値に直す。
  必要な最低版は `cores/decode_profile.py` の `MIN_LIBRAW_ENHANCED` を見るよう書く。

## 4. 段階 1：削除

### 4.1 A1 Subpixel shift

根拠 (実測)：出力は 3×3 のぼかし (1-2-1) と差 1.2e-7 で一致。周期 2 px の模様は 0%、4 px は 50% しか残らない。

| 場所 | 内容 |
| --- | --- |
| `effects.py` | `SubpixelShiftEffect`、`create_effects()` の `lv0['subpixel_shift']`、`subpixel_shift_adapter` の import |
| `main.kv` | Details の「Subpixel shift」の行 (`switch_subpixel_shift`)、`switch_details` の 3 つの一覧 (2148〜2150 行) から `'subpixel_shift'` |
| `widgets/switch_reset_map.py` | `switch_details` の一覧から `"subpixel_shift"` |
| `effect_backends/` | `subpixel_shift_adapter.py`・`_reference.py`・`_capi.h`・`_cpu.c`・`_pybind.cpp`、`setup.py` の拡張の定義、`__init__.py` の一覧 |
| `tests/` | `test_subpixel_shift_backend.py` を削除。`test_effect_param_bindings.py` の該当 1 組を削除。`test_async_inpaint_flow.py` の `SubpixelShiftEffect` (クラス名の文字列) を `BokehRefineEffect` に置き換える |
| `docs/` | `environment-variables.md` の `PLATYPUS_SUBPIXEL_SHIFT_*` 2 行、`current-code-design.md`・`effect-backends-design.md` の該当箇所 |
| `README.md:150`・`README_JA.md:150` | 機能一覧の「subpixel shift」「サブピクセルシフト」 |

削除の直後に `pixi run install-effect-backends` を 1 回行う (環境の変更ではなく再ビルド)。
残る古い部品 `effect_backends/_subpixel_shift_cpu.cpython-311-darwin.so` (git 管理外) は、実装者がゴミ箱へ移す (`mv <ファイル> ~/.Trash/`)。
`.so` を入れ直すと環境の指紋が変わるので、このあとの full は全件の実行になる。
Lens Modifier の「Subpixel」チェックボックス (`checkbox_subpixel_distortion`) は別の機能なので触らない。

### 4.2 A2 Exposure fusion

根拠 (実測)：出力は入力と ±3% で同じ明るさ。0〜4.0 の 4096 段が 686 段に、暗部 (1e-4〜0.02) は 26 段に減り、4.0 超は切り捨て。

| 場所 | 内容 |
| --- | --- |
| `cores/exposure_fusion_debevec.py` | ファイルごと |
| `effects.py` | `ExposureFusionDebevecEffect`、`lv0['exposure_fusion_debevec']`、import |
| `main.kv` | Details の「Exposure fusion」の行、`switch_details` の 3 つの一覧 |
| `widgets/switch_reset_map.py` | `switch_details` の一覧 |
| `tests/test_async_inpaint_flow.py` | `ExposureFusionDebevecEffect` (クラス名の文字列) を `PSFRestorationEffect` に置き換える |
| `docs/current-code-design.md` | 該当箇所 |

**計測スクリプト。** `scripts/feature_triage/` は今は未追跡。削除の根拠を残すため、**先にコミットする。**
そのうえで A1・A2 の削除と同時に、`measure_subpixel_fusion.py` (全体がこの 2 機能の計測) をファイルごと削除し、
`measure_sharpen_bands.py` の Exposure fusion を呼ぶ部分 (import と最初の計測) を削り、
`scripts/feature_triage/README.md` の該当行を「削除済み。結果は `status/機能の取捨選択.md`」に置き換える。

**消し残しの検出。** `main.kv` の一覧や `switch_reset_map.py` に名前が残ると、Details の見出しを押したときや
プリセット保存のときに初めて KeyError になる。これを実行前に見つけるテストを 1 本足す：
「`main.kv` の `switch_details` の 3 つの一覧と、`switch_reset_map` の全部の名前が、`create_effects()` の該当する層の鍵に含まれる」。

### 4.3 A9 色名解釈の言語モデル

現状：カラーピッカーをダブルクリックして色を言葉で入力すると、`cores/color_resolver.resolve_color` が
「割合つきの混色 → 複数色の混色 → 辞書の最長一致 → webcolors の英語名 → 言語モデル (Qwen2.5 1.5B)」の順に試す。
言語モデルのために `setup.sh` が 1.1 GB の GGUF を取得し、`requirements.txt` に llama-cpp-python がある。
配布用アプリは `checkpoints/` を丸ごと同梱するので GGUF も入る。`THIRD_PARTY_NOTICES.md` にこのモデルと llama-cpp の記載は無い。
GGUF が無い環境では、今でも例外が握られて色は変わらない。

変更：

1. `cores/color_resolver.py` から次を削除する：`from llama_cpp import Llama`、`import atexit`、`from functools import lru_cache`、
   `GGUF_PATH`・`N_CTX`・`N_THREADS`・`DEBUG_LLM`、`_llm`・`_get_llm`・`atexit.register(...)`、`_LLM_SYSTEM`・`_LLM_FEWSHOT`、
   `_clean_llm`・`_extract_color_from_llm`・`_semantic_neutral`・`_llm_fallback`、`if __name__ == "__main__":` 以下 (戻り値が必ず色である前提で書かれている)。
   `os`・`re`・`json`・`colorsys`・`webcolors` は使い続けるので残す。
2. `resolve_color` の最後の `return _llm_fallback(norm)` を `return None` にする。
3. `widgets/color_picker.py`：`rgb is None` のとき、メインスレッドで知らせる。
   `KVClock.schedule_once(lambda dt: device.alert("No matching color name was found.", title="Enter Color"), 0)`。
   `resolve_color` はワーカースレッドで呼ばれ、`alert` はメインスレッドでしか呼べないため、必ず `schedule_once` を通す。
   例外のとき (辞書ファイルの読み込み失敗など) は今までどおりログだけにする。スレッドは残し、「LLM で重くなる」というコメントを直す。
4. `setup.sh` から GGUF のダウンロード (384〜386 行) を削除する。
5. `tests/test_color_resolver.py` を足す (今はテストが 1 つも無い)。
   - **変更前のコードで**次の入力の結果を記録し、変更後も同じ値になることを確かめる (辞書までで決まる入力。言語モデルには届かない)：
     `桜色`、`小豆色`、`翡翠色`、`マリンブルー`、`とても明るいオレンジ`、`やや暗いグレイッシュな青`、`くすんだグレー`、
     `青10%、赤20%、緑30%を混ぜた色`、`抹茶と桜色の中間`。
     この 9 個が今のコードで言語モデルを呼ばないこと、`zzqx` だけが言語モデルまで届くことは 2027-01-01 に実行して確認済み。
     英語の混色 (`red and blue mix` が青になるなど) は辞書側の既存の挙動で、今回は変えず、テストにも固定しない。
   - 辞書のどの鍵も含まない入力 (`zzqx`。テストの中で「どの鍵も含まない」ことも確かめる) が `None` になる。
   - `mock.patch.dict(sys.modules, {"llama_cpp": None})` の下で `cores.color_resolver` を import できる。
6. 既存の `checkpoints/qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.1 GB) は、実装者がゴミ箱へ移す (うにさんの確認後、§7 の 1)。

**環境の変更 (うにさんの指示が要る)。** `requirements.txt` から `llama-cpp-python` を外し、現在の環境からもアンインストールする。
指示が出るまでは、コードが import しなくなるだけで、パッケージは環境に残る (動作に影響は無い)。

採らなかった案：

- **見つからないときに `_semantic_neutral` (暖・寒・明・暗の語から作る中立色) を返す。** 入力と関係の薄い色が黙って入り、間違いに気づけない。
- **言語モデルを任意の部品として残す。** 用途はカラーピッカーの色名だけで、1.1 GB の取得・同梱・ライセンス表記の手間に見合わない。

### 4.4 保存済みの編集・プリセット

削除した 2 つの鍵 (`subpixel_shift`・`exposure_fusion_debevec`) を `params.py` の 1 か所に定義し、次の 2 か所で取り除く。

- `params.deserialize`：`.pmck` の `primary_param` から除く (`pp.pop("rating", None)` と同じ場所)。
- `utils/preset_utils._strip_unwanted`：プリセットの読み込み・保存・設定の貼り付けが全部ここを通る。
  「Details」を選んで保存したプリセットには、この 2 つの鍵が値 False でも入っている。

取り除く理由：鍵が残ると「編集が空か」の判定 (`params.is_empty_param`) が偽のままになり、編集を全部戻しても `.pmck` が消えなくなる。

影響：

- この 2 つを有効にして保存した写真は、開くと見た目が変わる。Subpixel shift は弱いぼかしが消え、Exposure fusion は階調の段が消える。
  読み替えは入れない (同じ結果になる別の機能が無く、どちらも劣化を取り除く方向の変化)。
- **この 2 つだけを有効にしていた写真は、次の保存で `.pmck` が削除される** (編集が空になるため)。
- 鍵を除くと、使っていた写真を後から特定できなくなる。先に数えたい場合は、`.pmck` を読むだけのスクリプトで数えられる (§7 の 3)。
- マスクの層の設定 (`effects_param`) にこの鍵が入ることがあるかは未確認。lv0 の機能なので入っても絵には効かない。
  実装時に 1 度確かめ、入るなら同じ定義を使って除く。
- 同梱のプリセットは 1 件 (Old Master) で、この 2 つを含まない。ユーザーが保存したプリセット (リポジトリ外) は見ていない。履歴は保存されない。

テスト：`tests/test_params_msgpack_safe.py` に「2 つの鍵を含む保存データを `deserialize` すると、鍵が無くなっている」を 1 件、
プリセット側に同じ確認を 1 件足す。

### 4.5 版と記録

- `define.py` の `VERSION` を 3.26.0 にする (機能の削除 = 仕様の変更なのでマイナーを上げる)。
- `STATUS.md` と `status/機能の取捨選択.md` に、削除した機能・見た目が変わる条件・検証の結果を書く。
- `THIRD_PARTY_NOTICES.md`・`APP_NOTICES.md` は、言語モデルの記載が元から無いので変更なし。

## 5. 検証と合格条件

| 対象 | 確認 | 合格条件 |
| --- | --- | --- |
| 段階 0 | `pixi run test-full` を 2 回続けて実行 | 2 回目は、合格して skip の無いファイルがすべて再利用になる |
| 段階 0 | `cores/color_data.json` を 1 文字変えて full | 全体の鍵が変わり、全ファイルが実行される (再利用されない側の確認)。確認後に元へ戻す |
| 段階 0 | `cores/flare_removal.py` にコメントを 1 行足して fast | `flare_removal` に依存するテストだけが選ばれる。本数を記録する |
| 段階 0 | `effects.py` にコメントを 1 行足して fast | `effects` に依存するテストが選ばれる。本数と所要時間を記録し、fast が数分に収まるかを報告する |
| 段階 0 | §3.3 の安定性の計測 | 全ケース一致。揺れるケースがあれば報告して確認を取る |
| 段階 1 | `effect-baseline --check` | 削除した 2 ケース以外はビット一致 (揺れるケースは §3.3 で決めた扱い) |
| 段階 1 | `pixi run test-full` | 失敗と skip のテスト ID の集合が、`.test_cache/stage0_results.json` から増えていない (削除したテストは除く) |
| 段階 1 | `python -c "import cores.color_resolver"` | llama-cpp が無くても import できる (テストで確認) |

**アプリでの確認 (うにさんが行う項目)。** 実装者は起動して落ちないことまでを確かめ、次はうにさんに依頼する。

- Details に 2 つのスイッチが無い。Details の見出しのスイッチを ON/OFF できる。
- Details を選んで設定のコピー・貼り付け、プリセットの保存、リセットができる。
- カラーピッカーで辞書の色名 (例：桜色) が入り、辞書に無い言葉では通知が出て色が変わらない。

コードの変更は、完了の前に `/ponytail-review` にかける。実装のあと `/egm:egm-drift-report` で設計書とコードのずれを確かめる。

## 6. 作業の順序と報告点

1. (段階 0) `scripts/run_tests.py`、pixi のタスク、`tests/test_tiers.json`、`.gitignore`。
2. (段階 0) 最初の full。所要時間を記録し、失敗を分類する。**ここで 1 回報告する** (上限にかかった 3 ファイルの名前、fast の見込み時間が分かる)。
3. (段階 0) §3.2 の 3 ファイルを直す。`newtests/` を `tests/` へ移す。
4. (段階 0) `scripts/effect_baseline.py` を作り、安定性を測り、基準を書く。文書を直す (§3.4)。
   **ここで報告して止まる。** うにさんが失敗の表と安定性の結果を確認する。
5. (段階 1) `scripts/feature_triage/` をコミット。A1 → 再ビルド → A2 → A9 の順に、1 件ごとに `effect-baseline --check` と `test-fast`、1 件ごとにコミット。
6. (段階 1) §4.4 の鍵の除去、版、status。`test-full`、レビュー、アプリでの確認の依頼。

役割分担 (`~/.claude/CLAUDE.md` の Model roles)：スクリプトと削除の実装は Sonnet、レビューは Opus、`test-full` の実行と結果集めは Haiku。

規模の目安：段階 1 で消えるのは約 900 行、段階 0 で増えるのは 600〜800 行の見込み (どちらも概算)。

## 7. うにさんに確認したいこと

**回答 (2027-01-01)：1 は「良い」、2 は「良い」、3 は「該当写真がない」(この Mac の編集ファイル 5 個に該当なし。集計は `status/機能の取捨選択.md`)。**
ゴミ箱へ移す前には、対象の一覧を見せてから行う。

1. **A9 の環境変更。** `llama-cpp-python` を `requirements.txt` と今の環境から外してよいか。GGUF (1.1 GB) をゴミ箱へ移してよいか。
2. **辞書に無い色名。** 色を変えずに「No matching color name was found.」と知らせる、でよいか
   (今は、GGUF があれば言語モデルが何かしらの色を返し、無ければ何も起きない)。
3. **見た目が変わる写真。** Subpixel shift か Exposure fusion を有効にした写真は、開くと見た目が変わる (読み替えなし)。
   この 2 つだけを有効にしていた写真は、次の保存で編集ファイルが消える。これでよいか。先に該当する写真を数えるか
   (写真の入った外部ドライブをつないで、読むだけのスクリプトを走らせる)。

## 8. 未確認の点

- テストごとの所要時間と、fast が「数分」に収まるか。最初の full と §5 の計測で分かる。
- 時間の上限にかかった 3 ファイルの名前、失敗 7 件のテスト名。
- `export_pipeline` がスタブだけで通るか。Metal の結果が同じ Mac で毎回同じビットになるか。どちらも段階 0 で実行して確かめる。
- マスクの層の設定に、削除する 2 つの鍵が入ることがあるか。
- `.pmck` とユーザーのプリセットのうち、この 2 つの機能を使っているものの数。

## 9. レビューの指摘の採否

採用したもの (番号はレビュー報告の指摘番号)：

| 指摘 | 反映した内容 |
| --- | --- |
| 1 キャッシュの鍵が変更を見逃す | full は全体の鍵 1 本にし、ファイル別の依存は fast の選択にだけ使う。指紋に全パッケージの版、`external/` の状態、環境変数、ランナー自身を足した |
| 2 skip と 0 件実行が合格になる | 実行数と失敗・skip のテスト ID を記録。0 件は不合格。skip を含む結果は再利用しない。段階 1 の条件をテスト ID の集合の比較にした |
| 3 fast の選び方 | git の差分をやめ、ファイル別の鍵の変化で選ぶ。60 秒での除外をやめた |
| 4 ビット一致の前提 | 段階 0 で安定性を測る。経路の記録、`--force` なしの上書き禁止、Cross Filter の Random を 0 に |
| 5 lv0 の通し方 | `export_pipeline` を通す形に変更 |
| 6 通知のスレッド | メインスレッドへの `schedule_once` と、確定の文言を明記 |
| 7 効いていないケース | 除外の表を追加。`--write` が「何も動かさないケース」との違いを確かめる。容量の上限を削除 |
| 8 鍵の除去の範囲 | プリセットの経路を追加。理由と、編集ファイルが消える副作用を明記 |
| 9 消し残し | 一覧の名前を確かめるテストと、アプリでの確認項目を追加 |
| 10 直らないファイル | `setUpClass` での skip、`test_capture_sharpening.py` の追加、報告点の追加 |
| 11・12・13・15 | 削除リストの残り物、README、置き換え先のクラス名、計測スクリプトのコミット、ランナーの細部、事実の訂正 |
| 14 過剰な部分 | ファイルごとの上限、手書きの `nocache`、容量の上限、基準の置き場所の質問を削除 |

採らなかったもの：

- **削除した鍵を保存データから除かない** (レビュアーの 1 人の案。使っていた写真を後から特定できるように)。
  鍵が残ると編集の空判定が偽のままになるため、除く。特定したい場合は、除く前に数える手順で補う (§7 の 3)。
- **ランナーが `PLATYPUS_`・`SHADEWAVE_` の環境変数を消して子を起動する。** `SHADEWAVE_PHOTO_ROOT` など、テストが必要とする変数まで消える。
  値を指紋に入れて、違う設定の結果を再利用しない形にした。
- **全エフェクトのケースの設定を設計書の表に書く。** 設定はスクリプト内の表で持ち、設計書には選び方と除外を書く。
  効いていないケースは `--write` が機械的に見つける。
- **実写の入力をやめる** (合成 1 枚で足りるという指摘)。絵柄から推定する処理の確認と、段階 2 以降でも使うために残す。
