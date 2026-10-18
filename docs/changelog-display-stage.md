# 表示後段（パイプライン完了後〜blit）の高速化 変更履歴

## 3.3.1（未コミット）

スライダードラッグ中、apply スレッドが「パイプライン → 表示後段 → ヒストグラム」を直列に処理しており、
表示後段とヒストグラムだけで 1 フレーム約 43ms かかっていた（1 フレーム約 70ms の主因）。
表示精度（float32 テクスチャ・カラーマネジメント）は一切落としていない。確定後（リリース後）の表示画像と
ヒストグラムは旧処理とビット単位で一致する（テストで旧アルゴリズムの逐語コピーと比較）。

### v3.3.0（プレビューゲート）との区別

- v3.3.0（プレビューゲート / half-res governor / INTER_LINEAR）とは別コミットにしてある。
  - 3.3.1 だけを戻す: このコミットを `git revert` する。
- 3.3.1 で触ったファイル:
  - 新規: `preview_display_post.py`, `tests/test_preview_display_post_flow.py`, `docs/changelog-display-stage.md`
  - 3.3.1 のみ: `cores/core.py`, `tests/test_geometry_history_crop_mode_flow.py`
  - v3.3.0 と同居: `main.py`（`import preview_display_post`、`blit_image` の blit_buffer とタイミングログ、`draw_image_core` の表示後段とヒストグラム部分のみ）、
    `docs/environment-variables.md`（2 行追加）、`define.py`（VERSION 3.3.0 → 3.3.1）

### 測定条件

1500×1500 float32（プレビューテクスチャの想定サイズ）、8 コア Mac、合成画像、中央値。
単体ベンチでの値で、**実機でのドラッグ fps は未測定**（下の「実機での確認方法」参照）。

| 段 | 変更前 | 変更後 |
| --- | --- | --- |
| zero-wrap（表示用） | 13.0ms | ほぼ 0ms（境界のスライス代入） |
| clip | 7.8ms | 3.2ms |
| ヒストグラム（zero-wrap 再計算 + 間引き + calcHist） | 約 22ms | 確定時 約 8ms / ドラッグ中 約 2.5ms |
| **表示後段 + ヒストグラム 合計** | **42.8ms** | **確定時 14.5ms / ドラッグ中 6.2ms** |
| blit 用 `tobytes()` コピー（メインスレッド） | 2.1ms | 0ms |
| 色変換 `display_color_transform`（変更なし） | 18〜20ms | 18〜20ms |

推定: ドラッグ中 1 フレーム ≒ パイプライン 15〜21ms + 色変換 約 20ms + 後段 約 6ms ≒ 40〜47ms（変更前 約 70ms）。

### 変更内容

#### 1. zero-wrap を高速化し、表示とヒストグラムで共有
- ファイル・関数: `cores/core.py` の `zero_wrap_layout()`（新規）, `zero_outside_rect_inplace()`（新規）, `apply_zero_wrap()`（中身を作り直し）
- 何を・なぜ: 旧実装は毎回 画像サイズの `np.ones` マスクを `np.pad` で作って全画素に掛け算していた（13ms）。
  さらに表示用とヒストグラム用で 2 回実行していた。黒塗りする矩形（幾何情報）だけを求める `zero_wrap_layout` に分離し、
  矩形の外側の行・列をスライス代入で 0 にするようにした。`apply_zero_wrap` の戻り値 `(img, zero_count)` は従来どおり。
  Ge タブ（クロップ編集中）の回転 quad マスクは従来どおりマスク乗算。
- 結果の差: 矩形内は完全一致。パッド部分に NaN/Inf があった場合、旧処理は NaN（NaN×0）、新処理は 0 になる。
- 実測: 13.0ms → ほぼ 0ms（表示用）、ヒストグラム側の再計算 約 14ms → 0ms

#### 2. clip を cv2.threshold で実行
- ファイル・関数: `preview_display_post.py` の `clip01()`
- 何を・なぜ: `np.clip` が遅い（7.8ms）。`cv2.threshold` の TRUNC（上限 1）と TOZERO（下限 0）を 2 段にした。
  float32 のまま処理し、有限値では `np.clip` とビット一致。NaN は 0 になる（旧処理では NaN のまま）。
  float32・C 連続以外の入力は `np.clip` にフォールバックする。
- 実測: 7.8ms → 3.2ms

#### 3. 表示後段を `prepare_display_frame()` にまとめる
- ファイル・関数: `preview_display_post.py` の `prepare_display_frame()`、`main.py` の `draw_image_core`（表示後段とヒストグラムの部分）
- 何を・なぜ: out-of-range 表示 → zero-wrap → clip（表示用）と、zero-wrap → 間引き（ヒストグラム用）を 1 か所で計算する。
  ヒストグラム用は間引いた後の小さい配列にだけ zero-wrap をかける。順序（out-of-range 表示の後に zero-wrap）は旧処理と同じなので、
  パッド部分が青く塗られることはない。ヒストグラムの計算は従来どおり blit を投げた後に行う。

#### 4. ドラッグ中だけヒストグラムを粗く間引く
- ファイル・関数: `preview_display_post.py` の `HISTOGRAM_DRAG_DECIMATION = 4`, `histogram_decimation()`
- 何を・なぜ: drag_quality フレーム（lv0〜2 スライダーのドラッグ中）だけ、間引きを 2 から 4 にする（各軸。画素数は 1/16）。
  ドラッグ中もヒストグラムは毎フレーム更新される。drag_quality フレームはリリース時に必ずフル解像度で描き直されるため、
  確定後のヒストグラムは従来（間引き 2）と同一。
- 実測: ヒストグラム 約 8ms → 約 2.5ms（ドラッグ中のみ）

#### 5. float テクスチャへの blit で `tobytes()` のコピーをやめる
- ファイル・関数: `main.py` の `blit_image`（float 経路のみ。dither / downscale の ubyte 経路は変更なし）
- 何を・なぜ: Kivy 2.3 の `blit_buffer` は 1 次元・C 連続・書き込み可能なバッファをそのまま受け取れる。
  `img.reshape(-1)` を渡してメインスレッドのコピーを省いた。条件を満たさない配列は `np.ascontiguousarray` で作り直す。
  テクスチャは float のまま。
- 実測: 2.1ms → 0ms

#### 6. 計測ログ
- ファイル・関数: `main.py` の `draw_image_core`, `blit_image`、`preview_display_post.display_post_timing_enabled()`
- `PLATYPUS_DISPLAY_POST_TIMING=1` で 1 フレームごとに次のログを出す。
  - `[DISPLAY_POST]`: color_ms / prepare_ms / hist_ms / post_total_ms
  - `[DISPLAY_BLIT]`: blit_ms / resize_ms / overlay_ms / pixel_ms / total_ms

### 戻し方

- 環境変数 `PLATYPUS_DISPLAY_POST_FAST=0`: 変更 1〜4 を旧処理に戻す（mask 乗算の zero-wrap 2 回 + `np.clip`、ドラッグ中も間引き 2）。
  `apply_zero_wrap` 自体は新実装のままだが、結果は旧実装と同じ。
- 変更 5（blit）と変更 6（ログ）にはキルスイッチがない。完全に戻すには 3.3.1 のコミットを `git revert` する。

### テスト

- `tests/test_preview_display_post_flow.py`（新規 8 件）: 旧アルゴリズムの逐語コピーと `assert_array_equal` で比較し、
  一致すれば OK、ずれれば NG。対象は次のとおり。
  - レターボックス × 間引き 1〜4 × out-of-range 表示の ON/OFF
  - 間引き幅で割り切れない奇数サイズ
  - クロップ編集中（quad あり / なし）
  - 入力画像が書き換えられないこと
  - clip01（HDR 値・負値・非連続・float64）
  - キルスイッチ OFF で旧処理と一致すること
  - `apply_zero_wrap` 単体
- 既存テストの修正: `tests/test_geometry_history_crop_mode_flow.py` の
  `test_zero_wrap_uses_runtime_crop_editing_not_param_crop_enable`。
  ソース検査していた文字列が `zero_wrap_layout` に移ったため、検査対象に `zero_wrap_layout` を加えた（判定内容は同じ）。
- 全体: 1115 tests, errors=22（ベースライン 1107 tests / errors=22 に新規 8 件を足した数。エラーは既存のもので、
  edge_refine / geometry_deferred_cache / hls_pipeline_channel_guard / geometry_editor_resize_view_reset_flow）。

### 実機での確認方法（未実施）

```bash
PLATYPUS_DISPLAY_POST_TIMING=1 PLATYPUS_PIPELINE_TIMING=1 PLATYPUS_DEBUG_PREVIEW_GATE=1 pixi run python main.py
```
スライダーをドラッグし、ログの `[DISPLAY_POST]` / `[DISPLAY_BLIT]` と、フレーム間隔が 70ms より明確に短いかを確認する。

### 今回やらなかったこと（候補）

- `blit_image` の `resize()` / `refresh_mask2_overlay()` をテクスチャサイズが変わらないときにスキップする:
  実機で `[DISPLAY_BLIT]` の resize_ms / overlay_ms を測ってから判断する。スキップ条件を誤るとズームやマスク表示がずれる恐れがある。
- 色変換（18〜20ms）の GPU 化、または色変換・clip・zero-wrap を 1 パスにまとめたネイティブカーネル。
