# 機能の取捨選択 段階 2 設計書

作成：2027-01-02。状態：**実施済み (2027-01-02、3.28.0)。**

うにさんの回答 (0:00)：「1.良いです。互換性は無視して良いです。2.残します。3.移してください。」
これを受けて、次を省いた：§3.1 の読み替え (Opponent Contrast の値は捨てる)、マスクの層と一括貼り付けの処理、RAW での残差の計測。
`REMOVED_PARAM_KEYS` に鍵を足すだけにした。§3.5 は、消す設定を含まないケースに直すだけで済み、`--removed-case` は作らなかった。

- 計画書：https://claude.ai/artifact/KcA85uV9rUEGnoh5qBpvXq (提案の番号 A3 などはこの計画書のもの)
- 前段：`docs/feature-triage-stage0-1-design.md` (実施済み)。経過：`status/機能の取捨選択.md`
- 対象の版：3.27.1。完了でマイナーを 1 つ上げる (番号は着手時に `define.py` を見て決める)。

## 1. 目的と範囲

うにさんが「採用」にした、重複するスライダーの削除 3 件。

| 番号 | 削除するもの | 代わりに使うもの | 保存済みの編集 |
| --- | --- | --- | --- |
| A3 | Global Color の Opponent Contrast | Separation | Separation へ読み替える (§3.1) |
| A6 | Level (Black Level・Mid Level・White Level) | Tone の Black・Midtone・White、Tone Curves | 値を捨てる |
| A7 | Lens Simulator の Coating・Coating mix・Light (flare) | Lens Character の Glare・Rendering・Density | 値を捨てる |

範囲外：

- A4 Separation と A5 Micro Contrast (要相談)、A8 Face (未定)。**この設計は Separation を残す前提で書く** (理由は §2)。
- `core.apply_level_adjustment` の削除。Glow が内部で使う。
- Lens Simulator のほかの項目 (収差、ボケ、光条、Lensblur)。

## 2. 根拠

**A3。** Opponent Contrast と Separation は、どちらも「輝度を保ったまま、色の差を、画素ごとに決まる倍率で広げる」処理で、倍率の上限 (Opponent 1.26 倍、Separation 1.70 倍) と、
暗部・高彩度で弱める範囲と、処理の順番が違う。両方使うと倍率は掛け算になる。Separation の 0.37 倍 (= 0.26 / 0.70) で置き換えると、JPEG 5 枚での残差は次のとおり。

| 元の設定 | 置き換え | 残差 |
| --- | --- | --- |
| Opponent 100 / 50 / 10 | Separation 37 / 18.5 / 3.7 | 1.6〜1.8% |
| Separation 6 + Opponent 6、12 + 10 (Auto ボタンが入れる程度の値) | 8.2、15.7 | 1.2%、1.9% |
| Separation 50 + Opponent 50 | 68.5 | 8.1% |
| Separation 77 + Opponent 30 | 88.1 | 5.7% |
| Separation 80 + Opponent 100 | 100 (上限) | 25.8% |

残差は「二つの結果の差 ÷ 元の設定が画像に与えた変化」。計画書の「Separation 35 で 5.6%」は 5 刻みで探した値で、37 にすると 1.6% まで下がる。計測は `~/Prototype/ShadeWave/triage-stage2/opp_fit.py`。

**A6。** Mid Level を動かすと、明るさ 1.0 で傾きが折れる (Mid 64 で 0.55 から 1.0、Mid 200 で 5.96 から 1.0)。RGB の各チャンネルに別々に掛かるので色も変わる。

**A7。** プリセットの色の行列と係数は手で置いた値で、測定や出典の記載が無い。後から作った Lens Character が、同じ役割 (フレア、微コントラスト、彩度) を露出に依存しない式で持つ。

**Separation を残す前提にする理由。** Separation 100 と Saturation +70 は見た目がほぼ同じだが (比較画像 `a4_compare.png`)、Separation は暗部の彩度を上げない。
暗い緑や影で差が見える。うにさんの編集 5 個中 3 個で大きな値 (51・65・77) で使われてもいる。

**使用状況。** この Mac の編集ファイル 5 個に、3 機能の設定は 1 つも無い。外付けドライブの写真は未確認。

## 3. 変更

### 3.1 保存済みの編集・プリセット

`params.py` の `REMOVED_PARAM_KEYS` に次を足す。

```text
opponent_contrast
switch_level, black_level, mid_level, white_level
coating_preset, coating_strength, coating_light
```

鍵を除く処理を 1 つの関数にまとめ、次の 4 か所で使う。

```python
def drop_removed_features(pp):
    """削除した機能の設定を除いたコピー。Opponent Contrast は、同じ働きの Separation へ足す。"""
    opponent = pp.get("opponent_contrast") or 0
    out = {k: v for k, v in pp.items() if k not in REMOVED_PARAM_KEYS}
    if opponent > 0:
        out["color_separation"] = min(100.0, (pp.get("color_separation") or 0) + 0.37 * opponent)
    return out
```

| 場所 | 対象 |
| --- | --- |
| `params.deserialize` の `primary_param` | 写真全体の編集 |
| `params.deserialize` の `mask2` | マスクの層の `effects_param`。3 機能はどれも lv2 なので、**マスクの中でも絵に効く** (段階 1 の 2 機能は lv0 で効かなかった) |
| `utils/preset_utils._strip_unwanted` | プリセットの読み・書き、設定の貼り付け |
| `utils/preset_utils.apply_partial_to_pmck_file` | 開いていない写真への一括貼り付け。**貼り付け先**の `primary_param` を、貼る前に通す。通さないと、貼り付け先に残った Opponent が、次に開いたとき貼った Separation へ足される |

マスクの木を辿る処理は `cores/curve_migration._migrate_mask2_tree` に既にある。これを、`effects_param` に掛ける関数を受け取る
`map_mask2_effects_params(mask_list, fn)` に変え、カーブの移行と両方で使う。`migrate_serialized` は新しい版のデータを素通りさせるので、
読み替えはその中ではなく `params.deserialize` の直後の段で行う。

```python
if ser.get("mask2") is not None:
    ser = {**ser, "mask2": curve_migration.map_mask2_effects_params(ser["mask2"], drop_removed_features)}
```

見た目が変わる写真：

- Level か Coating を使って保存したもの。
- Separation と Opponent Contrast の**両方を強く**使ったもの (50 と 50 で残差 8%、80 と 100 で 26%)。Opponent だけなら 2% 未満でほぼ同じ。

### 3.2 A3 Opponent Contrast

| 場所 | 内容 |
| --- | --- |
| `effects.py` | `ColorSeparationEffect` の binding と引数 |
| `main.kv` | `slider_opponent_contrast` のスライダー |
| `auto_adjust.py` | 既定値の表 (31 行)・計算 (244 行)・出力 (267 行) から消し、`color_separation = 丸めた今の値 + 0.37 × 丸めた旧 Opponent` とする (丸め直さない。最大 15.7)。Auto の結果の見た目を保つため。出力に古い鍵が残ると、保存後に Separation へもう一度足される |
| `effect_backends/color_separation_*` | 参照実装・アダプター・C・Metal・capi・pybind の引数と処理 |
| `tests/test_color_separation_effect.py` | 専用の 2 件を削除。ほかの件からは引数だけを外す |
| `tests/test_exposure_color_stability.py` | 位置引数の組 6 か所 (127・144・162・175・185・196 行) の末尾の値と、126 行のコメントを外す。名前が出ないので検索では見つからない |
| `scripts/feature_triage/` | `measure_saturation_family.py` と `fit_saturation_family.py` の該当行 |

### 3.3 A6 Level

| 場所 | 内容 |
| --- | --- |
| `effects.py` | `LevelEffect`、`lv2['level']` |
| `main.kv` | `switch_level` の見出しと 3 本のスライダー |
| `widgets/switch_reset_map.py:20`、`widgets/effect_selector.py:37,121` | `switch_level`。両方の一致を確かめる assert があるので、同じコミットで直す。設定に保存された古い名前は無視される |
| `pipeline.py` | デバッグ表示用の一覧の `"level"` |
| `tests/` | `test_effect_param_bindings.py` の該当 1 組、`test_contrast_log.py:258` と `test_tone_ev_bands.py:384` (`lv[2]["level"]` を、同じく後段にある `lv[2]["curves"]` に替える) |
| `docs/current-code-design.md`、`README.md`、`README_JA.md` | 機能一覧の Level / レベル |

### 3.4 A7 Coating

| 場所 | 内容 |
| --- | --- |
| `effects.py` | `LensSimulatorEffect` の binding 3 つ、`_coating_label_to_key`、`make_diff` の該当部分、import |
| `main.py` | `coating_adapter` の import、`_set_lens_presets` とその呼び出し、コメント |
| `main.kv` | Coating の選択欄と、Coating mix・Light (flare) のスライダー |
| `effect_backends/` | `coating_adapter.py`・`coating_reference.py`・`coating_metal.mm`、`setup.py` の拡張の定義 |
| `tests/` | `test_coating_backend.py` を削除。`test_effect_param_bindings.py` の該当 3 鍵 |
| `docs/environment-variables.md`、`tests/test_environment_variables_doc.py` | `PLATYPUS_COATING_*` |
| `scripts/generate_opf_presets.py`、`effect_backends/opf_*.py` | 「coating_reference と同じ慣習」というコメントを、式の説明だけに直す (Optical Preset Filter の coating は別物なので残す) |

### 3.5 エフェクトの基準

`scripts/effect_baseline.py` のケースを先に分け、そのあとで基準を作り直す。

- `color_separation`：`opponent_contrast` を外す。別に `opponent_contrast` だけのケースを足す。
- `lens_simulator_coating_ca`：`lateral_ca` だけのケースと、`coating_preset` だけのケースに分ける。
- `level`：そのまま (削除で無くなる)。

`--removed` はエフェクトの鍵で指定する仕組みなので、エフェクトを残して一部だけを消す 2 ケースには使えない。
ケース名で指定する `--removed-case` を足す (実行するケースから外し、予定した削除として数え、部品の差も許す)。
3 ケースは最後まで表に残し、指定を積み重ねる。

| 段 | 指定 |
| --- | --- |
| A6 のあと | `--removed level` |
| A7 のあと | 上 + `--removed-case lens_simulator_coating` |
| A3 のあと | 上 + `--removed-case opponent_contrast` |

最後にこの 3 ケースを表から消し、基準を作り直す。

### 3.6 ネイティブ部品

`_color_separation_cpu`・`_color_separation_metal` から、最後の引数 `opponent_contrast` が無くなる。この引数は既定値 0 を持つので、
**新しい Python は古い部品のままで動く。** 壊れるのは「古い Python と新しい部品」だけなので、次の順にする。

1. Python とテストを先に変え、古い部品のままで `--check`。
2. 写しのフォルダで作り直す。`git archive` で写し、`.pixi/opencv-install` へのリンクと基準のフォルダのコピーを置き、
   `CC=/usr/bin/clang CXX=/usr/bin/clang++ CONDA_PREFIX=<共有の環境> python setup.py build_ext --inplace` (段階 1 で成功した手順)。写しで `--check`。
   `pixi run install-effect-backends` は使わない (編集可能インストールの参照先が写しに変わるおそれがある)。
3. 新しい 2 個を `mv` で共有フォルダへ置き、もう一度 `--check`。古い Python で動いている別の作業があれば、終わるのを待つ。
4. 不要になる `_coating_metal.cpython-311-darwin.so` は、うにさんの承認後にゴミ箱へ移す。

## 4. 検証と合格条件

| 確認 | 合格条件 |
| --- | --- |
| `effect-baseline --check` | 削除した 3 ケース以外はビット一致 |
| 読み替えのテスト (`tests/test_params_msgpack_safe.py` に足す) | 写真全体・マスクの層・プリセットで、古い鍵が消え、Separation が `元 + 0.37 × Opponent` (上限 100) になる。2 回読んでも値が増えない。古い `.pmck` へ一括貼り付けして読むと、Separation が貼った値のまま |
| `tests/test_switch_effect_names.py` | 画面の一覧に古い名前が残っていない |
| Auto ボタンの計算 (`auto_adjust`) | 実写 3 枚で、**着手前に保存した** Auto の出力との残差が 3% 未満。Auto の結果に削除した鍵が無い |
| `pixi run test-full` 1 回 | 着手前の結果から、新しい失敗が増えていない |
| アプリ (うにさん) | Level と Coating が画面に無い。Auto ボタン、Global Color、Lens Simulator の残りが動く |

## 5. 作業の順序

1. コーディネーターへ知らせる (`params.py`、`docs/environment-variables.md`、`.so`)。並行作業の未コミットの変更と重なる行が無いことを確かめる。
2. 実写 3 枚の Auto の設定と出力を保存する (A3 のあとでは作れない)。RAW での残差もここで 1 枚測る。
3. 基準のケースを分け、`--write --force` → `--check`。
4. A6 → A7 → A3 の順に、1 件ずつ削除、照合、関係するテスト、コミット。部品の差し替えは A3 のときだけ。
5. §3.1 の読み替えは A3 と同じコミットに入れる (A6・A7 の鍵の除去は、それぞれのコミットで足す)。
6. `test-full` を 1 回。版、`STATUS.md`、`status/機能の取捨選択.md` を更新。

実装は Sonnet、レビューは Opus。

## 6. うにさんに確認したいこと

1. **Level か Coating を使った写真と、Separation と Opponent Contrast の両方を強く使った写真は、開くと見た目が変わる。** この Mac には該当する編集が無い。外付けドライブの写真に使っていなければ、このまま進めてよいか。
2. **Separation は残す、でよいか (A4)。** 推奨は残すこと。比較画像を見て決めてほしい。
3. **`_coating_metal.cpython-311-darwin.so` (ビルドで作り直せる部品) を、削除のあとにゴミ箱へ移してよいか。**

## 7. 未確認の点

- RAW での残差。今の値は JPEG 5 枚 (長辺 512 に縮小) のもの。Auto の行は Separation と Opponent だけで測り、Auto が一緒に入れる Color Density などは含まない。§5 の 2 で測る。
