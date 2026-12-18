# PaintedLook画像生成

更新：2026-11-14。状態：油絵の絵画化 (Painterly) は試作継続中、本体未変更。試作 **touch6** までの結果をユーザーが確認した所で区切り。**touch7 は仕様を書いて Sonnet が着手したが、写真の外部ドライブ移動のため途中で止めた (未検証)。**

## 目的とユーザーの合意

- 写真を Monet・Pissarro 寄り (穏やかな色の割れ、細かい筆の重なり) の油絵にする。Van Gogh 寄りではない。
- 判断の基準は実物 (`ShadeWave_proto/oilref/` の Monet 1947.196、Pissarro 2020.113) との見比べ。100%・300%・全体表示 (長辺 2000) の 3 つで見る。ユーザーは目視で採否を決める。
- 嫌われたもの：写真っぽさ、CG っぽさ (浮いたかけら・エアブラシの下地・規則的な縞)、浮き彫りフィルター、切り絵・ステンドグラスの暗い縁線、霞んだ膜、「こすったデジタル絵」、色の濁り、四角い板、丸い筆の端、筆の大きさが均一、全体表示の画像処理感。
- 好評だったもの：broken の soft-L の柔らかさ、下地 (下塗り・布目) が覗く感じ、touch2 以降の 300% の絵の具の質感、touch5 の「茂みは短い筆の色の割れ、水・空は長い束」。
- 下地・キャンバスの質感と紙プリント (PaperPrintEffect) の紙の質感の折り合いは後で検討する宿題 (メモリ painterly-ground-vs-paper-print)。
- 筆とナイフを場所で変える案は、絵画らしさが固まってから。ナイフの参考画像はダウンロードの許可が要る。

## 現在の到達点

1. **方式 (Fable の解析で決定、touch/design.md)**：筆の中身を高さの場から計算するのをやめ、実物 TIFF から切った小片 (細かい明暗 d・色筋 m・ツヤ・縁 nz) を筆ごとに向きを合わせて貼る「見本貼り」。出力 = 色 × exp(細かい明暗) + ツヤ。根拠は 1 mm 未満の明暗が実物の 1/3〜1/12 しか無かったこと (高さの場では 0.1〜0.4 mm の山谷と撮影の光を正しい形で作れない)。
2. **色**：窓ごとのパレット (基準・暖・寒・影・借りた色) から筆ごとに離散的に選ぶ「色の割れ」(broken 系)。色相ずらし 26°、筆の明るさは写真に合わせる。
3. **配置 (touch5 で確立)**：写真の細かさ b (0.4〜2 mm 帯の明暗と色の揺れ、縁・線は coh で弱め、σ4 mm) で、筆の長さ・幅・密度・向き・束・色の決め方を b の連続関数で補間。平らな所は長い束 (流線、縁で止める)、茂みは短い筆。
4. **touch6 (最新)**：筆の大きさの揺らぎ (筆ごと σ_log 0.30/0.35、4% のアクセント、波長 20〜60 mm の場所のリズム、筆圧) と、重なりの弱い陰影 (k_relief 0.05、左上の光、1 超の画素には掛けない)。100% の茂みは手描き感が増した。全体表示は touch5 とほぼ同じ。合格条件 (窓平均 ΔE ≤0.02、5263 は 0.0196 で余裕わずか)、HDR ×1.8 中央値 0.9989、全体表示 10〜20 秒。dskew_y (光の向き) は 4 窓中 1 窓のみ合格。
5. **全体表示の確認 (scale_check/)**：実物も縮小すれば質感はほぼ消える。ただし今の全体表示の描き方 (2.47 px/mm で直接描画、fit_gain 0.6) は細かい明暗が 100% の縮小の 6〜7 割に減り、縁がギザギザの平らな色の板に見える。100% の縮小でも、実物とは「縁のかすれ・筆の中の筋・細長い形」が違う。→ touch7 の仕様。
6. 失敗済みで再び試さないもの：高さの場 + Lambert/Phong (broken〜broken3)、全部の筆を厚く (broken2)、厚い筆の段差の陰影 (broken3)、Lambert を切り丸い山 + ぼかし (broken4)、実物の明暗を筆と無関係に全面へ掛ける (touch v2)、長い束の上に細部の層を後から重ねる (touch4、向きが横に揃い色が埋もれた)。

## 次にやること（先頭未完了を1つだけ）

- [ ] **touch7 を仕上げる (全体表示の描き方 + 筆の縁のかすれ・筋・細長く)。**
  - 仕様：`ShadeWave_proto/touch7_spec.md`。途中のコードが `ShadeWave_proto/touch7/` にある (go7.py、place7.py、stamp7.py ほか。`tmp_reg.py` は一時ファイルらしいので確認してゴミ箱へ)。Sonnet に、途中のコードを仕様と照らして確認させてから続けさせる。
  - 写真は外部ドライブへ移動済み。試作の写真は `ShadeWave_proto/photos/2026-08-04 Minatomirai/_DSF{5248,5252,5263}.JPG` を読む (pt9/ptlib12.py などの PHOTO_DIR は書き換え済み)。
  - 合否：全体表示の縮尺での細かい明暗が 100% の縮小 ±15% かつ実物 (26〜47)、縁のギザギザが無い、touch6 の合格条件を保つ。最終判断は Opus が `fitcheck_x3.jpg` と zoom を 3 倍程度に拡大して自分で見る (Sonnet の目視判定を信じない)。
- [ ] 光の向き (dskew_y) を見本側で直す (上から光の当たった小片だけを使う等)。配置では直らないと分かっている。
- [ ] 気になる跡の確認：touch6 の step_5263_1 中央の記号のような白い跡と、布目の格子が見える四角い面 (見本の小片の中身が原因の疑い)。
- [ ] 他の写真での確認 (b のしきい値は 3 枚だけで決めた。窓の並ぶ建物で b が高く出る)。
- [ ] 製品化の設計案 (Metal 化、速さ 全体表示 1 秒以下の見込み、見本の表のテクスチャ化、権利、紙プリントとの折り合い) を作り、ユーザーの承認を得る。承認前に本体を変更しない。

## 入力・基準・出力の正本

- 試作の場所：`~/PythonProjects/ShadeWave_proto/`。各回の仕様は `<名前>_spec.md`、結果は同名フォルダの `report.md` と画像。系譜：colorpaint → broken・broken2・broken3・broken4 (高さの場、全部失敗) → touch (Fable 解析・design.md) → touch2 (見本貼り) → touch3 (長い束) → touch4 (失敗) → touch5 (b で連続) → touch6 (揺らぎ・陰影) → touch7 (途中)。
- 写真：`ShadeWave_proto/photos/` (5248・5252・5263 の JPG。他に本体の試験用 RAW を Pictures と同じ並びで置いた)。
- 実物：`ShadeWave_proto/oilref/<id>_full.tif` (Cleveland Museum of Art、CC0 と記録あり。製品に同梱する前に作品ページで再確認)。水彩は `wcref/`。
- 寸法：写真の長辺 = 81 cm。100% = 9.54 px/mm、全体表示 = 長辺 2000 (約 2.47 px/mm)。
- 物差し：`touch/a1_measure.py` (帯ごとの L_rms、fine_*、coh、dskew_y、cgrad)、touch3 以降の ruler.py (筆の続き・平行さ・向きの揃いの広がり)、bchecks (窓平均 ΔE・色相)、`scale_check/fitcheck.py` (全体表示の縮尺での細かい明暗)。
- 経過の資料 (HTML)：(非公開ページ) (`ShadeWave_proto/report/painted-look-record.html`、11/12 時点。touch 系は未反映)。

## 検証・再現上の注意

- 試作の実行：`<フォルダ>/px.sh <script>` (= `pixi run --manifest-path ~/PythonProjects/ShadeWave/pixi.toml python -I`)。px.sh を引数なしで呼ばない (対話の python が残る)。
- HDR：1 超の値を保つ。入力 ×1.8 の 5263 で 1 超の所の出力/入力 中央値 0.97〜1.03、負値・NaN 0 を毎回確かめる。
- 比較画像の列ラベルが中身と違うことがあった (broken4)。必ず中身を確かめる。
- 使用制限で Sonnet が途中停止したら、新しく立てず SendMessage で続けさせる。

## 保留（棄却ではない・忘れない）

- 強さの目盛りの変更 (水彩 Shapes・紙プリント Light の ×0.7 と移行) が本体に未コミットで残っている：`cores/strength_migration.py` (新規)、`cores/paper_print.py`、`cores/watercolor.py`、`params.py`、`utils/preset_utils.py`、テストほか。境界のバージョン `STRENGTH_SCALE_VERSION = "3.20.1"` は今のアプリ 3.22.2 より古いので、コミット前に決め直す。コミットするかはユーザー未回答。
- 写真の移動対応で本体を 3 ファイル変えた (未コミット)：`scripts/pixi_env_libraw.sh` (SHADEWAVE_PHOTO_ROOT の既定を `ShadeWave_proto/photos` に)、`tests/test_embedded_preview_orientation.py`・`tests/test_rgb_load_orientation.py` (写真の根を photo_root() から、フォルダ名を `2026-10-29 Ichinokurasawa` に)。どちらのテストも実写真で全件 OK を確認済み。
- 筆とナイフを場所で変える。
- 水彩の実物参照による見直し (wcref/ はダウンロード済み)。
- 紙プリントとの質感の折り合い。

## 再開確認

- 再開名：`PaintedLook画像生成`。同じ ShadeWave 作業フォルダで再開する。
- コマンドが使えない場合は、新しいチャットへ以下を渡す。

```text
作業フォルダは ~/PythonProjects/ShadeWave です。
~/AGENTS.md、STATUS.md、status/PaintedLook画像生成.mdを読み、
個別作業「PaintedLook画像生成」の「次にやること」の先頭未完了1タスクだけを実行してください。
完了後はstatusを更新して停止してください。
```
