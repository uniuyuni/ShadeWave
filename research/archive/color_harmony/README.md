# color_harmony — 最終合意版(Lab v8)の計算を Python に移植した研究コード

**本体からは import しない。** UI と計算は最終合意版 Lab v8(`research/archive/chat-archive/color-harmony/prototypes/shadewave_color_harmony_lab_v8.html`)をそのまま採用し、その計算部分を NumPy に移した。

## 入っているもの
- `engine.py`
  - 解析: `analyze`(無彩色候補から RGB ゲイン)、`make_clusters`(マップの代表色12点)
  - 演算: `params` / `correction_lab` / `look_lab` / `local_field` / `gamut` / `pixel` / `render`
  - マップ操作: `map_points` / `map_geometry` / `nearest` / `MapController`(移動・回転・伸縮・代表点、Undo 40段)。Kivy などの UI には依存しない。
- `tests/test_v8_parity.py`: v8 HTML の関数を**無改変のまま** Node で実行し、同じ入力・15状態(全ルック、回転・伸縮、Correction/Look の局所編集、色域外の緑を含む)で Python 版と比較する。浮動小数の差は 1e-8 未満、v8 の 8bit 出力は完全一致。
- `tests/test_contract.py`: 研究上の契約とマップ操作のテスト。

## 作業基底
| 基底 | 用途 |
|---|---|
| `SRGB_V8` | v8 と同じ linear sRGB・同じ OKLab 係数・同じ SDR 処理(L の [0,1] 制限と6回二分の色域処理)。v8 との照合用。 |
| `PROPHOTO` | scene-linear ProPhoto D50(`research/common`)。途中の L 制限・SDR 色域処理・8bit 化をしない。出力色域は別段で扱う。 |
| `PROPHOTO_SDR` | ProPhoto で v8 と同じ SDR 処理をする比較用。 |

## v8 から意図して変えた点
統合仕様(`docs/color-editing-integration-p0.md`)の契約に合わせるための差分で、UI と計算式自体は変えていない。
- OFF、または変化のない状態(補正0・ニュートラル・手動差分なし)では入力配列をそのまま返す。v8 は常に L 制限と色域処理を通す。
- 非有限値の画素は処理せず元の値を返す。
- `MapController.cancel()` は drag 開始時の状態に戻して履歴も取り消す。v8 は pointercancel でも変更を残す。
- 局所編集の適用順は代表点番号の昇順(v8 の `Object.values` と同じ順)。

## 未実施
- 実写での見た目の確認(この移植は v8 と同じ数値を出すことだけを確認した)。
- UI ウィジェット化と本体への組み込み(このプロジェクトの範囲外)。

## テスト
```bash
python -m pytest research/archive/color_harmony/tests -q   # Node があれば v8 照合も実行
```
