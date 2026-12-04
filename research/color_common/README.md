# color_common — 研究用の共通色変換

Color Harmony と色域範囲自動判定補正(ACM・混色境界)の研究コードが共有する色変換。**本体からは import しない。** 本体へ組み込むかどうかは研究完了後に別途判断する。

## 契約
- 入力は (..., 3) の scene-linear ProPhoto RGB D50、float32。負値・1超はそのまま保持し、途中でクリップしない。
- 経路: ProPhoto → XYZ D50 → Bradford → XYZ D65 → OKLab(符号付き立方根)。行列は `cores/color.py` と同じ値を使う(テストで一致を確認)。
- `oklab_to_prophoto` は順変換の代数的な逆。
- `apply_oklab_edit`: OFF または amount=0 なら入力配列をそのまま返す(変換往復なし、ビット一致の no-op)。非有限値を含む画素は編集せず元の値で返す。出力色域への制約は別段で扱う。
- 低クロマでの色相は不定。呼び出し側で C に応じたゲートを掛ける。

## テスト
```bash
python -m pytest research/color_common/tests -q
```
