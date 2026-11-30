# ShadeWave / Color Structure Lab v0.1.3

`index.html` をブラウザで開き、「写真を開く」からJPEG/PNG/WebPを指定。外部依存、画像アップロード、認証不要。元写真は同梱しない。長辺1440pxに縮小してsRGB Canvasで処理する試験版。PNG保存もその解像度。RAW/HDR/ICC出力は未対応。

- スポイトで最大3点（元画像の色を採取、編集後の表示から再分類しない）。点をクリックしてカーブ対象、ドラッグして色相。近接時のみ下に補助選択ボタンを出す。ほぼ無彩色は取得対象外。
- 棒クリックでペアを選択、短い元色相弧を対象とする。離散パレット2段（元色相9区間から実際の出力代表画素を表示、代表色間のL/C/h補間9色）。空区間は斜線。実画像パレットは各区間の高クロマ側半数から代表画素を選ぶ（面積平均ではない）。基準パレットは補間色。分離/統一1本、ペアごとに保持。
- カーブはA/B/C × 彩度（暫定C/0.4）/明度（OKLab L）の6本。対角線identity、クリック追加・ドラッグ、右クリック削除、Shiftドラッグ一律移動（0〜1に制限）。単調三次補間。
- 旧P0 wheel.py局所固定ガード写像とPhase7 PYMの16反復版を移植。点の重みは局所色標本の分散を使用した暫定Gaussian、旧ACM混色境界の完全移植ではない。複数ペアは元参照上の変位を正規化して合成する暫定法。単一区間の幾何の保証は重み付き複数色/曲線の合成には及ばない。広い選択や色域制約は継続研究。色彩階調・密度の専用UIは追加しない。
- テスト: `python test_browser.py /path/to/photo.png`（playwright、Chromium。環境のfile URL制限により同じHTMLをset_contentで実行）。`test.log`参照。LinuxヘッドレスChromiumでの試験、Mac/Safari未検証。1440×960の処理1回は約0.9秒で、リアルタイム性能未達。

Cloudflareに置く場合: 既存Labを上書きせず、別プロジェクトにこのHTMLのみを静的資産として配置する。例: `mkdir -p public; cp index.html public/; npx wrangler deploy --name shadewave-color-structure-lab --assets=./public` （認証・アカウント権限および現在のWrangler設定が必要。未実行）。写真をpublicに入れない。


## v0.1.1
Muted wheel background and complementary ghost fill: OKLab L=.54, C=.085 (previous .74/.15), preserving hue angles. Anchor and palette colors and all photo processing are unchanged.

## v0.1.2
- Opaque wheel background: OKLab L=.48 C=.055; edge antialias and ghost marker remain translucent. More muted than v0.1.1. Hue geometry and image processing unchanged by wheel style.
- Quadratic-exact local slopes with nonnegative cubic derivative Bernstein coefficients. C1, monotonic for ordered monotonic knots, exact identity. Extreme requested shapes still require steep slopes; no claim of monotonicity for the complete spatial/color weighted transform.
- Curve reset icon inside grid bottom-right, right-click only, intermediate knots right-click delete; knots take hit priority. Double-click an anchor restores its own hue offset to zero, retaining curve and pair edits (other hue transformations may still affect displayed position). Undo supported.
- test_controls.py verifies opacity/RGB, left-click no-op, right-click reset/deletion, double-click restoration and undo, 1800 randomized monotonic curves, exact quadratic example. Previous versions are optional for the color comparison. Mac/Safari not tested. Photos and screenshots not included in ZIP.

## v0.1.3
- Bの見本そのものに合わせてホイールをsRGB HSL S=.48/L=.44で生成。3600点のHSL→OKLab色相表を逆引きし色相環の座標対応を保つ。8bit化後最大色相誤差0.6853°、HSL S=.48214/L=.43922、円内部alpha255。
- 実画像パレット：元の選択区間内9ビンに出力RGBの実画素を集め、各ビンの高クロマ側半数からC/L/元区間位置の中央値に近い代表色を選ぶ。色を人工的に鮮やかにしない。分布全体の平均や最頻色ではない。空ビンは斜線。2点間の基準パレットは従来のL/C/h補間を維持（両端は実際の代表点の出力色）。
- 同一写真・同一スポイト3点・分離+35でv0.1.2とv0.1.3の出力RGBA SHA256が一致。9チップはすべて出力画像の実画素と一致。基準色9チップも同一。通常操作・右クリック等回帰テスト合格。写真非同梱。Mac/Safari未試験、Cloudflare未公開、本体未変更。
- test_palette.py は同梱 baseline_v012.html と比較。test_controls.py の旧版別色測定は旧版ディレクトリがある場合のみ。実行には別途写真とPlaywright/Chromiumが必要。

## v0.1.4
- 色相環の点を右クリックして当該アンカー削除。重なり時の補助選択ボタンも右クリック可能。従来の削除ボタンは維持。
- 関連するペア設定のみ削除し、他アンカー・ペアの補正と有効な選択を維持。Undoで復元。
- B配色、パレット、写真演算、カーブ補間は変更なし。
- Chromium実写 test_delete.py / test_browser.py 合格。Mac/Safari未検証。
- 自動範囲推定は未変更。既存13×13局所サンプルの分散・固定上下限のGaussian選択を、画像内の色分布と近接色の識別に基づく方式と比較する次段階。
