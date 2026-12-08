# 原本回収・開発再開資料 — 2026-11-30

最新の研究到達点はR67。従来のTECHNICAL_DIGEST v2にある「R57未実行」は当時の回収範囲であり、現時点の研究状態ではない。R57以降の原本コード・READMEを回収した。製品本体への統合、実写の再実行、全画像の目視合否判定は今回行っていない。

## 独立した実装単位

|対象|入口|扱い|
|---|---|---|
|Color Harmony|color-harmony/README.md、検証済みLab v8|独立実装可能。色彩構造研究の完了を待たない|
|ACM|acm/README.md、既存P0設計|既存HLSを維持。混色補正はopt-in|
|色彩構造・混色|color-structure/recovered-2026-11-30/|R67までの研究原本。未採用候補を製品仕様に昇格しない|
|IGC|igc/recovered-2026-11-30/|研究原本を追加回収。既存docsと実験資産を併読|
|ATR|atr/README.md|独立研究として継続|

## R57以降の到達点

各行は回収READMEによる既報。今回再計算した指標ではない。

|ラウンド|方法と結果|判断・制限|
|---|---|---|
|R57|Yは符号付き成分差分を表示変換前に合成。3枚でHの出力一致を既報。明度マイナスはプラスRGB変位の反転|独立したOKLab暗化ではない。黄葉の新試験なし|
|R59|Zは閉じた穴、AAは局所暗部、ABは積でY-H変位のみを保護。H/Y一致を既報|穴・暗部は物理的素材所属の証明でない。Yは別途ACR研究候補|
|R60|直接選択AF/AGと残留伝播AC/AD/AEを分離|赤の試験なし。変更画素の減少だけで採用しない|
|R61|AGで直接補正とH境界補正、元mで成分端点。AH/AI/AJの支持を比較|黄葉は旧Tから退行。Tは真値でない。H再生成に最大3画素の不一致|
|R62|独立5枚のPEF由来2048px線形画像に同じ処理|強い明度プラスのみ。端点失敗時zero gate fallbackの発生記録なし|
|R63|11枚JPEGを使い直接選択の安定化AK/ALを比較。ALは元画像を変えずマスクを平滑化|完了したのはdirect63.py。統合run63.pyは時間切れ。JPEGへ入力条件変更|
|R64|11枚1024px、AL/AH_restored/AM統合比較。白に近づく予測前景に応じ裾・混色支持を緩和|旧AHのbitwise再現ではない。黄葉不自然、赤/ガラスも要診断|
|R65|G_work、途中radialを含むAM、成分差分AN、表示差分AOを分離|AOは物理整合なしの診断用。ANも白増で採用保留|
|R66|境界拡張×裾緩和の2×2対照。ガラス白増の主因は裾緩和|APは追加白を約98%減らすが黄葉退行。単一画像の改善で採用しない|
|R67|混色証拠をGaussian σ3で平滑化、ASはそのまま、ATはsmoothstep(evidence/.25)で裾緩和を制御|11/11計算の既報。改善限定、未採用、目視合否待ち|

R67の黄葉旧Tとのcrop MAEはAM 5.2006 / AP 6.4225 / AS 6.3949 / AT 6.3580。ガラス白画素は110795 / 107416 / 107489 / 107641。旧Tへの近さや白画素数だけでは自然さを証明できない。

## R67の具体的な演算と注意点

`run67.py`が実装原本、`run63.py`と同梱`deps/`が依存。入力はICCをsRGBへ変換したJPEGを長辺1024に縮小し、線形float32化。作業域ProPhotoの製品パイプラインではない。

直接所属mと安定化所属ml、bilateral guide由来msを区別する。予測全補正輝度からstrengthを求め、旧AMは `R=ml+strength*(ms-ml)`。R67は `evidence=gate*hg*tg*local`、`supportmix=Gaussian(evidence,3)` を使用し、ASは `R=ml+strength*supportmix*(ms-ml)`、ATはsupportmixを `smoothstep(supportmix/.25)` に置換する。境界演算base(R)と残留成分合成を続ける。

前景F・背景B・alphaの推定には元mを使う。`Fe=F+3*(rgb(lab(F)+[.08,0,0])-F)`、`target=x+alpha*(radial(Fe)-F)`。途中radialが残る診断経路であり、純粋なscene-linear成分編集完成版ではない。ValueError時は候補をfallbackする。負値/HDR/全解像度/負方向/通常強度の品質は未確認。

## 回収・公開範囲

`RECOVERY_INDEX.json`がZIP/member/サイズ/SHA-256/公開先の実測台帳。Python・Markdown・HTML等のソースのみ新規公開。元の計測JSON・ログ・画像・NPZ・ZIPはprivateパッケージに保持。台帳JSONは原本JSONではなくサイズ・ハッシュ・パスを列挙する新規資料。ACM-evidence原本はGitHubへ追加しない。

元ZIPはアーカイブ単位のディレクトリに展開した。重複依存は原本のまま残し、単一最新版へ上書き統合しない。原本の絶対パスと依存はそのままなので、構文合格は実行可能を意味しない。Python 501ファイルのAST検査に合格、62 ZIPのCRC正常。入れ子ZIPは外側の原本として保持し、全件の実行検証はしていない。

R1/R39/R44/R56/R58の独立ZIPは今回の検索で未回収。R40はpartial。まとめZIPには複数ラウンドが含まれるので、独立ZIP不在と実験コード不在を同一視しない。ColorWheel P0は保存済みファイルの存在を確認したが今回の62個には含めていない。写真・RAW・R56 NPY・旧T等の出力参照は未回収。本台帳を全資産完全回収の宣言として扱わない。

## 実行再開時

1. まず各ラウンドのREADMEとimport、`/mnt/data`参照、出力先を読む。原本を別の実行用ディレクトリへ複製し、元の計測JSONを上書きしない。
2. R67はrun63.pyとdepsを参照。run63.pyの入力一覧と出力ディレクトリを実在のprivate入力へ対応させる。旧T参照、R53/R56/R57依存も復元する。欠損を別画像で黙って代用しない。
3. 11枚を同じ条件で回帰。まず保存済み結果と照合し、その後、通常/弱/強、正負L/C/h、独立画像、全解像度を別試験にする。途中表示変換・マスク・成分差分を個別に記録する。
4. Harmony実装は別チケットで進める。研究用の白化・途中radial・固定SDRクリップを製品へ移植しない。

Macへの転送は未実施。このWork環境にはresearch:の設定がない。private一括ZIPをMacで展開後、ハッシュを確認し、既存のresearch:へ `rclone copy <展開先> research:ShadeWave/chat-archive/recovery-2026-11-30 --immutable --dry-run`、確認後dry-runを外してcopy、`rclone check <展開先> research:ShadeWave/chat-archive/recovery-2026-11-30 --one-way --download`。sync/move/purgeは使わない。
