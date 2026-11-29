# ShadeWave 色彩研究 引継ぎ（2026-11-29）
この文書を次チャットの開始点とする。過去設計・研究報告と矛盾する場合、ここに記載した最新の採否判断を優先。ただし、本体の実際の仕様とローカル変更は現行ソースで確認する。本体への組込みは未実施、研究コードは試験実装であり製品完成ではない。

## 目的とユーザー確定事項
- ShadeWaveは撮影時の空気感、透明感、立体感、色彩の響きを表現するRAW現像。ACMは従来HSLの範囲指定の煩雑さ・混色境界の不自然さを解消する。Color Harmonyは独立した色調・配色関係編集。VeraTesseraは別のデモザイク研究。
- 既存の粗い局所マスクを使う。遠方の同系色まで自動分離する必要はない。ただしマスク内の緑など非対象色への漏れは許容しない。被写体の完全分離、詳細なtrimap、光学層の完全復元は対象外。
- 実写の前ボケ・透過・反射・霞で補正後の色彩変化の連続性を重視。マスクのIoU・平滑性だけを指標にしない。補正量を弱めただけの改善は不可。
- UIは既存マスクを利用。KivyからネイティブUIへの移行は別チャット。本研究ではUI非依存の演算のみ。既存HSLは保持。新たな必須スライダーを増やさない。1717色スライダーはネタ（正式機能化未決定）。
- 102組の目視評価を繰り返さない。理論・既知正解の合成試験・少数の実写評価を優先。写真、RAW、辞典、認証情報を無断でGitHubに上げない。

## 必読（順序）
1. [統合仕様](color-editing-integration-p0.md) — 共通色彩演算、パイプライン、sidecar、キャッシュ、ICC、テスト。
2. [Color Harmony詳細設計](color-harmony-design.md) — 合意した透明フローティングUI、Correction/Look、色彩マップと操作。
3. [混色理論](../research/acm-lab/experiments/mixing-theory-design.md) — 線形光で I=alpha F+(1-alpha)B、編集差分 D=alpha(T(F)-F)、成立条件、非識別性。ガラスは反射・透過の加算/吸収を別扱い。
4. [混色P0設計](acm-mixed-boundary-p0-final.md) — 変位場の凸最適化と統合。ただしその後のユーザー評価で緑への漏れが発覚。初回方式を既定採用しない。
5. [漏れの原因](../research/acm-lab/experiments/real-mixture-leakage-report.md)、[自動色代表点](../research/acm-lab/experiments/auto-chromatic-endpoints-report.md)、[信頼度の反例](../research/acm-lab/experiments/chromatic-confidence-report.md)、[全色対応・最新結果](../research/acm-lab/experiments/generalized-mixture-report.md) — 最新の方式と未解決点。

## その他の研究記録
research/acm-lab/experiments/ の color-name-benchmark-report.md（独仏の回答による色名推定）、dictionary-prior-benchmark-report.md（辞典単純混合を不採用）、spatial-mask-benchmark-report.md（単純ぼかしは細線破壊、joint bilateralは条件付き）、real-mixed-boundary-report.md、real-joint-boundary-report.md（色域圧縮と境界の相互作用、探索的パラメータ）、unknown-mixture-psf-report.md（PSF事前知識の有効性と反例）。JSベンチマークも同ディレクトリにある。ACM Labのブラウザ版 research/acm-lab/ は研究用8bit JPEG/ICC・Workers/R2・ローカル計測、製品処理と区別。LAB_TOKEN等の秘密は再発行・公開しない。実験報告のバージョンやコードを混同しない。

## 現在の採用判断
- 共通演算: float32 scene-linear ProPhoto D50、Bradford D65を経てOKLab（signed cbrt）と逆変換。負値、1超を保持。出力色域制約と作業色空間を分離。既存RAW、ハイライト復元、ICC契約、LUT順序は現行本体と照合。
- 色選択: 固定OKLabを基準に、実測色名認識と画像分布適応は採用候補。独仏データの改善は一般化保証でなく、実写・日本語・全色の確認は残る。RGB辞典は名称→代表色用途、回答確率には単純混合しない。周辺色知覚の係数は未校正で保留。バイラテラルは条件付き。
- 混色: 自動代表色（Otsu式1D二分、OKLab ab射影）+線形RGBの定方向変位場を試験モードとする。色名スコアもab射影も物理alphaではない。初回の黄スコアを前景スコアで除算した方式は植生に過大な漏れ。手動背景指定を経て自動推定。5領域平均漏れは初回の2.74%に低下（512px、中央明度一致）、境界平均明度は73.02%に低下。guardで漏れ0.81%だが境界67.71%、過度抑制を既定化しない。手動評価ROIは真値ではなく独立検証でもない。
- 信頼度: 分散比R=d²/(d²+12sigma²)はヒューリスティックで成功確率ではない。ab/Lは正の一様光量変化に不変だが緩やかな色変化は誤認。自動ブレンド・PSFフィット・mattingは既定化しない。
- 全8色×L/C/h正負に拡張済み。合成432試験、対向色では誤差改善、ノイズ付き同色では失敗。完全均一のみfallback。通常ACMを既定、混色方式はopt-in。複合操作、skin、brilliance/depth/separation、実測色名統合、全解像度等は未検証。
- 色域: 出力色域を越えない方向制約は飽和色のC+を止める。黄色JPEGで確認、赤にも同種の問題。次の最優先は色域内で補正意図を維持すること（色相・明度・クロマ間の明示的なトレードオフ、滑らかな肩、単調性、no-op、勾配、出力変換との整合）。物理的に達成不可能な彩度上昇を保証しない。作業RGBにSDR clampを持ち込まない。現行の有界方向制限を製品の最終色域処理にしない。
- 辞典カラーホイールの別件: apply_modifiersが無修飾でもS,Vを制限するため元RGBが変わる。厳密no-opを後で修正。辞典の出典・RGB色空間・ライセンス未確定。

## コード
[acm_generalized.py](../research/acm-lab/experiments/acm_generalized.py) と依存 [acm_mixture_candidate.py](../research/acm-lab/experiments/acm_mixture_candidate.py) は今回追加保存。ローカル実験ファイルとGit blob SHAが一致（83b202ba5bfebe02f9a7e71e4a5afc6ffb6217e8 / 486f4abf444b556d741731c6ef729b6c1d883d92）。試験用、現行本体へ未接続。mixture_field_reference.py は整理版で別API、generalizedの依存ではない。旧 acm_mixture_candidate.apply は既定 bounds=(0,1) なのでRAWでは明示的にNoneが必要、generalized.applyはbounds=Noneが既定。
チャット添付 ShadeWave_color_research_handoff_2026-11-29.zip に全手元Python実験、計測JSON、初期詳細設計 adaptive-color-mixer-design.md、最新Harmony v8 HTML、Lab初期ZIP、ACM初期A/Bエビデンスを保存。写真/RAW/画像出力/色辞典/トークンは含めない。GitHub未保存の詳細設計・テストはこのZIPから復元可能。初期設計は歴史資料で最新判断を優先。一部スクリプトは/mnt/data固定パスや同階層JPEGを前提とするため、移行先でパスを調整。ZIPはGitHubにはないので必要なら次チャットへ添付する。

## 実写基準とユーザー意図
- _DSF9281.jpg / _DSF9281.RAF: 黄葉の大きな前ボケを明るく。Lightroomではボケ境界が不自然になるか弱補正にするしかなかった。初回新方式は欲しい仕上がりに近いが緑漏れが大きいというユーザー評価。後続の自動推定画像について最終目視評価は未実施。
- _DSF9353.JPG / _DSF9353.RAF: ガラス越しの写り込み。具体的な補正意図未指定なので安全性試験候補、未試験。
- 両JPEG 2048x1365、埋め込みICC sRGB（引継ぎ時再確認）。RAF未現像。原画像は手元/元チャットにのみ保存し、必要なら再添付。研究のために画像を公開しない。
- 実写の計測では手動近似粗マスク・ROI、縮小画像、実験用HSL/OKLabを利用。Lightroom実機比較やShadeWave現行HLS比較ではない。高周波差分はハロー/自然さの補助指標、正解ではない。

## 次にやること（優先順位）
1. 色域制御: 既存研究と規格に照らし、出力の目標と制約を明確に定義。赤/黄のC+が停止する条件で、同じ強度条件の合成テスト・実写テスト。漫然とパラメータを増やさない。
2. 通常ACMを本体統合するため、ローカルHEAD・未コミット変更・色空間・Effect/sidecar/マスク・キャッシュを確認。UI移行と独立。旧HLSとOFFの完全一致、preview/export一致、M1性能、広色域/HDRとICCを検証。
3. 混色はopt-in試験経路として統合。ノイズ付き同色の誤分離・複数色分布・飽和・解像度依存を検証。信頼度の根拠なく自動切替を既定化しない。
4. Harmony P0を独立に実装。色名・マップUIは合意設計を維持。
5. 必要な時だけ前ボケの強補正を少数比較。追加の大量A/B評価を要求しない。
研究・設計の保存と、本体の実装完了は別。今後のチャットはこの引継ぎから再開し、同じ研究を繰り返さない。

## 2026-11-29 追加：高彩度色研究 IGC の実写段階
この追記を色域研究の最新判断とする。先行記録 [IGC理論・合成試験](../research/acm-lab/experiments/intent-gamut-control-report.md)、[実写・強度整合試験](../research/acm-lab/experiments/intent-gamut-real-report.md) を順に読む。旧ZIPを復元し、ユーザー再添付の3 JPEG（IMGP1299高彩度赤、_DSF9281黄葉、_DSF9353ガラス、すべてsRGB）で検証済み。赤では最小誤差型が方向制限より約3.8倍クロマ増加するが質感の下位勾配保持を悪化。旧肩は実現可能な要求も弱める。固定Lの余地Fをアンカーとする新しい肩は赤でその問題を解消、ただし平均クロマ増加量・勾配RMSを含めた優越未確定。最小誤差は比較基準、新肩は採用候補。RAW処理、既定ACM、既存混色採否は変更しない。
実行済みコード [gamut_reference.py](../research/acm-lab/experiments/gamut_reference.py)、[real_benchmark.py](../research/acm-lab/experiments/real_benchmark.py)、[matched_benchmark.py](../research/acm-lab/experiments/matched_benchmark.py)、旧ICC loaderを含む [acm_candidate_test.py](../research/acm-lab/experiments/acm_candidate_test.py) をGitHubに保存。チャット添付 ShadeWave_IGC_real_2026-11-29.zip は全計測JSONと依存コード、写真なし。再実行時は元JPEGをローカルパスで指定し、出力写真をcommitしない。Web ACM Lab本体・アプリは未変更。
次の優先は新肩の全色・3色空間・Cusp/青・明度ランプ・単調性と同等達成クロマでの階調維持。既存合成・実写の同じ比較を反復せず、旧結果を基準に新候補のみ追加。赤の結果から黄・ガラスへの一般化を確認し、少数の実写比較で判断。広色域・HDR出力変換と統合は別検証。

## 2026-11-29 追加：IGC Phase 3（最新）
[色域到達可能性・明度階調報告](../research/acm-lab/experiments/intent-gamut-reachability-report.md) を前回の実写報告に続けて読む。sRGB青の固定色相断面は分離する。入力連結成分かつC>=C0を制約にする新肩を9720点、明度ランプ216組、青630点で検証。達成平均dCを揃えた明度ランプの最低隣接色差は改善。青分離成分への移動103→0、ただし色相掃引の合流時急変は残る（最大L/C差0.008499）。最大二次差分も悪化する条件あり。全ての実現可能な要求を厳密に保持しつつ境界を横断してC1という要求は一般に両立しない。厳密no-opと実現可能要求の完全保持を区別し、局所的な連続化・許容誤差の理論を次に検討。旧ベクトル化新肩は黄とガラスにも確認、同じ強度での比較であり達成強度整合ではない。新連結根ソルバの実写適用は未実施。本体とWeb Lab未変更。
コード [geometry.py](../research/acm-lab/experiments/geometry.py)、[igc_reachability_benchmark.py](../research/acm-lab/experiments/igc_reachability_benchmark.py) を保存。全実行コード・依存・JSON・ログはチャット添付 ShadeWave_IGC_phase3_2026-11-29.zip（写真なし）。次は青の合流点の連続性と局所的な階調保存の両立、固定色相制約の必要な緩和を定量評価。旧結果は再利用し、製品採用は未決定。

## 2026-11-29 追加：IGC Phase 4（最新）
[連続移動・割線計量報告](../research/acm-lab/experiments/intent-gamut-continuity-report.md) を読む。青の合流点対策として固定色相の速度制約付き軌跡を試験。一定ステップの軌跡と端数補間でC単調性を構成し、9720条件で逆転なし。青掃引で平均dCを前回に揃え最大隣接LC変位0.008499→0.000463（94.5%減）、ただし平均|dL|0.004721→0.011223、実現可能な通常色要求にも最大約0.0256のLab誤差。tau=.1は青の探索による仮設定。既定化しない。別の割線ヤコビアンによるRGB凸最適化は青の急変を減らすが色相ずれ・階調平坦化・C逆転を生じるため不採用。固定色相維持、実現可能要求、連続性、明度ドリフトのトレードオフ未解決。コード [flow.py](../research/acm-lab/experiments/flow.py)・[secant.py](../research/acm-lab/experiments/secant.py) は実行済みファイルとSHA一致。全試験コード・依存・数値データ・前回fixtureはチャット添付 ShadeWave_IGC_phase4_2026-11-29.zip。今回新規実写検証・本体/Web Lab変更なし。次は全域減衰を避ける数学的に根拠ある局所連続化、同等達成dCでの明度/色相/勾配評価。旧結果再利用し、漫然と全域係数探索をしない。その後HDR・出力色域変換・本体統合。

## 2026-11-29 追加：IGC Phase 5（最新）
[局所色域境界の連続化報告](../research/acm-lab/experiments/intent-gamut-local-envelope-report.md) を読む。中性色から連結したt=C/L上限のLipschitz下包絡（0.01°grid、K=1/°暫定）を既存到達制約に追加。108000断面中sRGBの6点のみ包絡が変化。初期方式は上側成分への新しい急変、ハード除外は入力C方向の急変を発生させ不採用。v3は分離中から一貫して上限適用。青の旧掃引で平均dC整合（0.079%差）、最大隣接LC差0.007338→0.000552（92.47%減）、平均|dL|0.004232→0.004295。追加1885点でC逆転なし、最大急変0.023790→0.002241（同じ要求強度）。ただし既に実現可能な補正の追加誤差最大0.015819、階調平坦化と全域連続性未解決、既定化しない。元の赤/黄/ガラスJPEGには該当青色相帯でC>=.10の画素なし、実写の青の裏付けなし。コア[local_envelope.py](../research/acm-lab/experiments/local_envelope.py)実行版SHA一致、全実行・データ・旧fixtureはチャットZIP ShadeWave_IGC_phase5_2026-11-29.zip。青の狭い特殊条件の追試をここで保留し、次は出力色域外の入力・HDRからSDRへのトーン/色域処理とICC統合を優先する。本体/Web Lab未変更。旧ACMの採否維持。

## 2026-11-29 追加：IGC Phase 6 RAW診断（最新）
[RAW段階診断](../research/acm-lab/experiments/intent-gamut-raw-diagnostic.md) を参照。ユーザーから3枚の元RAWを受領、LibRaw 0.21.4で展開成功。PEF赤は上限16383到達11標本、WB後1超56825標本。黄葉・ガラスはセンサー上限到達あり、黄葉Bは16323に集積。24x24 CFAブロック平均、上限64以内の標本を含むブロック除外、WB・近似カメラ行列で線形sRGB診断。赤・黄は負RGBが約36%・34%で正の輝度スケールでは解消しない。RAFの実行環境rgb_camは単位行列のためLibRaw開発者公表X-T5行列を暫定使用。正確なRAW現像・プロファイル校正・JPEGとの画素対応未検証。実行コードと全JSONはチャットZIP ShadeWave_IGC_phase6_RAW_diagnostics.zip、GitHubは報告書のみ、元RAW非公開。次は現行本体のRAW色管理契約の確認とHDR/広色域出力マッピング比較。既存ACM採否と青研究保留を維持。本体/Web Lab未変更。

## 2026-11-29 追加：IGC Phase 7（最新）
[トーン・出力色域協調報告](../research/acm-lab/experiments/intent-gamut-output-report.md) を参照。現行GitHub mainのimageset/export/colour_functionsを確認。RAWはlre ProPhoto/32bit/linear、previewは負値処理とHDR保持、通常exportは負値圧縮・transfer・clip、EXRはbypass。出力先によらずRec.709係数を使う箇所と反復.9圧縮を発見。現地未commitやnative実行は未確認。Y保持負値圧縮とY依存正スケールtoneは交換可能、数値一致。3 RAWの非飽和24x24 CFA平均・正Y（X-T5近似行列）と合成19125色で3出力色空間、EV0/+2、7方式比較。新perceptual_Yは物理YとOKLab h維持、実現可能なtone RGBは厳密保持、赤/黄の+2EVで旧export近似より勾配下位5%改善、EV0やガラスでは逆の結果。C強度未整合、実際の本体現像ではない。固定Y,hでt=C/L探索、二分法は全域・連結性保証なし。新候補は比較基準、既定化なし。実行コア[output_mapping.py](../research/acm-lab/experiments/output_mapping.py) Git blob一致、全コード/JSON/ログはチャットZIP ShadeWave_IGC_phase7_2026-11-29.zip。次は本体実際のfloat32 ProPhoto出力・X-T5プロファイル確認、固定Y/h三次根の連結区間、同等Cで階調/質感、ICC/SDR preview/export一致・HDR/EXR保持。製品/Web Lab未変更。RAW/写真非公開。

## 実写目視評価の追記（2026-11-29）
黄色前ボケの同一ACM C+1・sRGB JPEG入力、旧出力変換とPYMを比較。ユーザー評価：新方式に違和感はないが彩度増加感もない。色ムラ改善と編集意図達成を区別し、C+として不合格。元JPEGの中心ROI x=.78-.94,y=.45-.67を5px間隔で3960画素抽出。geometry.pyのcoeff/components/capacityで各元色の固定h中性連結成分の最大Cおよび最大t=C/Lを算出。平均画素別相対増加余地 sRGB C 11.5026%, t .02422%; P3 C 29.8394%, t 15.3166%; AdobeRGB C 22.5647%, t 5.4869%。最大Cの点の平均dLはそれぞれ+.08678/+.09523/+.12246。C/Lは知覚彩度の代理指標、最大Cと最大tは一般に別の上限。これは編集結果やRAWの上限ではない。黄色sRGBだけでC+成否を判定しない。次は彩度余地のある被写体・中彩度の領域とRAW広色域を使い、C+意図達成を優先。目視提示は一操作・同条件・一画像一方式、全体と同位置拡大を別画像、画像ラベルに方式と操作量明記。写真非公開、本体未変更。

## Color Resonance P0 実写試験（2026-11-29）
color-harmony-design.md §8–9 の色彩分離研究を再開。黄葉JPEG ICC→sRGB 2048x1365、黄前ボケ中心ROI固定。既存緑評価矩形＋左側緑矩形から黄アンカーより緑側3–65°、C .025–.12の40520画素を採取。OKLab平均的な代表点（中央値）と共分散のMahalanobis affinity、色相・クロマのsmoothstep保護、前ボケ高C seedへの距離のGaussian重み（σ=.19幅）を積算し、最大30°の一方向色相回転（L/C固定、色域内の回転を8段階＋18二分で制限、連続経路の厳密保証なし）。色彩分離+1の暫定仮説で、グラフ全体最適化や知覚モデルの実装ではない。黄中心のRGB変化0、緑側試料の平均色相変化14.554°、黄アンカーまでの平均ab距離0.103961→0.112231（+7.96%）、max L/C差は丸め誤差、8bit変化239715画素。実写目視評価待ち。緑選択は意味マスクではなく他の低中彩度色にも及ぶ可能性あり。色相対比の強調であり彩度上昇ではない。距離/角度係数は暫定、空間文脈なし対照やマルチスケール、他写真、RAW未検証。単独全体PNG A/B・同位置等倍cropをチャット提示、画像非公開。本体未変更。実行コード separation.py・gamut_reference.py・metrics.json はチャット添付 ShadeWave_ColorResonance_P0.zip（写真なし）。separation.py SHA256 3379f6fc845f7c23357d14b0930c7f985867bb3005274867a2f8f3b28c943510。次は目視結果で方向性判断し、色の分離と自然な照明色の維持を別評価する。必要なら色相関係だけでなく明度/クロマを固定した比較や局所文脈のablationを行う。既存IGC/PYMの採否は変更しない。

### P0目視評価・強度対照
ユーザー評価「黄色が変わったかと思ったら緑だったw 色彩というより彩度がキツくなった感じ」。黄色中心RGB固定・緑のOKLab C/L固定でも見えが変わったとの単一観察であり、知覚的色彩豊かさの改善は確認できず。既存separation.pyの強度のみ1.0→0.35へ変更し、A_original.pngから再実行（同一色空間・同一画素・同一選択）。緑試料平均色相移動5.09388°、ab距離0.10396086→0.10637136（+2.32%）、黄中心RGB差0、L/C差は丸め誤差。2048x1365全体と既存同位置cropを提示。0.35は暫定対照で最適値ではない。色彩分離と彩度感の強さ・自然さを別々に評価。次段で色相回転以外の関係調整や同一色内分離を検討。製品変更なし。

## 2026-11-29 3点色彩編集 UI合意・計算P0（最新）
[3点色彩編集設計書](color-wheel-three-anchor-design.md) を最初に読む。最大3スポイト点、半径にL/Cの意味を持たせない色相環、点クリック/ドラッグ、線上のグラデ棒で区間選択、実色分布と代表点間補間の離散パレット2段、分離/統一まず1本、A/B/C×彩度/明度カーブ6本を1面切替、identity対角線。半径操作保留。従来Harmony見比べ/Correctionとの統合未確定、旧HSL/VS廃止は未決定。過去P0の35%でキツさ軽減との利用者評価を保存。今回の正の弧長・周期C1単調三次写像2403条件、固定ガード局所2点1200条件で順序逆転0。黄葉先行ROI色相間隔16.447→20.590度、全周変更画素90%→局所55%（s=.35、元JPEG、出力に既存PYM候補使用）。局所でも範囲広くACM統合必要。ガード幅/係数暫定、同色相/交差/複数ペア・カーブ・実UIは未実装。次はACMと統合した選択、彩度/明度カーブ軸と拡張域、分離とパレットの意味を検証。実行コード/依存/結果はチャット添付 ShadeWave_ColorWheel_P0.zip。写真は非公開、本体未変更。

## 2026-11-29 Color Structure Lab v0.1（最新）
ユーザー合意の3点色相環UIを単一HTMLとして実装・実行。チャット添付 ShadeWave_ColorStructure_Lab_v0.1.zip（index.html、README、Playwright試験コード、ログ、写真なし）。HTML SHA256 581468a852917798a668409bd813d3f38046a424f8b3496b58edfce7fd07262e。HTMLソースはこのZIPにあり、GitHubには今回記録のみ。Cloudflare公開未実施（認証・デプロイ経路未確認）。端末内ブラウザでJPEG等をsRGB Canvasへ長辺1440px以下に縮小。最大3スポイト、外周点クリック/ドラッグ、補色、棒でペア選択、重複時だけ補助ボタン、離散パレット2段各9色、ペア別分離/統一1本、点別彩度/明度計6カーブを1面切替、対角線identity、Shiftドラッグで全体上下、Undo/Reset、前後表示、ズーム/パン、PNG保存。色彩階調と密度の独立UIおよび半径操作は保留。ペアは3点でも短弧を仮採用（近接点で全周に近い弧となる問題を回避、重複合成未検証）。元色相の9区間で編集後OKLab平均を表示、基準パレットはL/C/h補間。点選択は局所サンプル分散のGaussian暫定重みで旧ACM完全移植ではない。既存wheel.py固定ガード局所写像・PYMの16反復版移植。カーブは単調三次、彩度軸C/.4・明度Lは暫定、0–1のSDR試験のみ。複数ペアの変位正規化合成、全3D単射や意図達成は未保証。Linux Chromium実写（黄葉1440x960、3点h86.78/50.44/63.41）で読込・no-op・3点取得・両カーブ・ドラッグ・undo・分離・パレット・前後・PNG・ズーム・reset試験合格、ページエラーなし。file URLが環境ポリシーで禁止のため同一HTMLのset_contentによる実行。Mac/Safari未試験、1レンダー約891ms、演算対象99%（微小変化含む）、性能・選択範囲に課題。写真は公開しない。本体・既存Lab・既存方式の採否は変更なし。次はUI使用感と選択範囲、ACM統合、描画高速化を優先。元の3点設計書と原初6意図を参照。

### Color Structure Lab v0.1.1
ユーザーが控えめな色相環の配色Bを選択。ホイール背景と補色ゴーストのOKLab L/Cを .74/.15→.54/.085 に変更（BのHSL模式図を厳密再現するのではなくOKLab角度対応を維持）。選択点・パレット・写真演算は変更なし。既存Chromium実写回帰試験全項目合格。添付 ShadeWave_ColorStructure_Lab_v0.1.1.zip、HTML SHA256 1f98a93163036ff56194b6f95ac4cb43f9b87db803133b3e85bb42d79784b3d5。Mac実機未試験・Cloudflare未公開。ユーザーの極端な明度カーブで葉内部の不自然な色ムラと縁取りが発生したスクリーンショットを確認。色選択重みと曲線の合成後の明度順序、混色境界、出力色域の寄与を切り分ける必要あり。原因未確定、今回修正対象外。

### Color Structure Lab v0.1.2
ユーザー指摘：v0.1.1ホイールの変化を感じない、カーブ中央1点で急になる。ホイール内部RGBA実測alpha255（外周AA・補色ゴースト以外不透明）、L/C .54/.085→.48/.055。曲線は二次式を再現する局所微分推定＋三次Hermite、区間ごとの非負Bernstein微分係数制約（隣接微分和<=3割線傾き、単調ノットを前提）。C1、中央(.5,.7)の二次弧最大誤差2.22e-16、1800乱数単調ノット組×400区間の増分最小1.617e-11、ノット誤差1.11e-16。カーブ表示と画素演算は同じ関数。極端な形状やACM重み合成後の階調順序・混色境界は未解決。ShadeWave操作規約：リセットはグリッド右下・右クリックのみ、中間制御点右クリック削除（ノット優先）、色相環の点ダブルクリックで当該点の直接色相補正のみ0（他点や分離の影響は残り得る）、Undo対応。Chromium実写既存回帰＋新操作試験合格。Mac/Safari未試験。添付 ShadeWave_ColorStructure_Lab_v0.1.2.zip（写真なし、index.html SHA256 9e7de29348b4d363cbc4325246c32b48efeeac947a3945d4a353b54dc0fa3a8d）。本体・Cloudflare未変更。ユーザーの見た目確認待ち。

### Color Structure Lab v0.1.3
利用者指摘「ホイールの色変わってないどころか、カラーパレットの色もどんより」。旧ホイールは内部alpha255で透過ではないが、B案のHSL見本と異なるOKLab固定L/Cを使っていた。今回はsRGB HSL S=.48/L=.44の3600点をOKLab hで逆引き、B配色そのものと色相角を両立。1440色8bit実測最大角度誤差0.68524°、S=.48214/L=.43922、内部alpha255。実画像パレットはOKLab平均によるくすみを避け、元区間9ビンの出力RGB実画素を収集、高C側半数の中央値（C/L/元区間位置）に近い実画素を選択。代表色優先の仮仕様で分布平均・最頻色ではない。下段L/C/h補間パレットは従来どおり、端点保持。黄葉同一3点・分離+35の実写で実画像9チップ全て出力画素一致、下段9チップ旧版一致、出力RGBA SHA256旧版一致（3d3769197f048298dd25ddb71cd3a3c57c945d034f7d5b8f2d997b5f10866162）。ブラウザ回帰・右クリック等の操作試験合格。HTML SHA256 18fef8f48a960d2ee086cf1613104eb9387238113a63034d111ea147228dfcec。添付 ShadeWave_ColorStructure_Lab_v0.1.3.zip（v0.1.2比較HTMLとテスト・ログ含む、写真なし）。上部にv0.1.3 B paletteを明示。Mac/Safari未試験、ユーザー環境で旧版が表示されていたかは未確認。写真演算・曲線・本体・Cloudflare未変更。

### Color Structure Lab v0.1.4
ユーザー目視で配色改善確認。ホイール上の点と重なり時の補助ボタンを右クリックで直接削除。削除対象の関連ペアのみ消し、残りの編集・有効な選択を維持。Undo、最終点削除時の元画像一致、既存操作のChromium実写回帰試験合格。HTML SHA256 f1782fc203fba23db360554b0c54f52202ecd9fcea9fe6449486af6013a196c4。添付 ShadeWave_ColorStructure_Lab_v0.1.4.zip、Mac/Safari未検証。配色・写真演算・本体未変更。次の優先課題は色補正範囲の自動推定。現在のスポイト近傍13×13の分散＋固定上下限Gaussianを基準に、画像の色分布、対象色内部の変動、近接色との境界、混色・ボケの連続性を既存ACM研究に照らして検証する。意味的な物体選択とは区別し、補正対象の可視化で誤推定を評価。今回は推定演算の変更なし。

### 任意スポイト色の自動範囲推定 P0（2026-11-29）
既存ACM設計§3.2–3.4、混色境界研究、Lab v0.1.4のpickColor/affinityを再確認。13x13近傍L/C/h RMS Gaussianを対照に、全画像の層化グリッドから他2軸で条件付けした1D密度ヒストグラム（正規化座標bin .05、Gaussian sigma .2）を構築。クリック近傍ピークと隣接密度谷/裾から軸別smoothstep境界を推定し積算。Mean Shift (Comaniciu & Meer 2002 DOI 10.1109/34.1000236)の密度モード思想を参考、同アルゴリズムの実装ではない。6種類×40合成分布（中心クリック、各8000対象/非対象、物理sRGBや実混色制約なし）。対象外平均重み旧→新：色相差.1012→.0035、同h明度差.0287→.0016、同hクロマ差.0201→約0、広い対象内変動.0554→.0020、重複h分布.5534→.6491（悪化）、周期境界.1015→.0033。5条件で対象重み増、密度谷なし時旧方式へ戻すguardは同じ試験の重複悪化を回避するが独立検証なし。実写黄葉sRGB既存PNG 1440x960、黄スポイト(1224,528)中心ROI平均重み.88345→.98201、全画像平均.32734→.33974、w>.5画素率33.88→34.20%。橙(223,211)全画像平均.09259→.17444、過選択懸念。双方谷なし、guardは旧方式と同じ。写真の正解マスクなし。+0.12 OKLab L×重み、共通PYMで出力した実写比較は輪郭/不均一残存、LabカーブやRAW現像ではない。複数スポイトmax和集合の重複・順序不変を2マスクで確認、C1保証なし。製品既定化・Lab UI変更なし。添付 ShadeWave_AdaptiveSelection_P0.zip（selection.py SHA256 8bb81e844f2dbd4adc480fc726b40d32c5c6b0aff983ebdb1ef5125fe1f92444、実行コード・JSON・ログ・README、写真なし）。次は競合を考慮する3D分布推定、混色/境界勾配・非中心クリック独立試験、範囲可視化と追加スポイト統合。既存ACM/IGC/PYM採否維持。

### 任意スポイト色の自動範囲推定 P1
P0再利用、完全共分散GMMをscaled OKLab上で比較。3600乱数標本、BICでK=1..4合成/1..8実写、近傍とクリックの所属で成分選択、Mahalanobis 2.5–4 taper。guardはK>1、収束、クリック/近傍所属>=.65、最大Bhattacharyya係数<=.55。係数暫定。独立seed 10条件×24、旧6生成器+相関2/小面積/識別不能各1、追加4条件は非中心スポイト。相関2条件の対象外平均重み現行→GMM .554→.108/.488→.064、小面積 .236→約0、重複h .560→.983で悪化、guardは重複悪化を回避するが良好な成分も拒否し軸別方式より悪化するケースあり。黄葉同一PNG/スポイトで中心ROI .883449→軸別.982015→GMM.991782、全画像平均 .327336/.339742/.329975。橙全画像平均 .092594/.174436/.127868。実写の正解マスクなし。共通L+.12*w・PYM出力でも偽輪郭残る。追加の線形sRGB 2色混合4条件、90px alphaランプ、周辺行ノイズ、中央行真値。ランプMAE現行/軸別/GMM .16925/.31845/.30792、最大傾斜比の4条件平均1.5088/5.3229/9.2762、GMM最大14.9766。guard全4採用で失敗。分類所属と光学混色率は異なることを確認。次は既存ACM混色境界の線形RGB混合率推定を再利用し、3D密度推定は純色の基準候補抽出に限定、境界で分類重みを直接使わない。未知の端点/多色混合/非中心スポイトを検証。製品採用なし、Lab変更なし、RAW未検証。添付 ShadeWave_AdaptiveSelection_P1.zip（実行コード・数値・ログ、写真なし、mixture.py SHA256 893142704053125a88bff325b38c124d1c158af7e26753777523ced765ec2d89）。

### 任意スポイト色の自動範囲推定 P2
P1のGMMと過去ACM混色研究（auto-chromatic-endpoints-report/chromatic-confidence-report/generalized-mixture-report）を再利用。GMM重み>.9/<.02、局所sigma3低勾配（MADノイズ代理から閾値）、2px erosionで純色候補F/B。近傍2px平滑色を最近傍種から伝播しsigma3平滑、線形RGB射影p=clip(dot(x-B,F-B)/||F-B||²,0,1)。残差・端点差・種までの距離で連続的に従来選択へ戻す。GMM guard不合格または種16未満もfallback。推定pは物理alpha保証なし。成分変位x+p*(T(F)-F)と通常画素変位を信頼度で混合、作業域clipなし、出力は既存PYM比較候補。既存混色solverは無制約時にpriorそのものが解なので反復なし。係数・画素スケール暫定。旧4ランプのMAE base/axis/GMM/P2 .16925/.31845/.30792/.11843、最大傾斜比1.5088/5.3229/9.2762/1.7660。追加16曲線境界（同4端点組、テクスチャ・ノイズ）のMAE .11010/.15784/.07634/.06686、傾斜比2.7599/7.4190/12.7259/2.5347。既知FのdL=.06理想成分変位に対する線形RGB RMSE旧4 .018576/.029125/.026681/.015086、追加16 .015947/.023595/.018054/.010503。P2の背景平均重み.18189/.16804、GMMほぼ0、背景保護は未解決。単一素材4条件の全域補正意図に対するMAE .18564/.19821/.26651/.19364、3fallback・1誤分離。黄葉P1と同じJPEG由来1440x960 PNG・スポイト、core重み.88345/.99178/.98773、全体.32734/.32998/.38572（base/GMM/P2）。同一PYM出力core dL=.105615695に補正強度整合、要求.12/.1068133/.1072674。境界ROIの補正差HF RMS L .003858/.005153/.004146、ab .002591/.002418/.002173、緑ROI dL .005314/.00000343/.011630（悪化）。実写正解マスクなし。橙はF種25のみで不安定。採用見送り。次は純色競合の保護と混色遷移を別々に制約し、単一素材・多色混合・既存手動追加を検証する。Lab/本体変更なし。実行コード・JSON・ログは添付 ShadeWave_AdaptiveSelection_P2.zip、hybrid.py SHA256 6c97dab1bc0e71561fe83d44de66ccfd2eb98cb2ab2f92ac2b9ec46e6d13d07d、写真なし。

### 任意スポイト色の自動範囲推定 P3
P2の実行コード・同一24合成fixture・黄葉1440x960 PNG・スポイト・評価ROI・PYMを再利用。新規独立データではなく回帰試験。P2 guard不合格時はbase維持。3対照：(1)純色種までの距離6px smoothstep（旧伝播sigma3の2倍、暫定）をpureとしてdirect=base+pure*(g-base)、混色信頼度c'=c*(1-pure)。(2)guard合格時のdirectをGMMへ置換。(3)全GMM成分のposterior×Mahalanobis距離1–3のsmoothstep taperの和をpureとし(1)と同じ合成。3は平坦領域に依存しないが、分類所属は光学alphaではない。P2の端点・射影は変更なし。補正RGB変位にも同じ重みを適用。16曲線境界のP2→(1)：混色率ランプMAE .066857→.019650、背景平均重み.168042→.013790、対象.997272→.992989、RGB変位RMSE .010503→.003403、傾斜比2.535→2.713。旧4ランプMAE .118431→.116819だが傾斜比1.766→5.072。3の旧4ランプMAE .285244、追加16傾斜比11.1265。単一素材4条件MAE base/P2/1/2/3=.185639/.193636/.212392/.222893/.228971で改善なし。実写core dL=.105615695整合。緑ROI dL base/P2/1/2/3=.005314/.011630/.011672/.006869/.003160、境界L HF .003858/.004146/.004150/.005873/.005397、ab HF .002591/.002173/.002287/.002515/.002417。1は純色種近傍しか保護できず実写純色重み平均.15643。3は緑漏れをP2比約73%減らすが階調指標悪化。真値マスク・新目視評価なし、JPEG、RAW未検証。全3候補不採用。既存ACM/IGC/PYM採否・Lab本体未変更。固定係数の試行を続けるより、局所多端点モデルと意図の曖昧性を分離し、既存追加スポイトの救済経路・除外色指定の研究を比較すべき。添付 ShadeWave_AdaptiveSelection_P3.zip（実行コード・旧新JSON・ログ、写真なし、protected.py SHA256 498d1136b22dde9d8ce4bec9117ae22f75310b239ed863e2742f6e642195ef7d）。

### 自動色選択の文献再調査（最新・2026-11-29）
ユーザー指示により独自係数調整から文献調査へ戻る。[文献再調査と比較計画](color-selection-literature-restart.md) に15文献と優先順位を保存。既存設計のRGBXY/ColorfulCurves/LoCoPalettesを再利用、Antialias Map（2012）、Aksoy soft color segmentation（2017）、LLE edit propagation、Blind Color Separation（2022）、PASTEL（2026-11-13）等を比較候補に追加。次はRGBXY公開実装の再現と境界の編集伝播対照。分類所属、編集意図、混合重みを分離し、内部基底数はUIの3点から独立。今回実行・実写・本体変更なし、全文精読/ライセンス/RAW未確認。旧P0–P3の結果とUI合意を維持。

### 色彩構造研究・一人評議会 第1ラウンド
ユーザーが明示起動。Libraryのcollaboration SKILL.md（2026-11-24）全文確認。目的別編成、短報告→再指示、コスト抑制、収束・停滞時報告とユーザー判断を採用。実際の独立モデル/サブエージェント起動機能はなく単一モデル内の役割別検討。文献、理論、反証/検証の3役から開始。既存UI・本体・ACM既定・IGC/PYM採否を維持。
文献役：RGBXY (https://cragl.cs.gmu.edu/fastlayers/) の著者実装 JianchaoTan/fastLayerDecomposition のREADMEとRGBXY_method.pyを確認。RGB+正規化位置の5D凸包、RGBのstar triangulation、5D Delaunay、重みの積を確認。GitHub repository metadata license=null、rootにLICENSEなし。公開コードは利用許諾と同義でない。論文に基づく独自実装と利用条件確認を優先。Antialiased Edit Propagation 2012（https://www.sciencedirect.com/science/article/abs/pii/S0097849312001367）は境界画素を周辺色で補間、ColorfulCurves（https://cragl.cs.gmu.edu/colorfulcurves/）は色別明度カーブ、Aksoy SCS（https://yaksoy.github.io/scs/）は統計的色分解。候補を統合前に別々に評価する。
理論役：H1 多成分線形RGB分解＋成分変位再合成（既存文献系）。H2 分解不要の編集変位場を疎な編集/保護条件から推定し、局所色線で混合整合性を課す（LLE/Antialias Mapを参考にする仮説）。色選択確率を光学alphaと同一視しない。物理分解の一意性は要求せず編集意図に対する結果を評価。
反証役：同一観測RGB x=(F+B)/2 と単一素材xは入力が一致しても編集意図による正解が異なる。色分解の再構成誤差ゼロは編集正解の証明にならない。局所アフィン変位 D((1-t)B+tF)=(1-t)D(B)+tD(F) は2色混合に整合するが、単一素材の非線形カーブ意図とは一般に両立しない。ユーザーの追加スポイトで曖昧性を減らし、必要時は選択可能な保守的経路を残す。
統合判断：RGBXY単独を採用せず、同じfixtureと強度でH1/H2を比較。まず真値のある独立3/4色混合、同一観測で異なる意図、単一素材の階調、非連続複数色の追加指示、極端カーブの検証を先に設計。原著実装の再現条件/ライセンス、linear ProPhoto signed HDR拡張を別検証。実写黄/赤/ガラスは二次評価。実装・数値実験は未実施、文献全精読未実施。次ラウンドは理論候補の最小比較実験、計算コストも計測。停滞時は報告し方針を尋ねる。今回収束判断なし。
