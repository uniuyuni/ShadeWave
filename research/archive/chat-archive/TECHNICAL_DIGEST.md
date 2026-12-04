# ShadeWave — TECHNICAL DIGEST v2 + 原本回収追補 / 2026-11-30

更新: [RECOVERY_HANDOFF.md](RECOVERY_HANDOFF.md) がR57–67の最新状態。以下の「R57未実行」「その他原本未回収」はv2作成時点の記録で、回収台帳RECOVERY_INDEX.jsonと追補を優先。元本文は研究の来歴として維持。
対象：Chatでの色彩研究・実装引継ぎ。正本は GitHub uniuyuni/ShadeWave @ e83a62e747ffc97144c83547d0ea49aeb1301519 の docs/ と research/archive/acm-lab/experiments/。本書は高密度再開資料であり、未回収コードの完全な再現仕様ではない。記号：[確]合意仕様、[候]実装・比較候補、[実]既報実験（今回再実行なし）、[否]既定不採用、[未]未検証。数値は特記なき限りOKLab単位。製品本体への統合未確認。

## 0 共通契約・実装順
- [確] 撮影時の空気・透明感・立体感・質感を維持。旧WB/HLS/Color Separation/Clean Highlight・既存粗マスクを保持。全物体の自動意味分離は不要。粗マスク内部の非対象色漏れと混色境界を重視。
- 入力 X∈float32[H,W,3] scene-linear ProPhoto D50（1=基準白、負値/1超許容）。XYZ50=Mwork X; XYZ65=Bradford50→65 XYZ50; Q=M2 cbrt(M1 XYZ65)=(L,a,b)。符号付き実立方根。逆は逆行列→立方→逆CAT→逆Mwork。C=hypot(a,b), h=atan2(b,a)（周期角、低Cでは不定）。sRGB用行列をProPhotoに直適用禁止。ICC・作業域・表示域・RAW飽和・WB後超過を分離。非有限値の扱いを現コード契約に合わせる。OFF/amount=0は変換往復せずexact identity。
- P0順序候補：既存上流→HLS変換→hls2rgb2→ACM→clean_highlight→Harmony(Correction→Look)→look_lut→film等→出力変換。旧HLSバイパスは明示代替時のみ。独立Effect、個別ON/OFF、版付き.pmck、旧sidecar不変。P0 globalのみ、Mask2へ暗黙適用禁止。共通数学のみ共有し分析参照が異なるキャッシュは共有しない。
- 現HEAD・未commit差分・既存テスト確認→共通色変換/ICC→ACM固定/適応/制約→UI、およびHarmony独立実装。IGC・色彩構造・ATR研究は別チケット（完成待ち不要）。M1速度/メモリ、preview/export同一演算、crop/ROI/タイル/履歴/キャッシュ/旧画像回帰を確認。HDR/EXRをSDRへ強制変換しない。

## 1 Color Harmony（独立実装）
正本 docs/color-harmony-design.md, color-editing-integration-p0.md。
### UI [確]
既存プレビュー不動。通常パネルは左「見比べ」右「色彩マップ」の2アイコンのみ。独立開閉・同時表示・移動、背景透明/ぼかしなし、文字点100%不透明、マップ幅25%/拡大60%、下部見比べ。余分な凡例・色バー・設定なし。Correction/Look/全工程切替。OKLab ab平面（上+b）に代表点・変位矢印。空白=平行移動、円周=回転、伸縮ツール=scale、点=局所変形、枠=位置移動。点>円周>背景のhit優先。drag開始の座標・変換固定、pointer-upで1履歴、Esc/画像切替/フォーカス喪失でキャンセル。候補選択で当該工程の手動差分置換、他工程保持、Undo可能。Correction変更でLook候補再評価するが採用済みLookを自動変更しない。最終UIはLab08設計書＋回収済みv8 HTML（§1.4）、保存済みv1–3は旧版。
### 解析・補正 [候]
- 線形縮小長辺768–1024、層化最大50k標本、固定seed K-means K=6–12、d²=wLΔL²+Δa²+Δb², wL=.25–1。ノード μ,Σ,p, L分位, C分散,信頼度, 所属 r_i（Σr_i=1）。変換後代表点 μ'_i=Σ_x r_i(x)T(Q_x)/Σ_x r_i(x)（T(μ_i)で代用不可）。ID固定、上流変更時マッチング。グラフ d_ij,ΔL,Δh,p, 隣接A_ij=4/8近傍のr_i(x)r_j(y)集計を境界数/面積で正規化。空間隣接≠色距離。P0は分布のみ可。
- 無彩色候補 L=.25–.9,C<.04–.08、非clip高SNR、重み中央値/Huber、3–5明度帯・タイル別偏差 b(L)。Grey-world/edge e_c=(mean(|∇^n(Gσ*X_c)|^p))^(1/p), n=0/1,p=1,4,6。適切なCAT/センサ応答で比較、物理WBと同一視しない。信頼度は標本数・分散・空間カバレッジ・推定器不一致・単色支配・飽和率（未校正確率ではない）。夕景・森林を無彩色化しない。
- z=(a,b); z_c=z−α m(L,C)b(L), L保持（Y保持ではない）。m∈[0,1]保護、滑らかな最大移動制約。候補α={0,.35,.65,1}×信頼度、補正なし必須、暖色明部保護など異方向も提示。既存WBを書き換えない。
### Look変形 [候]
Tg(z)=sRθ(z−p)+p+t, p=0初期,s>0。z'=z+n(C)(Tg(z)−z), n=smoothstep(.005,.03,C)。局所アンカー Qk, δk=(Δa,Δb): d²=(Q−Qk)^T(Σk+λI)^−1(Q−Qk); φ=exp(−d²/2); F=Σφk vk; v=argmin||Φv−δ||²+λ||v||²。影響半径は分散/隣接距離で適応、上下限を設定（未確定）。固定L格子 J=I+∂F/∂z, detJ>0, σmin>.2目安、危険時変位縮小/正則化/段階合成。有限格子は大域単射保証なし。
研究用弾性 E=Σui||z'i−target_i||²+λdΣwij(||z'i−z'j||−s dij)²+λvΣwij||(z'i−z'j)−sR(zi−zj)||²+λpΣpin_i||z'i−zi||²+E_gamut。Look探索 θ±5–15°, s=.8–1.2, |t|≤.02初期。統一・分離・階調・照明色・色域/折返し/中立色リスクを別評価、単一美しさスコアで決定しない。候補は変換パラメータで保存。UI main.kv/main.py + widgets/color_harmony_overlay.py候補、effects.py、effect_backends/color_harmony_{adapter,reference}.py候補、params.py/pipeline.py/export.py。

### 1.4 回収済み Harmony Lab 08：実動試作の厳密な実装契約 [実・歴史]
原本 `shadewave_color_harmony_lab_v8.html`（44810 B、ZIP内SHA-256照合済み、Git `research/archive/chat-archive/color-harmony/prototypes/shadewave_color_harmony_lab_v8.html` blob `9c940da2541a3fc7a83d17a6ac59fdc608e9db28`）。単一HTML、ブラウザで直接開く。UIの形状・操作の正本。以下のSDR演算は製品数値設計§1.2–1.3の代替ではない。
- 読込：createImageBitmap→Canvas長辺≤1200→RGBA8→sRGB transfer LUT→linear RGB float32。Correction推定は7画素間隔、max RGB∈[.045,.9]、sat=(max−min)/(max+.001)≤.40、w=(1−sat/.40)^2。各chの加重和 R_c、μ=ΣR_c/3、g_c=clamp(μ/max(R_c,.001),.65,1.55) if Σw>1 else 1。n=候補数/輝度条件通過数。n<.025なら初期strength=0。通常strength=65、look=neutral、lookAmt=70、rot=0、chroma=100、dx/dy/ldx/ldy=0、cedits/ledits空。Correctionカード strength={0,35,65,100}。補正RGB_c=X_c*g_c^(strength/100)。
- Look係数 (c,r[deg],w,k,split)：neutral=(1,0,0,1,0)、clear=(1.16,0,−.013,1.04,0)、warm=(1.06,−3,.026,1.02,0)、soft=(.82,0,.009,.92,0)、contrast=(1.12,0,0,1.04,.033)。m=lookAmt/100、θ=(r*m+rot)π/180、s=(1+(c−1)m)*chroma/100、W=w*m、S=split*m、K=1+(k−1)m。
- Correction：Q=OKLab(g^strength*X)、z=(a,b)+.0006(dx,dy)、局所場F_c適用、Lを[0,1]制限→gamut。Look：Correction出力を再度OKLab化、z1=sRθ z、v=clamp(C/.045,0,1)、z2=z1+(.28Wv,Wv+Sv*clamp(2(L−.5),−1,1))+.0006(ldx,ldy)、局所場F_l、L'=clamp(.5+K(L−.5),0,1)、gamut。gamut：範囲内RGBはそのまま、範囲外は固定L/hでz縮小率を6二分、最後sRGB encodeと8bit化。base表示はCorrectionまで。製品では途中clamp/8bit/二重SDR gamutをそのまま移植しない。
- 局所場：t_i=||z−z_i||²/.065²、w_i=(1−t_i)^2 if t_i<1 else 0、z'=z+Σw_i δ_i/max(1,Σw_i)。これは§1.3 RBF正則化とは別の試作実装。代表色は19画素間隔、OKLab bin=(floor(L/.16),floor(a/.055),floor(b/.055))、上位12binの平均線形RGB・個数。マップの3点は元平均RGB→Correction→Lookの変換値（所属付き全画素平均ではない）。extent=1.5 max(.075,max原点C)、scale=R/extent*mapZoom、screen=(cx+a*scale,cy−b*scale)、R=canvas幅/2−78。ガイド円は色域境界でない。
- hit：代表点の半径max(16,7+12sqrt(n/nmax))、最寄り優先、R+25外無効、Lookでr>R−13なら回転、その他移動。scale開始r<15無効。drag開始snapshotとscale固定、Δa=(x−x0)/scale、Δb=(y0−y)/scale。移動state+=Δ/.0006（±200制限）、回転=角差wrap±πから度へ（±180°）、chroma=初期値*r/r0（20–220%）、個別δは各軸±.15。個別アンカー計算では当該工程の局所場を外す。Correctionではrotate/scale無効。Undo snapshot最大40。drag中出力幅≤440、候補幅≤240、thumb debounce150ms、RAFでrender。枠移動は別pointer capture、プレビュー内clamp。M/Cキーでmap/compare独立開閉、Escで両者非表示。最終幅60%はユーザー合意仕様を優先（HTMLの値を無条件に固定しない）。
- 仕様との差：候補は固定look係数、代表色bin、単純RGB gain、選択時手動差分保持、pointerdown履歴・cancelでもendDrag、初期65%補正。製品は画像適応候補、固定参照/正則化、当該工程の差分置換とUndo、pointer-up単位、cancel復帰、既存画像OFF no-opを優先。UI確認は原本ブラウザ、数値品質は製品別テスト。今回再実行していない。

## 2 ACM P0（独立実装）
正本 docs/color-editing-integration-p0.md, acm-mixed-boundary-p0-final.md。参照 research/archive/acm-lab/public/engine.js。
- 固定8色中心 h=[28,58,105,140,195,265,300,340]°（red/orange/yellow/green/cyan/blue/purple/magenta）。円周Gaussian σ23°、低C gate smoothstep((C−.006)/.04)（1引数は0–1正規化後3t²−2t³）、背景込み正規化。global別、skin互換。所属は確率/alphaではない。
- 適応：最大2048決定的標本、K≤10、12回kmeans、L距離係数.65、対角分散床(.000025,.000064,.000064)、logdet=−.5log∏var、距離項−.25。クラスタ内固定スコア平均をsoft所属で補間、固定.45+適応.55、smoothstep(C/.012) gate。経験的係数、固定型fallback。詳細正規化はengine.jsを正本とする。
- uL,uC,uh,usep∈[−1,1]。L*=L exp(uL)/(1−L+L exp(uL))（SDRのみ）；C*=C exp(.55uC)；h*=h+30°uh。Q'=Q+m(Q*−Q)。分離はカテゴリ中心z0からの偏差増減 (exp(.4usep)−1)(z−z0) 別項。輝き/深みはL/C連動で二重加算禁止。複数カテゴリは共通上流Qから差分、Σm>1なら除算を初期比較、global合成規則は未確定。編集後の色で再選択しない。L/Cマップはスライダー同期、透明25/60%。
- [実] ACM-evidence 34記録/15名/102票、現行v2 28/84票。適応vs固定10:3:差なし14:両否1、HLSvsOKLab10:5:12:1。強度未較正・単一評価者・JPEG、現行HLC+gain比較でない。旧HLS廃止不可。
### 混色opt-in
I=αF+(1−α)B、理想D=Mα[T(F)−F]（M粗マスク）。単写ではα,F,B非識別。代表F, d=T(F)−F, p=M*color_weight。min_{0≤a≤u} .5||a−p||²+.5ℓ²||∇(a−p)||², u=M（bounded時のみ固定dのRGB headroomで上限追加）。4近傍のLipschitz≤1+8ℓ²、投影加速勾配、projected-gradient residual確認。p feasibleならa=p。I'=I+a d。bounds=Noneでscene-linear。mixture_field_reference.py は整理版（wrapper未再試験）。
[実] 黄JPEG2048×1365 ICC→linear sRGB→1024/512、core中央値F、黄色スコアσ12@1024, ℓ=3px比例、endpoint ΔL=.025/.05/.075。1024強：core .07196755/.07196756（direct/candidate）、境界 .06275935/.05637215、L HF .00565732/.00414254、ab HF .00204319/.00067349、残差4.92e−7/240反復。境界強度低下約10%、HF≠自然さ。合成6例×4、noise .002、projection αhat=clip((I−B)·(F−B)/||F−B||²,0,1) はcategoryより改善（近色RMSE .08278→.02919）、純色種不可信では失敗。
後続：Otsu型ab射影で自動端点、定方向線形変位、初回比緑漏れ2.74%/境界73.02%、guard .81%/67.71%（512px core整合）。信頼度 d²/(d²+12σ²) はheuristic。ab/Lは正の一様光量変化不変だが素材変化で誤認。8色×L/C/h±、432合成で対向色改善・ノイズ付き同色失敗。acm_generalized.py + acm_mixture_candidate.py（旧apply bounds=(0,1)注意、generalized既定None）。通常ACM既定、混色opt-in、保護一律乗算は不採用。

### 2.1 初期詳細設計 v0.1 の追加数式（回収原本、研究候補）
`adaptive-color-mixer-design.md`（26339 B、Git `research/archive/chat-archive/acm/design/adaptive-color-mixer-design.md` blob `f7450e42396bee31fae6538f0598299f554ed1d1`）。以下は初期仮説。上の確定P0および後続反証が優先。
A0: f_j(q_s)=Σ_k π_jk exp[−.5(q_s−μ_jk)^T Σ_jk^−1(q_s−μ_jk)]、p_j^0=f_j/(f_bg+Σ_j f_j)。A1: r_i=softmax(log π_i−d_i²/2−log|Σ_i|/2)、d_i²=(q_s−μ_i)^T(Σ_i+λI)^−1(q_s−μ_i)、a_ij=クラスタ内p_j^0加重平均、p_j^dist=Σ_i r_i a_ij、p_j^1=(1−β)p_j^0+βp_j^dist、β上限.65暫定。初期設計K8–24/50k層化標本と実装済みLab値を区別。選択用q_sと編集用q_eを分け、基準露出・固定表示条件・上流signatureを保存。モニタICCだけで保存結果を変えない。
A2 [保留]: z=(a,b), B_s=周辺統計, q_p=(L+δL,z+Σ_s κ_s(z−B_s))。s=長辺.5/2/8%、δL=0初期、κ_sは符号も未校正なら0、変位上限例.02。環状/中心除外Gaussian/領域統計を比較。分類専用、画像の直接変色禁止。
A3 [保留]: min_{m∈[0,1]} Σ_x c_x(m_x−p_j(x))²+λ_mΣ_(x,y)g_xy(m_x−m_y)²、g_xy=exp(−||q_s(x)−q_s(y)||²/(2σ_q²))*boundary_weight_xy。非対象アンカー保護、全緑と物体選択を区別。guided/region graphは条件付き、R39保護の硬化を反証として残す。
B操作軌跡 [候]: 明度 sigmoid(logit(L)+kL*u)、クロマ C exp(kC*u)（初期kC=log1.6、実行.55）、知覚彩度代理 l=L/Lref,c=C/Cref,r=hypot(l,c),φ=atan2(c,l),φ'=bounded(φ+ks*u), (l',c')=r(cosφ',sinφ')、Lref/Cref暫定1/.3。輝き (L',C')=(L,C)exp(kB*u)、深み L'=L exp(−kd*u*g(L,C)), C'=C exp(kc*u*g(L,C))。分離 z'=z+u*kSΣ_i r_i(z_i−μ_j) または μ_j+exp(kS*u)(z−μ_j)。未確定係数は実装前比較、輝き/深み独立軸の価値未証明。P0はL/C連動。元色qからカテゴリ変位Δ_j=T_j(q)−q、q_target=q+Σ m_j/max(1,Σm_j)*Δ_j、global別固定順。初期案の内部順L→輝き/深み→C→h→分離は研究仮説。
C [保留]: t=q_target−q、D*=(q_x−q_y)+(t_x−t_y)、E(v)=Σ c_x||v_x−t_x||_W²+λ_sΣ g_xy||v_x−v_y||²+λ_rΣρ_xy||(q_x+v_x)−(q_y+v_y)−D*||²。P0ρ=0比較、非対象v=0（global共通分除外）、SPD/PCGまたは領域graph+joint upsample候補。画像自体のテクスチャをぼかさない。後処理万能でない。
API候補: analyze_color(reference,context,options)→Analysis; infer_memberships(analysis,tile,context,mode)→Memberships; target_transform(working,memberships,params)→Target; optimize_delta(working,target,memberships,options)→Output; apply_adaptive_color_mixer(image,analysis,params,options)→float32。sidecar version/enabled/engine/selection_model/context_model/categories/global/reference_context/analysis_snapshot。上流確定時のみ再解析、編集中固定、旧snapshot再現、未知値安全bypass。M1目標P95追加30–50ms/初回解析~1s（未測定）。A0/A1+B固定画像の点演算は33³/65³ tetrahedral LUT比較、定義域・境界直接評価を明示。A2/A3/Cは空間依存で単一LUT不可。40MP×9×4 B=1.44 GB（画像等除外）、使用カテゴリ/タイルのみ、haloとgeneration ID。
### 2.2 ACM Lab 0.1 原本の実行方式 [実・歴史]
回収 `ACM_Lab_01.zip` 内 `acm-lab/engine.py,server.py,index.html,batch.py,test_engine.py,requirements.txt,initial-report.json`。Python 3.11–3.13、NumPy≥1.24/OpenCV-headless≥4.8/Pillow≥10/FastAPI≥.110/Uvicorn≥.27。展開→venv→pip install -r requirements.txt→python server.py→localhost:8765。ACM_DATA/ACM_PORT環境変数、data/に縮小RGB/PNG/SQLite履歴。認証TLSなし、インターネットへ公開しない。RAW非対応、25MB/60MP、EXIF transpose、ICC→sRGB、長辺1200 Lanczos（初版は符号化RGB縮小後linear化、後期linear-gaussian-v2と別）。pytest -q、batch.py /path/to/photos --category green --sweep。初版はライブ補正なし。
- Lab01 固定HLS中心[0,35,60,120,180,240,280,320]°、固定mask=(1−smooth((|wrap(h−h0)|−15*width)/(25*width)))*smooth(S/.15)。global=1。HLS対照 h+=30u_h*m, L=clip(L+.20u_L*m), S=clip(S exp(.55u_C*m))（encoded sRGB HLS、現行HLC+gainではない）。OKLab fixed同mask、baseは§2の8色スコア、adaptは下記。OKLab target L logit、ab回転とexp(.55u_C)、分離中心μ=Σm z/Σm、t_ab+=(z−μ)(exp(.4u_sep)−1)。q_out=q+m(t−q)。固定L/hクロマ15二分のSDR gamut、m=0元画素復元、全ゼロexact。
- Lab01 Analysis: raster等間隔最大16000標本、L*.65、OpenCV seed12345/K≤12/kmeans++/40回またはeps1e−5/1試行、Lを戻す。クラスタ内base平均a_i、分散床(.005²,.008²,.008²)、d=Σ(q−μ)²/var、w=exp(−d/4)/sqrt(Πvar)、dist=Σw a_i/Σw（den≤1e−10ならbase）。adapt=(.45base+.55dist)*smooth(C/.012)。Web後期P0の2048/10/12とは別。初版の合成IoU HLS .188/base .527/adapt .527、適応追加効果なし。
- 指標 Δ=||Lab(out)−Lab(in)||、mean/P95/affected_pct=100 mean(Δ>.005)、pre_gamut_pct=100 mean(bad)、badはraw RGB<−1e−6または>1+1e−6。既知truthのIoU threshold m≥.5、softIoU=Σmin(m,truth)/Σmax(m,truth)（分母下限1）、内外Δ平均。実写truthなし。
### 2.3 ACM evidence 原本再集計 [実]
`ACM-evidence-2026-11-28.json` 171680 B、schema acm-evidence-1、exported 2026-11-28T12:15:50.298Z、scope=local IndexedDB; not an exhaustive cloud export。34 records/15画像名/102票。resize v2=28 records/84票、v1=2、未記録=4。各recordのid,created,name,w,h,version,task,options,colorManagement,representative,centers,results,pairs,votesを保持。A/Bは `results[pairs[vote.pair][0/1]].mode` に復号し、tie/rejectは別集計。表示順のA/Bを直接集計しない。以下は原本を今回読み直し再計算（画像再評価なし）。
|対照（左/右）|全34：左/右/tie/reject|v2 28：左/右/tie/reject|
|---|---:|---:|
|hls / oklab_fixed|13/7/13/1|10/5/12/1|
|oklab_fixed / oklab_base|13/12/9/0|10/9/9/0|
|oklab_adaptive / oklab_base|11/5/17/1|10/3/14/1|
差なしを勝利に含めない。独立標本34とは言えず、同一画像複数操作、単一評価者、操作強度未較正。JSON原本はprivate research: に保存する方針、Mac転送未実施。画像・UAなどの個別情報は本書へ転載しない。
### 2.4 回収コードの正確な混色アルゴリズム [実・試験専用]
`acm_mixture_candidate.py`: graph Laplacian 4近傍Neumann、p=M*clip(prior,0,1)。固定Dのchannel上限 u=min(M, (hi−x_k)/D_k if D_k>0, (lo−x_k)/D_k if D_k<0)、各cap≥0。bounds=Noneならu=M。解法: a0=clip(p,0,u), y=a0,t=1, λ=length², step=1/(1+8λ); d=y−p; v=clip(y−step*(d+λLap(d)),0,u); t_next=(1+sqrt(1+4t²))/2; restart if Σ(y−v)(v−a)>0 →t_next=1,y=v; else y=v+(t−1)/t_next*(v−a); a=v,t=t_next。20回ごとに max|a−clip(a−[(a−p)+λLap(a−p)],0,u)|<1e−6なら停止、最大500。出力x+aD。コードのrestartはgradient判定でありdocstringのobjective増加判定ではない。旧apply bounds=(0,1), length3既定、RAW必ずNone。endpoint_edit SDR: L'=clip(L+dL,0,1), C固定でfeasibleならそのまま、不可ならzの縮小率30二分。目標Dは同じ線形RGB基底の差。
`acm_auto_endpoint_test.py`: s=幅/1024、Gaussian(x,12s,REFLECT101)、4px間隔M>.99を採取。方向v=(cos105°,sin105°)、射影をsortし、分割kに対しJ=k(N−k)/N²*(平均上−平均下)²最大（同値隣接除外）、cut=隣接平均。上側RGB中央値F、v=Lab(F)_ab/||ab||で再分割し下側RGB中央値B。q_f=Lab(blur(x)), p_raw=(q_f,ab−b_ab)·(f_ab−b_ab)/max(||f_ab−b_ab||²,1e−12)、p=clip(p_raw,0,1)。guard floor=下側標本p_rawの95%点、p_guard=clip((p_raw−floor)/max(1−floor,1e−6),0,1)。guardは境界抑制し得るため既定不可。
`acm_confidence_v3_benchmark.py`: c(x)=ab/max(L,1e−6)、d=c(F)−c(B)、v=d/||d||、r=[c(blur(x,12s))−c(blur(x,24s))]·v on M>.99、σ=median|r−median(r)|/.67448975、confidence=||d||²/(||d||²+12σ²+1e−12)、sep<1e−12→0。blend=c*p+(1−c)*category。低周波の素材色変化を分離と誤認する。反例128×192、seed42、noise .001、F=sRGBdecode(.72,.64,.18)、flat/illumination .12 sin(x/35)乗算/slow chroma .04 tanh((x−96)/24)または.04 sin(x/32+y/25)×(1,−.5,.1)加算。RGB観測だけでは識別不能。
`acm_generalized.py`（回収時最新ACM試験コード）: apply(image,mask,category,dl=0,dc=0,hue=0,to_srgb=None,bounds=None,sigma=2,length=.6,mode='projection',iterations=500)→(float32 RGB,info)。A=to_srgb 3×3（作業基底→linear sRGB D65、表示変換でない）、Q=Lab(x@A.T)、D=RGB(T(Q))@inv(A).T−x。T: **L'=L+.075dl**（通常ACMのlogit式とは別）、z'=exp(.55dc)R(hue*π/6)z。abs(dl,dc,hue)≤1。shape/有限/sigma,length≥0/iterations≥1/category/mode/bounds検査。Mclip[0,1]、ゼロ編集/ゼロMはx.copy。projection: blur(x,sigma)→Lab→上記Otsu型anchor（stride4,M>.99、カテゴリ中心角で初分割、F上側中央値、Fが固定8色の対象最大scoreかつC≥1e−8を要求、F方向で再分割B）。dd=||F_ab−B_ab||²>1e−16ならp=clip(dot(q_f,ab−B_ab,F_ab−B_ab)/dd,0,1)、D=T(F)−F、bounds時endpoint Dも先にheadroomで制限、solve_field(M*p,u,length)。それ以外category fallback（不足/degenerate/endpoint不一致/coincident）、D画素別、a=min(M*score,u)、out=x+aD。M==0は元x明示復元。色名scoreと物理alphaを混同しない。confidence v3はこのapplyの自動blendに組み込まれていない。
- 合成 `acm_generalized_test.py`: 72×120、α=Φ((x−60−8sin(y/13))/7)、F=(L=.63,C=.085,h=カテゴリ角)、B=(L=.61、同色のみ.63、C=.085,h+π/.08/0 rad)、seed17 Gaussian noise .0008。8色×3背景×6編集(各±.8)×3方式=432。truth=α[T(F)−F]、err=out−obs−truth、RMSE=sqrt(mean(err²))、gradientRMSE=sqrt((mean(diff_y(err)²)+mean(diff_x(err)²))/2)。原本JSON再集計（各48）：opponent RMSE category/.normalized/projection=.01544665/.00785222/.00155451、near=.02991697/.03925191/.00109381、same=.03194142/.04285447/.03827292、same gradient=.00095075/.00100381/.01039697。projection全144条件で使用（ノイズ同色fallbackなし）、最大gamut誤差1.96e−9。既報no-op/zero mask/signed extended合格、基底変換最大誤差category5.96e−8/projection7.32e−8、完全均一のみdegenerate fallback。これらは保存済みJSONの値で今回の実行結果ではない。通常ACM既定、混色opt-in維持。
- 実写共通：ICC→sRGB→linear→INTER_AREA幅512/1024、正規化座標t=x/(w−1),y=y/(h−1)。M=smooth((t−.33)/.065)*smooth((y−.22)/.10)。core .78<t<.94,.45<y<.67。boundary=((.46<y<.84) & abs(t−(.55−.30(y−.46)))<.065) OR (.50<t<.64,.77<y<.91)。緑5ROI (xmin,xmax,ymin,ymax)=(.37,.44,.64,.72),(.39,.46,.54,.61),(.40,.46,.61,.66),(.43,.49,.48,.54),(.36,.43,.48,.54)。HF=ΔQ−Gaussian(ΔQ,3s)、境界L/ab RMS、漏れ=5ROI平均ΔLの平均。brentq endpoint ΔL∈[0,.16],xtol2e−5でcore .071968整合（自動anchor試験）。generalized_real は幅512, sigma6,length1.5,L+/C±/h±各1, category/projection、coreΔL/ab移動/gamutのみ、画像出力なし。

## 3 IGC 色域制御・出力変換（研究独立）
参照 research/archive/acm-lab/experiments/intent-gamut-{control,real,reachability,continuity,local-envelope,raw-diagnostic,output}-report.md（raw-diagnosticのみ末尾-reportなし）。
### C+ intent（入力in-gamutのbounded表示実験）
固定h, L0,C0, target T=C0 exp(.55u), u∈[0,1]。min (L−L0)²+(C−T)² s.t. RGBdst∈[0,1]³,C0≤C≤T。等OKLab重み暫定。大域最適ならT増加にC非減少（相互feasibleな逆転解の最適性不等式加算で矛盾）。数値解は証明でない。
t=C/L,L>0; k=M2^−1[0,cos h,sin h]^T; v(t)=Ndst(1+t k)^3（要素別cube、NdstはLMS立方→XYZ→dst RGB）。RGB=L³v。v_i≥0, Lmax=max(v)^−1/3。L∈[C0/t,min(Lmax,T/t)]。各tのL*=clamp((L0+tT)/(1+t²),interval)。v_i=0の根で区間分割、初版2049点 t∈[0,4]+入力方向/feasible target+局所minimize（範囲保証なし）。青は非連結。
肩：H=Cmax−C0, d=T−C0; g=d(d≤H/2), else H−H/2 exp(−2(d−H/2)/H); H=0→0。C1だがfeasible要求も減衰。[否]全域肩・budgeted |ΔL|≤d（暗色過明化）。[候]固定Lの連結余地Fをアンカーにする新肩（詳細式はgamut_reference.py/matched_benchmark.py）。
到達可能性：追加制約 C0³v_i(t)−t³≤0、入力を含む連結区間。Cmax候補＝区間端・v_i=v_j・3v_i−tv_i'=0。257格子+入力+capacity+局所精密化。青h264.1°のt区間[0,.5959808119],[.6836463097,.6926003649]。9720条件で逆転0、青630点の飛越103→0。L=.47,C=.27,h264–264.4°/.001°掃引で隣接LC jump .041078→.008499（合流急変残る）。216明度ランプ等達成dCで最小隣接比改善も二次差分悪化。全feasible target identityと境界横断global C1は一般に両立不能、no-opと区別。
Phase4 flow：固定h速度制約軌跡、一定step+端数補間、τ=.1暫定。jump .008499→.000463、mean|dL| .004721→.011223、feasible Lab誤差最大.0256。[否]割線RGB凸最適化（色相ずれ、平坦化、C逆転）。Phase5 v3：中性連結t上限のLipschitz下包絡（h grid .01°,K=1/°）、分離中から適用。108000断面のsRGB6点変更。青jump .007338→.000552（dC差.079%）、追加1885点逆転0、jump .023790→.002241、feasible誤差最大.015819。青実写裏付けなし、既定化しない。コード geometry.py,flow.py,secant.py,local_envelope.py。
### HDR/SDR・出力（PYM/perceptual_Y）
現行監査：imageset.py lre ProPhoto32bit linear, WB camera, highlight_mode=5, AMaZE（実際の拡張ライブラリ/カメラprofile未確認）。export.py named space→負値圧縮→transfer→clip、custom ICC別、EXR bypass。旧負値圧縮はRec709固定Y係数/反復.9最大10回→clip（dst primaries不整合・段差懸念）。preview別処理で1超保持。現地ソース・native parity未確認。
Y=w·x, w=dst行列Y行/白正規化。実験tone T(x)=x/(1+max(Y,0))（新look既定ではない）。負値のみG=Y+s(x−Y), s=min(1,Y/(Y−min x)) if Y>0,min x<0, else identity（Y≤0別契約）。Y保存/正斉次ゆえG(T(x))=T(G(x)) (Y>0), 実測誤差1.78e−15。上限制約では一般化不可。
SDR radial: d=x−Y, r=max(max(−d)/Y,max(d)/(1−Y)), 0<Y<1。hard g=min(r,1); soft g=r(r≤k=.8), else k+(1−k)(r−k)/(1−k+r−k); x'=Y+(g/r)d（r=0 identity）。Y/RGB方向保持、知覚h非保証。hard平坦化、soft feasibleも減衰。[否]global soft/joint_peak既定。
PYM：固定物理Y・OKLab h、t=C/L,v(t)上記。x'=Y v(t)/(w·v(t))。35二分で[0,t_input]内のfeasible端を探索、既にfeasibleのtone RGBはexact保持。Y,L不正時radial fallback。二分は青の非連結で最大性保証なし。次は v_i≥0, (w·v)−Yv_i≥0, w·v>0 の三次根で連結区間選択。output_mapping.py + gamut_reference.py。
[実] LibRaw0.21.4、24×24 CFA平均、白上限64以内の標本を含むblock除外、WB、近似X-T5行列（rgb_camが単位行列だったため）。赤PEF上限16383到達11/WB後1超56825、赤/黄負RGB約36/34%。正Y block赤41138/黄61811/ガラス67001、合成19125 seed7 signed RGB[-.35,2]、3色域×EV0/+2×7方式。sRGB+2EV export_proxy→PYM: 赤Y MAE .04482→~0,h P95 8.413°→~0,C比 .84043→.77520,grad P05 .22281→.41322；黄 .00982→~0,5.567°→~0,.87115→.90679,.55787→.74533；ガラスgrad .32807→.28264悪化。EV0赤/黄もgrad悪化。等C未比較、実RAW最終現像でない。
[実] 黄葉C+1目視：自然だが彩度増加感なし→意図達成不合格。ROI x=.78–.94,y=.45–.67,5px間隔3960画素の固定h中性連結最大C/最大t平均相対余地：sRGB 11.5026%/.02422%, P3 29.8394%/15.3166%, AdobeRGB 22.5647%/5.4869%。最大C点ΔL+.08678/.09523/.12246。CとC/Lの最大点は別、C/Lは彩度代理のみ。次は中彩度/広色域実RAW、等達成Cで質感、ICC/SDR同条件preview/export、HDR/EXR保持。物理的に不可能な彩度増加は保証しない。

## 4 Color Resonance・3点色彩編集（Harmonyとは別の操作系）
正本 docs/color-wheel-three-anchor-design.md。従来Harmony Correction/Lookとの統合未決定、旧HSL廃止未決定。
- [確] 最大3スポイト代表点A/B/C、半径にL/Cを持たせない色相環。点click/drag、線上gradient棒で区間選択、短弧は暫定。上段実画像色分布9chip、下段基準L/C/h補間9chip。点別彩度/明度計6曲線を1面切替、identity対角線、ペア別分離/統一1本。Shift曲線dragで全体上下、右クリック中間点削除/右下reset、色相点double-clickで直接色相変位のみ0、右click代表点削除・関連pairのみ削除、Undo。追加スポイトは同グループ範囲の和集合（max比較基準、重複不変）、代表点を平均移動しない。複数離散色間の未選択色を埋めない。半径操作/密度独立UI保留。
- [候] 周期h写像：正の弧長を再配分、周期C1単調三次補間、局所2点は固定guard。2403条件+局所1200条件で順序逆転0。黄ROI間隔16.447→20.590°、変更画素全周90%→局所55%（s=.35）。複数pair合成・同h/交差未検証。コード原本 ShadeWave_ColorWheel_P0.zip 未回収。曲線は単調ノットの局所微分推定+三次Hermite、非負Bernstein微分係数条件 m_i,m_{i+1}≥0, m_i+m_{i+1}≤3 secant_i。v0.1.2の中央(.5,.7)二次再現誤差2.22e−16、1800組×400の最小増分1.617e−11。重み付き編集後の階調単調性は保証しない。軸C/.4とLはSDR試作のみ、拡張域未設計。
- Lab v0.1.4：JPEG等→sRGB Canvas長辺1440、13×13近傍L/C/h RMS Gaussian所属（固定上下限）、複数pair変位正規化、PYM16反復版。B配色 sRGB HSL S=.48,L=.44の3600色をOKLab h逆引き（1440色8bit角誤差最大.68524°）。実画像chipは元h区間9bin→出力RGB実画素の高C側半数→C/L/元区間位置中央値に近い実画素、平均色くすみを避ける。基準chip端点保持。v0.1.4 HTML原本SHA256 f1782fc203fba23db360554b0c54f52202ecd9fcea9fe6449486af6013a196c4。Git archiveの抽出版は原本一致未検証。Chromium実写操作試験既報合格、Mac/Safari未検証、v0.1約891ms/render（Linux）。
- Resonance P0：黄JPEG2048×1365、緑側3–65°/C .025–.12の40520標本、ab/LではなくOKLab中央値・共分散Mahalanobis affinity×h/C smoothstep×高C seed距離Gaussian(σ=.19画像幅)。L/C固定、h最大30°回転、色域8段+18二分制限。黄中心RGB差0、緑平均Δh14.554°、黄までab距離.103961→.112231(+7.96%)、ユーザーは彩度がきついと評価。強度.35でΔh5.09388°、距離+2.32%、きつさ軽減。彩度/色彩豊かさ改善未証明、他写真/RAW未検証。原本 ShadeWave_ColorResonance_P0.zip。

## 5 自動選択・光学混色研究 R1–56（独立研究）
正本 docs/color-research-handoff.md / color-research-interim-r56.md / color-selection-literature-restart.md。色彩所属m、光学混色率α、信頼度q、階調応答g、編集強度を別変数。素材編集と観測色編集を区別。I=Σα_i F_i+ε, α_i≥0, Σα_i=1。理想編集 I'=I+Σα_i[T_i(F_i)−F_i]（残差ε保持）。非線形Tでは I+m[T(I)−I] と非同値。二端点射影は局所近似、実ボケはPSF空間積分、反射/透過/遮蔽を含む。同一RGBが純色でも混色でもあり得る。再ぼかしは独立観測でない。R2同一観測反例：理想変位差RMS .08599648、決定論RGB写像のminimax≥.04299824。追加正負スポイトは曖昧性を減らすが完全識別不可。
### 選択推定の基礎（AdaptiveSelection P0–P2）
P0：13×13近傍Gaussian対照。画像層化grid、他2軸で条件付け1D密度、正規化bin .05、Gaussian σ.2、クリック近傍modeと谷/裾→軸別smoothstep積。6族×40、各8000対象/外、対象外平均重みh差 .1012→.0035、同h L差 .0287→.0016、重複h .5534→.6491悪化。谷なしfallback。実写黄(1224,528)core .88345→.98201、橙過選択。P1：scaled OKLab full covariance GMM、3600標本、BIC K=1..4合成/1..8実写、クリック/近傍所属で成分、Mahalanobis 2.5–4 taper。guard K>1,converged,所属≥.65,max Bhattacharyya≤.55。独立10条件×24、相関改善・重複h .560→.983悪化。90px既知α ramp 4条件：MAE old/axis/GMM .16925/.31845/.30792、最大傾斜比平均1.5088/5.3229/9.2762。guard通過でも失敗。分類所属≠α。
P2：GMM重み>.9/<.02、σ3低勾配（MAD代理閾値）、2px erosionでF/B純色seed。近傍2px平滑色→最近傍種伝播→σ3平滑、αhat=clip((I−B)·(F−B)/||F−B||²,0,1)。残差・端点距離・seed距離で連続fallback。種<16またはguard不合格もfallback。成分編集 I+αhat[T(F)−F]。元ZIP未回収につき閾値・fallback曲線詳細は原記録/コード優先。
### R1–33 の採否（個別条件・数値は詳細正本）
R1–3 凸結合・局所affine変位・幾何palette：3/4色混合に有効、内部純色/混色非識別。R3保持。R4–6 局所mattingは近接色に有効、遠隔同色島に弱い、単純graph過伝播、正負点の有界証拠は第三色誤選択抑制候補。R7 L依存除去/順序制約は広域意図に有効・狭域LCh意図に悪化。R8 量子着想overlap=古典二乗内積、密度適応metricのみ条件保持。R9–20 光学/色線/再ぼかし/方向/質感補助証拠、同一観測反例、R20同族BA~.75・未知円形~.52–.59、分類gate強制不可。既知PSF倍率の二観測は条件付き有効、実撮影未検証。R21–23 17正点と6正負は別評価、固定平均は最良単独をほぼ超えず、局所適応は同族優位/未知弱い。R23分布距離は変則族改善、新形状でR3に劣る。成分別変位4操作改善傾向。R24–33 領域router・正負合成・分類gate・自然素材人工合成・解像度依存。gate多数悪化、R26領域route/R27 signed/R33後段保護/成分別を条件保持。R32 2倍bilinear 7枚の共通選択差 base/palette/global/region .004685/.104515/.063108/.063841。固定窓依存。
### R34–37 固定スケール・モザイク [確] 部品・可視化採用／製品未実装
R34 88×144 linear sRGB→area2、6族×3。残差復元 m=clip(up(region_low)+base_native−up(base_low),0,1)（ここでclipは所属のみ）。joint bilateral 4×4近傍OKLab σ.025。低解像度paletteを元RGBへ転送。MAE base/native/fixed bilinear/joint/fixed palette/residual .272295/.094852/.125996/.124518/.136476/.098402。細線 residual .007442 vs bilinear .021333；texture residual .091975 vs base .063387悪化。共通Plan read-only source/mask、key=source/mask/shape/dtype/spot/method/model/version/linear-sRGB content hash。6seed×4操作×direct/component=48、31px tile vs full bitwise一致、preview=area2(full)一致、amount0 identity。別スケール推定一致・性能未証明。実装時key解析前生成、halo/メモリ考慮。
R35 4/8px格子平均（端replicate）、局所線形RGB guided radius4/8 eps1e−5、半block位相、残差、SLIC OKLab compactness .15 約64px/領域→R3幾何palette→元RGB所属。6族×4seed(4–7)。MAE native .129395/grid4 residual .119115/grid8 residual .188988/SLIC transfer .133159。細線/質感で最良方式異なる。固定平均・全域平均モザイクの一律採用不可。
R36 同6族×seed8–11、8px grid/SLIC、各セルμRGB,Σ,主軸、主軸射影median二分→2実測部分平均+標本数。最大4色greedy幾何palette→元RGB simplex転送/ガイド復元。セルRGB MSE mean/two grid .000621070/.000221529、SLIC .000500581/.000185763。選択MAE grid .131025/.132689、SLIC .133962/.129399、native17 .081808。2色化は表現改善だが選択万能でない。Color Mosaic/Structure/Components/Adjustment Map、粒度調整/元画像切替を採用。
R37 SLIC 4/8/16px、隣接尺度画素重複疎行列、粗所属を重複面積正規化で細へ転送、3尺度平均・guided・残差・不一致適応(.15)比較。黄領域4169/1056/244、複数親43.44/72.63%、最大重複率88.88/85.05%→独立SLICは木でない。6族×seed12–15、MAE base/native/fine/graph_adaptive .189136/.086915/.127837/.134673。グラフ平均は細単独を超えない。多粒度の持続性/分裂/結合/残差から構造発見へ。物理レイヤーを主張しない。
### R38–56 実写の失敗と到達点
基準：黄JPEG2048×1365、強補正、同要求量とcore達成強度整合を分ける。HF（高周波変位）やROI平均は診断値で自然さ/alpha真値ではない。数値だけで僅差候補を棄却しない。
| R | 方法・条件／主要既報値 | 判断 |
|---|---|---|
|38|A direct/B graph+成分+保護、core ΔL=.12185649整合。緑方向max(−Δa,0)平均 gamut前 .0000330/.0000342→後 .001833/.003169、緑ROI ΔL .005805/.000738。C direct+保護/D σ18高L低C支持（L .70–.90,C .03–.15）、別crop。E固定ab・L cap二分16・肩 cap*r/(cap+r)、core .085326で未整合|全候補不自然。負a変化は黄の脱彩度でも発生|
|39–40|探索/保護/積の可視化、中心重み旧.982/探索.466/保護後.466、全平均.327/.326/.147、>.5面積.340/.145/.041|保護が滑らかな境界を硬化。保護なしB/D色境界改善、明度境界残る。操作属性依存の選択を検討|
|41–43|B L選択なし/C明部のみ緩和。R42 D明暗/E低C/F応答探索 core .2015/.2015/.2027, 緑 .0155/.0191/.0148 (B .2031/.0182)。R43 G明部/H暗部/I両端を最大75%強化、core≈.2031、緑 .01950/.01842/.01973|B範囲理想/C自然。R43差小。ATR独立|
|44|葉脈J/外周Kスポイト、core重みB/J/K .992/.944/.877、ΔL .2031/.1951/.1838、緑 .0182/.0191/.0096|漏れ減は強度低下も伴う|
|45|共通mask、旧/遅肩/早肩 core .1951/.1820/.1170、完全白315793/18/18|白数低減でなく橙側の遷移拡張が要求|
|46–47|既存白固定、距離減衰8/24px、局所5–72px・双方向・統合H。R47 E/F/G/H完全白419666/408846/320737/328213、追加明化816226/822587/264313/697604、暗化0/0/323072/96085|Hを比較基準。左右で適切な幅/符号が異なる、PSF測定でない|
|48–49|Hにblur gate Gaussian σ3/8混合.65；M'=M+λG max(blur(M)−M,0), σ8/16、平均増加.151/.178%|Hを好む。混色maskの境界が立ちノイジー、後処理を主方式にしない|
|50–51|選択前線形RGB明度guide局所回帰σ2/5、方向保持O/P。HF H .01054→M/N .00795/.00796、O/P .00895/.00840|O候補、根本解決なし|
|52|局所成分σ24/64、4構造×6条件×4操作、direct→component MAE 均質 .00470→.00203、質感 .00531→.00301、近色 .06881/素材変化 .05136はfallback不変|旧合成再利用、実写残留あり|
|53|H端から内部F/外部Bを推定し残留色探索、S=64px/σ24,T=128px/σ48、追加重み>.1 274353/346064画素、既存白変更0|Tで緑にかかる下側以外は十分との目視。固定白目標・8bit H依存、限定成功|
|54|遠隔色相U/V、近似h≤20°変更なし、>.1 6027/22011、変更94686/124745|目視差なし。T維持|
|55|V/係数積→minのW/信頼度sqrtのX、>.1 22011/28365/44654、crop RGB差>10 673/951/4615|目視改善未確定、漏れ増懸念|
|56|_IMG2338.DNG, IMGP2139.PEF, IMGP2166.PEF、LibRaw16bit linear展開6022×4024/6020×4016/6020×4016→長辺2048解析、赤実/絵馬pink/落葉橙。A/H/T/直接係数1。平均所属4.50/35.46/7.10%、T対H 8bit任一ch差>10:78375/755007/54985、H完全白601/0/0|絵馬・落葉の過剰白化でT汎用化失敗。旧白化演算不採用。RAW入力だが最終8bit依存|

### R57 再開アルゴリズム [候・未実行]
1. 入力Iの線形float作業域を維持。上流から対象編集の選択/成分/信頼度を推定し固定（色彩所属m≠α）。Hを同一操作で再現し、対象操作のみの D_H=H(I)−I を保存。
2. R53残留探索の境界支持を利用候補とし、内部・外部の代表成分F/Bおよび局所混合率αを推定。二端点射影・多成分simplex・残差/純色反例/低C信頼度を比較。固定白へのベクトルは禁止。
3. 同じ編集T_editをFに適用、d_F=T_edit(F)−F, D_mix=α d_F（複数成分ならΣα_i d_i、必要なら粗マスクを一度適用）。I_new=I+D_H+q(D_mix−D_H), q∈[0,1]は信頼度付き残留境界支持。q=0→H、q=1→成分モデル、二重補正なし。未確定なのはF/B/α/qの具体推定・閾値。原本なしにR53の厳密再現を断言しない。
4. A/H/旧T（負対照）/成分のみ/合成。黄+R56の3枚+未使用独立画像、L/C/h±、0/弱/通常/強、同要求量および等達成強度。ゼロexact、背景変位、残留、勾配/局所構造、色域前後、同位置A/B（照明・倍率固定）、白以外の色変化/暗化で成立必須。合成既知α＋素材変化・近似色・細線・ノイズ・多成分を含める。過適合回避。HDR/負値/ProPhoto/ICC/全解像度/M1/preview-export別gate。

## 6 ATR 適応型階調応答（独立研究）
L'=L+m g(L), m∈[0,1]固定選択、g=要求属性の階調変位。∇L'=(1+m g')∇L+g∇m。T=L+g単調でも第2項で局所反転。R7の選択性/anchor強度/全域順序の同時達成不能を尊重。R41 B/C、R42–43の数値は§5。操作属性の距離係数1/.5/.25/0を比較（明度編集のL寄与弱化、色相編集に無条件転用しない）。暗部低Cと明部白混合/飽和を同一過程と仮定しない。自然さ、同素材内階調順序、局所contrast、多尺度構造、色彩/境界連続性、編集意図を別目的とし、無補正解を避ける。画像適応曲線自動探索は仮説（目的関数の正確な係数・最適化方法は原本回収/追加設計が必要）。将来既存明度/ハイライト/シャドウへ応用。クロマ独立slider、構造適応Vibranceは未実装候補。

## 7 検証・資産・再現
- GitHub入口 research/archive/chat-archive/README.md, ASSET_MANIFEST.md, color-structure/rounds.json。コード正本 research/archive/acm-lab/experiments/（gamut_reference.py, real_benchmark.py, matched_benchmark.py, geometry.py, igc_reachability_benchmark.py, flow.py, secant.py, local_envelope.py, output_mapping.py, acm_generalized.py, acm_mixture_candidate.py, mixture_field_reference.py）。各reportと依存、固定/mnt/dataパスを確認。
- ローカル research: (=~/ResearchData) の ShadeWave/chat-archive/<track>/archives/,datasets/{raw,originals,synthetic,ground-truth},experiments/<ID>/{src,results,masks,metrics.json,config.json,README.md}。原本ZIP保存→SHA256/size/来歴/ライセンス→分類・検証。rclone copy SOURCE DEST --immutable --dry-run →同command dry-run解除→rclone check SOURCE DEST --one-way --download。原本を削除/上書きしない、sync/move/purge禁止、写真/RAW/認証Git非公開。
- 入力名：_DSF9281.jpg/.RAF（前ボケ黄葉）、_DSF9353.JPG/.RAF（ガラス反射）、IMGP1299（高彩度赤、実ファイル名/拡張子要確認）、R56 3 RAWは§5。元ICC/現像条件/解像度/スポイト/ROI/seed/operation/strength/コードcommit/依存/log/結果/目視/採否を台帳化。入力と成果の対応未確認はmissingと記録。回収済みZIP：ShadeWave_color_research_handoff_2026-11-29(2).zip（Harmony08・Python/JSON・ACM evidence、§7.1）。その他原本未回収ZIP：ShadeWave_IGC_real_2026-11-29.zip, Phase3/4/5/6/7, ColorResonance_P0, ColorWheel_P0, ColorStructure_Lab_v0.1–.4, AdaptiveSelection_P0–P2, ColorCouncil R1–56（まとめZIP含む、全存在未確認）。正確名はdocs記録を参照。
- 数値・視覚gate：NaN/Inf・zero exact・出力bounds・色相/階調単調性・局所勾配・背景漏れ・既知αの誤差・意図達成を分離。等要求と等達成を区別。強補正はストレス試験。実写真値なし、単独評価者、HF/RGB差は知覚の真値でない。全画面+同位置等倍crop、同じ倍率/照明、必要時blind。小差はユーザー判断、102組の反復要求不要。前提破壊と反証を別役割として常設（単一モデル役割分担、独立AI合議の証拠なし）。既存研究RGBXY, Statistical Color Separation, Antialiased Edit Propagation, ColorfulCurves, closed-form/KNN/information-flow matting, SLIC, guided filtering, PSF; 原著再現・新規性・市販優越未証明。

### 7.1 回収原本・再現手順（2026-11-30更新）
元ZIPを保存済みMacから `research:ShadeWave/chat-archive/shared/archives/` にimmutable copy。以下は今回の添付ZIPの検査結果。ZIP内CRC正常、SHA256SUMS.txtの35件全一致。元ZIP SHA-256 `265c23adaf63919920c52c076a84ce06c643385d5fc002955a7540c9d1cc3cde`。Harmony08・ACM初期設計はGit blob一致確認済み。他の実験資産はGitHub一部保存、全件Git反映済みとはしない。ACM evidenceはprivate。ZIP自体を保管すれば全35原本の再回収が可能。

再現コマンド（ZIP展開先で、元データを別ディレクトリに複製してから実施。出力JSON上書き防止）：
```sh
shasum -a 256 -c SHA256SUMS.txt
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy opencv-python-headless Pillow
python acm_generalized_test.py
# 以下、元JPEGを実験用コピーで指定
python acm_candidate_test.py /path/to/_DSF9281.jpg ./candidate-rerun
python acm_auto_endpoint_test.py /path/to/_DSF9281.jpg ./anchors-rerun 512
python acm_generalized_real.py /path/to/_DSF9281.jpg ./generalized-real-rerun.json
```
confidence系は同階層 `_DSF9281.jpg` を要求、一部旧スクリプトは /mnt/data 固定。実行前に各 `__main__` と出力先を確認。元ZIPは上書き禁止。依存の厳密バージョン未固定。初期Labのrequirementsは§2.2。

原本ハッシュ台帳（ZIP内相対パス、bytes、SHA-256。全件実測）：

|原本|bytes|SHA-256|
|---|---:|---|
|`acm_auto_endpoint_synthetic.py`|1178|`97886f8aa6f9a629e9ccdf98057df23908b798fb9f41eb8351a01ef58aea4b80`|
|`acm_auto_endpoint_test.py`|3567|`6dcffdcecbddc52904ada6f75863a241ace8a1d51817f8f6408f1517f524c5d8`|
|`acm_candidate_test.py`|4870|`d7d1fe99a4770a7d4bc98a16f9d2084d1fd166b95f13f92008ddcc20469ef3e1`|
|`acm_confidence_benchmark.py`|3391|`347b1f4a7f00e13657d3c7c3247af836831957fa504bcc655349a787f1f1c93d`|
|`acm_confidence_counterexample.py`|851|`028cceda600a9fc24933c35ee5be52021d306a7dd2a40f55998084a0c15ecb61`|
|`acm_confidence_v2_benchmark.py`|3418|`e146a561e3707ce14c542e65964feffb85c9f3ee8392a80bdea3cb96926786bc`|
|`acm_confidence_v3_benchmark.py`|3475|`c10f706530e6a9e132e6f0dac580b558fab10c9cd1ed2083e9d1cb948874a7ec`|
|`acm_confidence_v3_counterexample.py`|854|`eaa91f7ad4346b4fb17cda3333b6c56ad5358aa01e13d62ad33c5e8c23b33ad5`|
|`acm_generalized.py`|4672|`d2eeb03c8f9a5e46b8e06eb7f0e28eea86317942de4bf9a9ced07f96163861c3`|
|`acm_generalized_real.py`|923|`9222ee790ea6667bce55d593f6479bfac778526545d64908e4f9905cb41b8ccc`|
|`acm_generalized_test.py`|3810|`720705ab6dd8250ec528bcdeb9c981b389c1d777997b6a4153cc42197a3191e9`|
|`acm_joint_boundary_benchmark.py`|4961|`f76e4348b83b2863f4b969bdbcfb21465cad013b7fad7b2f1f6546b42248c7d7`|
|`acm_leakage_test.py`|2180|`f9f66744083be526606404e290af3c346c078cf35c32e63dbc42603a5886704c`|
|`acm_mixed_real_benchmark.py`|5880|`ec19d515a9d241b512bbb80f4c0dec694c0862c909e9d998f3dd9ef4bd092332`|
|`acm_mixture_candidate.py`|4408|`487e049be8d2c558711ade4d87d4c2e38432af4522e5aee684206bed4c2966da`|
|`acm_unknown_mixture_benchmark.py`|5200|`0f669c8df376edba659c9bc49d363640be286c27b39d63c47555dce0fe291f85`|
|`acm_confidence_results.json`|11652|`cb5f9f40417784f35b01b505cb5b926533f42d296cfc0592bc05fdb7d52583a9`|
|`acm_confidence_v2_results.json`|11662|`1c5db5e6b9832629dee4558c40ef3a2cf6f1a881ece0d80d8fd7a769bea2ef42`|
|`acm_confidence_v3_results.json`|11654|`6af1d827360477c5c3a2add60bcae53eb92f102a98facaa9a15c2f8031d31996`|
|`acm_generalized_real_results.json`|2679|`d136febe9c4c5dbe675841433cc5af1354270d5f9144b8dd44ae2ceaeabd7f3b`|
|`acm_generalized_results.json`|113626|`cc97f7bf557eb3d3fea9d3207c4a25e22ca517e7cd26aa17f30ae2666fe1639a`|
|`acm_joint_boundary_results.json`|9333|`84c666c64ffaf740868809e5a0bf34e711477513c94b854b456fab8dacd6803c`|
|`acm_joint_boundary_results_512.json`|9390|`f372d685b86b53ee800ddff368610b40a966016059283be4f584e0750eebbf2d`|
|`acm_mixed_real_results.json`|12323|`cdf90807585809f97a5335ad3ff3dddb267f468b6acd4c0aac91ba5beb483301`|
|`acm_unknown_mixture_results.json`|23111|`db911ed81caa6ccf0bf4be74ae5b245b6576c8403e1f0c9da739e37741451ac8`|
|`acm_confidence_counterexamples.json`|778|`5b9420df5cdfa7cb7ae13f114e95e26f7ab6688d730684d544ac80bd467410a0`|
|`acm_confidence_v3_counterexamples.json`|776|`8c6e8e7738100f66f5ed4a3218df3d6f5e957cde2711991e6217e41251cf6e0a`|
|`acm_completion/metrics.json`|11407|`d4d55b43556f44f61455ffbe4ec9d5386f7991fbfa1004a02753586eac6a7f40`|
|`acm_leakage/metrics.json`|1670|`cc7ea6d08427c179974da7d6d7cb750b2c1d038f2058094fbd3c25d9d41ff2b5`|
|`acm_auto_endpoint/metrics.json`|3524|`17ccf04060cb2b9bd731709085c6fa1fbde55ed1638ff08083039029de8e7f1e`|
|`acm_auto_endpoint/synthetic.json`|2456|`52f4e5e4d1854322ae49d59d1846b2cc6493e1a1d80c0a4fd0aaec8158bf0b4d`|
|`adaptive-color-mixer-design.md`|26339|`5da6052e56c7992565b255a2e4828686a4843d9d43214d3f6f0bdb1b562c88ee`|
|`shadewave_color_harmony_lab_v8.html`|44810|`26bd9f27c721b7366f3b68d6440952f32549a0d4efd7388db09e95385292247a`|
|`ACM_Lab_01.zip`|33198|`39377aaf7fbb98b330e7a610ceebb862cc2d8041abe76810a2cba93fcbd0ed50`|
|`ACM-evidence-2026-11-28.json`|171680|`da65c4bfe5af18d1ea7f3b2fb8b678ee65696e198b7b4afdbfe78862f44a1d89`|

## 8 この資料の限界
R1–33の個別実験・IGC新肩/flow/envelope・3点写像・製品Harmony候補評価の未確定部分は正本やコードへの参照を併用すること。本書は確認できた数式・主要設定・意思決定を短くまとめたもの。原本コード/全測定JSON/画像/RAW未回収部分の完全再現は不可能であり、未確認の数式や係数は補作していない。今回のv2作成で研究再実行、GitHub変更、ローカルResearchDataへの転送は行っていない。原本照合・保存済み計測JSONの再集計は実施。回収済みHarmony08とACMの計算式・原本台帳を追記した。
