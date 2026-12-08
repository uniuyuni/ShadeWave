# Color Structure Lab — 自動色選択の文献再調査（2026-11-29）
## 背景
AdaptiveSelection P0–P3 はすべて採用見送り。色の分類所属、光学混色率、編集意図を同一のスカラーとして扱うと純色保護と境界連続性が衝突する。GMMの係数探索は一旦停止。既存UI・ACM既定・IGC/PYMの採否は維持。既存設計に列挙済みのRGBXY・ColorfulCurves・LoCoPalettesも今回は演算の比較基準として再評価する。今回の調査は著者サイト・出版社・公開要旨、入手できたHTML本文に基づく。全論文全文精読・実装再現・ライセンス確認は未実施。

## 優先文献
1. Efficient antialiased edit propagation for images and videos (2012), https://www.sciencedirect.com/science/article/abs/pii/S0097849312001367 — 混色境界画素を近隣画素の線形補間で表し、元の混色画素に直接編集伝播を適用せず、近隣画素の編集結果を補間。P1–P3の偽輪郭に直接対応する発想。幅広い光学ボケへの適用性は未確認。
2. Unmixing-Based Soft Color Segmentation for Image Manipulation (Aksoy et al., 2017), https://yaksoy.github.io/scs/ DOI 10.1145/3002176 — 統計的色モデル、自動ソフト色レイヤー分解、色再推定。色分解の評価基準に重要。物理的な素材の真値を得る保証ではない。
3. Efficient palette-based decomposition and recoloring of images via RGBXY-space geometry (Tan et al., 2018), https://cragl.cs.gmu.edu/fastlayers/ DOI 10.1145/3272127.3275054 — 5次元RGBXY幾何・RGBパレットの2段階凸結合。Python実装・Webデモ公開。著者報告の前処理後6MP/20msは当環境やRAWの測定値ではない。最初の実装比較候補。内部パレット数とUIの3点は独立。
4. Manifold Preserving Edit Propagation (Chen et al., 2012), https://gruvi.cs.sfu.ca/publications/ と Efficient manifold preserving edit propagation with adaptive neighborhood size (Ma & Xu, 2014), DOI 10.1016/j.cag.2013.10.013 — LLEで局所線形関係を保存、疎な編集制約から伝播。後者は近傍数適応とクラスタ化による高速化。RGBXYとの独立対照。
5. ColorfulCurves (Chao et al., 2023), https://cragl.cs.gmu.edu/colorfulcurves/ DOI 10.1145/3592405 — 色相・クロマパレットと色別明度カーブ、L2,1疎最適化による画素制約。現在のLabに直結。彩度カーブの実現はShadeWave側の追加研究。コード・Webデモ公開。
6. LoCoPalettes (2023), https://doi.org/10.1111/cgf.14892 — 全体パレットで解けない局所制約を局所パレット・意味的階層へ分割。公開コード https://github.com/tedchao/LoCoPalettes 。任意の色選択と物体選択を区別し、意味分割は必要時の候補。
7. Edit propagation via color palettes (2024), https://doi.org/10.1016/j.cag.2024.01.002 — パレットの混合重みと疎な画素編集を小規模最適化で結合。追加/除外スポイトの制約設計の参考。
8. A Blind Color Separation Model for Faithful Palette-Based Image Recoloring (Zhang et al., 2022), https://repository.hkust.edu.hk/ir/Record/1783.1-152738 DOI 10.1109/TMM.2021.3067463 — 色漏れ、変形、編集意図への不忠実性を直接対象とする分解prior。全文確認を優先し、要旨から3つのpriorの詳細を推測しない。
9. An Improved Geometric Approach for Palette-based Image Decomposition and Recoloring (Wang et al., 2019), https://doi.org/10.1111/cgf.13812 — 凸包頂点が実在色を代表しない問題、非凸多面体とmean value coordinates。公開コード https://github.com/amberwangyili/palette-refine 。RGBXYの弱点対照。
10. A Closed-Form Solution to Natural Image Matting (Levin et al., 2008), https://pubmed.ncbi.nlm.nih.gov/18084055/ DOI 10.1109/TPAMI.2007.1177 — 局所色線仮定・matting Laplacian、疎な前景背景制約。再現研究 https://www.ipol.im/pub/pre/532/ 。二層の正解alphaを必要とする合成試験用対照、全体色編集とは区別。
11. Interactive local adjustment of tonal values (2006), https://doi.org/10.1145/1141911.1141936 — 疎な指定をエッジ配慮エネルギーで伝播。HDRも対象。色差ベースの伝播と比較。
12. User-Assisted Intrinsic Images (2009) — 照明/反射率分離をユーザー制約で補助。単写の識別不能性を理解する参考。物理分離を必須にしない。
13. Fast Soft Color Segmentation (2020), https://openaccess.thecvf.com/content_CVPR_2020/html/Akimoto_Fast_Soft_Color_Segmentation_CVPR_2020_paper.html — 学習型RGBA分解、コード https://github.com/pfnet-research/FSCS 。M1実行、モデル/ライセンス、HDR汎化は未確認。
14. PASTEL (2026-11-13出版社初出), https://doi.org/10.1111/cgf.70638 — パレット親和性の正規化とレイヤー別残差で質感を維持する学習型分解。https://diglib.cgv.tugraz.at/items/1f3e867a-676f-40f7-a592-4dfc80cb589d に論文・補足掲載。コード/モデル未確認。最新候補であり優越は未検証。
15. Semantic Palette-Guided Color Propagation (2025 preprint), https://arxiv.org/abs/2506.01441 — 色・意味特徴のパレットを介した編集伝播。意味情報は任意の補助手段であり、色編集に常時強制しない。

## 次の実験（提案、未実施）
A. 公開実装のRGBXYをまず再現。旧P0–P3 fixtureと同じ画像・スポイト、独立の3/4色混合、単一素材の色変化、異なる位置の同色、極端カーブ、実写赤/黄/ガラスで比較。B. Antialias MapまたはLLE伝播を独立対照とし、混合の線形整合性 T(sum w_i x_i) と sum w_i T(x_i) の違いを評価。後者は成分編集の意図に限る。C. ColorfulCurvesから色別明度写像、疎制約を比較。D. 色分解の再構成誤差だけでは正しい編集を保証しないので、既知混合の編集RGB誤差、非対象漏れ、境界勾配、素材内部階調、実際の補正強度一致、追加スポイトの順序/重複不変性、無編集exact identityを評価。単一素材か混色か識別不能な場合は追加指示/通常方式を選択可能にする。内部色基底は3点に固定しない。既存3点UIはそのまま。
候補の加法混合を x=sum w_i p_i+r, w_i>=0,sum w_i=1 として、x'=x+sum w_i(T_i(p_i)-p_i) とするのは次の比較仮説。残差r固定はno-op・再構成には有利だが、明度カーブが残差にどう作用するか、純色内質感維持、HDR/負値は未解決。入力はsigned linear ProPhoto float32、作業域clipなし、出力ICCは分離。パレット幾何・知覚軸と線形RGB混合を混同しない。学習型は非学習基準より先に採用しない。既存P0–P3結果は破棄しない。今回コード実行・実写生成・製品改修なし。
