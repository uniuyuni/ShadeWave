# ACM spatial selection benchmark — 2026-11-29

## 実験目的
色の選択を空間的に安定化するためのマスク後処理を評価する。色の見えそのもの（chromatic induction）とは分離する。正解は合成画像の生成時に設定した領域であり、人間が緑と呼ぶ領域の正解ではない。

## 方法
spatial-mask-benchmark.mjs: 現行 public/engine.js (0.4-icc.1) を直接実行、160x120 sRGB 8bit合成画像7種類、green選択、補正量0。mask画像から8bitの重みを復元する。基準はoklab_baseとoklab_adaptive。半径2px、空間sigma1.4pxのGaussian、OKLab距離sigma=.05のjoint bilateral、元マスクmを保持する抑制版 m'=m+.65*(1-|2m-1|)*(bilateral(m)-m)。パラメータは探索用の固定値で最適化していない。実験では画像に直接適用せず、マスクのみ比較。指標はIoU at .5、inside/outside平均重み、recall、同一正解領域内隣接画素の平均重み差(withinTV)。

| scene | adaptive IoU | blur | bilateral | anchored |
|---|---:|---:|---:|---:|
| clean | 1 | .9903 | 1 | 1 |
| noise | .9603 | .9869 | 1 | 1 |
| gradient | .4765 | .4682 | .4763 | .4762 |
| thin | 1 | .1235 | 1 | 1 |
| islands | 1 | .9472 | 1 | 1 |
| ambiguous | .7907 | .9954 | .9974 | .9434 |
| identical | .5184 | .5184 | .5184 | .5184 |

noise: withinTV .0334/.0055/.0063/.0188, outside .0002/.0048/.0004/.0002 (adaptive/blur/bilateral/anchored). thin: inside .7137/.3740/.7063/.7110. ambiguous: outside .3087/.3109/.3093/.2919, inside .6301/.6281/.6311/.6345. Thus a threshold IoU of .9974 can coexist with large soft-mask leakage. Gradient/identical cannot be solved by local smoothing. Identical represents indistinguishable chromaticities across a synthetic object boundary, not a failure of color recognition. Clean synthetic scenes use deliberately simple separable colors, so near-perfect results cannot establish natural-photo performance. No matched strength render test, human judgments, ICC wide gamut, runtime on M1, or resolution invariance test. 8bit mask quantization is only an artifact of the test interface; product processing should retain float32.

## 採用条件
Reject unconditional Gaussian smoothing. Joint bilateral is a candidate for noise-induced fragmentation, not an unconditional selection enhancement. Keep spatial filtering optional/off by default pending real rendering, thin low-contrast edges and multi-resolution tests. Preserve same upstream reference mask, separate spatial scale and preview tile halos; do not blur image or raw values. Do not add new UI controls unless needed. Avoid pretending the filter solves semantic object selection. Improve base color naming and uncertainty before strengthening propagation.

## 周辺色知覚
- Kanematsu & Koida 2022, https://doi.org/10.3389/fpsyg.2022.818149: direction/magnitude of induction depend on stimulus geometry and opponent channels. Raw data available from authors; no numeric human measurements retrieved here.
- Monnier & Shevell 2004, https://pubmed.ncbi.nlm.nih.gov/14992830/: near and far patterned induction can have opposite directions.
- Pei et al. 2025, https://doi.org/10.1002/col.22980: CIECAM16 extension with three experiments; source reports better prediction; raw data on request. Full equations/validation data not accessed here.
- He et al. 2013, https://pubmed.ncbi.nlm.nih.gov/23599054/: edge-preserving guided filtering as performance alternative.

For ACM, color induction may alter the classification feature, not the rendered RGB. Candidate only: q_eff=q + k_near*(near_mean-q) - k_far*(far_mean-q), with chromatic coordinates, neutral/edge confidence, bounded displacement and explicit reference viewing geometry. Zero gains reproduce baseline. Opposite signs reflect published effects qualitatively, not quantitative calibration; do not choose coefficients from synthetic object IoU. No default activation. Human reference data needed to assess category transition and uncertainty. If no usable data, defer rather than invent coefficients. Next engineering task: empirical naming LUT and smooth gamut constraints; compare render deltas at matched edit strength, guard against halo and clipping, maintain UI independence.

Status: JS benchmark executed against actual engine in V8; CLI wrapper and native runtime not executed. Research only; no modification to app, no deployment, no extra user rating.
