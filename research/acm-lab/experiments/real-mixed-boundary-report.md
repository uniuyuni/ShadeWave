# ACM 実写混色境界 P0 — 2026-11-29

## User requirement
Main regression fixture is autumn foreground bokeh, brighten the large yellow blurred leaf with a natural transition. User explicitly clarified that same-color objects elsewhere are excluded by a coarse existing local mask; do not prioritize semantic segmentation or distant object protection. Second fixture is glass reflections, reserved for later safety evaluation because no requested edit was specified. Original JPEG/RAF assets stay private, not added to GitHub.

## Executed benchmark
Private source _DSF9281.jpg, 2048x1365, embedded ICC description sRGB, decoded and area-resampled in linear RGB to 1024x682. Python NumPy/OpenCV/Pillow, not actual Lightroom, not ShadeWave production engine. Reimplemented ACM OKLab fixed category scores and generic HLS hue weights; no clustering or empirical learned category model in this run. Same first-order brightness field m*L*(1-L), normalized to mean core delta L=.025/.05/.075, eight methods, 24 runs. Float32 OKLab and SDR output gamut tests, no RAF decoding. Original photo not published. Approximate coarse mask and ROIs chosen by investigator (not true alpha or ground truth): x,y normalized, local=smoothstep((x-.33)/.065)*smoothstep((y-.22)/.10), core .78<x<.94,.45<y<.67 (24600 px); boundary .46<y<.84 and abs(x-(.55-.30*(y-.46)))<.065, plus .50<x<.64,.77<y<.91 (47471 px). Local mask applied after smoothing. Same core mean delta L, not same perceptual total effect or boundary mean for all methods.
Gaussian smoothing of the *requested brightness change*, not of original image (sigma=4/12/24 px at width1024). Baseline out-of-gamut pixels use fixed-L chroma compression via 14 bisection iterations. Other modes spread reduction via dilation radius8 then Gaussian sigma4 and maximum with necessary reduction; soft-knee smoothing of minimum chroma reduction (width min(.025,deltaL/2), 15-step gamut search); convex linear RGB lift toward white (core brightness matched by bisection). No actual visual comparison performed.
Boundary high-frequency metric = RMS of delta OKLab minus Gaussian(delta OKLab,sigma=3). This is a proxy for edit-induced local changes, not a validated perceptual halo detector. Per-channel metrics are RMS, not Delta E thresholds.

## Strongest edit (.075 mean core delta L)
| mode | boundary HF all | L HF | ab HF | core chroma loss | boundary chroma loss | premap boundary out-of-gamut |
|---|---:|---:|---:|---:|---:|---:|
| HLS mask | .003350 | .005172 | .001859 | .000001 | .001575 | 19.20% |
| OKLab base | .003854 | .005896 | .002215 | .000000 | .006403 | 35.10% |
| delta sigma4 | .002773 | .000754 | .003355 | .000000 | .006850 | 35.99% |
| delta sigma12 | .002810 | .000151 | .003440 | .000001 | .006947 | 35.91% |
| delta sigma24 | .003016 | .000141 | .003693 | .000002 | .007391 | 35.49% |
| sigma12 + spread | .002449 | .000151 | .002997 | .000080 | .027781 | 35.91% |
| sigma12 + white lift | .004349 | .006927 | .002092 | .071227 | .053456 | 0% by convex construction |
| sigma12 + soft knee | .002713 | .000151 | .003321 | .001213 | .007994 | 35.91% |

Premap excursions do not imply final output clipping or sensor saturation. No independent final gamut verification in this run. HF brightness reduced 97.4% vs OKLab base with sigma12, but chromatic HF increases 55%. Spread improves aggregate HF further at the cost of desaturation. White lift rejected as primary mode because core chroma loss .0712 and higher HF. Soft knee modestly improves on hard chroma compression, not yet enough. Sigma4/12 candidate; resolution scaling and ROI sensitivity unknown. Numerical improvement cannot establish natural visual appearance. No image edit delivered, no subjective ratings requested, no production change. Original RAW assets preserved, glass fixture not yet processed. Code/results generated as private local Python/JSON files in conversation, not included in this commit.

## Next
Compare joint brightness/chroma displacement field with smooth gamut constraints, preserving near-core yellow chroma and original fine structure. Include synthetic known-alpha composition for accuracy and real photo for robustness. Separate working extended ProPhoto D50 from output gamut; do not import SDR clamps into RAW engine. Before choosing a default, test no-op, true final gamut, resolution invariance, matched core and boundary brightness, and a single visual comparison on foreground bokeh. User does not need to label many images or draw a detailed mask. No additional UI required.
