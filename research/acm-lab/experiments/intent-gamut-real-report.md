# IGC real-image follow-up — 2026-11-29

## Scope
Continues intent-gamut-control-report.md and docs/color-research-handoff.md. Original handoff archive restored; user re-uploaded 3 private JPEGs, all embedded sRGB, 2048x1365. Reuse ICC-aware loader and fixed ACM category score, not actual main application or Lightroom. Linear-light area resize width512. Same fixed target for all methods: C_target=C*exp(.55*p), p=category score times coarse mask (not identical to old linear RGB blended ACM). No repeated mixture experiment. Red IMGP1299: red category, ROI C>.18 and score>.4, n=70554; yellow _DSF9281: prior coarse mask smooth((x-.33)/.065)*smooth((y-.22)/.10), core x=.78-.94 y=.45-.67, n=6068; glass _DSF9353: orange category as diagnostic, ROI score>.35 and C>.025, n=75017, no user-specific edit intent. ROI selection is not independent ground truth. Fraction of requested out-of-gamut colors in these ROIs: red .998951, yellow 1, glass .001813. Not RAW clipping rates.

## Numerical results
Gain = mean per-pixel actual dC/requested dC, abs dL = mean absolute OKLab L change. Direction is RGB ray from input toward requested target; fixed = constant L/h C limit, nearest = equal-weight squared L/C error, soft = prior half-headroom exponential shoulder. P05 = fifth percentile output/input adjacent OKLab distance over ROI-neighbor pairs with input distance >.001. A diagnostic of local contrast, not perceptual proof. Results at same requested strength:
|fixture|mode|gain|mean dC|mean abs dL|P05|stall dC<1e-6|
|---|---|---:|---:|---:|---:|---:|
|red|direction|.035455|.002668|.000011|.909880|.045639|
|red|fixed|.035441|.002668|0|.908511|.045596|
|red|nearest|.135855|.011261|.020620|.393610|.000638|
|red|soft|.083251|.006605|.009425|.822360|.002622|
|yellow|direction|.000765|.000037|0|.992939|.508405|
|yellow|fixed|.000759|.000037|0|.992185|.508405|
|yellow|nearest|.041127|.002063|.009882|.955475|0|
|yellow|soft|.015194|.000751|.003484|.953155|0|
|glass|direction|.999695|.012389|0|1.000060|0|
|glass|fixed|.999690|.012389|0|1.000060|0|
|glass|nearest|.999703|.012389|.000002|1.000060|0|
|glass|soft|.999703|.012389|.000002|1.000060|0|

Yellow mask=0 RGB exactly unchanged; no evaluation of green leakage inside mask or mixed-boundary fidelity. Yellow nearest increases mean L .009882 (not necessarily lower L; actual direction depends on hue/cusp). Red nearest mean signed dL .019759, abs dL P95 .033584. Max excursion across methods/fixtures ~2e-10, nearest ~5.03e-12. Fixed/nearest/soft maintain OKLab hue within numerical precision. Nearest feasible target maximum error ~9e-16; soft attenuates some feasible requests (red max .013159, yellow .010023). Scalar reference checked 64 random out-of-gamut ROI points per fixture, max OKLab deviation from vectorized nearest 4.83e-9, not a global certificate. Vectorized solver assumes connected positive RGB ray t=C/L within [0,4], 97 grid points plus t0, local ternary refinement; general disconnected blue/cusp behavior and all-space numerical guarantees not established. No full-res, arbitrary ICC, HDR, M1 or production testing.

## Matched achieved strength and anchored shoulder
Calibrate nearest request multiplier on deterministic 8192 red ROI sample (seed901, 12 bisections), verify full ROI. Scale .448364, mean dC .006548 vs prior soft .006605, difference -0.87%. Matched nearest P05 .630217 vs soft .822360. However adjacent gradient magnitude change RMS matched nearest .002931 vs soft .003528 (lower better); no universal improvement. Full nearest RMS .005441.
New anchored shoulder: F=available fixed-L chroma gain (computed as min(request, fixed cap)); H=sampled hue-slice maximum C-C0, clipped to >=0. For d<=F, g=d; else g=F+(H-F)*(1-exp(-(d-F)/(H-F))), with H<=F handled by zero residual capacity. g is C1 at F when H>F, monotone for fixed F,H. Then use nearest objective with target C0+g. No new UI coefficient. This preserves fixed-L feasible targets, unlike earlier half-headroom soft. It does not guarantee C1 in hue/lightness or actual image gradients, global monotonicity, or equal achieved strength.
Red anchored same initial request: mean dC .006099 (7.7% average request retained), mean abs dL .008158, P05 .831998, median gradient ratio .963031, gradient RMS .003300, max feasible target error 6.21e-17, max gamut excursion 2.65e-12. Gain is 7.66% smaller than prior soft in mean dC, so not matched to it. Do not claim anchored beats matched nearest at equal strength. Anchored evaluated on red only. Reference nearest remains comparator; anchored is candidate for feasible-target-preserving shoulder. No change to default ACM, no product integration or deployment.

## Reproduction
All private JPEGs and comparison images stay outside repository. Use Python NumPy, SciPy, OpenCV, Pillow. In experiments directory:
  python real_benchmark.py /private/IMGP1299.JPG /private/_DSF9281.jpg /private/_DSF9353.JPG
  python matched_benchmark.py /private/IMGP1299.JPG
The scripts generate private JPEG comparison sheets, metrics JSON and log locally; DO NOT git add rendered photos. Same actual executed core files saved: gamut_reference.py blob 39786e58e884b2bb0a0717660a0014c177078ac6, real_benchmark.py 58b318d81b6b04dfee97ffcda30fca826330a5ee, matched_benchmark.py 2368b0cf62513a4685d303988ad97a526213d2b3. acm_candidate_test.py restored from original archive for shared ICC loader; depends on acm_mixture_candidate.py and acm_generalized.py. Prior reports remain valid for their scope. Chat ZIP ShadeWave_IGC_real_2026-11-29.zip contains executed code, dependencies and full metric JSON, not photos. Code is research only, not new ACM Lab deployment.

## Next
1. Extend anchored and matched comparisons across the existing hue/space synthetic fixtures, hue sweeps, fixed-C L ramps and dark/blue/cusp counterexamples; verify feasibility and slider monotonicity. No unneeded parameter sweeps or 102-rating campaign.
2. Examine local gradient/Jacobian preservation at matched achieved dC, with robust statistics not only P05. Avoid treating reduced strength as improvement. Then check yellow/glass anchored and selected full-resolution red crop.
3. Separate display-intent enhancement from final gamut mapping for already-out-of-gamut inputs; preserve signed extended ProPhoto scene data and existing color selection/mixture contracts. Test output ICC and tone/gamut order. Do not use bounded SDR research as RAW clamp.
4. A small visual comparison only when required, then actual current main pipeline integration and performance. Previous mixed-boundary leakage investigation remains opt-in, not re-opened by this C+ diagnostic.
