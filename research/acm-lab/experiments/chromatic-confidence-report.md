# ACM chromatic anchor reliability — 2026-11-29
Follow auto-chromatic-endpoints-report.md. Existing auto_anchors and mixture_field candidate reused unchanged. Compare normalized category prior, automatic projection prior, and convex blend p=R*p_auto+(1-R)*p_category using identical auto F and endpoint edit. Category prior is the existing simplified normalized yellow score, not production ACM or Lightroom. R=d²/(d²+12*sigma²+1e-12), motivated by variance 1/12 of uniform alpha and projected noise variance sigma²/d². This is a heuristic reliability weight, not calibrated probability or optimal blend with the category prior. The noise model is not verified. d=norm of anchor difference; sigma=1.4826*MAD of scalar residual in direction of anchor difference inside M>.99. V1 residual between raw and sigma12*width/1024 lowpass; V2 between sigma12 and sigma24. V3 same V2 with illumination-invariant q=(a/L,b/L), L floor 1e-6 (SDR only, dark/negative HDR handling not validated). Original auto anchors and priors still computed with ordinary OKLab ab. For positive linear RGB scaling k, OKLab scales k^(1/3), so a/L,b/L are invariant. A slow chromatic change is not distinguishable from a smooth mixture using color observations alone.

## Executed synthetic tests
192x128, five backgrounds, curved or overlapping boundaries, noise std .001/.006, texture amplitude .015, 20 cases each variant, 3 render modes. Ground truth alpha known, fixed foreground sRGB [.72,.64,.18], delta via endpoint_edit(F,.075). Seeds deterministic. RGB RMSE averaged across 4 cases per background:
|bg|category|auto|blend V1|blend V2|blend V3|
|---|---:|---:|---:|---:|---:|
|blue|.014711|.001316|.001302|.001315|.001315|
|green|.036149|.006156|.006412|.006167|.006164|
|ochre|.070911|.001763|.008511|.001809|.001811|
|near|.081428|.008146|.071077|.011044|.016451|
|same|.081581|.071348|.081485|.071513|.071720|
V1 rejects near-color true mixture excessively. V2/V3 mostly retain projection, but blend does not consistently beat automatic projection. Same-color cases cannot identify physical alpha; lower confidence does not imply lower oracle RMSE. V2 near R=.859-.983, same=.227-.405; V3 near=.713-.961, same=.219-.403.

## Counterexamples
Single material, no two-layer mixture: constant color with noise, achromatic positive illumination variation, slow chromatic variation (tanh and sinusoid). Both V2 and V3 produce a forced anchor split spanning prior 5th-95th percentiles 0 to 1.
|scene|R V2|R V3|
|---|---:|---:|
|flat|.27457|.26804|
|illumination|.99940|.07338|
|slow chroma tanh|.99993|.99993|
|slow chroma sine|.99731|.99730|
V3 helps reject pure multiplicative illumination, not arbitrary low-frequency chromatic drift. High R does NOT certify optical mixture. No statistically calibrated threshold or default switching adopted.

## Real bokeh
_DSF9281.jpg private ICC-aware linear resize width512; previous M and evaluation ROIs; core dL matched .071968. Average vegetation ROI dL category .085316, auto .002757, V1 blend .003206, V2 .003731, V3 .002847. Boundary dL auto .043582, V3 .043598; L HF .00117917/.00117910, ab HF .00024761/.00024768. V3 R=.999121. Slightly more leakage than auto alone, no practical gain on this image. No visual evaluation, no RAF, no glass, no resolution check. No image or private metadata uploaded.

## Decision
Reject claim of automatic reliable layer identification. Keep auto chromatic endpoint projection as optional local color-edit model, not recovered optical alpha; confidence can be a diagnostic/limited safeguard only, not default blend. Prioritize actual main pipeline integration as opt-in with ordinary ACM retained, ensure no forced split on degenerate distributions and no zero/NaN issues, preserve existing local masks. Further evaluation should test whether chromatic projection preserves color-edit intent for single-material gradients, and representative hues, rather than invent another hard threshold or promise layer recovery. No production changes or deployment. Executed Python code and JSON in chat attachments; not bundled here.