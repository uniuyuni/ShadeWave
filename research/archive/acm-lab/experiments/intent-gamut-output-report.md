# IGC Phase 7 — tone / output gamut cooperation (2026-11-29)
Follow intent-gamut-raw-diagnostic.md. Research only, no production edits, Web Lab deployment, or private image upload.

## Current main source audit
imageset.py blob a4bb2e4e86b216b2d7739d98dea16e05f5954727 uses libraw_enhanced postprocess ProPhotoRGB, AMaZE, output_bps=32, camera WB, gamma=(1,1), highlight_mode=5. no_auto_bright=True commented out; actual enhanced library defaults and camera profile not verified. EXR loader explicitly skips gamut mapping. export.py blob 3612019358a690c577bd8830d7e9f704dc04efa5 converts ProPhoto to destination linear RGB, named spaces apply_RGB_gamut_mapping then transfer and [0,1] clip (non-EXR); custom ICC matrix branch differs. EXR bypasses gamut mapping/encoding. effect_backends/colour_functions_reference.py default gamut_compress_preserve_luminance uses fixed Rec.709 weights for all destinations, scales deviations by .9 up to 10 times, then clips negative. Display transform uses different exact negative-only compression and preserves >1, also defaults to Rec.709 weights. Potential staircase at changes in iteration count and incorrect destination luminance for other primaries. Native backend parity, actual local checkout, monitor EDR/SDR and arbitrary ICC not verified. Do not blindly unify HDR preview and SDR export; only compare same target contract.

## Theory
Y=w dot x with destination matrix Y row normalized to white. T(x)=x/(1+max(Y,0)) is provisional shared tone target, not a new default look. Negative-only exact radial compression G(x)=Y+s(x-Y) with s=min(1,Y/(Y-min(x))) for Y>0 and negative channel. G is homogeneous and Y-preserving, so G(T(x))=T(G(x)) for Y>0. Maximum measured commutation error 1.78e-15. Does not generalize to upper bound, clipping, nonlinear chromaticity-dependent tone or arbitrary rendering. 
Radial SDR: d=x-Y, r=max(max(-d)/Y,max(d)/(1-Y)). Hard g=min(r,1); soft g=r up to k=.8 else k+(1-k)*(r-k)/(1-k+r-k). Output Y+(g/r)d. Preserves physical Y and destination linear RGB direction, NOT necessarily perceptual hue. Soft scalar C1 knee, not globally C1 across channel maxima; k experimental. Hard collapses beyond-capacity radial ramp; soft avoids exact collapse but attenuates feasible colors. Joint peak comparator negative-only compression then divide by (1+max RGB) trades Y for chromaticity, not same tone target.
New perceptual_Y: hold output Y and OKLab hue. t=C/L, v(t)=RGB(1,t cos h,t sin h), output RGB=Y*v(t)/(w dot v(t)). Search t in [0,t_input] with 35 bisections, retain feasible endpoint, identity for already feasible tone RGB. OKLab L adjusts to enforce Y. Bisection not proof of maximality/connectedness, especially blue. For invalid Y or L fallback to RGB radial (not hue guarantee). Use cubic inequalities v_i>=0 and (w dot v)-Y*v_i>=0 with positive denominator for exact connected interval in future. No universal monotonic/gradient guarantee.

## Executed comparison
Phase 6 LibRaw 0.21.4 block mean estimator (24x24, WB, exclude blocks with sample within 64 of nominal white), same approximate X-T5 matrix. Not demosaiced or calibrated final RAW output. Additionally exclude Y<=0 (clean positive-Y blocks PEF 41138, yellow 61811, glass 67001). 19125 positive-Y synthetic random signed RGB vectors, uniform [-.35,2] seed7. sRGB/P3/AdobeRGB, EV0/+2, seven modes. All modes share experimental tone target except joint_peak. export_proxy uses current Python negative mapper then linear clip AFTER shared tone (monotone transfer assumed), not actual whole app comparison. Output gamut fractions after tone at +2 EV: red 42.267/21.790/39.017%, yellow 40.237/6.853/5.365%, glass .651/.533/.543% (sRGB/P3/AdobeRGB).
sRGB +2 EV, Y MAE and C ratio on out-of-gamut clean blocks; hue P95 on all clean blocks with input C>.03 and output C>.001; grad P05 ratio on adjacent out-of-gamut block pairs with input OKLab distance>.001:
|fixture|mode|Y MAE|hue P95 deg|C ratio|grad P05|
|---|---|---:|---:|---:|---:|
|red|export_proxy|.04482|8.413|.84043|.22281|
|red|radial hard|~0|3.548|.77609|.36268|
|red|radial soft|~0|3.630|.73458|.35916|
|red|joint peak|.10498|1.309|.77776|.28900|
|red|perceptual_Y|~0|~0|.77520|.41322|
|yellow|export_proxy|.00982|5.567|.87115|.55787|
|yellow|radial hard|~0|5.302|.89096|.72273|
|yellow|radial soft|~0|5.713|.78362|.70842|
|yellow|joint peak|.09229|.271|.91516|.47908|
|yellow|perceptual_Y|~0|~0|.90679|.74533|
|glass|export_proxy|.01058|~0|.79047|.32807|
|glass|perceptual_Y|~0|~0|.72038|.28264|
All methods max excursion <=2.22e-16, perceptual_Y exact identity on feasible tone-mapped RGB, max mean Y error 5.16e-17, max tested hue P95 3.26e-13 degrees. Not max hue or global proof. Red EV0 export vs perceptual_Y grad P05 .73728/.61985 (worse), yellow .91591/.88117 (worse); no universal gradient superiority. No matched C strength, no visual or full-res test. Synthetic fixed Y=.4 chromatic ray with 301 samples up to 3x boundary: hard min adjacent OKLab distance 0 beyond boundary, soft min 9.66e-6 but feasible color shift up to .03356 Lab in synthetic EV0. Reject global soft and joint peak as defaults. Perceptual_Y priority comparator for preserving Y/h, not adopted; need smooth gradient preservation and exact connected interval. Existing C+ research unchanged.

## Reproduction and next
output_mapping.py executed Git blob 159147e9e161b146b97a24e7ae9f8e03a553f4e6, depends on gamut_reference.py. Complete benchmark.py, raw_blocks.py, raw_probe.py, metrics.json, ramp.json, run.log and README in private chat ZIP ShadeWave_IGC_phase7_2026-11-29.zip, no photographs. C ABI pointer specific to installed LibRaw. Next get actual ShadeWave float32 postprocess fixtures and current libraw_enhanced X-T5 profile, test cubic connected intervals at fixed Y/h, compare gradient/texture at matched achieved C, maintain HDR/EXR bypass, decide SDR preview/export contract and matrix ICC/native parity. No continued global parameter sweep or blue-specific research without real fixture. No main app changes.
