# Intent-aware gamut control (IGC) — research 2026-11-29

Follow docs/color-research-handoff.md, color-editing-integration-p0.md, generalized-mixture-report.md. This is a display-referred bounded C+ research reference, NOT a production output transform, RAW clamp, ACM integration or aesthetic validation. Keep float32 scene-linear ProPhoto D50 extended values. No change to earlier mixture or color-selection adoption decisions. No photos or secrets committed.

## Theory
References: https://bottosson.github.io/posts/gamutclipping/ (OKLab cubic hue slices), https://www.w3.org/TR/2026/CRD-css-color-4-20261118/ (constant hue/lightness mapping, local MINDE), https://docs.acescentral.com/system-components/output-transforms/technical-details/gamut-compression/ (two-dimensional perceptual compression), https://learn.microsoft.com/en-us/windows/win32/wcs/wcs-gamut-map-model-profile-schema-and-algorithms (lightness compensation). These are references, not claims of reproducing their implementations. Output gamut conversion and enhancement of an already in-gamut color are separate problems.

Given fixed hue h, initial (L0,C0), target T=C0 exp(.55 u), 0<=u<=1 (same generalized ACM reference scale), solve min (L-L0)^2+(C-T)^2 subject to RGB_destination in [0,1]^3 and C0<=C<=T. Equal OKLab unit weights are a provisional cost, not a calibrated perceptual preference. Exact optimum, if attained globally, has nondecreasing C for increasing T: if two optimal solutions violate order, each is feasible at both targets; adding the two optimality inequalities contradicts (T2-T1)(C2-C1)<0. The numerical reference is not a global-optimality certificate.

At L>0 define t=C/L, k=M_inv*[0,cos(h),sin(h)], v(t)=N_destination*(1+t*k)^3 (componentwise cube). RGB=L^3*v(t). Thus t is feasible for v>=0, Lmax(t)=max(v)^(-1/3), and L range for fixed t is [C0/t,min(Lmax,T/t)]. The optimum L at each t is clamp((L0+t*T)/(1+t^2), interval). This reduces the fixed-hue 2D search to 1D. Compute lower-bound polynomial roots, sample each positive interval (2049 points, t domain [0,4], not universally proven), refine best sample locally using bounded scalar minimization, include input direction and feasible exact target. Do not assume the blue hue slice is convex/connected. Check actual channel bounds. Exact feasible input no-op in L/C test; RGB/float32 and mask integration still need tests.

Soft comparison: H=sampled maximum C in hue slice minus C0. Requested increment d=T-C0 maps to g=d for d<=H/2, else H-H/2*exp(-2*(d-H/2)/H). H=0 returns input. This is C1 at the join and monotone for fixed H. Replace T by C0+g before minimization. Half-headroom onset is a provisional experimental choice, not a new UI parameter. It can attenuate already feasible edits; do not default it until this issue and hue/gradient behavior are resolved.

Other comparison: budgeted joint: |L-L0|<=d, sample available C headroom within band, same soft shoulder, then choose nearest feasible L at actual C using all cubic roots and intervals; smooth clamp width min(g/4,interval_width/2). Can brighten dark colors too much. Fixed-L baseline uses first connected cubic ray exit. RGB displacement baseline is a single straight RGB ray to same target, not actual product HSL.

## Executed results
Python NumPy/SciPy float64, rounded OKLab inverse matrices with exact inverses for tests, linear sRGB / Display P3 / Adobe RGB (1998) D65 matrix spaces, not arbitrary ICC. Broad initial comparison 72 hues every 5 deg x 3 spaces x 3 lightness (0.6 cusp L, cusp L, 55% from cusp to white) x 3 relative fixed-L chromas (.7,.95,1) x 5 strengths (0,.25,.5,.75,1) x 3 modes = 29160 point evaluations; 216 fixed-L ramps x 81 samples at u=.8. No joint control monotonicity failures on these discrete slider steps, max excursion 1.20e-14. At C>=.95 boundary, u=1, sRGB n=432, fixed-L mean request retained .035889 vs joint .391127, joint mean |dL| .047890, max .137471. P3 joint .422749 and AdobeRGB .427930. Budgeted joint is too aggressive in dark colors, not adopted.

Follow-up uses the existing 8 category centers [28,58,105,140,195,265,300,340], same lightness/chroma/strength protocol, 3 spaces and 5 modes = 5400 evaluations, 24 ramps x 21 points. Explicit upper C bound included. Table for u=1, C>=.95 fixed-L boundary, n=48 per space/mode (gain=mean achieved dC/requested dC, dL in OKLab units):
|space|mode|gain|mean abs dL|max abs dL|stall (dC<1e-6)|
|---|---|---:|---:|---:|---:|
|sRGB|fixed|.035889|0|0|.5|
|sRGB|RGB direction|.034621|.000015|.000147|.5|
|sRGB|budgeted joint|.408214|.051513|.127294|.166667|
|sRGB|nearest|.244608|.021050|.063980|.166667|
|sRGB|nearest+soft|.234314|.018674|.049408|.166667|
|P3|fixed|.035889|0|0|.5|
|P3|nearest|.269657|.024951|.066048|.166667|
|P3|nearest+soft|.258293|.022097|.051004|.166667|
|AdobeRGB|fixed|.035889|0|0|.5|
|AdobeRGB|nearest|.273411|.024007|.064883|.166667|
|AdobeRGB|nearest+soft|.263275|.021322|.050105|.166667|

sRGB dark: budgeted joint gain .398668 and mean |dL| .102787; nearest .164050 and .033835; nearest+soft .137525 and .026813. Bright: nearest .533885 and .029315; nearest+soft .529528 and .029209. At sampled cusp all modes retain ~.035889 from the .95 inputs and stall at boundary. Primary/secondary pure corners in all three spaces cannot gain fixed-hue C (within sampled reference). Red linear RGB (.8,0,0) has headroom by brightening; yellow (1,.9,.1) has headroom by lowering L. Edge color (1,.7,0) stalls in the budgeted joint test.

All 5400 follow-up evaluations max RGB excursion 5.26e-15; nearest/soft min gain 0, max gain overshoot 2.78e-17; no nonzero edit in u=0 reconstruction comparison (not a bit-exact production RGB roundtrip). No discrete C reversal with slider in joint/nearest/soft. Ramps: fixed-L baseline minimum adjacent OKLab distance ratio 0 (flattening); nearest minima sRGB .07796, P3 .66048, AdobeRGB .81917; soft .52445/.51451/.52278. These are selected constant-hue, constant input L ramps, not proof of global gradient or perceived naturalness. Max normalized second finite difference still >1 in some nearest+soft ramps; softness of scalar curve alone does not prove image continuity. No real JPEG retrieved in this chat, no RAF, no glass, no monitor ICC or M1 performance. The broad first-run summary log and the final follow-up code/metrics are in the chat ZIP; first-run full JSON was overwritten, not archived. No repeated mixture tests.

## Decision and next gates
Nearest cost formulation is the preferred reference; budgeted joint is not default; shoulder is a comparison candidate rather than an adopted curve. Do not promote any bounded operator to RAW editing or final output renderer. Unbounded ACM remains requested working-space transform, final output tone/gamut mapping must be evaluated independently and together (including already out-of-gamut input). For display-intent edits, freeze selection reference and apply same input strength, do not attenuate masks to claim improvement. Next evaluate local smooth constrained optimization without suppressing feasible edits, hue sweeps especially blue/cusp transitions, fixed-chroma lightness ramps, random HDR-to-SDR and destination conversion fixtures, zero-mask RGB exact no-op, and mixed-boundary preservation at equal achieved endpoint strength. Then use a small number of original red/yellow photos with ICC and verify visual appearance. No new mandatory slider, no actual app modifications, no deployment.
