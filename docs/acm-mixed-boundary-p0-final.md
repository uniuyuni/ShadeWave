# ACM mixed-boundary P0 — research handoff (2026-11-29)

## Decision
Finish exploratory research and move to trial integration, not claim finished production ACM. Keep regular ACM as default. Add an optional mixed-boundary brightness path only; no mandatory semantic segmentation, trimap, explicit PSF fit, new slider or reflection separation. User provides a coarse existing local mask. Color name probability is not alpha. Preserve the existing HSL, color harmony and local mask interfaces; the UI can change independently.

## Model and implementation
For a two-layer linear-light model, desired edit D(x)=M(x) alpha(x) [T(F)-F]. Unknown F/B and alpha cannot generally be recovered uniquely. Reference approximation uses a representative foreground endpoint F, constant direction d=T(F)-F, and contribution proxy p=M*color_weight. Solve the strongly convex discrete problem
min_a 0.5||a-p||² + 0.5 ell² ||grad(a-p)||², 0<=a<=u.
u=M, optionally intersect with per-channel headroom in a bounded linear RGB space for a fixed d. I'=I+a*d. This preserves the supplied transition when feasible (not an independent estimate of optical alpha); the gradient penalty smooths departures from the prior, not original image or all gradients. Projected accelerated gradient, Lipschitz upper bound 1+8 ell² on the 4-neighbor grid, projected-gradient residual as convergence check. If p is feasible, a=p. Do not confuse the prior's spatial smoothing with the solver's constraint handling.

Reference module research/archive/acm-lab/experiments/mixture_field_reference.py exposes apply(image,mask,delta,prior,length=...,bounds=None). Same solver as private executed Python experiment, but cleaned input-validation wrapper not independently executed. No UI dependency. All RGB values in same linear basis. bounds=None for scene-linear extended ProPhoto; optional finite bounds only for an explicitly bounded output representation. Keep ICC conversion/Bradford/OKLab transforms outside module, derive endpoint target in perceptual space then convert displacement to working RGB. Do not use demo sRGB-based yellow score directly in ProPhoto. Output constraints cannot guarantee smooth nonlinear display rendering; handle output gamut separately.

## Real experiment
Private _DSF9281.jpg, 2048x1365, ICC converted to sRGB, linear area resized to 1024/512. Approximate existing P0/P1 mask and manually chosen core; median F inside core; prior normalized OKLab fixed yellow score of linear RGB blurred sigma12 at width1024, ell=3 px scaled by resolution. These scales are exploratory settings inherited from prior experiments, not derived optical PSF. Target endpoint dL=.025/.05/.075, endpoint chroma cap at constant hue/L when needed. Comparison baseline per-pixel OKLab fixed hue category, fixed-L chroma compression, same achieved core mean L; no clustering or learned color model, no actual Lightroom comparison. 12 real evaluations. No photo or private data uploaded to GitHub.

Strong at width1024:
| metric | baseline | candidate |
|---|---:|---:|
| core delta L | .07196755 | .07196756 |
| boundary delta L | .06275935 | .05637215 |
| boundary L HF | .00565732 | .00414254 |
| boundary ab HF | .00204319 | .00067349 |
| core mean C loss | .00000026 | .00011190 |
| boundary mean C loss | .00513172 | -.00260317 |
| max RGB excursion | 0 | 5.93e-9 |
Candidate projected-gradient residual 4.92e-7, 240 iterations. At width512 core .07201419, boundary .05970773, L HF .00340342, ab HF .00062938. Output outside M=0 exactly unchanged in this run. Strong candidate improves both HF metrics relative to this direct baseline, but boundary brightness ~10% lower, weak/mid ab HF can increase. HF is a diagnostic, not ground-truth naturalness. P1 used different core/strength conditions and much stronger smoothing; no claim of outperforming P1 or production ACM. No resolution invariance established. No actual glass/RAF test. Real candidate uses a smoothed category prior, not the synthetic projection estimator. Real foreground endpoints from manual core do not establish automatic endpoint inference.

## Synthetic
6 cases (3 backgrounds x curved/multiple boundaries), 4 modes each (24 evaluations), known-alpha ideal edit. Noise std .002, textured background; approximate endpoints from broad left/right seed bands. Smoothed category vs smoothed projection RGB RMSE curved blue .00968/.00125, ochre .07213/.00663, near .08278/.02919; multiple .01293/.00259, .07492/.00700, .08560/.02933. Oracle with exact endpoint and alpha reproduces ideal edit to ~2e-9. Category is not a physical alpha estimate; projection only works when endpoint seeds are credible. No automatic confidence switching implemented. No-op float32 and extended-range smoke checks passed in private experiment. No universal proof of gamut for all edits or exact optical reconstruction.

## Trial integration gates
1. Reuse existing upstream mask and reference color cache. For manual experiment use explicit coarse core/representative endpoint; production automatic representative endpoint estimation needs validation. Existing ACM remains fallback and default.
2. Generalize endpoint selection and supplied prior beyond yellow; do not silently replace legacy HSL or global ACM. No new mandatory UI.
3. Benchmark on actual current local source (possibly uncommitted), signed/HDR float32 ProPhoto, preview/export resolution, cache, M1 speed, all controls, no-op, nonfinite, and output ICC. Dense iterative solver is reference only; accelerate if needed. 
4. Compare the real bokeh candidate visually against original/direct baseline once, at matched strength. If rejected, use the existing ordinary ACM. Glass fixture is a later optional safety test; no claim of layer separation.
5. Integrate Harmony and ACM P0 following docs/color-editing-integration-p0.md; independent features. Do not alter local mask UI or native UI migration.

Private executed scripts and numerical JSON provided in chat; reference implementation and this report committed. Main application untouched. No deployment. Research exploration closed for this candidate; trial implementation and validation are next, not another unbounded parameter sweep.
