# ACM mixture-preserving editing — theoretical foundation P2

## Scope
Existing local mask M defines approximate spatial extent. No semantic segmentation, mandatory trimap UI, or reflection removal. Foreground bokeh (_DSF9281) is the primary real fixture. Glass (_DSF9353) is a separate mixed-light robustness fixture. Existing real experiments P0/P1 are exploratory; HF edit energy is not perceptual truth, and joint75 is not a theoretically derived optimum.

## Derivation
In a scene-linear tristimulus space, for a two-layer approximation I = a F + (1-a) B, changing only F to T(F) gives I_new = I + M a [T(F)-F]. M in [0,1] is the user mask, independent of optical alpha. For a constant F and M=1, grad(delta I) = [T(F)-F] grad(a); for varying F add a grad(T(F)-F). Thus the desired gradient is not zero: preserve the optical transition rather than minimize all high-frequency edit energy. For a normalized nonnegative PSF K, constant foreground and fixed background approximation, a=K*binary occupancy. More general aperture integration with occlusion requires spatially varying radiance/visibility; layer compositing is a simplified model, not a full lens simulation.

With known F,B and equal isotropic linear RGB errors, a_hat=clip(dot(I-B,F-B)/||F-B||²,0,1) minimizes squared residual. Under I=I_true+e and exact endpoints, |a_hat-a| <= ||e||/||F-B||; for estimated endpoints, substitute e + a(F-F_hat)+(1-a)(B-B_hat) and denominator ||F_hat-B_hat||. Zero separation is non-identifiable. Small residual alone cannot guarantee correct alpha; near-collinear or coincident endpoints and multiple decompositions remain ambiguous. Color naming probability is not alpha. Estimate endpoints only from reliable local evidence; use existing mask as spatial prior, not physical opacity. Candidate confidence based on noise/endpoint uncertainty relative to separation, plus residual/model validity; no arbitrary fixed coefficient selected. No automatic default yet.

Generalize I=sum(w_k P_k), w_k>=0, sum(w)=1, delta=M sum(w_k [T_k(P_k)-P_k]). Local palette decomposition is an approximation, not physical layer recovery. Perceptual OKLab can define T on endpoint colors; reconstruct and combine in linear working RGB. If all endpoints before/after are inside the same convex linear RGB output gamut and M in [0,1], all mixtures are also in gamut (sufficient, not necessary). Do not force scene-linear ProPhoto values into SDR gamut; nonlinear output rendering/tone mapping does not in general commute with mixing. For reflection I=T_transmission+R_reflection (or attenuation operators), change the reflection by delta=R'-R; alpha convex model not generally physical, no promise of separation. Handle separately.

## Existing research
- Levin et al., 2008, A Closed-Form Solution to Natural Image Matting: https://pubmed.ncbi.nlm.nih.gov/18084055/
- Tan et al., 2016, Decomposing Images into Layers via RGB-space Geometry: https://cragl.cs.gmu.edu/singleimage/
- Tan et al., 2018, Efficient palette-based decomposition and recoloring via RGBXY: https://cragl.cs.gmu.edu/fastlayers/
- LoCoPalettes, 2023: https://cragl.cs.gmu.edu/locopalettes/
- Zheng et al., 2021, Single Image Reflection Removal With Absorption Effect: https://openaccess.thecvf.com/content/CVPR2021/html/Zheng_Single_Image_Reflection_Removal_With_Absorption_Effect_CVPR_2021_paper.html
These are related principles, not evidence that the proposed ACM method solves the user's photo.

## Synthetic benchmark executed
mixing-theory-benchmark.mjs, actual current ACM engine used for adaptive yellow mask. 256x32 smoothstep alpha, foreground sRGB (.72,.64,.18) decoded to linear, foreground gain 1.5, four backgrounds with/without sinusoidal texture amplitude .025 linear RGB. Input to mask and alpha estimation quantized to 8bit sRGB; output comparison uses original unquantized I as shared base to isolate alpha/operation error. Category weights normalized by pure foreground mask score, clipped. Category pixel gain is simplified matched endpoint exposure comparator, NOT actual existing ACM brightness transform or Lightroom. Known endpoint projection is oracle; constant background uses true nominal B, biased uses known nominal values perturbed by fixed offsets. All 8 scenarios, 5 modes; no training or parameter sweep. Linear RGB RMSE, not perceptual metric.

| textured background | category pixel gain | category endpoint delta | known endpoints | constant B | biased endpoints |
|---|---:|---:|---:|---:|---:|
| blue | .039701 | .038049 | .000318 | .003076 | .003114 |
| gray | .043739 | .046777 | .000559 | .005795 | .005966 |
| ochre | .085055 | .094907 | .002714 | .021135 | .025579 |
| near | .102440 | .105634 | .008436 | .070150 | .057015 |

No RGB gamut violations in any mode for these fixtures; test chosen endpoint lift stays in gamut, not evidence for all edits. Near identical foreground/background alpha poorly conditioned, even oracle suffers quantization. Exact model with unquantized input and exact separated endpoints recovers alpha analytically; no optical decomposition from actual photo tested. No production changes, no private images committed.

## Next engineering gate
Estimate local candidate endpoint colors from photo with existing coarse mask, quantify uncertainty and compare to constrained palette/closed-form matting; first evaluate on variable foreground/background, noise, near colors, multiscale PSF, gamut and nonlinear output. Reject if endpoint estimation adds visible artifacts or requires detailed manual mask. Use stable fallback to standard ACM for unidentifiable regions, do not claim accurate layer recovery. Verify target strength, gradient error to known ground truth, color error, no-op, resolution consistency, run time. Then a single real bokeh comparison. No new UI controls required.
