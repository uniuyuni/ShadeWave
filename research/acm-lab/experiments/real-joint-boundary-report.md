# ACM 実写混色境界 P1 — 2026-11-29

## Setup
Follow real-mixed-boundary-report.md. Private _DSF9281.jpg, embedded sRGB, linear area resize width 1024 and 512, OKLab, same approximate coarse local mask and core/boundary ROIs. No RAF, no glass edit, no actual Lightroom comparison. Core delta L requested .025/.05/.075. Eight modes per strength/resolution, 48 runs. Sigma and morphology radii scale with resolution. All data generated in Python NumPy/OpenCV. User photograph not uploaded to GitHub. Full script/results available in chat attachments, not in this commit.

## Candidate
Starting from requested brightness delta d (Gaussian sigma12 at width1024), compute required chroma decrease R=max(C-Cmax(L+d,h),0) via 16-step binary search. Smooth spatial majorant E(R)=max(R, Gaussian(dilate(R,r),r/2)), radius8 scaled with width. Allocate fraction f of gamut correction to brightness rather than chroma: c=max(C-E((1-f)*R),0); estimate upper feasible lightness Lmax(c,h) by binary search between original L and 1. Reduce d by E(max(d-(Lmax-L),0)); clamp negative delta to zero. Final chroma safety cap at actual L, same hue. Restore untouched outside local mask. This is a heuristic, not an exact joint optimizer; assumes feasible intervals along searched rays. Candidate f=.25/.5/.75, not a UI setting. Spread-only baseline applies E(R) to C, fixed-L baseline uses R directly; linear RGB positive-increment exponential shoulder tested as alternative. No hard final RGB clipping; tolerance 2e-6 for measured output. Does not establish strict no-op, signed extended working gamut, or general hue/negative edits.

## Strong edit width1024
| mode | core delta L | boundary delta L | boundary L HF | boundary ab HF | boundary C loss |
|---|---:|---:|---:|---:|---:|
| fixed-L | .075000 | .065381 | .000151 | .003440 | .006947 |
| spread8 | .075000 | .065381 | .000151 | .001214 | .024014 |
| spread16 | .075000 | .065381 | .000151 | .001306 | .034455 |
| joint25 | .074987 | .061779 | .000308 | .000908 | .018013 |
| joint50 | .074972 | .057051 | .000482 | .000605 | .012009 |
| joint75 | .074954 | .051925 | .000657 | .000303 | .006005 |
| fixed-L-matched | .075000 | .051925 | .000120 | .002416 | .001449 |
| RGB shoulder | .075000 | .063665 | .001743 | .000861 | .003430 |

Matched baseline diagnostic reduces requested d by a smooth ROI-dependent weight (Gaussian sigma20 of boundary ROI), bisection on attenuation, renormalizes core mean. Not an automatic product algorithm; uses evaluation ROI and joint75 result. Controls regional mean brightness, not identical per-pixel shifts. Relative to matched baseline joint75 reduces ab HF 87.5%, increases L HF ~5.5x, increases average boundary chroma loss ~4.1x. Relative to unattenuated fixed-L, ab HF decreases 91.2%, boundary brightness decreases 20.6%, boundary chroma loss decreases 13.6%. Core chroma loss .000020. HF is RMS high-pass of edit delta, not validated halo metric. At width512 joint75 vs matched: boundary L .057846/.057846, ab HF .000132/.001507, L HF .000425/.000128, boundary C loss .003565/.002848. Improvement direction persists but boundary strength differs by resolution despite scale adjustment: not resolution invariant. Joint75/fixed-L output violations beyond tolerance 0% at strong edit both sizes; max numerical excursion 1.91e-6 width1024 and 3.05e-7 width512. RGB shoulder width1024 violation .000573%, max ~3e-6, likely numerical. Strict gamut/no-op and all strengths not certified.

## Decision
Promote joint correction as candidate, not default. The remaining tradeoff is lightness HF and boundary desaturation versus chromatic continuity; tune against known-alpha synthetic reference, broader ROI sensitivity and actual visual appearance, not HF minimization alone. Avoid user-visible additional slider. Need preview/export resolution consistency (gamut computed after resampling changes local extrema), preserve linear scene data and separate SDR output mapping, real pipeline baseline, performance, no-op, other directions, glass safety. No user visual test yet, no app edits or deployment. No claim of solving real Lightroom issue.
