# R90c reframeA: the range's lightness term is a tone curve, and it is not monotone
Code: research/color_range/history/r89/r90c_reframeA.py (`tone_extra`, `tone_extra_isos`; v1 `mono_mask` and v2 `tone_floor` kept as discarded steps).
Images: this folder (yellow_cur_te0_te.1.jpg, yellow_cur_isos_teisos.jpg, valley_cur_isos_te.png, glass_cur_te.jpg, glass_m_mc_g.png) and runs/r89/r90c/rA_*.jpg.
## Reframe (reasoned)
For a colour-matched pixel the current edit is a 1-D tone curve of input lightness: out(L) = L + S(wL(L)), wL = the range's
Gaussian L window (effective sigma sL/sqrt(.25) = .12 L). +1.6 stops moves the seed from L .56 to ~.87, i.e. .31 L = 2.6 sigma.
A window narrower than the lift it gates MUST produce a non-monotone curve: out rises to a peak (input L ~.62 -> .87) and then
falls back to the identity. Ring 2 is that fall (measured along row y=340: input L .55 -> .87 rising smoothly, output .80 ->
.87 -> .80 -> .87). So this is not an edge problem and not a "which pixels are in range" problem; it is the L dimension of the
range being used as a gain gate. Colour edits do not have this problem, so the range itself stays as decided.
## Proposal: `tone_extra` (lightness edit only)
stops(p) = S(m(p)) [current, unchanged] + gate(mc(p)) * E(l_in(p))
- E = (monotone envelope of the seed tone curve) - (the curve): a 1-D LUT from the seed's L, sL and the edit strength. It is 0 up
  to the curve's peak, then exactly the lift that keeps a matched pixel from being overtaken (plateau; optional slope kappa),
  and returns to 0 where the input is already brighter than the plateau. Bright side only for a lift (mirror for a darkening edit).
- mc = the same range without the L term (hue + log-chroma, same guided filter); gate = smoothstep(mc, .3, .6).
- l_in low-passed (sigma 4) so texture shares one gain. No spatial search, no neighbourhood: cost ~ one extra range evaluation.
- Small edits: the curve is already monotone, E = 0, nothing changes. No new control. Compression, not full gain: the flare-lit
  part lands on the interior's level and merges into the light spot; it cannot go to white (notch white-clip 0).
- Complementary to isos (mixed-pixel edges, other mechanism): combine by per-pixel max of the two stops fields.
## Measured (kappa 0 unless noted)
Ring 2, ring2_eval (all of the box, incl. background foliage) and my own on-leaf restriction (sel & mc>.5, valley > .01 L):
| variant | valley_frac / p99 (ring2) | on-leaf frac>.01 / p99 | notch_L | notch clip |
|---|---|---|---|---|
| current | .098 / .072 | .067 / .057 | .842 | 0 |
| isos | .074 / .068 | .030 / .018 | .853 | 0 |
| tone_extra | .073 / .076 | .019 / .012 | .863 | 0 |
| tone_extra + isos | .074 / .071 | .021 / .013 | .863 | 0 |
| tone_extra kappa .1 | .064 / .078 | .002 / .006 | .872 | 0 |
| tone_extra kappa .1 + isos | .066 / .072 | .004 / .006 | .872 | 0 |
ring2's valley_frac barely moves because 74% of the remaining valley pixels have mc < .4 (background foliage in the box, not leaf).
On-leaf valley pixels with mc>.5: 3488 -> 1010 (tone_extra).
stops_eval (limits: inside_d .02, out_mean .05, out_p99 .25, bottom dip .03):
| variant | yellow inside_d / bottom dip, rmse | IMGP2139 out | IMGP1322 out | glass out, inside_d |
|---|---|---|---|---|
| tone_extra | .000 / .076, .048 (= current) | .031/.131 | .035/.134 | .021/.137, +.003 |
| tone_extra + isos | +.001 / .028, .030 (= isos) | .032/.133 | .152/.504 (= isos) | .025/.214, +.003 |
| tone_extra k.1 + isos | +.001 / .028, .030 | .032/.133 | .152/.504 | .027/.252 (over), +.006 |
tone_extra alone adds no halo on the three sharp images (out numbers equal current to 3 digits on 2139/1322; glass +.003/+.004).
## Eyes (1:1 crop x2, whole box)
kappa 0: the dark diagonal band is gone; the area reads as a smooth bright plateau running into the light spot.
kappa .1: best numbers, but it turns the valley into a faint pale ridge beside the spot (over-lift). Prefer kappa 0.
glass: frames look the same at a glance.
## Risks / not verified
- Glass: seed L is .72 and the white window frames are the same hue; 10% of the image (frames) gets +.1 to +.35 stops
  (current: 0). It is compressive and passes stops_eval, but it IS a change over a large area that the 0-12 px metric does not see.
  A spatial-support factor (near in-range pixels, sigma 24) did not remove it (.106 -> .105). User should look at glass.
- The plateau flattens modelling inside the flare-lit part (60 px wide here). Only yellow has such a region in the test set.
- Not tested: darkening edits (mirror), other strengths, the other 7 images, JS port, yellow 'top' ring (unchanged: this is not its cause).
## Discarded
- v1 `mono_mask` (envelope multiplied by partial mc into m): mc is .5-.7 in the flare, so the floor is throttled; valley .092, no gain.
- v2 `tone_floor` (raise every gated pixel to the envelope level): also lifts dark-side partial pixels; inside_d +.03 to +.10, 28-33% of IMGP1322/glass lifted.
- Empirical monotone curve fitted on in-range pixels (isotonic): same result as the analytic LUT in principle, but image-dependent and unstable for small ranges; analytic is predictable.
- No L term for the lightness edit at all / global lower l_weight: full gain on the flare -> white, known leak (R90b).
- Local (windowed) monotone tone curve: already rejected in R90 (steps); the global colour-gated LUT has no window.
- Target-lightness edit ("set L to", absolute instead of gain): order-safe by construction but changes the decided exposure-type UI semantics.
## Verdict
Adopt-candidate: `tone_extra` (kappa 0) + isos. It removes the on-leaf band of ring 2 at zero inside change and no new halo on the
metrics, with a 1-D LUT; the open point for the user is the mild frame lift on glass (brighter same-hue objects get a compressed lift).
