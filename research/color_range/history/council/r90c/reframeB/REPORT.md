# R90c reframe B (other fields) — REPORT
Code: research/color_range/history/r89/r90c_reframeB.py (`ramp`, `f_ramp`; discarded `veil`). Crops: runs/r89/r90c/reframeB_*.jpg,
this folder *_cur_ramp_lift.jpg (current | ramp k.10 | lift map, white = .6 stops).

## Finding that changes the frame (measured)
Profile across ring 2, (520,300)->(640,400): hue and C/L stay constant (C/L .212 -> .206, hue 98 -> 92) while L_in rises
.57 -> .66 -> .76 -> .86-.89 and m falls .99 -> .61 -> .15 -> 0. Current output L: .83, .86, **.80**, .86, .89.
So the band is a 10-20 px strip at L_in ~.74-.78, between the lifted interior and a still brighter, unedited outer part.
It is one material under a pure intensity ramp (in OKLab an intensity change scales L and C alike). Along that ramp the
edit is a 1-D tone curve o(Y) = Y(1 + m(L)(g-1)) which turns down because the lightness term of the range falls faster
than Y rises. The inversion is a property of the colour map (range x gain), not of the picture; no spatial rule is needed.

## Idea kept: `ramp` — order rule on the illumination axis, pointwise in colour
For each pixel brighter than the seed, walk its own darker "ancestors" (same hue and C/L, Y' = rY, seed L <= L' < L),
give them the membership they would have (s x the range's own lightness term; s = hue + log(C/L) membership, no L term),
and do not let the pixel end below the brightest edited ancestor x (Y/Y')^kappa. kappa 0 = flat plateau (minimum fix),
kappa > 0 keeps that share of the log contrast. Properties by construction (reasoned): no spatial operator, so no halo and
no spread; pixels at or below seed lightness never change; the lift stops by itself where the input reaches the plateau
(L_in ~.86 at kappa 0); m ~ 1 pixels unchanged; expressible as a LUT over (L, s) (prototype: 48 passes, ~3-8 s numpy).

## Numbers (measured; ring2_eval + stops_eval, +1.6 stops)
"band" = pixels of region 2 with current valley > .01 and s > .5 (n = 3570); share still > .01 after the fix.
| variant | band left | ring2 valley_frac/p99 | notch L / clip | inside_d (4 img) | out mean/p99 2139 · glass · 1322 | bottom dip |
|---|---|---|---|---|---|---|
| current | 1.00 | .098/.072 | .842/0 | 0 | .031/.131 · .018/.133 · .035/.134 | .076 |
| isos | — | .074/.068 | — | <=.001 | .032/.133 · .023/.178 · .152/.504 | .028 |
| ramp k0 | .33 | .075/.073 | .857/0 | 0 | .031/.131 · .019/.133 · .035/.135 | .076 |
| **ramp k.10** | .16 | .066/.074 | .863/0 | 0 | .031/.131 · .019/.133 · .035/.135 | .076 |
| ramp k.15 | .12 | .065/.074 | .866/0 | 0 | same | .076 |
| ramp k.25 | .02 | .062/.074 | .875/0 | <=.001 | same | .076 |
| ramp k.10 on isos | — | .067/.070 | .863/0 | <=.001 | = isos (1322 .152/.504 fails, from isos) | .028 |
- valley_frac has a floor near .06: the rest is background foliage above/left of the leaf (seen in the valley map), not the band.
- Profile after k.25: .835 -> .862 -> .874 -> .874 -> .874 -> .883 -> .886 (monotone). k.10 at 2x: band not visible (my reading).
- k.25 and "s >= .75 counts as full" both show pale, desaturated patches near the light spot; k0-k.15 do not (my reading of crops).
- ramp does nothing for the bottom edge (dip .076 = current); it is orthogonal to isos and stacks with it.

## Risks / not verified
- Not spatially gated: every same-chromaticity pixel brighter than the seed gets the catch-up lift. Share of image lifted
  > .05 stops (k.10): yellow .069, glass **.120** (mostly the white window frame, m .2-.9, mean +.21 stops, dL +.045, max .52),
  IMGP1322 .005, IMGP2139 0. stops_eval does not see it (m<.05 & 0-12 px, m>.9). Far smaller than lseed3's full +1.6, but
  it is a range change for partial-m pixels; needs the user's eye on glass.
- yellow 'top' profile rmse rises .052 -> .065 (the 'ideal' there assumes no lift of the bright outer part); dip/over unchanged.
- Only +1.6 stops tested; darkening would need the mirror rule (darker ancestors -> brighter). Other 7 images not run.
- Only region 2 and the three lines above were checked at pixel level, not the whole ring; R89e top ring (same L, hue
  drift) is a different cause and is not addressed.
- kappa is a tuning constant (suggest fixed ~.1, no new control). Depends on stops, so the LUT is rebuilt per slider value.
## Discarded
- Veiling-glare layer (`veil`: Y_out = sh(F*g + (Y-F)), F = local in-range level): measured valley .096/.104, a white
  stripe, inside_d .015-.036; F is biased high at the fringe and an additive lift never ends on the bright side (L .89 -> .98).
- Gradient-domain / Poisson (clip gain gradients that reverse the input gradient): once gated to one material it reduces
  to the same 1-D monotone curve (kappa is its "kept contrast"); the solver adds cost and a data-term halo. Not built.
- Bilateral base/detail (gain on base only): the notch is 70+ px of low m on a smooth ramp, nothing for a base layer to bridge.
- Chromaticity-only guide for the range filter: r8 filter cannot fill the notch; larger r = spread (R82 family).
- Matting with a lit variant / 2nd seed: R90 already showed a 2nd eyedropper pulls in background leaves.
- "s >= .75 = full" membership: closes the band (.02-.08 left) but doubles the lifted area (.14 of yellow).
## Verdict
The dark band is a non-monotone tone curve along the illumination axis; fix it in colour space (`ramp`, kappa ~.1): band
gone in region 2 with all stops_eval limits at current values, cost = a mild (+.2 stop) lift of the partly-in-range white
frame on glass, which the user should judge. Overlaps reframer A's order-preserving curve; the new parts are the C/L
invariant "same material" axis and the ancestor rule that needs no spatial pass.
