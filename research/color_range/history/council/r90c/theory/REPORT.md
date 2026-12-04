# R90c theory member (saved by the lead from the member's hand-back; Write was blocked in the subagent)
Verdict: invariant = slope limit on the stops field along one object's lightness axis (ds/dl >= -kappa); "same object" = chromaticity constancy
(notch is a pure illumination scale, C/L .206 vs .214, hue 93.7 vs 99.5, additive veil 1.6% of Y: not needed). Prototype olip (r90c_theory.py).
- Current slope in notch: -1.42..-1.45 (< -1 -> inversion).
- olip: for same-object pixels (gate A on local a/L, b/L, sigma 32) brighter than the local in-range reference, s >= s_ref - kappa (l - l_ref), capped by T,
  lift only; one-sided (dark side floor falls 2 stops/stop) - this stopped the glass/IMGP2139 leak of the first version.
| variant | ring2 frac/p99 | notch-box valley | notch L/clip | out mean/p99 2139, 1322, glass |
| current | .098/.072 | .139 | .842/0 | .031/.131, .035/.134, .018/.133 |
| isos | .074/.068 | .070 | .853/0 | .032/.133, .152/.504, .023/.178 |
| olip k.9 | .064/.064 | .024 | .860/0 | .031/.131, .035/.134, .019/.133 |
| olip k.8 | .062/.064 | .006 | .867/0 | .031/.131, .035/.134, .019/.133 |
| isos+olip k.9 | .058/.061 | .006 | .864/0 | .033/.133, .152/.504, .023/.178 |
- bottom dip: olip alone .076 (=current), isos+olip .028. kappa .5-.7 gives a pale streak (headroom ~.6 stops), so kappa ~.9 fixed.
- Residual ring2 valleys mostly not same-object (background left of leaf, top edge y180-260). Possible thin valley where support ends (x595-615,y245-295).
- Untested: darkening, other strengths, near-grey targets, JS cost.
Crops: runs/r89/r90c/th2_cmp_cur_k1_k09_k08.jpg, th2_olip_k0.9.jpg, th2_isos_olip_k.9.jpg.
