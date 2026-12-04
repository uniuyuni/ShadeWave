# R89d d_exp (experiment + rebuttal member) — all angles FAIL acceptance
E = q*(Dw - D), Dw = wgf32n delta, q = 1 where m>.5.
| variant | y.bottom dip/rmse | 2139 out mean/p99 | 1322 | glass |
| current | .076/.048 | .031/.131 | .035/.134 | .018/.133 |
| wgf32n | .020/.025 | .258/.681 | .291/.626 | .280/1.09 |
| e1 a_lin (clean F/B, a gate .15-.45) | .040/.033 | .088/.454 | .066/.392 | .073/.513 |
| e1 a_lin lo.25-.6 | .045/.035 | .060/.318 | .053/.315 | .050/.494 |
| e1 a_lab | .042/.034 | .109/.508 | .050/.301 | .185/1.09 |
| e2 erosion2+reconstruction | .080/.045 | .041/.291 | .037/.139 | .026/.254 |
| e2 a-variance gate | .081/.048 | ~current | | |
| e3 contour-consistent a (min) | .046/.035 | .069/.429 | .056/.356 | .058/.464 |
| e4 HF-fraction (defocus sig.) | .081/.048 | .134/.596 | .152/.512 | .255/1.09 |
Inside stops all +.003 (yellow) / 0 (others).
Why: o-band a-distributions match (yellow 66% a<.1, 19% .1-.3; sharp 62-79% / 17-31%). Yellow bottom at 80px:
m=0, a=.18 (B field brighter/textured), wgf adds .38 stops and ideal wants +.07 L -> wgf32n's win is lifting
a~0 pixels, the same class as the sharp-image gaps. HF fraction is reversed (yellow band .6-.8, glass .24).
Crops crop_*.png: before|current|wgf32n|a_lo25|cmin. a-gated: sky gap in IMGP1322 cut out (outlined, darker
than lifted grass); glass hard-edged white patches; yellow left dark-rimmed blob. Not natural.
