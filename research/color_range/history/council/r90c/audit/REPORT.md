# R90c audit: measure what the user sees
Verdict: ring2_eval and stops_eval both have blind spots that matter for this council. Use `r90c_audit.ring(fn, name)` and
`r90c_audit.leak(fn)` (research/color_range/history/r89/r90c_audit.py) next to them. Thresholds below are provisional (not yet tied to a user judgment).
## 1. Ring "2" is not a box: it is one band, hook + top ring (measured)
- On the displayed 'current' image the edit-made dark band is ONE connected component of 24,207 px spanning x 513-1023, y 177-408:
  the hook from the notch (≈520,400) up past the flare (≈600,330) to the leaf's top-left corner (≈640,215), then on along the
  top edge to the right border (the R90 "top ring"). Plus a small piece at x 451-493, y 362-413. This is why no box held it.
- ring2_eval: its window (x440-720, y180-500) holds 44% of that band; inside the hook part (x<700, y<420, 10,176 px) it
  flags 51% (valley along the smoothed-m normal only, half-width <= 24 px, L from unclipped linear values, share of a
  window that is mostly not band). Its headline moved the wrong way for 'wide isos': valley_frac .098 -> .101 although the
  band is visibly thinner.
- New metric (ring): valley on the displayed image (sRGB -> OKLab L), max over 8 directions and half-widths 4-32 px, minus the
  larger of the input's valley and the valley of the fully edited image T(x) (so shading/texture is not counted). Zone = within
  48 px of the picked leaf's outline; sectors r2 / top / left / bottom; B0 = the fixed band found in 'current' (25,086 px).
  Also ridge (bright rim/bulge), longest connected band, a wide-scale (thumbnail) valley, newly white-clipped px.

| candidate | B0 left (mean valley vs current) | B0 still >.01 | r2 longest band px | r2 ridge p99 | new white px | ring2 valley_frac |
|---|---|---|---|---|---|---|
| current | 1.00 (.057 L) | 100% | 295 | .052 | 1 | .098 |
| isos | .85 | 92% | 134 | .039 | 36 | .074 |
| wide isos (r64 rb96 d.2) | .69 | 83% | 307 | .048 | 331 | .101 |
| lseed3 (no isos) | .37 | 34% | 91 | **.089** | **5283** | .050 |

  Reading: isos breaks the hook's lower arm but leaves 85% of the whole band (top-left arm and top ring unchanged: top sector
  v_px01 15,366 -> 15,851). That matches "the ring is still there". lseed3 removes most of it but is caught by ridge and white px.
- Proposed pass line (reasoned, not validated): B0 left <= .5 and still>.01 <= 50%; r2 and top longest band < 100 px; ridge p99
  per sector <= current + .01; new white px <= 50; thumb v_p99 and v_px01 not above current. Bottom sector not worse than isos.
- Limits: 'left' sector and the outer side of 'top' sit on textured background (noisy, read only as "not worse"). Only the
  ordering current > isos > wide is checked against what was seen; the absolute pass line needs one user look.
## 2. stops_eval misses range leaks (measured)
stops_eval looks at m<.05 within 12 px of m>.5, and m>.9. A candidate that widens the range moves pixels that are far from the
old range or have m .05-.9: nobody looks there. lseed3 on glass (window frame, chandelier): stops_eval out_mean/p99 .024/.178,
inside_d 0 = PASS, identical to isos. `leak(fn)` adds far (m<.05, d>12), mid (.05<=m<=.9, extra stops over current), grow
(px gaining >.5 stops / px of m>.5):
| candidate | glass far p99 / px>.25 | glass mid mean / p99 | grow glass · 1322 · 2139 | 1322 near mean/p99 |
|---|---|---|---|---|
| current | .117 / 0 | 0 / 0 | 0 · 0 · 0 | .035/.134 |
| isos | .125 / 526 | .006 / .096 | 0 · .001 · 0 | .152/.504 |
| wide isos | .338 / 6563 | .024 / .353 | .041 · .163 · 0 | .249/.573 |
| lseed3 | **.755 / 16430** | **.208 / 1.04** | **.50 · .43 · .69** | .063/.636 |

- IMGP1322 sky gaps: caught by the existing near metric (isos .152/.504, wide .249/.573). Wide also spreads beyond 12 px
  (far px>.25: 43,183), which stops_eval under-reports.
- Proposed added limits on the three sharp images: grow <= .01; far p99 <= .25; mid p99 <= .25 (isos passes all on glass and
  IMGP2139; IMGP1322 mid p99 .253 is at the line). Not measured: lseed, lseed+isos.
## 3. Checklist from the user's past judgments (each candidate must pass; show the crops)
1. Strong lift preferred (R89b): no weakening inside the range. inside_d within .02, and look for unevenness inside.
2. No haze outside the range (R89b): glass reflections/dark stripes, IMGP1322 sky between grass. Crops r90_side_glass, r90_side_IMGP1322.
3. No bulge / bright rim (endpoints rejected, R89): ridge p99 and r_len per sector; crop_left, hump (top).
4. No block steps or cut-out outlines (wgf guard, R89d per-pixel cues): 1:1 look at the ring crop.
5. Ground texture under the leaf kept (isov rejected, R89d): crop_bottom; bottom dip <= .03 (stops_eval).
6. No dark ring anywhere on the outline, 1:1 AND thumbnail (R89e, R90, R90b): `<name>_ring_1to1.png` (x400-1024, y140-560),
   `<name>_hook_3x.png` (x480-700, y200-440), `<name>_thumb.png` (512 wide), `<name>_map.png` (red valley, blue ridge).
7. The darkest part counts, not the mean (R90: p10 .62 remained): report still>.01 and longest band, not only means.
8. No white blow-out of the flare-lit part (lseed3, R90b): new white px, notch_clip.
9. No range growth on other images (window frame, chandelier, R90b): leak() grow/far/mid.
10. No thin dark line between ranges (second eyedropper, R90): valley map over the whole zone. 11. Report a number for the whole region, never one profile (R90: .74-.77 was one line; region mean was .694).

Files: runs/r89/council/r90c/audit/{current,isos}_{ring_1to1,hook_3x,thumb,map}.png. Not done: no user validation of the pass
line; candidates of other members not run; thumbnail checked by eye once (current vs isos, band visible in both).
