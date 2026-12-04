# R90c / verify, round 1 (saved by the lead from the member's hand-back; Write was blocked in the subagent)
Code: research/color_range/history/r89/r90c_verify.py (diag | fill | head | leak | glassinv | isoleak | isogate). M = measured, R = reasoned.
## 1. Diagnosis holds (M)
- Fixed band B (3297 px): input monotone along the m normal for 97.8 %, output not. Mean profile out->in: L_in .865..626; L_cur .868 .861 .845 .821 .808 .820 .842 .851 .847.
- Cause = lightness term (l_weight 0: band_frac 1.0 -> .018, zone blows out). Guided filter, display transform, hue/chroma: not causes. Shoulder of T: ~1/3 of depth.
- Gain falls 1.2-1.8 stops per input stop between +.4 and +1.2 stops above seed; ramp runs 2.57 stops from leaf to unedited flare core.
- A: depth modest, mean .034 L, p90 .061. B: ring2 valley_frac has a .057 floor not from this band (band = 42 % of .098); use band_metrics.
- C: notch_clip misses blow-out (l_weight 0: clip 0, but 52 % of zone L>.93, saturation halves); use zone_L93/zone_sat.
- D: stops_eval cannot see a grown range (lseed3 passes glass .024/.178); added leakstat.
- E: glass "leak" is 74 % the brighter centre of the same window frame the eyedropper sits on (76 % already order-inverted in current); 26 % foreign.
  IMGP1322/IMGP2139 gains all on the darker side of the seed (0 %/2 % brighter).
## 2. Headroom: well-posed (M)
- Need +.06..+.15 stops median (p90 +.22..+.30); room to Y .95 .53-.92 stops; need > room 0 %.
- stops = 1.6 - k (stops above anchor) feasible for .62 <= k < 1; ramp compressed to ~1 stop (R).
| yellow | band_frac | zone_frac | zone L>.93 | zone sat |
| current | 1.0 | .206 | .009 | 1.00 |
| lseed3 full | .021 | .031 | .784 | .26 |
| lseed3 + slope k.8 | .015 | .004 | .009 | .97 |
| decided m + slope k.8 | .36 | .218 | .009 | 1.00 |
| os085 | .018 | .003 | .009 | .95 |
- os085 (lightness term dropped only on the bright side + slope k.85 anchored at in-range p95): inside_d <= +.009 on 4 images; out mean/p99 2139 .031/.131,
  1322 .037/.140, glass .023/.134; bottom dip .071; area m>.5 1322 .096->.105, glass .091->.173 (frame). Existence proof. k 1.0 leaves band .32.
## 3. Separating leak vs notch (M, AUC)
- Sign of lightness vs seed: 1322/2139 AUC 1.00, glass .74 (same-object frame). Path smoothness separates all (R82 family, confounded with defocus).
- Wide-isos out lift is other colours; a lightness-free colour gate brings all three back to passing, band keeps 65 % (91 % with lseed3 gate), but wide isos lifts only .09 stops median.
## Risks
One image carries the case; os085 raises ring2 p99 to .080 somewhere outside the band (not located); no darkening/other strengths/isos combination; 2x crops only.
Glass frame near white under any variant: user call.
Verdict: diagnosis holds, target well-posed; judge with band_metrics + leakstat, bright side only.
