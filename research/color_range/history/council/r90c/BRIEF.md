# R90c council brief: "the bright part must not be overtaken"

Repo (worktree): /Users/uniuyuni/ResearchData/ShadeWave/worktree, code in research/color_range/history/r89/ (read NOTES.md sections R89d, R90, R90b first;
common.py, edge_order.py (isos), local_seed.py (lseed, lseed3), stops_eval.py, ring2_eval.py). Python: /Users/uniuyuni/ResearchData/ShadeWave/venv/bin/python,
run from the worktree as `python -m ...` or with `from research.color_range.history.r89 import ...`. Outputs: /Users/uniuyuni/ResearchData/ShadeWave/runs/r89/ (images,
your own files under runs/r89/council/r90c/<your role>/). Do not edit shared files other than adding your own new module
research/color_range/history/r89/r90c_<role>.py. Do not commit. Never use the GPU/Metal.

## Setting
Colour-range local edit in a raw editor. User picks an eyedropper colour; range m in [0,1] (common.rng: OKLab spot_full: hue, log-chroma, and
a lightness term with weight .25, then colour-guided filter). Edit: exposure-type lightness +1.6 stops: y = x + m (T(x) - x), T = 2^1.6 gain with
a shoulder above Y .7 (common.T). Test image 'yellow' (defocused yellow leaf), eyedropper (788,400). Other images: IMGP2139 (pink ema), IMGP1322 (pampas vs sky),
glass (window reflection). 'isos' (edge_order.py) is the current best edge rule: order preservation floor (an edited out-of-range pixel must not be darker than
edited in-range pixels whose input was >= delta stops darker), smooth stops field, capped.

## Problem (R90b)
Box 2 = upper-left diagonal edge of the yellow leaf, from the white light spot down-left, roughly x 460-640, y 230-470 on the 1024-wide image (the user says
the ring extends beyond any box we drew). There, the leaf is brightened by flare: OKLab L .76 vs seed .56, hue 92-94 (seed 97.5), chroma .156-.161 (seed .119).
The lightness term drops it from the range (m .1-.4, a notch in m). After +1.6 stops the darker interior reaches L ~.87 while the notch stays ~.80-.84:
tone-order inversion, seen as a dark band. Including it fully (lseed3: L/chroma drift of the local centre) blows it to white and doubles the range on glass
(window frame, chandelier). Global lower l_weight: same leak. Wide isos (r64 rb96 delta .2): band thinner, but out-of-range 0-12 px stops mean/p99 IMGP1322
.249/.573, glass p99 .467 (limit .05/.25).

## Constraints
Research only. Decided UI stays (3 anchors, hue wheel, per-anchor saturation/lightness curves, shade slider; one extra control only if clearly needed).
Criterion: naturalness. Inside-range result for ordinary pixels stays close to current (stops_eval inside_d within .02). No new halos on IMGP2139, glass,
IMGP1322 (stops_eval out_mean <= .05, out_p99 <= .25). Keep the earlier bottom-edge fix (yellow 'bottom' dip <= .03) not worse.
Rejected families, do not repeat: connected-surface spread (R82), heavier tails (R83), wider hue width, ACM name score, plain threshold tuning of isos.
Lesson: verify at the exact place the user named, at 1:1, the whole ring.

## Tools
ring2_eval.ring2(fn, name): region-2 valley_frac/p99 (current .098/.072, isos .074/.068), notch_L, notch white-clip, interior L; writes 2x crop runs/r89/r90c/<name>.jpg.
stops_eval.evaluate(fn): acceptance on 4 images. fn(x, m) -> edited linear ProPhoto (H,W,3). C.load(key), C.rng(x, C.eyedropper(key)) -> (m, q oklab).
Each full evaluate takes a few minutes; isos itself ~1 min per image.

## Output
Write runs/r89/council/r90c/<role>/REPORT.md (<= 60 lines): idea(s), why, numbers you measured (state what is measured vs reasoned), risks, and a
one-line verdict. Return a short summary.
