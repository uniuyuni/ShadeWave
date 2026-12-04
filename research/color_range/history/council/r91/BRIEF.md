# R91 council brief: remove the blue fringe around the clipped sky (lantern _DSF6470, top right)

Repo (worktree): /Users/uniuyuni/ResearchData/ShadeWave/worktree, code research/color_range/history/r89/ (read NOTES.md R89..R90c briefly; pair_edge.py,
r91_eval.py, candidates.py wgf, common.py). Simulator engine (JS, reference only, DO NOT EDIT): research/color_range/simulator/engine.js
(editor(): saturation curve on u = C / cmaxAt(h, L) (Rec.2020-type cone max per hue), lightness curve as exposure gain; pairGate/blendPair
= "pair seam" edge mode). Python: /Users/uniuyuni/ResearchData/ShadeWave/venv/bin/python, run from the worktree with PYTHONPATH=. .
Cached images: runs/r89/_cache/<key>.npy (linear ProPhoto, long side 1024). Your files: research/color_range/history/r89/r91_<role>.py and
runs/r89/council/r91/<role>/. Do not edit shared files, do not commit, CPU only, never push photos.
If your Write tool is blocked for report files, return the full report text in your final message instead.

## Problem
Lantern photo, top right: blurred background, a clipped white sky (OKLab L 1.0-1.4) surrounded by a blue fringe (hue ~260, L 1.0 -> .6,
chroma .2 -> .05) that meets an almost neutral cream wall (C ~.01, hue ~60-80, i.e. nearly opposite). The user chose "remove the colour of
the fringe" so that white -> cream joins naturally. User's setting: A = blue (880,180): saturation down, lightness up, shade slider .75;
B = cream (960,200): lightness up, shade .25. In the simulator the dark band is gone with the pair-seam edge mode, but blue remains:
- the saturation curve reduces chroma proportionally inside the range; the outer fringe (C < .05) is only half in range A, so blue remains;
- the cream edge carries a trace of sky blue (C ~.01, opposite hue) and is half outside the neutral range B.

## Constraints
Research only. Decided UI (3 anchors, hue wheel, per-anchor saturation/lightness curves, shade slider; one extra control only if clearly
needed, e.g. a dedicated defringe). Criterion: naturalness. Do not break other photos (yellow leaf _DSF9281, backlit yellow leaves
_DSF9235, light-blue sweater _DSF7937 next to blue-grey rocks of similar hue). Rejected before: R67 mixing toggle (bulges), using the
mixing model for lightness (bumps).

## Yardstick (r91_eval.py)
lantern(fn, name): fringe_C (mean chroma on the input fringe band), fringe_blue (share still blue, C>.03), fringe_dab_cream (chroma-plane
distance to the edited cream), Lviol (light/dark order violations on 3 lines vs input), out_dC/out_dL (outside both ranges, >12 px).
Writes runs/r89/r91/<name>.png (1:1, eyedroppers drawn) and _2x.jpg. others(fn): A-type edit on 3 other photos, in-range change vs
current and out-of-range chroma change. fn(x, ms, ops, pxs) -> y; ms = [mA, mB] (pair_edge.shade_range), ops = [dict(sat, stops, dh)].
Baseline current (sequential): fringe_C .045, fringe_blue .916, dab_cream .059, Lviol [.094 .14 .102] (input [.002 .134 .062]).
pair_edge.joint (summed delta, wgf refit): .043/.857/.058, Lviol [.074 .126 .091], out_dL .012.

## Output
runs/r89/council/r91/<role>/REPORT.md (<= 60 lines): idea(s), why, measured numbers (mark measured vs reasoned), risks, verdict, and for
the recommended form: the formula and constants (the cloud side will port it to engine.js). Return a short summary.
