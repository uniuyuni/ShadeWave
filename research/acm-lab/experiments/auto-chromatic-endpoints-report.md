# Automatic chromatic anchors — P0 leakage correction
2026-11-29. Source private _DSF9281.jpg, ICC-aware linear resize width512; reuse the prior approximate coarse M and core. No RAF or glass test. No photo committed.

## Method
Low-pass linear RGB (Gaussian sigma12*width/1024), then OKLab. Sample stride4 inside M>.99. Use projection onto existing yellow prototype angle105 degrees (or known F ab direction for semi-auto). Exact 1D two-means/Otsu split maximizing between-class variance; estimate high-class F from componentwise median of linear RGB, then repeat split along its chromatic direction, estimate lower-class B median. Compute p=clip(dot(q_ab-B_ab,F_ab-B_ab)/||F_ab-B_ab||²,0,1). This is a chromatic contribution proxy, NOT physical alpha, or calibrated color probability. Optional guard subtracts lower-cluster 95th percentile of projected coordinate, rescales to preserve endpoint 1. The percentile and Gaussian scale are heuristic; no parameter sweep. Existing box-constrained mixture solver, length3*width/1024. All six real modes core delta L matched to .071968 using scalar root solve; this calibration is for comparison only and uses a manually defined evaluation core. Auto anchor selection does not use core or vegetation ROIs. Prior auto modes not normalized by core.
 
## Real results
Mean OKLab L increase per ROI:
|mode|core|boundary|g1|g2|g3|g4|g5|L HF|ab HF|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|previous|.071972|.059683|.112853|.124320|.149561|.057668|.058344|.003401|.000629|
|manual B|.071970|.047605|.012354|.006407|.018758|.021662|.014923|.001650|.000353|
|auto B|.071971|.042421|.003496|.000841|.008067|.001608|0|.001198|.000246|
|auto B guard|.071964|.038928|.001158|.000049|.003049|.000165|0|.001088|.000192|
|auto F+B|.071968|.043582|.003604|.000774|.007870|.001537|0|.001179|.000248|
|auto F+B guard|.071966|.040413|.001130|.000030|.002774|.000148|0|.001081|.000191|

Equal-weight average of five ROI means relative to previous: manual14.74%, auto both2.74%, guard0.81%. Boundary dL relative to previous: manual79.76%, auto both73.02%, guard67.71%. New 3 ROIs (x0,x1,y0,y1 normalized): (.40,.46,.61,.66),(.43,.49,.48,.54),(.36,.43,.48,.54); previous g1/g2 from leakage report. ROIs are approximate mixed vegetation/adjacent background patches, not ground-truth green labels; same image used for fit, not independent heldout validation. Auto background median linear RGB [.79635,.54969,.24617] is relatively bright, not literal background layer. Solver residual <6e-8, max excursion <7e-9 for these runs. HF diagnostic not perceptual artifact detector. Main remaining risk is under-editing boundary.

## Synthetic
192x128 linear-light Gaussian CDF curved edge, foreground sRGB [.72,.64,.18], background sinusoidal texture amplitude .015, linear noise std .001. 5 background colors x 3 methods, same known-alpha delta ground truth, no supplied seeds or core. Auto F used for all three comparator endpoints. Category comparator on unblurred x; different smoothing from automatic model, no causal attribution to clustering alone.
|bg|category RMSE|auto RMSE|guard RMSE|anchor ab distance|
|---|---:|---:|---:|---:|
|blue|.011969|.000684|.009132|.254663|
|green|.035115|.004862|.005345|.081590|
|ochre|.070110|.000639|.007787|.031241|
|near|.080607|.004468|.008074|.003519|
|same|.080718|.083299|.089961|.000366|
Same nominal color with texture/noise demonstrates false split. Guard loses legitimate mixed color; no default. Need model identifiability criterion, not forced clustering: compare separation against uncertainty and model evidence, fallback to standard ACM when unresolved. Validate multiple foreground clusters, arbitrary hues, all edit directions, resolution consistency, actual RAW pipeline. No claim of complete optical separation or automatic reliability. No user visual rating required this turn. Local scripts acm_auto_endpoint_test.py and acm_auto_endpoint_synthetic.py plus metrics in chat; no production changes/deployment.
