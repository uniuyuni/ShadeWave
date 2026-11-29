# IGC Phase 6 — RAW stage diagnostic (2026-11-29)
Follow intent-gamut-local-envelope-report.md. User supplied original PEF/RAF of the three JPEG fixtures. Private RAW/JPEG not committed. This is a stage diagnosis, NOT a calibrated RAW rendering or a new gamut mapper.

LibRaw 0.21.4 C ABI (raw2image, subtract_black, COLOR, get_cam_mul, get_rgb_cam, get_color_maximum). CFA site counts include zeros/potential padding in LibRaw raw2image dimensions, not final crop. Nominal white 16383 for all; black-corrected nominal whites PEF 16319, yellow 15360, glass 15362. PEF dimensions 6020x4016, RAF 7752x5184. PEF R/G1/B/G2 each 6044080 sites, RAF R/B each 8930304, G 22325760. Counts at nominal white:
|fixture|R|G (combined)|B|
|---|---:|---:|---:|
|PEF|11|2189|3|
|yellow|91010|484683|0|
|glass|25829|419894|30429|
Yellow blue max 16323 with 46605 samples at that value; do not call it unsaturated solely based on nominal threshold. Actual physical clipping level not measured. PEF green-normalized As Shot WB [2.109375,1,1.70703125]; yellow [2.1986755,1,1.4370861]; glass [1.7119205,1,2.1092715]. After black subtraction, counts with normalized WB sample >1: PEF R56825/B18255, yellow R551254/B65914, glass R144128/B207952. WB overflow is not sensor clipping.

## Color stage proxy
24x24 CFA block means, average green planes, black subtraction and nominal white normalization, green-normalized WB. Exclude any block with any sample >=white-64, to avoid nominal saturation/near-saturation incl yellow blue plateau. PEF runtime rgb_cam, RAF runtime rgb_cam identity invalid; use approximate row-normalized developer-reported X-T5 Camera2RGB from https://www.libraw.org/comment/7977 and source table https://github.com/LibRaw/LibRaw/blob/master/src/tables/colordata.cpp. This is not independently calibrated, not demosaic, no matching JPEG crop/orientation, no exposure or image look matching, not proof of exact pixel chromaticity. Clean block counts PEF 41138/41750, yellow 62243/69768, glass 67433/69768. Color diagnostics are over those blocks, not exact sensor samples or full resolution output.
Illustrative positive luminance-preserving chromaticity scale tone x/(1+max(Y,0)), Y=linear sRGB luminance, at fixed reference scale and +2EV. No final gamut mapping.
|fixture|negative before/after|above 1 before|above 1 after|above 1 +2EV before/after|
|---|---:|---:|---:|---:|
|PEF|35.8063%|1.7356%|0.1896%|30.6578% / 20.3996%|
|yellow|34.0263%|3.8141%|0.0402%|32.0197% / 9.4613%|
|glass|0%|0.3529%|0%|25.2176% / 0.6466%|
Negative channels cannot be removed by positive scalar tone mapping; some are valid wide-gamut tristimuli, others may be matrix error or nonphysical colors. Above-1 can be luminance and/or high chroma. Do not conflate with sensor clipping. No causal attribution of JPEG rendering by these diagnostics alone. No new renderer, final ICC, M1 performance, actual ShadeWave pipeline verification, highlight recovery or Web Lab deployment.

## Reproducibility / next
Executed raw_probe.py and raw_stage.py, metrics JSON, log and README in chat ZIP ShadeWave_IGC_phase6_RAW_diagnostics.zip. SHA256 raw_probe.py 6b7353b1de2ce831e57a64a401ff552af15eebaa2b60df10fc9b3682d97bbc82; raw_stage.py 4ebda54062367a3ccf5a60302092ba8e1948eb13945ec4233cef5d9c6aecc4fd. ctypes raw2image pointer assumes installed ABI, not production interface. The exact code archive is not in GitHub; keep local copy. Next verify actual ShadeWave RAW color contract and X-T5 profile/LibRaw version, implement controlled wide-gamut/HDR output mapping on unclipped data and compare tone-first vs joint mapping, including known synthetic truth and actual RAW. Keep existing C+ study trial-only and avoid repeated blue tuning.