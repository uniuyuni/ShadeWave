# ACM 第2段階 — 実測色名モデルの検証 (2026-11-29)

## 目的
画像の色相だけでなく、人が同じ色名に分類する色を選択する。追加の大量目視評価を避けるため公開色名判断データを利用。既存ACMの固定色名スコアを比較対象にする。現行本体・Web Labの製品機能は変更しない。

## 資料・データ
- Kim, Thayer, Gorsky, Heer (2019), Color Names Across Languages: Salient Colors and Term Translation in Multilingual Color Naming Models. https://idl.uw.edu/papers/multi-lingual-color-names
- Dataset repository (CC BY 4.0): https://github.com/uwdata/color-naming-in-different-languages
- model/lang_info.csv: English full judgments 217286, German 6458, French 4629, Japanese 15. Japanese full-color model unsupported by sample size. English CSV and Stanford C3 JSON exceeded current retrieval capacity; use German and French for this exploratory benchmark.
- Source CSV paths: model/cleaned_color_data_by_lang/cleaned_color_names-de.csv (blob e0e25f9ddeea3b6a19630dfc6d2432130f3ab979), cleaned_color_names-fr.csv (blob 3873992cd974b1d93547180b0c3cca26121dad60). Original data not redistributed. Attribution to original authors. 
- Kuriki et al. (2017), The modern Japanese color lexicon, https://doi.org/10.1167/17.3.1 — Japanese basic terms and further categories; use for UI hierarchy/term mapping, not a fitted Japanese model.
- Heer & Stone (2012), Color Naming Models for Color Selection, Image Editing and Palette Design, https://idl.uw.edu/papers/color-naming-models
- van de Weijer et al. (2009), Learning Color Names for Real-World Applications, https://pubmed.ncbi.nlm.nih.gov/19482579/

## 実験
color-name-benchmark.mjs. Only rgb/full observations, participant id not zero, explicit manually mapped basic terms and selected qualifiers. RGB encoded 0–255 to OKLab D65. All unmapped terms excluded (not treated as negatives). German 5122 eligible RGB/full rows, 1634 mapped from 98 participants; French 3977 eligible rows, 987 mapped from 69 participants. No participant metadata is copied into results. German training/French test and vice versa; participant overlap between language files not checked. Gaussian kernel regression over 3D OKLab with sigma=.045, normalized by summed weights. No tuning on test sets; fixed sigma chosen provisionally. HLS reference and current fixed color-name score reproduced as in engine.js; no image-adaptive mode because isolated stimuli lack image context. F1 at score >=.5, AP and ROC AUC also reported. Different score calibrations make threshold-dependent F1 exploratory.

| train→test | category | HLS F1/AP/AUC | fixed F1/AP/AUC | learned F1/AP/AUC |
|---|---|---|---|---|
| de→fr | green | .7139/.8019/.8909 | .8579/.9402/.9833 | .9078/.9709/.9902 |
| fr→de | green | .6364/.7346/.8489 | .8104/.9209/.9777 | .9009/.9590/.9871 |
| de→fr | red | .4417/.4369/.9571 | .5854/.5705/.9699 | .8119/.8951/.9890 |
| fr→de | red | .5283/.5376/.9609 | .6692/.7115/.9761 | .7241/.8638/.9847 |

Green de→fr FN 90/45/24 and FP 7/10/14; fr→de FN 188/98/31 and FP 12/26/42. Red de→fr FN 1/6/13 and FP 133/62/6; fr→de FN 7/18/42 and FP 168/68/6. The learned model's red specificity improves at cost of recall. No claim of uniformly better masks. More than half the full-RGB data was excluded by explicit term filter. Actual color name ambiguity, selection preference, culturally specific names and unlabeled colors remain unresolved. No matched operating-point comparison yet. No independent image/scene benchmark.

## 次の実装候補
1. Obtain full English dataset or C3 model via local download (check source license and record hash); create explicit basic+subordinate term mapping with coverage reporting and participant-disjoint splits, include uncertain terms and calibration. Compare per-category PR curves and matched precision/recall against existing HLS, fixed/cluster-adaptive masks. Do not tune on test participants.
2. Compile kernel model into compact 3D LUT (e.g. 33^3 x K, float16 or quantized, trilinear interpolation), compare to direct kernel for errors and speed. Input color naming is tied to reference viewing/rendering condition; do not clip working ProPhoto to sRGB as part of editing. Out-of-training-gamut points use confidence-aware fallback rather than silent clipping. Learn gray/brown and modifiers explicitly instead of forcing every pixel into eight chromatic classes.
3. Context and spatial regularization are distinct: local appearance correction can increase or decrease perceived chroma depending on size, pattern and surround. See https://pmc.ncbi.nlm.nih.gov/articles/PMC6022834/ and https://doi.org/10.1002/col.22980. Spatial filtering of the soft selection mask is not in itself a model of chromatic induction. Establish controlled stimuli and published human-response validation before fitting signed multiscale context effects. Keep appearance features for selection separate from editing output to avoid feedback.
4. Gamut research independent: CIE/OKLCh constant lightness/chroma mapping reference https://www.w3.org/TR/css-color/ and ACES 2.0 chroma compression https://docs.acescentral.com/system-components/output-transforms/technical-details/chroma-compression/. Compare fixed-L chroma compression, direction guard, smooth constrained L/C movement using synthetic gradients; distinguish working-space limits and display/output limits.
5. Final evaluate on real RAW pipeline. No new mass subjective review. Only small strong-adjustment checks when numeric evidence cannot decide.

Status: exploratory benchmark executed in JS runtime; script committed; CLI wrapper not executed locally. The result supports moving to an empirical color-name prior, not replacing ACM or declaring perceptual/scene adaptation solved. No new deployment, no source image upload, no main application code changes.
