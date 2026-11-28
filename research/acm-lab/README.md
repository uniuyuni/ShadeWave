# ACM Lab Cloud 0.4.3

Adaptive Color Mixer research lab; independent of ShadeWave runtime and VeraTessera. Browser Web Worker performs SDR image processing in float32 OKLab with source RGB gamut. Workers serves static assets and R2 storage API. No PC server, Python, D1 or paid AI needed.

## Cloudflare Workers Builds

- Worker name: acm-lab
- Git repository: uniuyuni/ShadeWave
- Production branch: main
- Root directory: research/acm-lab
- Build command: npm run build
- Deploy command: npx wrangler deploy
- Non-production builds: OFF recommended
- Before deploying, enable R2 on the same Cloudflare account and create a private Standard-storage bucket named `acm-lab-images` (or reuse that bucket if it already exists). The explicit `IMAGES` binding in wrangler.jsonc avoids inheriting a missing binding on first deployment (API error 10057). Retry the latest main commit after the bucket exists. Do not enable public bucket access.
- After deployment: Settings > Variables and Secrets > Add > Secret, name LAB_TOKEN, value your own random secret of at least 24 chars (32+ recommended); deploy/save. Do not commit the secret or put it in build variables. Use the same token in browser on Mac and phone. Never expose a public R2 bucket.
- Without token cloud API fails closed; local IndexedDB experiment mode works. Token kept only in browser memory. Uploaded results include filename, source thumbnail, processed images, masks, settings, numerical metrics and evaluations. All users sharing token can access the same workspace. R2 billing/usage limits apply; free-tier operation is a target, not an enforced billing cap.

## Color management (0.4)
JPEG APP2 ICC chunks and PNG iCCP are extracted before decode. RGB matrix/TRC ICC v2/v4 with XYZ D50 PCS is supported (e.g. common Adobe RGB 1998, sRGB, Display P3, ProPhoto RGB matrix profiles). Source encoded RGB samples are decoded without the embedded profile, converted by its TRCs and D50-to-D65 adaptation into extended linear sRGB (not clipped), then OKLab. The inverse matrix and TRCs return colors to the input gamut; output JPEG previews carry the original ICC. General HLS acts on encoded source RGB for comparison. Without embedded ICC, EXIF InteropIndex R03 or nonstandard ColorSpace=2 selects a locally generated standard Adobe RGB (1998) ICC. EXIF sRGB selects sRGB. Ambiguous EXIF (65535 alone) requires choosing Adobe RGB or sRGB in the fallback selector. Files without color metadata default to explicitly labeled unconfirmed sRGB; the selector can change that assumption. Embedded ICC and definite EXIF take priority; ambiguous PNG color metadata and unsupported ICC LUT/CMYK remain rejected. The original file is not modified. Embedded profile takes priority over EXIF. PNG 16bit is reduced to 8bit, and browser decode/resize and JPEG previews are not lossless. JPEG orientation is handled explicitly. Original images are not modified. Device info (CSS gamut, P3 canvas/float16 capability and user agent) and profile metadata are saved with the experiment. CSS gamut queries do not identify the actual monitor ICC or prove calibration. Use a calibrated monitor and cross-check Safari/Chromium. Prior records remain sRGB; rerun original images for wide-gamut evaluation. Actual browser ICC decode/encode and monitor comparison still require physical-device verification. No new Cloudflare bindings needed.

## Antialiased resizing (0.4.3)
Input images are downsampled using a separable positive Gaussian low-pass kernel in linear source RGB, with scale-dependent support and bounded strip memory. No sharpening is applied. Display thumbnails are generated from the saved JPEG at the target physical-pixel dimensions, without an additional JPEG encoding: display-only PNG retains the original ICC. Display errors are shown and block A/B votes until both current images are decoded; no silent browser-default fallback. Display is capped at native device pixel resolution. The positive Gaussian width is reduced from 0.55 to 0.46 times the reduction ratio, with 3.5 sigma support; new real-image experiments use long edge 1024px. Legacy records are retained but excluded from normal evaluation queue unless explicitly enabled. They are labeled in history and report. New experiment JPEG quality is 0.95; the existing 8 MiB per-record storage limit still applies. Existing saved previews cannot recover aliasing already baked into them; rerun from the original image for a fair comparison. No Cloudflare configuration changes are needed. Physical-browser testing and visual review of actual photographs remain required.

## Automatic workflow (recommended)
Open the dashboard and click 自動実験を開始 without selecting photos to run the synthetic green-selection test. Select one or more real photos to test their dominant chromatic category in two directions (depth and brilliance); neutral-only input uses a global adjustment. Each task runs four methods once. The plan is deterministic and rule-based, not an LLM or autonomous researcher. Identical rendered previews are skipped in the automatic A/B queue. The report summarizes actual metrics, limitations, and human votes; it does not certify superiority. The 評価待ちを見る button searches saved records for unanswered pairs. Cloud counts include only the latest listed records and downloaded vote states; other-device votes refresh on record retrieval. Manual settings and the direction overlay remain in collapsible panels. Cloud synchronization still requires the same LAB_TOKEN on both devices.

## Manual workflow
Open demo or select multiple photos, adjust controls (overlay movable, two sizes, synchronized with sliders), run experiments, compare A/B without labels, save ratings, optionally reveal metrics and export JSON. Run stays in browser; stop cancels active web worker. Connect to cloud first for automatic sync of new results. Existing result can be synced manually. Phone can view synced records and vote without Mac running. Browser must remain open and active during computation; OS/browser may suspend background tabs. R2 results are capped at 8 MiB each; list latest 100 experiments and up to 50 votes per record. Source previews are lossy JPEG; full-size originals are not uploaded, and exact reruns need original source. Browser storage is device-local and may be evicted.

## Research status
Four comparison modes: generic fixed HLS, OKLab using identical fixed mask, hand-set color-name scores, image-adaptive scores using deterministic sampled clustering and regularized variance. Separation removes HLS comparison because it lacks that axis. Two strengths optional. Synthetic green target allows IoU and leakage metrics. General HLS is NOT ShadeWave HLC+gain; scores are not fitted human probabilities. Web port differs from local Python in clustering initialization/sample count and image decoding; no parity or superiority established. Same control values are not calibrated equal perceptual effect. Map shows representative L/C target before gamut handling, updated after experiment; not live preview. SDR, long edge 1024px, 8bit raster input, no RAW or full 16bit ProPhoto processing; matrix/TRC ProPhoto ICC can be parsed. Perceptual/spatial adaptation and context optimization remain research hypotheses. The R2 API requires authentication; local-only mode can still run without setup.

## Build and validation
npm install
npm run build
npm run dev

Build validates JS syntax and runs numerical and mock cloud API tests. Real Cloudflare deployment and mobile hardware tests are separate. Main ShadeWave code unchanged.
