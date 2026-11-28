# ACM Lab Cloud 0.2-web.1

Adaptive Color Mixer research lab; independent of ShadeWave runtime and VeraTessera. Browser Web Worker performs actual SDR/sRGB image processing. Workers serves static assets and R2 storage API. No PC server, Python, D1 or paid AI needed.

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

## Workflow
Open demo or select multiple photos, adjust controls (overlay movable, two sizes, synchronized with sliders), run experiments, compare A/B without labels, save ratings, optionally reveal metrics and export JSON. Run stays in browser; stop cancels active web worker. Connect to cloud first for automatic sync of new results. Existing result can be synced manually. Phone can view synced records and vote without Mac running. Browser must remain open and active during computation; OS/browser may suspend background tabs. R2 results are capped at 8 MiB each; list latest 100 experiments and up to 50 votes per record. Source previews are lossy JPEG; full-size originals are not uploaded, and exact reruns need original source. Browser storage is device-local and may be evicted.

## Research status
Four comparison modes: generic fixed HLS, OKLab using identical fixed mask, hand-set color-name scores, image-adaptive scores using deterministic sampled clustering and regularized variance. Separation removes HLS comparison because it lacks that axis. Two strengths optional. Synthetic green target allows IoU and leakage metrics. General HLS is NOT ShadeWave HLC+gain; scores are not fitted human probabilities. Web port differs from local Python in clustering initialization/sample count and image decoding; no parity or superiority established. Same control values are not calibrated equal perceptual effect. Map shows representative L/C target before gamut handling, updated after experiment; not live preview. sRGB SDR, long edge 768px, no RAW/ProPhoto. Perceptual/spatial adaptation and context optimization remain research hypotheses. The R2 API requires authentication; local-only mode can still run without setup.

## Build and validation
npm install
npm run build
npm run dev

Build validates JS syntax and runs numerical and mock cloud API tests. Real Cloudflare deployment and mobile hardware tests are separate. Main ShadeWave code unchanged.
