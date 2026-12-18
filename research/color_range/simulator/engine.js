// ShadeWave eyedropper colour-range simulator engine (research port, R70-R88 decisions).
// Same maths as the Python research code: spot_full (l_weight .25), shade slider (segment of 9 hills),
// colour-guided filter (OKLab L,2a,2b; r=8, eps=1e-3), ACM hue/saturation, exposure-type lightness, R67 radial display.
(function (root) {
  const FWD = [[0.7153871655464172, 0.3528085947036743, -0.06826406717300415], [0.2744342088699341, 0.6678289771080017, 0.057756002992391586], [0.10983819514513016, 0.18630312383174896, 0.7041946649551392]];
  const INV = [[1.7385765314102173, -0.9880999326705933, 0.24957728385925293], [-0.7071694731712341, 1.9343637228012085, -0.2272033393383026], [-0.08408784866333008, -0.3576381504535675, 1.4412428140640259]];
  const M2 = [[0.21045425534248352, 0.7936177849769592, -0.004072046838700771], [1.9779984951019287, -2.4285922050476074, 0.4505937099456787], [0.025904037058353424, 0.7827717661857605, -0.8086757659912109]];
  const M2I = [[1.0, 0.3963377773761749, 0.21580375730991364], [1.0, -0.10556134581565857, -0.0638541728258133], [1.0, -0.08948418498039246, -1.2914855480194092]];
  const P2S = [[2.0343995094299316, -0.7274498343467712, -0.3067905902862549], [-0.22880785167217255, 1.2317016124725342, -0.0029167779721319675], [-0.008567693643271923, -0.1532498449087143, 1.161577582359314]];
  const YP = [0.2880402, 0.7118741, 0.0000857];        // ProPhoto luminance (exposure-type lightness)
  const WS = [0.2126390058715104, 0.715168678767756, 0.0721923153607337]; // sRGB luminance (radial display)
  const R = 8, EPS = 1e-3, HALF = 3, NEUTRAL_C = .025, LW = .25;
  const SHADE = { kL: .45, kC: .45, kH: 1.0, n: 9 };

  let SC = 1; const odd = v => Math.max(1, 2 * Math.round(v / 2 - .5) + 1), sr = v => Math.max(1, Math.round(v * SC));
  const smooth = t => { t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); };
  const cdist = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
  const cbrt = Math.cbrt;

  function decode(u16) { // log2 code -> scene-linear ProPhoto
    const x = new Float32Array(u16.length), k = 30 / 65535;
    for (let i = 0; i < u16.length; i++) x[i] = Math.pow(2, u16[i] * k - 20);
    return x;
  }
  function toLab(r, g, b, o) {
    const l = cbrt(FWD[0][0] * r + FWD[0][1] * g + FWD[0][2] * b), m = cbrt(FWD[1][0] * r + FWD[1][1] * g + FWD[1][2] * b), s = cbrt(FWD[2][0] * r + FWD[2][1] * g + FWD[2][2] * b);
    o[0] = M2[0][0] * l + M2[0][1] * m + M2[0][2] * s; o[1] = M2[1][0] * l + M2[1][1] * m + M2[1][2] * s; o[2] = M2[2][0] * l + M2[2][1] * m + M2[2][2] * s;
  }
  function fromLab(L, a, b, o) {
    let l = M2I[0][0] * L + M2I[0][1] * a + M2I[0][2] * b, m = M2I[1][0] * L + M2I[1][1] * a + M2I[1][2] * b, s = M2I[2][0] * L + M2I[2][1] * a + M2I[2][2] * b;
    l = l * l * l; m = m * m * m; s = s * s * s;
    o[0] = INV[0][0] * l + INV[0][1] * m + INV[0][2] * s; o[1] = INV[1][0] * l + INV[1][1] * m + INV[1][2] * s; o[2] = INV[2][0] * l + INV[2][1] * m + INV[2][2] * s;
  }

  // scipy.ndimage.uniform_filter, size k, mode 'reflect' (d c b a | a b c d), separable.
  const reflTab = (n, r) => { const t = new Int32Array(n + 2 * r + 1); for (let j = 0; j < t.length; j++) { let i = j - r; while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1; t[j] = i; } return t; };
  function box(src, w, h, k, out) {
    const r = k >> 1, tmp = new Float64Array(w * h), inv = 1 / k; out = out || new Float64Array(w * h);
    const tx = reflTab(w, r), ty = reflTab(h, r);
    for (let y = 0; y < h; y++) { // horizontal: tx[j] = reflected index of x = j - r
      const row = y * w; let s = 0;
      for (let j = 0; j < k; j++) s += src[row + tx[j]];
      for (let x = 0; x < w; x++) { tmp[row + x] = s * inv; s += src[row + tx[x + k]] - src[row + tx[x]]; }
    }
    const acc = new Float64Array(w); // vertical, row by row with one running sum per column
    for (let j = 0; j < k; j++) { const o = ty[j] * w; for (let x = 0; x < w; x++) acc[x] += tmp[o + x]; }
    for (let y = 0; y < h; y++) {
      const o = y * w, a = ty[y + k] * w, b = ty[y] * w;
      for (let x = 0; x < w; x++) { out[o + x] = acc[x] * inv; acc[x] += tmp[a + x] - tmp[b + x]; }
    }
    return out;
  }

  function prepare(x, w, h) {
    const n = w * h, q = new Float32Array(n * 3), C = new Float32Array(n), H = new Float32Array(n), o = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      toLab(x[3 * i], x[3 * i + 1], x[3 * i + 2], o); q[3 * i] = o[0]; q[3 * i + 1] = o[1]; q[3 * i + 2] = o[2];
      C[i] = Math.hypot(o[1], o[2]); H[i] = ((Math.atan2(o[2], o[1]) * 180 / Math.PI) + 360) % 360;
    }
    // guide statistics (depend only on the image): means and inverse covariance + eps
    const k = 2 * R + 1, G = [0, 1, 2].map(c => { const g = new Float64Array(n), s = c ? 2 : 1; for (let i = 0; i < n; i++) g[i] = q[3 * i + c] * s; return g; });
    const mG = G.map(g => box(g, w, h, k)), prod = (a, b) => { const p = new Float64Array(n); for (let i = 0; i < n; i++) p[i] = a[i] * b[i]; return p; };
    const pairs = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]], Vb = pairs.map(([i, j]) => box(prod(G[i], G[j]), w, h, k));
    const Vi = new Float64Array(n * 6);
    for (let p = 0; p < n; p++) {
      const a = Vb[0][p] - mG[0][p] * mG[0][p] + EPS, b = Vb[1][p] - mG[0][p] * mG[1][p], c = Vb[2][p] - mG[0][p] * mG[2][p],
        d = Vb[3][p] - mG[1][p] * mG[1][p] + EPS, e = Vb[4][p] - mG[1][p] * mG[2][p], f = Vb[5][p] - mG[2][p] * mG[2][p] + EPS;
      const A = d * f - e * e, B = c * e - b * f, Cc = b * e - c * d, det = a * A + b * B + c * Cc;
      Vi[6 * p] = A / det; Vi[6 * p + 1] = B / det; Vi[6 * p + 2] = Cc / det;
      Vi[6 * p + 3] = (a * f - c * c) / det; Vi[6 * p + 4] = (b * c - a * e) / det; Vi[6 * p + 5] = (a * d - b * b) / det;
    }
    return { x, w, h, n, q, C, H, G, mG, Vi };
  }

  function median(a) { const s = Float64Array.from(a).sort(), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
  function patchIdx(img, px) {
    const x0 = Math.min(Math.max(px[0], 0), img.w - 1), y0 = Math.min(Math.max(px[1], 0), img.h - 1), ids = [];
    for (let y = Math.max(y0 - HALF, 0); y <= Math.min(y0 + HALF, img.h - 1); y++) for (let x = Math.max(x0 - HALF, 0); x <= Math.min(x0 + HALF, img.w - 1); x++) ids.push(y * img.w + x);
    return ids;
  }
  function seedOf(img, px) {
    const ids = patchIdx(img, px), q = img.q;
    const L = median(ids.map(i => q[3 * i])), a = median(ids.map(i => q[3 * i + 1])), b = median(ids.map(i => q[3 * i + 2]));
    const Ls = ids.map(i => q[3 * i]), mL = Ls.reduce((s, v) => s + v, 0) / Ls.length;
    const sL = Math.max(.06, 2.5 * Math.sqrt(Ls.reduce((s, v) => s + (v - mL) ** 2, 0) / Ls.length));
    const C = Math.hypot(a, b), h = ((Math.atan2(b, a) * 180 / Math.PI) % 360 + 360) % 360;
    const hw = Math.max(8, 2.5 * Math.sqrt(ids.reduce((s, i) => s + cdist(img.H[i], h) ** 2, 0) / ids.length));
    const sab = Math.max(.012, 2.5 * Math.sqrt(ids.reduce((s, i) => s + (q[3 * i + 1] - a) ** 2 + (q[3 * i + 2] - b) ** 2, 0) / ids.length));
    return { L, a, b, C, h, sL, hw, sab, ids, neutral: C < NEUTRAL_C };
  }

  // Raw (unsmoothed) range for one eyedropper point with the shade slider t (0 = R73b spot_full L.25).
  function rawRange(img, px, t, brightFree, hi) {
    hi = hi || 0;
    const s0 = seedOf(img, px), n = img.n, q = img.q, m = new Float32Array(n);
    const steps = t > 0 ? SHADE.n : 1, seeds = [];
    for (let j = 0; j < steps; j++) {
      const u = steps === 1 ? 0 : j / (steps - 1);
      const f = 1 + u * ((1 - SHADE.kC * t) - 1);   // chroma ratio along the segment (log-linear == linear ratio here)
      seeds.push({ L: s0.L + u * (s0.L * (1 - SHADE.kL * t) - s0.L), C: s0.C * Math.exp(u * Math.log(1 - SHADE.kC * t || 1)), h: s0.h,
        hw: s0.hw + u * (s0.hw * (1 + SHADE.kH * t) - s0.hw), sL: s0.sL, a: s0.a * (s0.C ? Math.exp(u * Math.log(1 - SHADE.kC * t || 1)) : 1), b: s0.b * (s0.C ? Math.exp(u * Math.log(1 - SHADE.kC * t || 1)) : 1), f });
    }
    const lnk = Math.log(1.7);
    for (let i = 0; i < n; i++) {
      const L = q[3 * i], C = img.C[i], H = img.H[i]; let best = 0;
      for (const s of seeds) {
        let z2;
        if (s0.neutral) { const za = Math.hypot(q[3 * i + 1] - s.a, q[3 * i + 2] - s.b) / s0.sab, zl = (L - s.L) / s.sL; z2 = za * za + (brightFree && L > s0.L ? 0 : LW) * zl * zl; }
        else {
          // 12/8 highlight side (hi 0..1): above the seed lightness, the hue tolerance widens (bright leaves drift in OKLab hue),
          // the lightness penalty fades, and lower chroma toward white is not penalised down to s.C x (1-L)/(1-s.L).
          let zc = Math.log(Math.max(C, 1e-6) / s.C) / lnk, hw = s.hw, lw = brightFree && L > s0.L ? 0 : LW;
          if (hi > 0 && L > s.L) { const u = smooth((L - s.L) / .2); lw *= 1 - hi; hw = s.hw * (1 + 2 * hi * u);
            if (C < s.C) { const g = Math.max(.05, Math.min(1, (1 - L) / Math.max(1 - s.L, 1e-3))), Ce = s.C * (1 + hi * (g - 1)); zc = C > Ce ? 0 : Math.log(Math.max(C, 1e-6) / Ce) / lnk; } }
          const zh = cdist(H, s.h) / hw, zl = (L - s.L) / s.sL; z2 = zc * zc + zh * zh + lw * zl * zl; }
        const v = Math.exp(-.5 * z2); if (v > best) best = v;
      }
      if (!s0.neutral) best *= smooth((C - .5 * NEUTRAL_C) / (.5 * NEUTRAL_C));
      m[i] = best * smooth((best - .08) / .17);
    }
    const ref = median(s0.ids.map(i => m[i])), inv = 1 / Math.max(ref, 1e-6);
    for (let i = 0; i < n; i++) m[i] = Math.min(1, Math.max(0, m[i] * inv));
    return { m, seed: s0 };
  }

  function guided(img, p) { // colour-guided filter, guide (L,2a,2b)
    const { w, h, n, G, mG, Vi } = img, k = 2 * R + 1, mp = box(p, w, h, k);
    const cov = G.map((g, c) => { const t = new Float64Array(n); for (let i = 0; i < n; i++) t[i] = g[i] * p[i]; const b = box(t, w, h, k); for (let i = 0; i < n; i++) b[i] -= mG[c][i] * mp[i]; return b; });
    const A = [new Float64Array(n), new Float64Array(n), new Float64Array(n)], B = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = Vi, o = 6 * i, c0 = cov[0][i], c1 = cov[1][i], c2 = cov[2][i];
      const a0 = v[o] * c0 + v[o + 1] * c1 + v[o + 2] * c2, a1 = v[o + 1] * c0 + v[o + 3] * c1 + v[o + 4] * c2, a2 = v[o + 2] * c0 + v[o + 4] * c1 + v[o + 5] * c2;
      A[0][i] = a0; A[1][i] = a1; A[2][i] = a2; B[i] = mp[i] - (a0 * mG[0][i] + a1 * mG[1][i] + a2 * mG[2][i]);
    }
    const mA = A.map(a => box(a, w, h, k)), mB = box(B, w, h, k), out = new Float32Array(n);
    for (let i = 0; i < n; i++) { const v = mA[0][i] * G[0][i] + mA[1][i] * G[1][i] + mA[2][i] * G[2][i] + mB[i]; out[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
    return out;
  }

  // 12/8 edge width W (px): the mask itself carries the edge. max(m, min(1, 1.5 x gauss(m, W))) fills the partly-selected
  // interior (darker centre, veins) to full strength and gives a smooth outward ramp of about W px (it spills outward, like Lightroom).
  function soften(img, m, W) { if (!W) return m; const t = gblur(Float64Array.from(m), img.w, img.h, W), o = new Float32Array(img.n);
    for (let i = 0; i < img.n; i++) { const v = 1.5 * t[i]; o[i] = Math.max(m[i], v > 1 ? 1 : v); } return o; }
  // 12/8 v25: fill = 0..1 lets moderately matching pixels (slightly darker centre, veins) reach full strength: raw / th, th = 1 - .65 fill.
  // hi = highlight side (see rawRange), accepted only near the confident range (gauss(core>.5, 16px) x 3), so bright ground far away is not picked.
  function range(img, px, t, o) { o = o || {};
    const r = rawRange(img, px, t, false, 0), raw = Float32Array.from(r.m), n = img.n;
    if (o.hi) { const core = guided(img, r.m), bin = Float64Array.from(core, v => v > .5 ? 1 : 0), near = gblur(bin, img.w, img.h, 16), rr = rawRange(img, px, t, false, o.hi).m;
      for (let i = 0; i < n; i++) { const v = rr[i] * Math.min(1, 3 * near[i]); if (v > raw[i]) raw[i] = v; } }
    if (o.fill) { const th = 1 - .65 * o.fill, Ls = r.seed.L, q = img.q; // fill only up to the seed lightness (darker centre, veins); brighter pixels keep raw
      for (let i = 0; i < n; i++) { const f = 1 - smooth((q[3 * i] - Ls) / .08), d = 1 + f * (th - 1); raw[i] = Math.min(1, raw[i] / d); } }
    let m = guided(img, raw), HW = null;
    // 12/8 v30: near the range, also take the colour tool's weight (hue window x chroma gate, guided-smoothed), so highlights and
    // mixed edges that keep the picked hue follow like in the colour tool, while far-away same-hue areas stay untouched.
    if (o.hue) { const s0 = r.seed; if (!s0.neutral) { const W = o.W || 30, Wf = o.Wf || 0, cgw = o.cgw || .25, wm = new Float32Array(n), rs = s0.C / Math.max(s0.L, .02), cg = o.cg ?? .55;
        for (let i = 0; i < n; i++) { const C = img.C[i]; if (C < .005) continue; const d = cdist(img.H[i], s0.h); if (d >= W) continue; wm[i] = smooth((C - .005) / .025) * (d <= Wf ? 1 : .5 * (1 + Math.cos(Math.PI * (d - Wf) / (W - Wf)))); if (cg) wm[i] *= smooth(((C / Math.max(img.q[3 * i], .02)) / rs - cg) / cgw); if (o.hiOnly) wm[i] *= smooth((img.q[3 * i] - s0.L + o.hiOnly) / .05); }
        // v41: hiOnly = growth only to pixels no darker than seed L - hiOnly (the dark side is fill's job); sharp = light blur instead of guided (keeps tree leaves crisp)
        // v42 (o.edge): the gate is per pixel (no blur) and every smoothed result is capped by it again, so growth/fill cannot
        // spill across a colour edge into a different colour (pink ribbon inside a navy skirt); no step limit (runs until converged).
        const hw = o.edge ? wm : o.sharp ? Float32Array.from(gblur(Float64Array.from(wm), img.w, img.h, o.sharp)) : guided(img, wm); HW = hw;
        // v32: the window also needs C/L near the seed's (ratio gate from cg, default .55) so warm haze / ground is not grown into.
        // geodesic growth from the confident range through same-hue pixels (reconstruction by dilation, up to o.R steps of 2 px):
        // highlights and blurred edges attached to the leaf are reached; separate same-hue objects are not.
        let g = Float64Array.from(m, (v, i) => Math.min(v > .5 ? 1 : 0, hw[i]));
        for (let it = 0; it < (o.R || (o.edge ? 400 : 30)); it++) { const d = runExt(g, img.w, img.h, 5, true); let ch = 0; for (let i = 0; i < n; i++) { const v = Math.min(d[i], hw[i]); if (v > g[i] + 1e-4) { g[i] = v; ch = 1; } } if (!ch) break; }
        const gs = guided(img, Float32Array.from(g));
        for (let i = 0; i < n; i++) { const v = o.hue * (o.edge ? Math.min(gs[i], hw[i]) : gs[i]); if (v > m[i]) m[i] = v; } } }
    return { m, seed: r.seed, hw: HW }; }

  // Monotone cubic (Fritsch-Carlson) through control points [[x,y],...] on [0,1] -> LUT of n+1 samples.
  function curveLUT(pts, n) {
    n = n || 1024; const P = pts.slice().sort((a, b) => a[0] - b[0]), k = P.length, lut = new Float32Array(n + 1);
    const dx = [], sl = [], m = new Array(k).fill(0);
    for (let i = 0; i < k - 1; i++) { dx[i] = Math.max(P[i + 1][0] - P[i][0], 1e-9); sl[i] = (P[i + 1][1] - P[i][1]) / dx[i]; }
    m[0] = sl[0]; m[k - 1] = sl[k - 2];
    for (let i = 1; i < k - 1; i++) m[i] = sl[i - 1] * sl[i] <= 0 ? 0 : (sl[i - 1] + sl[i]) / 2;
    for (let i = 0; i < k - 1; i++) {
      if (sl[i] === 0) { m[i] = m[i + 1] = 0; continue; }
      const a = m[i] / sl[i], b = m[i + 1] / sl[i], h = a * a + b * b;
      if (h > 9) { const t = 3 / Math.sqrt(h); m[i] = t * a * sl[i]; m[i + 1] = t * b * sl[i]; }
    }
    let j = 0;
    for (let s = 0; s <= n; s++) {
      const x = s / n; while (j < k - 2 && x > P[j + 1][0]) j++;
      if (x <= P[0][0]) { lut[s] = P[0][1]; continue; } if (x >= P[k - 1][0]) { lut[s] = P[k - 1][1]; continue; }
      const t = (x - P[j][0]) / dx[j], t2 = t * t, t3 = t2 * t;
      lut[s] = (2 * t3 - 3 * t2 + 1) * P[j][1] + (t3 - 2 * t2 + t) * dx[j] * m[j] + (-2 * t3 + 3 * t2) * P[j + 1][1] + (t3 - t2) * dx[j] * m[j + 1];
    }
    return lut;
  }
  const lookup = (lut, x) => { const n = lut.length - 1, f = Math.min(Math.max(x, 0), 1) * n, i = Math.min(Math.floor(f), n - 1), t = f - i; return lut[i] + t * (lut[i + 1] - lut[i]); };
  const CMAX = .5;
  // The saturation curve's axis is C / cmaxAt(h, L) = (C/L) / (largest C/L of that hue in Rec.2020).
  // The data are scene-referred floats (a channel can exceed 1), so the gamut is a cone: C/L has one maximum per hue.
  // Rec.2020 rather than ProPhoto, whose cone reaches imaginary cyans (C/L up to 5.8) and would make the curve useless there.
  const S2R = [[.6274, .3293, .0433], [.0691, .9195, .0114], [.0164, .0880, .8956]];
  const GAMUTS = { prophoto: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], rec2020: S2R.map(r => [0, 1, 2].map(j => r[0] * P2S[0][j] + r[1] * P2S[1][j] + r[2] * P2S[2][j])) };
  let GM = GAMUTS.rec2020, CMT = null;
  function setGamut(k) { GM = GAMUTS[k]; CMT = null; }
  function cmaxTable() { // max C/L per hue degree (361 entries, wraps)
    const T = new Float32Array(361), o = [0, 0, 0], L = .5;
    for (let i = 0; i < 360; i++) {
      const ca = Math.cos(i * Math.PI / 180), sa = Math.sin(i * Math.PI / 180); let lo = 0, hi = 8;
      for (let k = 0; k < 26; k++) { const c = .5 * (lo + hi); fromLab(L, c * ca, c * sa, o); const v0 = GM[0][0] * o[0] + GM[0][1] * o[1] + GM[0][2] * o[2], v1 = GM[1][0] * o[0] + GM[1][1] * o[1] + GM[1][2] * o[2], v2 = GM[2][0] * o[0] + GM[2][1] * o[1] + GM[2][2] * o[2]; if (Math.min(v0, v1, v2) >= -1e-9) lo = c; else hi = c; }
      T[i] = lo / L;
    }
    T[360] = T[0]; return T;
  }
  // saturation-curve axis (12/4 comparison): 'rel' = C/L / max C/L of the hue in Rec.2020 (default), 'cl' = (C/L)/.6 (same scale for every hue), 'abs' = C/.3 (moves with exposure)
  let AXIS = 'rel'; function setAxis(k) { AXIS = k; }
  function cmaxAt(h, L) {
    if (AXIS === 'abs') return .3;
    if (AXIS === 'cl') return Math.max(L, 1e-3) * .6;
    if (!CMT) CMT = cmaxTable();
    const fh = ((h % 360) + 360) % 360, i = Math.min(Math.floor(fh), 359), th = fh - i;
    return Math.max(L, 1e-3) * (CMT[i] + th * (CMT[i + 1] - CMT[i]));
  }
  // Separate / unify the hue interval between two anchors (design doc "local 2-point" candidate): returns the hue shift (deg) per original hue, 0.1 deg steps.
  // s > 0: arc x 2^s, the outward move of each end limited to .45 w tanh; s < 0: arc x (1+s), s = -1 collapses to the middle hue. Identity outside the guards (w beyond each end).
  function pairLUT(h1, h2, s) {
    const N = 3600, lut = new Float32Array(N + 1), gs = ((h2 - h1 + 540) % 360) - 180, g = Math.abs(gs), half = g / 2, c = h1 + gs / 2;
    if (g < 1 || !s) return lut;
    const w = Math.min(g, (360 - g) / 3, 30), e = s > 0 ? half + .45 * w * Math.tanh(half * (Math.pow(2, s) - 1) / (.45 * w)) : half * (1 + Math.max(s, -1));
    const sec = (half + w - e) / w, m0 = Math.min(e / half, 3 * sec) * w, m1 = w;
    for (let i = 0; i <= N; i++) {
      const d = ((i / 10 - c + 540) % 360 + 360) % 360 - 180, ad = Math.abs(d); let out;
      if (ad <= half) out = ad * e / half;
      else if (ad < half + w) { const t = (ad - half) / w, t2 = t * t, t3 = t2 * t; out = (2 * t3 - 3 * t2 + 1) * e + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * (half + w) + (t3 - t2) * m1; }
      else out = ad;
      lut[i] = (d < 0 ? -1 : 1) * (out - ad);
    }
    return lut;
  }

  // Edit of one anchor: returns the edited colour of (x0,x1,x2) in o.
  // dh: hue rotation in degrees (wheel drag). cLUT: saturation curve on OKLab C/CMAX (C' = f(C), a,b scaled).
  // lLUT: lightness curve on OKLab L (L' = f(L)), applied as a linear-RGB gain (L'/L)^3 = exposure type.
  const hasL = op => !!op.lLUT || (op.eg !== undefined && op.eg !== 1), hasC = op => !!(op.dh || op.cLUT || op.hLUT || (op.ck !== undefined && op.ck !== 1));
  const lOnly = op => ({ dh: 0, cLUT: null, lLUT: op.lLUT, eg: op.eg }), cOnly = op => ({ dh: op.dh, cLUT: op.cLUT, hLUT: op.hLUT, ck: op.ck, lLUT: null });
  let KNEE = .6; function setKnee(k) { KNEE = k; }
  function editor(op) {
    const t = op.dh * Math.PI / 180, ct = Math.cos(t), st = Math.sin(t), cL = op.cLUT, lL = op.lLUT, hL = op.hLUT, ck = op.ck === undefined ? 1 : op.ck, eg = op.eg === undefined ? 1 : op.eg, doLab = op.dh !== 0 || cL || hL || ck !== 1;
    // ck: uniform chroma multiplier, eg: uniform exposure gain (linear) — the 'mask + basic correction' method
    const q = [0, 0, 0], r = [0, 0, 0];
    return function (x0, x1, x2, o) {
      let t0 = x0, t1 = x1, t2 = x2;
      if (doLab || lL) toLab(x0, x1, x2, q);
      if (doLab) {
        let a = q[1], b = q[2], k = ck, c2 = ct, s2 = st;
        if (cL || hL) {
          const C = Math.hypot(a, b);
          if (C > 1e-6) {
            const h = Math.atan2(b, a) * 180 / Math.PI;
            if (cL) { const u = C / cmaxAt(h, q[0]); k = u <= 1 ? lookup(cL, u) / u : lookup(cL, 1); if (!(k >= 0)) k = 0; }
            if (hL) { const f = (((h % 360) + 360) % 360) * 10, i = Math.min(Math.floor(f), 3599), tt = (op.dh + hL[i] + (f - i) * (hL[i + 1] - hL[i])) * Math.PI / 180; c2 = Math.cos(tt); s2 = Math.sin(tt); }
          }
        }
        fromLab(q[0], k * (a * c2 - b * s2), k * (a * s2 + b * c2), r); t0 = r[0]; t1 = r[1]; t2 = r[2];
      }
      if (lL && q[0] > 1e-4) {
        const L = q[0], L2 = L <= 1 ? lookup(lL, L) : L * lookup(lL, 1);
        const qq = Math.max(L2, 0) / L, g = qq * qq * qq; t0 *= g; t1 *= g; t2 *= g;
      }
      let g = eg;
      if (eg > 1 && KNEE < 1) { // 12/8: highlight shoulder, Lightroom-like: brighten without slamming near-white pixels into clip
        const Yi = Math.max(YP[0] * t0 + YP[1] * t1 + YP[2] * t2, 1e-6), Ye = Yi * eg;
        if (Ye > KNEE) { const Yc = KNEE + (1 - KNEE) * Math.tanh((Ye - KNEE) / (1 - KNEE)); g = Math.max(1, Yc / Yi); } }
      o[0] = t0 * g; o[1] = t1 * g; o[2] = t2 * g;
    };
  }
  // mix (optional, from mixing()): mixed boundary pixels get a*(T(F)-F) instead of m*(T(x)-x), blended by the gate.
  // 12/8 v30: base cap. A mixed edge pixel in front of a bright background is mostly background; multiplying the whole pixel
  // lifts the background part and makes a glowing ribbon. The edit is applied to the pixel scaled down to the local in-range
  // luminance (normalised average over m>.8 within ~sigma px), i.e. only up to what the leaf itself contributes.
  function baseCap(img, m, sigma) { const { w, h, n, x } = img, a = new Float64Array(n), c = new Float64Array(n), cap = new Float32Array(n).fill(1);
    for (let i = 0; i < n; i++) if (m[i] > .8) { c[i] = 1; a[i] = YP[0] * x[3 * i] + YP[1] * x[3 * i + 1] + YP[2] * x[3 * i + 2]; }
    const sa = gblur(a, w, h, sigma), sc = gblur(c, w, h, sigma);
    for (let i = 0; i < n; i++) { if (m[i] <= 0 || sc[i] < 1e-3) continue; const Yl = sa[i] / sc[i], Y = YP[0] * x[3 * i] + YP[1] * x[3 * i + 1] + YP[2] * x[3 * i + 2]; if (Y > Yl) cap[i] = Math.max(Yl / Y, 0); }
    return cap; }
  function applyCapped(y, m, op, cap) { const n = m.length, ed = editor(op), o = [0, 0, 0];
    for (let i = 0; i < n; i++) { const w = m[i]; if (w <= 0) continue; const c = cap[i], x0 = y[3 * i] * c, x1 = y[3 * i + 1] * c, x2 = y[3 * i + 2] * c; ed(x0, x1, x2, o);
      y[3 * i] += w * (o[0] - x0); y[3 * i + 1] += w * (o[1] - x1); y[3 * i + 2] += w * (o[2] - x2); } }
  function applyPoint(y, m, op, mix) {
    const n = m.length, ed = editor(op), o = [0, 0, 0], f = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const w = m[i], g = mix ? mix.gate[i] : 0; if (w <= 0 && g <= 0) continue;
      const x0 = y[3 * i], x1 = y[3 * i + 1], x2 = y[3 * i + 2];
      ed(x0, x1, x2, o);
      let d0 = w * (o[0] - x0), d1 = w * (o[1] - x1), d2 = w * (o[2] - x2);
      if (g > 0) {
        const F = mix.F, a = mix.a[i], F0 = F[3 * i], F1 = F[3 * i + 1], F2 = F[3 * i + 2]; ed(F0, F1, F2, f);
        d0 += g * (a * (f[0] - F0) - d0); d1 += g * (a * (f[1] - F1) - d1); d2 += g * (a * (f[2] - F2) - d2);
      }
      let y0 = x0 + d0, y1 = x1 + d1, y2 = x2 + d2;
      if (BLEND && g <= 0 && w < 1) { // v35: luminance is blended in stops (x * G^w), colour stays a linear mix, so a strong lift
        // does not pile up in the mask's outer tail (linear: half the visible change already at m = 1/(sqrt(G)+1))
        const Yx = YP[0] * x0 + YP[1] * x1 + YP[2] * x2, Yo = YP[0] * o[0] + YP[1] * o[1] + YP[2] * o[2], Yl = YP[0] * y0 + YP[1] * y1 + YP[2] * y2;
        if (Yx > 1e-6 && Yo > 1e-6 && Yl > 1e-6) { const k = Yx * Math.pow(Yo / Yx, w) / Yl; y0 *= k; y1 *= k; y2 *= k; } }
      y[3 * i] = y0; y[3 * i + 1] = y1; y[3 * i + 2] = y2;
    }
  }
  let BLEND = 0; function setBlend(v) { BLEND = v; }
  // v38: an edit-independent mask (usable as a real mask): valleys of m filled by reconstruction-by-erosion up to the hue gate hw,
  // then guided. No dependence on the edit; the stop-domain blend then makes its strength scale with the edit.
  function fillMask(img, m, hw, k, maxIt, cap) {
    const n = img.n, w = img.w, h = img.h; k = k || 9; maxIt = maxIt || 300; let r = new Float64Array(n).fill(1);
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) if (!yy || !xx || yy === h - 1 || xx === w - 1) r[yy * w + xx] = m[yy * w + xx];
    for (let it = 0; it < maxIt; it++) { const e = runExt(r, w, h, k, false); let ch = 0; for (let i = 0; i < n; i++) { const v = Math.max(m[i], e[i]); if (v < r[i] - 1e-4) { r[i] = v; ch = 1; } } if (!ch) break; }
    const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = Math.max(m[i], Math.min(r[i], hw ? hw[i] : 0));
    const g = guided(img, out); for (let i = 0; i < n; i++) g[i] = Math.min(1, Math.max(0, cap ? Math.min(g[i], Math.max(m[i], hw[i])) : g[i])); return g;
  }
  // v37: the edge refinement turned into a mask. meff = stops applied by the refinement / stops of this edit at m = 1;
  // inner valleys (pixels darker in meff than the ring around them, where the refinement stopped and the plain mask took over)
  // are filled by reconstruction-by-erosion, but only as far as the hue gate hw (same colour as the pick) allows;
  // the result is guided-smoothed and applied once with the stop-domain blend.
  function edgeMask(img, x, yE, op, m, hw) {
    const n = img.n, w = img.w, h = img.h, full = Float32Array.from(x); applyPoint(full, new Float32Array(n).fill(1), op);
    const Y = (a, i) => Math.max(YP[0] * a[3 * i] + YP[1] * a[3 * i + 1] + YP[2] * a[3 * i + 2], 1e-6), me = new Float64Array(n);
    for (let i = 0; i < n; i++) { const yi = Y(x, i), sf = Math.log2(Y(full, i) / yi); me[i] = Math.abs(sf) < .05 ? m[i] : Math.min(1, Math.max(0, Math.log2(Y(yE, i) / yi) / sf)); }
    let r = new Float64Array(n).fill(1); for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) if (!yy || !xx || yy === h - 1 || xx === w - 1) r[yy * w + xx] = me[yy * w + xx];
    for (let it = 0; it < 400; it++) { const e = runExt(r, w, h, 5, false); let ch = 0; for (let i = 0; i < n; i++) { const v = Math.max(me[i], e[i]); if (v < r[i] - 1e-4) { r[i] = v; ch = 1; } } if (!ch) break; }
    const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = Math.max(me[i], Math.min(r[i], hw ? hw[i] : 0));
    const g = guided(img, out); for (let i = 0; i < n; i++) g[i] = Math.min(1, Math.max(0, g[i]));
    return { m: g, me };
  }
  // Mixed-boundary layer (R67 'endpoints' idea): local foreground F and background B colours from the confident
  // inside (m>.72) and outside (m<.18) of the range, a = position of x on the B->F segment, gate = trust in that model.
  let FAST = 0; function setFast(v) { FAST = v; }
  function down(src, w, h, F) { const w2 = Math.ceil(w / F), h2 = Math.ceil(h / F), o = new Float64Array(w2 * h2), c = new Float64Array(w2 * h2);
    for (let y = 0; y < h; y++) { const r = ((y / F) | 0) * w2; for (let x = 0; x < w; x++) { const k = r + ((x / F) | 0); o[k] += src[y * w + x]; c[k]++; } }
    for (let k = 0; k < o.length; k++) o[k] /= c[k]; return o; }
  function up(src, w2, h2, w, h, F) { const o = new Float64Array(w * h);
    for (let y = 0; y < h; y++) { const fy = Math.min(Math.max((y + .5) / F - .5, 0), h2 - 1), y0 = Math.min(Math.floor(fy), Math.max(h2 - 2, 0)), ty = fy - y0, y1 = Math.min(y0 + 1, h2 - 1);
      for (let x = 0; x < w; x++) { const fx = Math.min(Math.max((x + .5) / F - .5, 0), w2 - 1), x0 = Math.min(Math.floor(fx), Math.max(w2 - 2, 0)), tx = fx - x0, x1 = Math.min(x0 + 1, w2 - 1);
        o[y * w + x] = (1 - ty) * ((1 - tx) * src[y0 * w2 + x0] + tx * src[y0 * w2 + x1]) + ty * ((1 - tx) * src[y1 * w2 + x0] + tx * src[y1 * w2 + x1]); } }
    return o; }
  // large-sigma blur on a 1/F grid (FAST only): the field is low-pass anyway
  function gblurL(src, w, h, sigma) { if (!FAST || sigma < 12) return gblur(src, w, h, sigma); const F = FAST, w2 = Math.ceil(w / F), h2 = Math.ceil(h / F);
    return up(gblur(down(src, w, h, F), w2, h2, sigma / F), w2, h2, w, h, F); }
  function gblur(src, w, h, sigma) { const k = Math.max(3, 2 * Math.round(Math.sqrt(sigma * sigma + 1) * .5) + 1); return box(box(box(src, w, h, k), w, h, k), w, h, k); }
  function mixing(img, m, sigma) {
    sigma = sigma || 12; const { w, h, n, x } = img, wF = new Float64Array(n), wB = new Float64Array(n);
    for (let i = 0; i < n; i++) { wF[i] = smooth((m[i] - .72) / .23); wB[i] = smooth((.18 - m[i]) / .15); }
    const field = (wt) => {
      const den = gblur(wt, w, h, sigma), den3 = gblur(wt, w, h, 3 * sigma), out = new Float32Array(n * 3);
      for (let c = 0; c < 3; c++) {
        const v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = x[3 * i + c] * wt[i];
        const a = gblur(v, w, h, sigma), a3 = gblur(v, w, h, 3 * sigma);
        for (let i = 0; i < n; i++) { const fb = a3[i] / (den3[i] + 1e-9); out[3 * i + c] = (a[i] + .002 * fb) / (den[i] + .002); }
      }
      return { f: out, den, den3 };
    };
    const Fr = field(wF), Br = field(wB), F = Fr.f, B = Br.f, A = new Float32Array(n), gate = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const d0 = F[3 * i] - B[3 * i], d1 = F[3 * i + 1] - B[3 * i + 1], d2 = F[3 * i + 2] - B[3 * i + 2];
      const e0 = x[3 * i] - B[3 * i], e1 = x[3 * i + 1] - B[3 * i + 1], e2 = x[3 * i + 2] - B[3 * i + 2];
      const dd = d0 * d0 + d1 * d1 + d2 * d2, a = Math.min(1, Math.max(0, (e0 * d0 + e1 * d1 + e2 * d2) / (dd + 1e-8)));
      const r0 = e0 - a * d0, r1 = e1 - a * d1, r2 = e2 - a * d2, res = Math.sqrt(r0 * r0 + r1 * r1 + r2 * r2), sep = Math.sqrt(dd);
      const scale = .5 * (Math.abs(F[3 * i + 1]) + Math.abs(B[3 * i + 1])) + .05;  // residual and separation relative to the local level
      const conf = Math.exp(-.5 * (res / (.035 * scale / .18 + .15 * sep)) ** 2) * smooth(sep / (.12 * scale / .18))
        * smooth(Fr.den3[i] / .02) * smooth(Br.den3[i] / .02);
      A[i] = a; gate[i] = conf * smooth((1 - m[i]) / .15) * smooth(a / .06);
    }
    // light smoothing so that grain in the background does not turn into speckles
    const As = gblur(A, w, h, 2.5), Gs = gblur(gate, w, h, 2.5);
    for (let i = 0; i < n; i++) { A[i] = As[i]; gate[i] = Gs[i]; }
    return { F, a: A, gate };
  }

  // ---------- R89 edge refinement of the edit (port of research/color_range/history/r89/candidates.py wgf / wgf_mix)
  // 1-D running min/max (van Herk / Gil-Werman) with scipy 'reflect' borders, separable 2-D.
  function runExt(src, w, h, k, isMax) { // van Herk / Gil-Werman running max/min, reflect border; vertical pass row-wise
    const r = k >> 1, out = new Float64Array(w * h), tmp = new Float64Array(w * h), sg = isMax ? 1 : -1;
    const line = (len) => { const N = len + 2 * r, ref = new Int32Array(N); for (let i = 0; i < N; i++) { let j = i - r; while (j < 0 || j >= len) j = j < 0 ? -j - 1 : 2 * len - j - 1; ref[i] = j; } return ref; };
    { const ref = line(w), N = w + 2 * r, pad = new Float64Array(N), g = new Float64Array(N), hh = new Float64Array(N);
      for (let y = 0; y < h; y++) { const o = y * w;
        for (let i = 0; i < N; i++) pad[i] = sg * src[o + ref[i]];
        for (let i = 0; i < N; i++) g[i] = (i % k === 0) ? pad[i] : (g[i - 1] > pad[i] ? g[i - 1] : pad[i]);
        for (let i = N - 1; i >= 0; i--) hh[i] = (i === N - 1 || (i + 1) % k === 0) ? pad[i] : (hh[i + 1] > pad[i] ? hh[i + 1] : pad[i]);
        for (let i = 0; i < w; i++) { const a = hh[i], c = g[Math.min(i + k - 1, N - 1)]; tmp[o + i] = sg * (a > c ? a : c); } } }
    { const ref = line(h), N = h + 2 * r, G = new Float64Array(N * w), H = new Float64Array(N * w);
      for (let i = 0; i < N; i++) { const so = ref[i] * w, go = i * w;
        if (i % k === 0) for (let x = 0; x < w; x++) G[go + x] = sg * tmp[so + x];
        else for (let x = 0; x < w; x++) { const v = sg * tmp[so + x], q = G[go - w + x]; G[go + x] = q > v ? q : v; } }
      for (let i = N - 1; i >= 0; i--) { const so = ref[i] * w, go = i * w;
        if (i === N - 1 || (i + 1) % k === 0) for (let x = 0; x < w; x++) H[go + x] = sg * tmp[so + x];
        else for (let x = 0; x < w; x++) { const v = sg * tmp[so + x], q = H[go + w + x]; H[go + x] = q > v ? q : v; } }
      for (let y = 0; y < h; y++) { const go = y * w, co = Math.min(y + k - 1, N - 1) * w, o = y * w; for (let x = 0; x < w; x++) { const a = H[go + x], c = G[co + x]; out[o + x] = sg * (a > c ? a : c); } } }
    return out;
  }
  // Purity-weighted guided filter of the edit delta D = m(T(x)-x): only local light/dark extremes vote in the
  // affine fit (linear RGB guide normalised by the local level), so a mixed edge gets the edit of the colour line.
  function wgfDelta(x, Df, m, w, h, r, raw) {
    const n = w * h, eps = 4e-3, K = 2 * r + 1, B = (z) => box(z, w, h, K);
    const Yl = new Float64Array(n); for (let i = 0; i < n; i++) Yl[i] = YP[0] * x[3 * i] + YP[1] * x[3 * i + 1] + YP[2] * x[3 * i + 2];
    const mu = box(Yl, w, h, 4 * r + 1); for (let i = 0; i < n; i++) mu[i] = Math.max(mu[i], 1e-3);
    const G = [0, 1, 2].map(c => { const g = new Float64Array(n); for (let i = 0; i < n; i++) g[i] = x[3 * i + c] / mu[i]; return g; });
    const P = [0, 1, 2].map(c => { const p = new Float64Array(n); for (let i = 0; i < n; i++) p[i] = m[i] * Df[3 * i + c] / (raw ? 1 : mu[i]); return p; });
    const pl = new Float64Array(n); for (let i = 0; i < n; i++) pl[i] = YP[0] * G[0][i] + YP[1] * G[1][i] + YP[2] * G[2][i];
    const lo = B(runExt(pl, w, h, 4 * r + 1, false)), hi = B(runExt(pl, w, h, 4 * r + 1, true));
    const wt = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const rg = hi[i] - lo[i], fl = 1 - smooth((rg - .05) / .1), t = Math.min(1, Math.max(0, (pl[i] - lo[i]) / Math.max(rg, 1e-6)));
      wt[i] = (1 - fl) * Math.pow(Math.abs(2 * t - 1), 4) + fl + 1e-3;
    }
    const W = B(wt), bw = (z) => { const t = new Float64Array(n); for (let i = 0; i < n; i++) t[i] = wt[i] * z[i]; const b = B(t); for (let i = 0; i < n; i++) b[i] /= W[i]; return b; };
    const prod = (a, b) => { const p = new Float64Array(n); for (let i = 0; i < n; i++) p[i] = a[i] * b[i]; return p; };
    const mG = G.map(bw), pairs = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]], Vb = pairs.map(([a, b]) => bw(prod(G[a], G[b])));
    const Vi = new Float64Array(n * 6);
    for (let p = 0; p < n; p++) {
      const a = Vb[0][p] - mG[0][p] * mG[0][p] + eps, b = Vb[1][p] - mG[0][p] * mG[1][p], c = Vb[2][p] - mG[0][p] * mG[2][p],
        d = Vb[3][p] - mG[1][p] * mG[1][p] + eps, e = Vb[4][p] - mG[1][p] * mG[2][p], f = Vb[5][p] - mG[2][p] * mG[2][p] + eps;
      const A = d * f - e * e, Bc = c * e - b * f, Cc = b * e - c * d, det = a * A + b * Bc + c * Cc, o = 6 * p;
      Vi[o] = A / det; Vi[o + 1] = Bc / det; Vi[o + 2] = Cc / det; Vi[o + 3] = (a * f - c * c) / det; Vi[o + 4] = (b * c - a * e) / det; Vi[o + 5] = (a * d - b * b) / det;
    }
    const out = new Float32Array(n * 3);
    for (let k = 0; k < 3; k++) {
      const mp = bw(P[k]), cv = G.map(g => bw(prod(g, P[k])));
      const A0 = new Float64Array(n), A1 = new Float64Array(n), A2 = new Float64Array(n), Bk = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const o = 6 * i, c0 = cv[0][i] - mG[0][i] * mp[i], c1 = cv[1][i] - mG[1][i] * mp[i], c2 = cv[2][i] - mG[2][i] * mp[i];
        const a0 = Vi[o] * c0 + Vi[o + 1] * c1 + Vi[o + 2] * c2, a1 = Vi[o + 1] * c0 + Vi[o + 3] * c1 + Vi[o + 4] * c2, a2 = Vi[o + 2] * c0 + Vi[o + 4] * c1 + Vi[o + 5] * c2;
        A0[i] = a0; A1[i] = a1; A2[i] = a2; Bk[i] = mp[i] - (a0 * mG[0][i] + a1 * mG[1][i] + a2 * mG[2][i]);
      }
      const a0 = B(A0), a1 = B(A1), a2 = B(A2), bb = B(Bk);
      for (let i = 0; i < n; i++) {
        const v = (a0[i] * G[0][i] + a1[i] * G[1][i] + a2[i] * G[2][i] + bb[i]) * (raw ? 1 : mu[i]), df = Df[3 * i + k];
        out[3 * i + k] = Math.min(Math.max(v, Math.min(0, df)), Math.max(0, df));
      }
    }
    return out;
  }
  // mode 'strong' = R89 wgf32s, 'strongn' = R89b wgf32n (never weaker than the direct edit), 'safe' = R89 wgfmix32. y is edited in place; m is the range of this point.
  function applyPointEdge(y, m, op, img, mode, mix, px, t) {
    if (mode === 'olipisos' || mode === 'olipisos1') { const x = Float32Array.from(y); applyIsos(y, m, op, img, mode === 'olipisos' ? .4 : .1, mode === 'olipisos'); return applyOlip(y, x, m, op, img, .9); }
    if (mode === 'os') return applyOneSided(y, m, op, img, px, t || 0, .85);
    if (mode === 'rampisos') { const x = Float32Array.from(y); applyIsos(y, m, op, img, .4, true); return applyRamp(y, x, op, img, px, .10); }
    if (mode === 'isos') return applyIsos(y, m, op, img, .4, true);
    if (mode === 'isos1') return applyIsos(y, m, op, img, .1, false);
    if (mode === 'gain') { // hue/saturation: strong + keep-inside on the additive delta; lightness: the same fit on the log2 exposure gain
      if (hasC(op)) applyPointEdge(y, m, cOnly(op), img, 'strongn');
      if (hasL(op)) {
        const n = img.n, ed = editor(lOnly(op)), o = [0, 0, 0], lg = new Float32Array(3 * n), x = Float32Array.from(y);
        for (let i = 0; i < n; i++) { ed(x[3 * i], x[3 * i + 1], x[3 * i + 2], o);
          const Y0 = YP[0] * x[3 * i] + YP[1] * x[3 * i + 1] + YP[2] * x[3 * i + 2], Y1 = YP[0] * o[0] + YP[1] * o[1] + YP[2] * o[2];
          lg[3 * i] = lg[3 * i + 1] = lg[3 * i + 2] = Math.log2(Math.max(Y1, 1e-9) / Math.max(Y0, 1e-9)); }
        const Dp = wgfDelta(x, lg, m, img.w, img.h, sr(32), true);
        for (let i = 0; i < n; i++) { const g = lg[3 * i], d = m[i] * g, s = g >= 0 ? Math.max(Dp[3 * i], d) : Math.min(Dp[3 * i], d), f = Math.pow(2, s);
          y[3 * i] = x[3 * i] * f; y[3 * i + 1] = x[3 * i + 1] * f; y[3 * i + 2] = x[3 * i + 2] * f; }
      }
      return;
    }
    const { w, h, n } = img, ed = editor(op), o = [0, 0, 0], Df = new Float32Array(n * 3), x = Float32Array.from(y);
    for (let i = 0; i < n; i++) { ed(x[3 * i], x[3 * i + 1], x[3 * i + 2], o); Df[3 * i] = o[0] - x[3 * i]; Df[3 * i + 1] = o[1] - x[3 * i + 1]; Df[3 * i + 2] = o[2] - x[3 * i + 2]; }
    const Dp = wgfDelta(x, Df, m, w, h, sr(32));
    let q = null;
    if (mode === 'safe') {
      const mx = mix || mixing(img, m, 12), qq = new Float64Array(n);
      for (let i = 0; i < n; i++) { const a = mx.a[i], den = Math.max(smooth(a / .06) * smooth((1 - m[i]) / .15), 1e-6); qq[i] = smooth(a / .25) * Math.min(1, Math.max(0, mx.gate[i] / den)); }
      q = gblur(qq, w, h, 2.5); for (let i = 0; i < n; i++) if (m[i] > .5) q[i] = 1;
    }
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
      const j = 3 * i + c, df = Df[j], D = m[i] * df; let d = Dp[j];
      if (q || mode === 'strongn') { const s = df > 0 ? 1 : df < 0 ? -1 : 0; d = s * Math.max(s * d, s * D); if (q) d = D + q[i] * (d - D); }
      y[j] = x[j] + d;
    }
  }

  // R89d 'isos': inside the range = current edit; the edge gets only the tone-order deficit (edited edge darker than
  // edited in-range pixels whose input was >= .4 stop darker), as a smooth stops field capped by a 49px closing of the
  // edited luminance and by the strong+keep-inside lift. Port of research/color_range/history/r89/edge_order.py isos().
  // v33: gate (optional per-pixel 0..1) limits the lift; ISOG > 0 gates by smooth(m / ISOG) (v34: .02 keeps the blurred tail m .02-.1 lifted as before) so pixels wholly outside the range
  // (ground beside the leaf) are not pushed up to stay brighter than the lifted edge.
  let ISOG = .02; function setIsoGate(v) { ISOG = v; }
  function applyIsos(y, m, op, img, delta, cap) {
    const x = Float32Array.from(y), yc = Float32Array.from(x); applyPoint(yc, m, op);
    const yn = cap ? Float32Array.from(x) : null; if (cap) applyPointEdge(yn, m, op, img, 'strongn');
    const gate = ISOG > 0 ? Float32Array.from(gblur(Float64Array.from(m, v => smooth(v / ISOG)), img.w, img.h, 2 * SC)) : null;
    isosCore(y, x, yc, m, img, delta, yn, gate);
  }
  // Tone-order deficit lift (R89d). x = input, yc = edited, m = range; yn (optional) = cap from wgf32n. Writes y.
  function isosCore(y, x, yc, m, img, delta, yn, gate) {
    const { w, h, n } = img, cap = !!yn, Yof = (a, i) => YP[0] * a[3 * i] + YP[1] * a[3 * i + 1] + YP[2] * a[3 * i + 2];
    const li = new Float64Array(n), lc = new Float64Array(n), lw = new Float64Array(n), Yc = new Float64Array(n);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const Yi = Math.max(Yof(x, i), 1e-6); Yc[i] = Math.max(Yof(yc, i), 1e-6); li[i] = Math.log2(Yi); lc[i] = Math.log2(Yc[i]);
      lw[i] = cap ? Math.log2(Math.max(Yof(yn, i), 1e-6) / Yc[i]) : 99; if (m[i] > .01) { if (li[i] < lo) lo = li[i]; if (li[i] > hi) hi = li[i]; } }
    const g = new Float64Array(n);
    if (lo < hi) {
      const lis = gblur(li, w, h, 4 * SC), lcs = gblur(lc, w, h, 4 * SC), step = .25, soft = .15, sup0 = .06;
      const l0 = Math.floor(lo) - 1, K = Math.ceil((hi + 1 - l0) / step) + 1;
      const k0 = new Int32Array(n), u = new Float32Array(n), num = new Float64Array(n), den = new Float64Array(n);
      for (let i = 0; i < n; i++) { const f = Math.min(Math.max((lis[i] - delta - l0) / step, 0), K - 1.001); k0[i] = Math.floor(f); u[i] = f - k0[i]; }
      // the level fields are low-pass (double box r=32), so they are built on a 1/4 grid and sampled bilinearly
      const F = SC >= .99 ? 2 : 1, w2 = Math.ceil(w / F), h2 = Math.ceil(h / F), n2 = w2 * h2, KB = odd(65 * SC / F), bx = (z) => box(box(z, w2, h2, KB), w2, h2, KB);
      const cell = new Int32Array(n), cnt = new Float64Array(n2), m2 = new Float64Array(n), wv = new Float64Array(n2), wy = new Float64Array(n2), Ns = [], Ds = [];
      for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) { const i = yy * w + xx, c = F > 1 ? ((yy / F) | 0) * w2 + ((xx / F) | 0) : i; cell[i] = c; cnt[c]++; m2[i] = m[i] * m[i]; }
      // sparse levels: a pixel's weight is ~0 below t = li - 1.8 and ~m^2 above t = li + 1.8 (|z| > 12); only the levels in between
      // need the sigmoid, the saturated part is a running sum (pixels sorted by the level where they saturate)
      const ZC = 12, idx = [], kS = new Int32Array(n), cntK = new Int32Array(K + 1), cumW = new Float64Array(n2), cumY = new Float64Array(n2);
      for (let i = 0; i < n; i++) { if (m2[i] < 1e-8) { kS[i] = K; continue; } kS[i] = Math.min(K, Math.max(0, Math.floor((li[i] + ZC * soft - l0) / step) + 1)); cntK[kS[i]]++; idx.push(i); }
      const st = new Int32Array(K + 2); for (let k = 0; k <= K; k++) st[k + 1] = st[k] + cntK[k]; const ord = new Int32Array(st[K + 1]), fillp = st.slice();
      for (const i of idx) ord[fillp[kS[i]]++] = i;
      // per pixel 1/(1+exp((L-t)/soft)) = 1/(1+EL*Et): EL per pixel, Et per level, so no exp in the level loop.
      // Pixels are bucketed by kS; at level k only buckets k+1..k+WB can be unsaturated and above t - ZC*soft.
      const na = ord.length, lact = new Float64Array(na), EL = new Float64Array(na), Ma = new Float64Array(na), Yv = new Float64Array(na), Ca = new Int32Array(na), WB = Math.ceil(2 * ZC * soft / step) + 2;
      for (let p = 0; p < na; p++) { const i = ord[p]; lact[p] = li[i]; EL[p] = Math.exp(Math.min((li[i] - l0) / soft, 700)); Ma[p] = m2[i]; Yv[p] = Yc[i]; Ca[p] = cell[i]; }
      for (let k = 0; k < K; k++) {
        const t = l0 + k * step; for (let p = st[k]; p < st[k + 1]; p++) { const i = ord[p], c = cell[i], mm = m2[i]; cumW[c] += mm; cumY[c] += mm * Yc[i]; }
        wv.set(cumW); wy.set(cumY);
        const tlo = t - ZC * soft;
        const Et = Math.exp(-(t - l0) / soft);
        for (let p = st[k + 1], pe = st[Math.min(K, k + WB) + 1]; p < pe; p++) { if (lact[p] < tlo) continue;
          const r = Ma[p] / (1 + EL[p] * Et), c = Ca[p]; wv[c] += r; wy[c] += r * Yv[p]; }
        for (let c = 0; c < n2; c++) { wv[c] /= cnt[c]; wy[c] /= cnt[c]; }
        Ns.push(bx(wy)); Ds.push(bx(wv));
      }
      for (let yy = 0; yy < h; yy++) {
        const fy = Math.min(Math.max((yy + .5) / F - .5, 0), h2 - 1), y0 = Math.min(Math.floor(fy), h2 - 2 < 0 ? 0 : h2 - 2), ty = fy - y0, y1 = Math.min(y0 + 1, h2 - 1);
        for (let xx = 0; xx < w; xx++) {
          const fx = Math.min(Math.max((xx + .5) / F - .5, 0), w2 - 1), x0 = Math.min(Math.floor(fx), w2 - 2 < 0 ? 0 : w2 - 2), tx = fx - x0, x1 = Math.min(x0 + 1, w2 - 1);
          const i = yy * w + xx, a00 = y0 * w2 + x0, a01 = y0 * w2 + x1, a10 = y1 * w2 + x0, a11 = y1 * w2 + x1, c00 = (1 - tx) * (1 - ty), c01 = tx * (1 - ty), c10 = (1 - tx) * ty, c11 = tx * ty;
          const sm = (Z) => c00 * Z[a00] + c01 * Z[a01] + c10 * Z[a10] + c11 * Z[a11], k = k0[i], uu = u[i];
          num[i] = (1 - uu) * sm(Ns[k]) + uu * sm(Ns[k + 1]); den[i] = (1 - uu) * sm(Ds[k]) + uu * sm(Ds[k + 1]);
        }
      }
      const clo = box(runExt(runExt(lcs, w, h, odd(49 * SC), true), w, h, odd(49 * SC), false), w, h, odd(5 * SC)), gw = cap ? gblur(lw, w, h, 4 * SC) : lw;
      for (let i = 0; i < n; i++) {
        const lfl = Math.log2(Math.max(num[i] / Math.max(den[i], 1e-9), 1e-6)), top = Math.min(lfl, clo[i]);
        g[i] = Math.min(smooth(den[i] / sup0) * Math.max(top - lcs[i], 0), Math.max(gw[i], 0));
      }
    }
    const gs = gblur(g, w, h, 2 * SC);
    for (let i = 0; i < n; i++) { const f = Math.pow(2, gs[i] * (gate ? gate[i] : 1)); y[3 * i] = yc[3 * i] * f; y[3 * i + 1] = yc[3 * i + 1] * f; y[3 * i + 2] = yc[3 * i + 2] * f; }
  }

  // ---------- R90c: bright side of the same object must not be overtaken by the lifted interior
  const lumP = (a, i) => Math.max(YP[0] * a[3 * i] + YP[1] * a[3 * i + 1] + YP[2] * a[3 * i + 2], 1e-6);
  // 'os085' (verification member): on the bright side of the seed the range ignores lightness; the lightness gain there
  // is slope-limited (k stops less per input stop above the bright end of the decided range). Hue/saturation use m.
  function applyOneSided(y, m, op, img, px, t, k) {
    const { n } = img, x = Float32Array.from(y);
    applyPoint(y, m, cOnly(op));
    if (!hasL(op)) return;
    const mo = guided(img, rawRange(img, px, t, true).m); for (let i = 0; i < n; i++) if (m[i] > mo[i]) mo[i] = m[i];
    const ed = editor(lOnly(op)), o = [0, 0, 0], sf = new Float32Array(n), l = new Float32Array(n), ins = [];
    for (let i = 0; i < n; i++) { ed(x[3 * i], x[3 * i + 1], x[3 * i + 2], o); const Y0 = lumP(x, i); l[i] = Math.log2(Y0);
      sf[i] = Math.log2(Math.max(YP[0] * o[0] + YP[1] * o[1] + YP[2] * o[2], 1e-6) / Y0); if (m[i] > .9) ins.push(l[i]); }
    let l0 = Infinity, S0 = 0;
    if (ins.length) { const srt = Float32Array.from(ins).sort(); l0 = srt[Math.min(srt.length - 1, Math.floor(.95 * srt.length))];
      let a = 0, c = 0; for (let i = 0; i < n; i++) if (m[i] > .9 && Math.abs(l[i] - l0) < .08) { a += sf[i]; c++; } S0 = c ? a / c : 0; }
    for (let i = 0; i < n; i++) {
      let s = sf[i]; if (S0 > 0 && s > 0) s = Math.min(s, Math.max(0, S0 - k * Math.max(l[i] - l0, 0)));
      const f = 1 + mo[i] * (Math.pow(2, s) - 1); y[3 * i] *= f; y[3 * i + 1] *= f; y[3 * i + 2] *= f;
    }
  }
  // 'ramp' (reframer B): pointwise in colour. A pixel brighter than the seed may not end below its own darker
  // 'ancestors' (same hue and C/L, luminance r*Y) after they get the edit with the membership they would have.
  function sameMaterial(img, px) {
    const s0 = seedOf(img, px), n = img.n, q = img.q, r = new Float32Array(n), ss = s0.C / Math.max(s0.L, 1e-3), lnk = Math.log(1.7);
    for (let i = 0; i < n; i++) { const C = img.C[i], zc = Math.log(Math.max(C / Math.max(q[3 * i], 1e-3), 1e-6) / ss) / lnk, zh = cdist(img.H[i], s0.h) / s0.hw;
      const v = Math.exp(-.5 * (zc * zc + zh * zh)) * smooth((C - .5 * NEUTRAL_C) / (.5 * NEUTRAL_C)); r[i] = v * smooth((v - .08) / .17); }
    return { s: guided(img, r), seed: s0 };
  }
  function applyRamp(y, x, op, img, px, kappa) {   // y: already edited base (current or isos), x: input
    if (!op.lLUT) return;
    const { n, q } = img, { s, seed } = sameMaterial(img, px), lut = op.lLUT, N = 48, rmin = .08, rs = [], r3 = [], rk = [];
    for (let j = 0; j < N; j++) { const r = rmin + (1 - rmin) * j / N; rs.push(r); r3.push(Math.cbrt(r)); rk.push(Math.pow(r, -kappa)); }
    for (let i = 0; i < n; i++) {
      const L = Math.max(q[3 * i], 1e-3); if (L <= seed.L || s[i] <= .01) continue;
      const Y = lumP(x, i); let P = 0;
      for (let j = 0; j < N; j++) { const La = L * r3[j]; if (La < seed.L) continue;
        const zl = (La - seed.L) / seed.sL, ma = s[i] * Math.exp(-.5 * LW * zl * zl), L2 = La <= 1 ? lookup(lut, La) : La * lookup(lut, 1), g = Math.pow(Math.max(L2, 0) / La, 3);
        const v = Y * rs[j] * (1 + ma * (g - 1)) * rk[j]; if (v > P) P = v; }
      const f = P / lumP(y, i); if (f > 1) { y[3 * i] *= f; y[3 * i + 1] *= f; y[3 * i + 2] *= f; }
    }
  }

  // 'olip' (R90c theory member): same-chromaticity pixels brighter than the local in-range mean get a slope-limited
  // lift: stops >= sref - kappa*(l - lref), capped by the full edit. y: edited base, x: input. Port of r90c_theory.olip.
  function applyOlip(y, x, m, op, img, kappa) {
    if (!hasL(op)) return;
    const { w, h, n, q } = img, beta = 2, sigma = 32 * SC, sc = .10, shh = 6, sup0 = .03, ed = editor(op), o = [0, 0, 0];
    const li = new Float64Array(n), sb = new Float64Array(n), sT = new Float64Array(n), W = new Float64Array(n), wl = new Float64Array(n), ws = new Float64Array(n), wa = new Float64Array(n), wb = new Float64Array(n), A = new Float64Array(n), B = new Float64Array(n);
    for (let i = 0; i < n; i++) { const Y = lumP(x, i); li[i] = Math.log2(Y); sb[i] = Math.log2(lumP(y, i) / Y);
      ed(x[3 * i], x[3 * i + 1], x[3 * i + 2], o); sT[i] = Math.log2(Math.max(YP[0] * o[0] + YP[1] * o[1] + YP[2] * o[2], 1e-6) / Y);
      const L = Math.max(q[3 * i], 1e-3); A[i] = q[3 * i + 1] / L; B[i] = q[3 * i + 2] / L;
      const ww = m[i] * m[i]; W[i] = ww; wl[i] = ww * li[i]; ws[i] = ww * sb[i]; wa[i] = ww * A[i]; wb[i] = ww * B[i]; }
    const den = gblurL(W, w, h, sigma), gl = gblurL(wl, w, h, sigma), gsb = gblurL(ws, w, h, sigma), ga = gblurL(wa, w, h, sigma), gb = gblurL(wb, w, h, sigma);
    const lis = gblur(li, w, h, 4 * SC), sbs = gblur(sb, w, h, 4 * SC), sTs = gblur(sT, w, h, 4 * SC), g = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const dn = Math.max(den[i], 1e-6), d = lis[i] - gl[i] / dn, fl = Math.min(gsb[i] / dn - kappa * Math.max(d, 0) - beta * Math.max(-d, 0), sTs[i]);
      const ar = ga[i] / dn, br = gb[i] / dn, dc = Math.log(Math.max(Math.hypot(A[i], B[i]), 1e-4) / Math.max(Math.hypot(ar, br), 1e-4)) / sc;
      const dh = ((((Math.atan2(B[i], A[i]) - Math.atan2(br, ar)) * 180 / Math.PI) + 540) % 360 - 180) / shh;
      g[i] = Math.exp(-.5 * (dc * dc + dh * dh)) * smooth(den[i] / sup0) * Math.max(fl - sbs[i], 0);
    }
    const gg = gblur(g, w, h, 2 * SC);
    for (let i = 0; i < n; i++) { const f = Math.pow(2, gg[i]); y[3 * i] *= f; y[3 * i + 1] *= f; y[3 * i + 2] *= f; }
  }
  // Research reference op (kept for the Python cross-check): hue/sat in ACM units, exposure-type lightness.
  function applyPointACM(y, m, op) {
    const n = m.length, t = op.hue * 30 * Math.PI / 180, ct = Math.cos(t), st = Math.sin(t), k = Math.exp(.55 * op.sat);
    const g = Math.pow(2, 1.6 * op.light), knee = .7, sh = v => v > knee ? knee + (1 - knee) * Math.tanh((v - knee) / (1 - knee)) : v;
    const o = [0, 0, 0], r = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const w = m[i]; if (w <= 0) continue;
      const x0 = y[3 * i], x1 = y[3 * i + 1], x2 = y[3 * i + 2];
      toLab(x0, x1, x2, o); const a = o[1], b = o[2]; fromLab(o[0], k * (a * ct - b * st), k * (a * st + b * ct), r);
      let t0 = r[0], t1 = r[1], t2 = r[2];
      if (op.light) { const Y0 = Math.max(YP[0] * t0 + YP[1] * t1 + YP[2] * t2, 1e-6); const s = (Y0 + sh(Y0 * g) - sh(Y0)) / Y0; t0 *= s; t1 *= s; t2 *= s; }
      y[3 * i] = x0 + w * (t0 - x0); y[3 * i + 1] = x1 + w * (t1 - x1); y[3 * i + 2] = x2 + w * (t2 - x2);
    }
  }
  function labOf(r, g, b) { const o = [0, 0, 0]; toLab(r, g, b, o); return o; }
  function srgbOfLab(L, a, b) { const p = [0, 0, 0]; fromLab(L, a, b, p); const rgba = new Uint8ClampedArray(4); display(Float32Array.from(p), rgba); return [rgba[0], rgba[1], rgba[2]]; }

  // ProPhoto -> linear sRGB -> R67 radial -> sRGB 8-bit, into RGBA.
  function display(y, rgba) {
    const n = y.length / 3, d = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const p0 = y[3 * i], p1 = y[3 * i + 1], p2 = y[3 * i + 2];
      const s0 = P2S[0][0] * p0 + P2S[0][1] * p1 + P2S[0][2] * p2, s1 = P2S[1][0] * p0 + P2S[1][1] * p1 + P2S[1][2] * p2, s2 = P2S[2][0] * p0 + P2S[2][1] * p1 + P2S[2][2] * p2;
      const Y = WS[0] * s0 + WS[1] * s1 + WS[2] * s2; let o0, o1, o2;
      if (Y >= 1) o0 = o1 = o2 = 1; else if (Y <= 0) o0 = o1 = o2 = 0;
      else {
        d[0] = s0 - Y; d[1] = s1 - Y; d[2] = s2 - Y;
        const lo = Math.max(Y, 1e-30), hi = Math.max(1 - Y, 1e-30);
        const rr = Math.max(Math.max(-d[0], -d[1], -d[2]) / lo, Math.max(d[0], d[1], d[2]) / hi);
        const sc = rr > 0 ? Math.min(rr, 1) / rr : 1;
        o0 = Y + sc * d[0]; o1 = Y + sc * d[1]; o2 = Y + sc * d[2];
      }
      const enc = v => { v = v <= .0031308 ? 12.92 * v : 1.055 * Math.pow(Math.max(v, 0), 1 / 2.4) - .055; return Math.round(Math.min(Math.max(v, 0), 1) * 255); };
      rgba[4 * i] = enc(o0); rgba[4 * i + 1] = enc(o1); rgba[4 * i + 2] = enc(o2); rgba[4 * i + 3] = 255;
    }
    return rgba;
  }

  // Where two anchors' ranges meet (lantern _DSF6470: blue fringe against an almost neutral wall), each range covers the shared edge
  // only partly and the partial edits leave a dark band. There the chosen result is blended toward the same anchors done with the
  // strong version + keep inside (wgf32n), whose colour-guided refit carries each edit to same-coloured pixels. pts: [{m}].
  // ---------- colour tool applied to the whole image (12/4: hue window x low-chroma gate instead of the eyedropper range)
  // pts: [{h0, dh, cLUT, W}] (W = half width of the hue window in degrees); pairHL: hue-shift table (3601) from pairLUT or null;
  // gate on chroma smooth((C-.005)/.025); optional mask narrows it. Window = raised cosine, widened to 1.6|dh| so hue order is kept.
  function colorTool(y, img, cfg) {
    const pts = cfg.pts.filter(p => p.dh || p.cLUT || p.lLUT), PH = cfg.pairHL; if (!pts.length && !PH) return;
    const N = 3600, wt = pts.map(p => { const W = Math.max(p.W, 1.6 * Math.abs(p.dh), 1), t = new Float32Array(N + 1);
      for (let i = 0; i <= N; i++) { const d = Math.abs(((i / 10 - p.h0 + 540) % 360) - 180); t[i] = d < W ? .5 * (1 + Math.cos(Math.PI * d / W)) : 0; } return t; });
    const sh = new Float32Array(N + 1), K = pts.length;
    for (let i = 0; i <= N; i++) { let s = 0; for (let k = 0; k < K; k++) s += wt[k][i]; const nz = Math.max(1, s); let d = PH ? PH[i] : 0;
      for (let k = 0; k < K; k++) { wt[k][i] /= nz; d += wt[k][i] * pts[k].dh; } sh[i] = d; }
    const n = img.n, q = [0, 0, 0], r = [0, 0, 0], M = cfg.mask;
    // 12/8 v28: the lightness part uses a spatially smoothed weight (colour-guided filter of hue window x chroma gate x mask).
    // Per-pixel weights made grey/brown speckles and their coloured neighbours get very different lifts, flipping their order.
    const LW = pts.map(p => { if (!p.lLUT) return null; const c = pts.indexOf(p), wm = new Float32Array(n), xi = img.x;
      for (let i = 0; i < n; i++) { const mm = M ? M[i] : 1; if (mm <= 0) continue; const C = img.C[i]; if (C < .005) continue;
        const f = img.H[i] * 10, j = Math.min(Math.floor(f), N - 1), tt = f - j; wm[i] = mm * smooth((C - .005) / .025) * (wt[c][j] + tt * (wt[c][j + 1] - wt[c][j])); }
      return guided(img, wm); });
    for (let i = 0; i < n; i++) {
      const mm = M ? M[i] : 1; if (mm <= 0) continue;
      toLab(y[3 * i], y[3 * i + 1], y[3 * i + 2], q); const C = Math.hypot(q[1], q[2]); if (C < .005 && !LW.some(a => a && a[i] > 0)) continue;
      const g = mm * smooth((C - .005) / .025), h = ((Math.atan2(q[2], q[1]) * 180 / Math.PI) + 360) % 360, f = h * 10, j = Math.min(Math.floor(f), N - 1), tt = f - j;
      let k = 1, gl = 1; if (K) { const u = C / cmaxAt(h, q[0]); for (let c = 0; c < K; c++) { const L = pts[c].cLUT, LL = pts[c].lLUT; if (!L && !LL) continue; const w = wt[c][j] + tt * (wt[c][j + 1] - wt[c][j]); if (w <= 0) continue;
        if (L) { let kc = u <= 1 ? lookup(L, u) / u : lookup(L, 1); if (!(kc >= 0)) kc = 0; k += w * (kc - 1); }
        } }
      for (let c = 0; c < K; c++) { const LL = pts[c].lLUT; if (!LL || q[0] <= 1e-4) continue; const ws = LW[c][i]; if (ws <= 0) continue;
        const L0 = q[0], L2 = L0 <= 1 ? lookup(LL, L0) : L0 * lookup(LL, 1), qq = Math.max(L2, 0) / L0; gl += ws * (qq * qq * qq - 1); }
      const hn = (h + g * (sh[j] + tt * (sh[j + 1] - sh[j]))) * Math.PI / 180, Cn = C * (1 + g * (k - 1));
      fromLab(q[0], Cn * Math.cos(hn), Cn * Math.sin(hn), r); const gg = gl; y[3 * i] = r[0] * gg; y[3 * i + 1] = r[1] * gg; y[3 * i + 2] = r[2] * gg;
    }
  }
  let PGS = 32, PGT = .003; function setPG(a, b) { PGS = a; PGT = b; }
  function pairGate(pts, img) {
    const { w, h, n } = img, K = pts.length, g = new Float32Array(n); if (K < 2) return g;
    const supp = pts.map(p => gblurL(Float64Array.from(p.m), w, h, PGS * SC));
    for (let i = 0; i < n; i++) { let s1 = 0, s2 = 0; for (let k = 0; k < K; k++) { const v = supp[k][i]; if (v > s1) { s2 = s1; s1 = v; } else if (v > s2) s2 = v; } g[i] = smooth((s2 - PGT) / (3 * PGT)); }
    const gs = gblurL(Float64Array.from(g), w, h, PGS * SC / 2); for (let i = 0; i < n; i++) g[i] = gs[i];
    return g;
  }
  function blendPair(y, ys, g) { for (let i = 0; i < g.length; i++) { const t = g[i]; if (t <= 0) continue; for (let c = 0; c < 3; c++) { const j = 3 * i + c; y[j] += t * (ys[j] - y[j]); } } }
  // R91 desat_low: where an anchor's saturation curve lowers chroma, the weight of that lowering also reaches the less-saturated side of
  // the same colour (e.g. the faint outer part of a blue fringe). Pixels with C < seed C are judged as if their chroma were the seed's
  // (hue and lightness kept); greys under C ~ .01 stay untouched. Returns w = max(m, m' * smooth((C - .004) / .012)).
  function lowRange(img, px, t, m) {
    const s = seedOf(img, px), n = img.n, Cs = s.C, q2 = Float64Array.from(img.q), C2 = Float64Array.from(img.C);
    for (let i = 0; i < n; i++) { const C = img.C[i]; if (C < Cs && C > 1e-6) { const k = Cs / C; q2[3 * i + 1] *= k; q2[3 * i + 2] *= k; C2[i] = Cs; } }
    const r = rawRange(Object.assign({}, img, { q: q2, C: C2 }), px, t), mp = guided(img, r.m), w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = Math.max(m[i], mp[i] * smooth((img.C[i] - .004) / .012));
    return w;
  }
  const lowersChroma = lut => { if (!lut) return false; let s = 0; const N = lut.length - 1; for (let i = 0; i <= N; i++) s += lut[i] - i / N; return s / (N + 1) < -.005; };
    // 12/8 v27: edge keeps up with strong exposure. With a plain linear blend the half-selected edge (m≈.5) lags the inside by
  // .43 stop at +1 and .87 at +3; m' = 1-(1-m)^(1+.5|stops|) keeps the lag near .3 stop at any strength (yellow leaf).
  function follow(m, stops) { const k = 1 + .5 * Math.abs(stops); if (k === 1) return m; const o = new Float32Array(m.length); for (let i = 0; i < m.length; i++) o[i] = 1 - Math.pow(1 - m[i], k); return o; }
  const API = { fillMask, edgeMask, setBlend, setIsoGate, baseCap, applyCapped, follow, setKnee, soften, runExt, gblur, setAxis, colorTool, hasL, hasC, setFast, setScale: v => { SC = v; }, box, lowRange, lowersChroma, setPG, pairGate, blendPair, wgfDelta, editor, applyPointEdge, decode, prepare, rawRange, guided, range, applyPoint, mixing, applyPointACM, curveLUT, display, seedOf, labOf, srgbOfLab, SHADE, CMAX, cmaxAt, setGamut, pairLUT };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.SWEngine = API;
})(this);
