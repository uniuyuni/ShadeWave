"""R90c council, member 'verify': falsification tests of the R90b diagnosis (ring "2" of the yellow leaf).
usage (from the worktree): PYTHONPATH=. python -m research.color_range.history.r89.r90c_verify diag|fill [names]|head|leak|glassinv|isoleak|isogate
  diag : along the smoothed-m normal through every valley pixel of region 2, is the input monotone where the output is not
         (tone-order inversion)? plus alternative causes (guided filter, shoulder of T, display transform).
  fill : counterfactuals: full include (lseed3), slope-limited gain over the filled range (order kept by construction).
  head : headroom of the notch pixels (lift needed to keep order vs distance to white clip).
  leak : features of lseed3 leak pixels (glass, IMGP1322, IMGP2139) vs the yellow notch pixels + separability (AUC).
  isoleak : same for the wide-isos out-of-range lift.
CPU only. Writes crops to runs/r89/council/r90c/verify/."""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates, distance_transform_edt
from PIL import Image
from . import common as C, ring2_eval as R2, local_seed as LS, edge_order as EO
from research.color_range.history.r70 import range_methods as RM

VD = C.OUT / 'council/r90c/verify'
G = 2 ** 1.6
np.set_printoptions(linewidth=220, precision=3, suppress=True)
lum = lambda y: np.maximum(y @ C.YP, 1e-6)
Q = lambda v, qs=(.1, .5, .9): np.round(np.quantile(v, qs), 3) if len(v) else None


def crop(y, name, box=(180, 500, 440, 720), z=2):
    VD.mkdir(parents=True, exist_ok=True); y0, y1, x0, x1 = box
    Image.fromarray(C.display(y)[y0:y1, x0:x1]).resize(((x1 - x0) * z, (y1 - y0) * z), Image.LANCZOS).save(VD / f'{name}.jpg', quality=92)


_B = {}


def band():
    """Fixed pixel sets on 'yellow'. B = the dark band of the current result inside the flare notch (valley > .01, m < .6,
    input L > seed + .08, x 490-650, y 240-430); Z = the flare-lit leaf zone around it (box 2, leaf-like by lseed3 > .3,
    input L > seed + .05), used to see a band that moved and the blow-out."""
    if not _B:
        P = R2._prep(); x, m, q = P['x'], P['m'], P['q']; Ls = np.median(q[397:404, 785:792, 0]); L = q[..., 0]
        v = R2._valley(gf(C.L_of(C.apply_current(x, m)), 1.5)) - np.maximum(P['vi'], 0); X, Y = P['X'], P['Y']
        m3 = LS.lseed3(q, C.eyedropper('yellow'), m)
        _B.update(B=(v > .01) & (m < .6) & (L > Ls + .08) & (X >= 490) & (X < 650) & (Y >= 240) & (Y < 430), m3=m3,
                  Z=(X >= 460) & (X < 640) & (Y >= 230) & (Y < 470) & (m3 > .3) & (L > Ls + .05), dsat=_dsat(x))
    return _B


def _dsat(y):
    d = C.display(y).astype(np.float64) / 255; return (d.max(-1) - d.min(-1)) / np.maximum(d.max(-1), 1e-6)


def band_metrics(fn, name=None, verbose=True):
    """Band-only version of ring2 (ring2's valley_frac also counts the top-edge ring and background leaves, ~.04-.06)."""
    P = R2._prep(); b = band(); y = fn(P['x'], P['m']); L = C.L_of(y)
    v = R2._valley(gf(L, 1.5)) - np.maximum(P['vi'], 0); B, Z = b['B'], b['Z']; ds = _dsat(y)
    r = dict(band_frac=float((v[B] > .01).mean()), band_depth=float(np.maximum(v[B], 0).mean()), zone_frac=float((v[Z] > .01).mean()), zone_p99=float(np.quantile(v[Z], .99)),
             zone_L=float(L[Z].mean()), zone_L93=float((L[Z] > .93).mean()), zone_sat=float((ds[Z] / np.maximum(b['dsat'][Z], 1e-3)).mean()),
             zone_stops=float(np.log2(lum(y) / lum(P['x']))[Z].mean()))
    if name: crop(y, name)
    if verbose: print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    return r


def lines(P, sel, fields, K=40):
    """Sample each field along the smoothed-m normal (t>0 = towards higher m) through the selected pixels."""
    ys, xs = np.nonzero(sel); t = np.arange(-K, K + 1)[:, None]
    co = [ys[None] + t * P['ny'][ys, xs][None], xs[None] + t * P['nx'][ys, xs][None]]
    return [map_coordinates(f, co, order=1, mode='nearest') for f in fields]


def diag():
    P = R2._prep(); x, m, q = P['x'], P['m'], P['q']; s = P['sel']
    Li = gf(q[..., 0], 1.5); yc = C.apply_current(x, m); Lc = gf(C.L_of(yc), 1.5)
    v = R2._valley(Lc) - np.maximum(P['vi'], 0); val0 = s & (v > .01); val = band()['B']
    print('region-2 pixels', int(s.sum()), 'valley(>.01)', int(val0.sum()), 'frac', round(val0.sum() / s.sum(), 3), ' of which in the band B:', int(val.sum()),
          '=', round(val.sum() / val0.sum(), 3), ' (rest: top-edge ring / background leaves; ring2 floor', round((val0 & ~val).sum() / s.sum(), 3), ')')
    hue = np.degrees(np.arctan2(q[..., 2], q[..., 1])); Cq = np.hypot(q[..., 1], q[..., 2])
    print('valley px: m', Q(m[val]), 'L_in', Q(Li[val]), 'L_cur', Q(Lc[val]), 'hue', Q(hue[val]), 'chroma', Q(Cq[val]), 'depth', Q(v[val]))
    K = 40; li, lc, lm = lines(P, val, [Li, Lc, m], K); c = K
    ki = c + 1 + lc[c + 1:].argmax(0); ko = lc[:c].argmax(0); j = np.arange(li.shape[1])   # inner / outer output peaks
    din, dout = li[ki, j] - li[c, j], li[ko, j] - li[c, j]        # input L of the peaks minus input L of the valley pixel
    oin, oout = lc[ki, j] - lc[c, j], lc[ko, j] - lc[c, j]
    print('inner peak: dist', Q(ki - c), 'm', Q(lm[ki, j]), 'input dL vs valley', Q(din), 'output dL', Q(oin))
    print('outer peak: dist', Q(c - ko), 'm', Q(lm[ko, j]), 'input dL vs valley', Q(dout), 'output dL', Q(oout))
    inv_in, inv_out = (din < -.005) & (oin > .005), (dout < -.005) & (oout > .005)
    print('share of valley px where the brighter-in-output INNER peak was darker in the input (inversion):', round(inv_in.mean(), 3))
    print('share where the OUTER peak was darker in the input (inversion on the outer side too):', round(inv_out.mean(), 3))
    print('share where the outer peak was already brighter in the input (ramp continues up):', round((dout > .005).mean(), 3))
    print('share explained by an inversion on at least one side:', round((inv_in | inv_out).mean(), 3))
    print('input monotone through the band (inner peak darker, outer peak brighter in the input):', round(((din < -.005) & (dout > .005)).mean(), 3))
    # alternative causes --------------------------------------------------------------------------------------
    def vf(y, tag):
        r = band_metrics(lambda *_: y, verbose=False); print(f'  {tag:34s}', {k: round(v, 3) for k, v in r.items()})
    print('alternative causes (region 2, same metric as ring2):')
    vf(yc, 'current')
    m0 = RM.spot_full(q.astype(np.float32), C.eyedropper('yellow'), l_weight=.25).astype(np.float64)
    vf(C.apply_current(x, m0), 'raw m (no guided filter)')
    vf(C.apply_current(x, np.clip(gf(m, 6), 0, 1)), 'm + gaussian 6 px')
    Tn = lambda z: z * G
    vf(x + m[..., None] * (Tn(x) - x), 'no shoulder (plain gain)')
    m_nl = np.clip(C.guided_multi(q * np.array([1, 2, 2]), RM.spot_full(q.astype(np.float32), C.eyedropper('yellow'), l_weight=0.).astype(np.float64)[..., None], 8, 1e-3)[..., 0], 0, 1)
    ynl = C.apply_current(x, m_nl); vf(ynl, 'no L term (l_weight 0), full T'); n = np.s_[330:400, 540:610]
    print('    notch m', round(float(m_nl[n].mean()), 3), 'notch clip(Y>.95)', round(float((lum(ynl[n]) > .95).mean()), 3))
    # display transform: valley measured on the displayed 8-bit image, gamut scaling share
    def disp_L(y):
        d = C.display(y).astype(np.float64) / 255; lin = np.where(d <= .04045, d / 12.92, ((d + .055) / 1.055) ** 2.4)
        return gf(np.cbrt(lin @ C.WS), 1.5)       # cube-root display luminance (L-like)
    vd = R2._valley(disp_L(yc)) - np.maximum(R2._valley(disp_L(x)), 0)
    print(f'  display-space luminance valley      band_frac {np.mean(vd[val] > .01):.3f} band_depth {np.maximum(vd[val], 0).mean():.3f}')
    sr = yc @ C.P2S.T; Y = sr @ C.WS; d = sr - Y[..., None]
    rr = np.maximum((-d).max(-1) / np.maximum(Y, 1e-30), d.max(-1) / np.maximum(1 - Y, 1e-30))
    print('  gamut-scaled share (rr>1): valley px', round(float((rr[val] > 1).mean()), 3), 'region', round(float((rr[s] > 1).mean()), 3),
          ' chroma kept (median 1/rr where >1) valley', Q(1 / rr[val][rr[val] > 1], (.5,)))
    print('  Y>=.95 share after edit: valley px', round(float((lum(yc)[val] > .95).mean()), 3))
    # hue / chroma of the displayed image across the band (does the band read as a colour band?)
    do = C.display(yc).astype(np.float64) / 255; di = C.display(x).astype(np.float64) / 255
    sat = lambda z: (z.max(-1) - z.min(-1)) / np.maximum(z.max(-1), 1e-6)
    so, si, lcl, lil, lml = lines(P, val, [gf(sat(do), 1.5), gf(sat(di), 1.5), Lc, Li, m], K)
    print('  mean profile along the normal through the valley px (t=-32..32 step 8; t>0 inside):')
    for nm, a in [('m', lml), ('L_in', lil), ('L_cur', lcl), ('disp sat in', si), ('disp sat cur', so)]:
        print(f'    {nm:12s}', a[c - 32:c + 33:8].mean(1))
    crop(x, 'before'); crop(yc, 'current')


def fill_fns():
    """Counterfactuals for ring 2. All take (x, m)."""
    def prep(x):
        q = C.cc.prophoto_to_oklab(x.astype(np.float32)).astype(np.float64); key = [k for k in C.RAW if C.load(k).shape == x.shape and np.array_equal(C.load(k)[:4, :4], x[:4, :4])][0]
        return q, C.eyedropper(key)
    def full3(x, m):
        q, px = prep(x); return C.apply_current(x, LS.lseed3(q, px, m))
    def slope(k, rng='l3'):
        def f(x, m):
            q, px = prep(x); mm = LS.lseed3(q, px, m) if rng == 'l3' else m
            Y = lum(x); l = np.log2(Y); l0 = np.log2(np.median(lum(x[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4])))
            sfull = np.log2(lum(C.T(x)) / Y); s = np.minimum(sfull, np.clip(1.6 - k * np.maximum(l - l0, 0), 0, 1.6))
            return x * (1 + mm * (2 ** s - 1))[..., None]
        return f
    def hyb(k):
        # inside the decided range unchanged; only the part added by lseed3 gets the slope-limited gain
        def f(x, m):
            q, px = prep(x); m3 = LS.lseed3(q, px, m); Y = lum(x); l = np.log2(Y)
            l0 = np.log2(np.median(lum(x[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4])))
            s = np.minimum(np.log2(lum(C.T(x)) / Y), np.clip(1.6 - k * np.maximum(l - l0, 0), 0, 1.6))
            return C.apply_current(x, m) + (np.maximum(m3 - m, 0) * (2 ** s - 1))[..., None] * x
        return f
    def slopeq(k, qt=.95):
        # anchor the slope at the bright end of the decided range (quantile of input log-luminance over m>.9), so that
        # ordinary in-range pixels keep the full gain
        def f(x, m):
            q, px = prep(x); m3 = LS.lseed3(q, px, m); Y = lum(x); l = np.log2(Y); l0 = np.quantile(l[m > .9], qt)
            s = np.minimum(np.log2(lum(C.T(x)) / Y), np.clip(1.6 - k * np.maximum(l - l0, 0), 0, 1.6))
            return x * (1 + m3 * (2 ** s - 1))[..., None]
        return f
    def onesided(k, qt=.95):
        # separation test: drop the lightness term only on the BRIGHT side of the seed (raw range, then the same guided
        # filter), never below the decided m; slope-limited gain anchored at the bright end of the decided range
        def f(x, m, ret=False):
            q, px = prep(x); qf = q.astype(np.float32); Ls = np.median(q[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4, 0])
            r = np.where(q[..., 0] > Ls, RM.spot_full(qf, px, l_weight=0.), RM.spot_full(qf, px, l_weight=.25)).astype(np.float64)
            mo = np.maximum(m, np.clip(C.guided_multi(q * np.array([1, 2, 2]), r[..., None], 8, 1e-3)[..., 0], 0, 1))
            Y = lum(x); l = np.log2(Y); l0 = np.quantile(l[m > .9], qt)
            s = np.minimum(np.log2(lum(C.T(x)) / Y), np.clip(1.6 - k * np.maximum(l - l0, 0), 0, 1.6))
            y = x * (1 + mo * (2 ** s - 1))[..., None]; return (y, mo) if ret else y
        return f
    return dict(os085=onesided(.85), os10=onesided(1.), slopeq085=slopeq(.85), slopeq10=slopeq(1.), hyb08=hyb(.8), hyb10=hyb(1.), full3=full3, slope06=slope(.6), slope08=slope(.8), slope10=slope(1.), slope08_m=slope(.8, 'm'))


def fill(keys=None):
    from . import stops_eval as SE
    for name, fn in fill_fns().items():
        if keys and name not in keys: continue
        R2.ring2(fn, name); P = R2._prep(); y = fn(P['x'], P['m']); band_metrics(lambda *_: y, name)
        Y = lum(y); n = np.s_[330:400, 540:610]; Yi = lum(P['x'])
        print('   notch Y p50/p90', Q(Y[n], (.5, .9)), 'stops in notch', Q(np.log2(Y[n] / Yi[n]), (.1, .5, .9)), 'Y>.95 new in box', int(((Y > .95) & (Yi <= .95))[230:470, 460:640].sum()))
        SE.evaluate(fn); leakstat(fn)
        if name.startswith('os'):
            for k in C.RAW:
                x = C.load(k); m, _ = C.rng(x, C.eyedropper(k)); y, mo = fn(x, m, ret=True); print(f'   {k}: area m>.5 {np.mean(m > .5):.4f} -> {np.mean(mo > .5):.4f}')
                if k == 'glass': crop(y, 'glass_' + name, (150, 684, 560, 820), 1); crop(y, 'glassfull_' + name, (0, 684, 0, 1024), 1)


def head():
    P = R2._prep(); x, m, q = P['x'], P['m'], P['q']; Yi = lum(x); yc = C.apply_current(x, m); Yc = lum(yc); L = q[..., 0]
    m3 = LS.lseed3(q, C.eyedropper('yellow'), m); Ys, Xs = P['Y'], P['X']
    box = (Xs >= 460) & (Xs < 640) & (Ys >= 230) & (Ys < 470)
    Ls = np.median(q[397:404, 785:792, 0]); notch = box & (m < .6) & (m3 > .5) & (L > Ls + .08)
    print('notch px (box2, m<.6, lseed3>.5, L>seed+.08):', int(notch.sum()), ' m', Q(m[notch]), 'L_in', Q(L[notch]), 'Y_in', Q(Yi[notch]), 'Y_cur', Q(Yc[notch]))
    # target A: the edited interior they border = local mean / p90 of edited Y over in-range (m>.9) pixels within r px
    from scipy.ndimage import maximum_filter
    for r in (16, 32, 48):
        w = (m > .9).astype(float); mean_in = C.box(C.box(w * Yc, r), r) / np.maximum(C.box(C.box(w, r), r), 1e-9); ok = notch & (C.box(C.box(w, r), r) > .02)
        mx = maximum_filter(np.where(m > .9, Yc, 0), 2 * r + 1)
        for tn, tg in (('mean', mean_in), ('max', mx)):
            need = np.log2(np.maximum(tg, 1e-6) / Yc)[ok]; room = np.log2(.95 / Yc)[ok]
            print(f' r{r} target {tn}: covered {ok.sum() / notch.sum():.2f} need stops', Q(np.maximum(need, 0)), 'share need>0', round(float((need > 0).mean()), 3),
                  ' room to Y.95', Q(room), ' share with need>room (ill-posed px)', round(float((need > room).mean()), 3), ' target>input-own-Y share', round(float((tg[ok] > Yi[ok]).mean()), 3))
    full = np.log2(lum(C.T(x)) / Yi)
    print(' current stops in notch', Q(np.log2(Yc / Yi)[notch]), ' full-T stops (clipped by shoulder)', Q(full[notch]), ' full-T Y', Q(lum(C.T(x))[notch]))
    # strict order-preserving (slope-limited) solution along the input ramp: s(l) = 1.6 - k (l - l0)
    px = C.eyedropper('yellow'); l0 = np.log2(np.median(Yi[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4])); l = np.log2(Yi)
    print(' seed Y', round(2 ** l0, 3), ' edited seed Y', round(float(np.median(Yc[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4])), 3), ' notch input stops above seed', Q((l - l0)[notch]))
    core = box & (Yi > .85); print(' flare core in box (Y_in>.85): n', int(core.sum()), ' Y_in>=.95:', int((box & (Yi >= .95)).sum()), ' max ramp stops above seed', round(float((l - l0)[box & (m3 > .2)].max()), 2))
    for k in (.6, .7, .8, 1.):
        s = np.clip(1.6 - k * np.maximum(l - l0, 0), 0, 1.6); Yo = Yi * 2 ** s
        print(f'  slope k={k}: notch stops', Q(s[notch]), 'notch Y_out', Q(Yo[notch]), 'Y>.95 share', round(float((Yo[notch] > .95).mean()), 3), ' contrast left over the ramp (stops per input stop)', round(1 - k, 2))
    # implied slope of the CURRENT gain along the ramp: d(stops)/d(log2 Y_in) on leaf-like pixels of the box
    lk = box & (m3 > .5); s_cur = np.log2(Yc / Yi)[lk]; o = np.argsort(l[lk]); ll, ss = l[lk][o], s_cur[o]
    bins = np.linspace(l0, l0 + 2.4, 13); ix = np.digitize(ll, bins); med = np.array([np.median(ss[ix == i]) if (ix == i).sum() > 20 else np.nan for i in range(1, len(bins))])
    print('  current: median stops vs input stops above seed (bins of .2):', med); print('  slope per bin (stops/stop; < -1 means inversion):', np.diff(med) / .2)


def feats(key, m3=None):
    """Per-pixel local features for the leak analysis."""
    x = C.load(key); px = C.eyedropper(key); m, q = C.rng(x, px)
    if m3 is None: m3 = LS.lseed3(q, px, m)
    P = q[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4].reshape(-1, 3); seed = np.median(P, 0)
    L = q[..., 0]; Cq = np.hypot(q[..., 1], q[..., 2]); hue = np.degrees(np.arctan2(q[..., 2], q[..., 1]))
    hs = np.degrees(np.arctan2(seed[2], seed[1])); dh = (hue - hs + 180) % 360 - 180
    inr = m > .8; d, (iy, ix) = distance_transform_edt(~inr, return_indices=True)
    Ls = gf(L, 1.5); gy, gx = np.gradient(Ls); gL = np.hypot(gx, gy)
    ga = np.hypot(*np.gradient(gf(q[..., 1], 1.5))) + np.hypot(*np.gradient(gf(q[..., 2], 1.5)))
    # path to the nearest in-range pixel: max L / ab gradient on it, and the largest single-pixel jump (edge crossing)
    Yg, Xg = np.mgrid[0:L.shape[0], 0:L.shape[1]]; mxL = np.zeros_like(L); mxab = np.zeros_like(L); mnm3 = np.ones_like(L)
    for t in np.linspace(0, 1, 33):
        co = [Yg + t * (iy - Yg), Xg + t * (ix - Xg)]
        mxL = np.maximum(mxL, map_coordinates(gL, co, order=1)); mxab = np.maximum(mxab, map_coordinates(ga, co, order=1))
    wv = m ** 2; den = C.gblur(wv, 24); locL = C.gblur(wv * L, 24) / np.maximum(den, 1e-6)
    hf = np.sqrt(gf((L - gf(L, 2)) ** 2, 4))                                    # local fine-texture energy of L
    Yi = lum(x)
    return dict(x=x, m=m, m3=m3, q=q, dL_seed=L - seed[0], zc=np.log(np.maximum(Cq, 1e-6) / np.hypot(seed[1], seed[2])) / np.log(1.7), dh=dh,
                C=Cq, L=L, dist=d, gradL=gL, grad_ab=ga, path_gradL=mxL, path_grad_ab=mxab, dL_local=(L - locL) * C.smooth(den / .15),
                support=den, hf=hf, dL_near=L - L[iy, ix], dab_near=np.hypot(q[..., 1] - q[iy, ix, 1], q[..., 2] - q[iy, ix, 2]),
                jump_ratio=mxL * np.maximum(d, 1) / (np.abs(L - L[iy, ix]) + .02), stops_above_seed=np.log2(Yi / np.median(Yi[px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4])), Y=Yi)


def auc(a, b):
    """P(a > b) by rank; .5 = no separation, 0/1 = perfect."""
    from scipy.stats import rankdata
    if len(a) > 20000: a = np.random.default_rng(0).choice(a, 20000, replace=False)
    if len(b) > 20000: b = np.random.default_rng(1).choice(b, 20000, replace=False)
    r = rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


FE = ['dL_seed', 'zc', 'dh', 'C', 'dist', 'gradL', 'grad_ab', 'path_gradL', 'path_grad_ab', 'dL_local', 'dL_near', 'dab_near', 'jump_ratio', 'hf', 'support', 'stops_above_seed', 'm']


def leak():
    F = {k: feats(k) for k in C.RAW}; Yg, Xg = np.mgrid[0:684, 0:1024]
    fy = F['yellow']; box = ((Xg >= 460) & (Xg < 640) & (Yg >= 230) & (Yg < 470))[:fy['m'].shape[0]]
    sets = {'yellow notch(box2)': fy['m3'] - fy['m'] > .3, 'yellow other gain': fy['m3'] - fy['m'] > .3}
    sets['yellow notch(box2)'] = sets['yellow notch(box2)'] & box; sets['yellow other gain'] = sets['yellow other gain'] & ~box
    src = {'yellow notch(box2)': fy, 'yellow other gain': fy}
    for k in ('glass', 'IMGP1322', 'IMGP2139'):
        sets[k + ' leak'] = F[k]['m3'] - F[k]['m'] > .3; src[k + ' leak'] = F[k]
        print(k, 'area m>.5', round(float((F[k]['m'] > .5).mean()), 4), '-> lseed3', round(float((F[k]['m3'] > .5).mean()), 4), ' gained px', int(sets[k + ' leak'].sum()))
    print('yellow area m>.5', round(float((fy['m'] > .5).mean()), 4), '-> lseed3', round(float((fy['m3'] > .5).mean()), 4), ' box2 gained', int(sets['yellow notch(box2)'].sum()), 'elsewhere', int(sets['yellow other gain'].sum()))
    print(f'{"feature":17s}' + ''.join(f'{n[:22]:>26s}' for n in sets) + '   AUC(notch vs glass, 1322, 2139)')
    for f in FE:
        row = f'{f:17s}'; a = src['yellow notch(box2)'][f][sets['yellow notch(box2)']]
        for n, s in sets.items():
            v = src[n][f][s]; row += f'{str(Q(v)):>26s}'
        row += '   ' + ' '.join(f'{auc(a, F[k][f][sets[k + " leak"]]):.2f}' for k in ('glass', 'IMGP1322', 'IMGP2139'))
        print(row)
    # does the gained region overlap what the user would call the same object? save masks for viewing
    VD.mkdir(parents=True, exist_ok=True)
    for k in C.RAW:
        f = F[k]; img = C.display(f['x']).astype(np.float64); g = (f['m3'] - f['m'] > .3)
        img[g] = .4 * img[g] + .6 * np.array([255, 0, 255]); b = (f['m'] > .5) & ~g; img[b] = .7 * img[b] + .3 * np.array([0, 255, 0])
        Image.fromarray(img.astype(np.uint8)).save(VD / f'leak_{k}.jpg', quality=88)
    np.savez_compressed(VD / '_leak_masks.npz', **{k: (F[k]['m3'] - F[k]['m'] > .3) for k in F})
    return F, sets


def leakstat(fn):
    """stops_eval only looks at m<.05 within 12 px, so it does not see a range that grew. This measures the extra stops
    (vs current) on the pixels lseed3 adds (m3-m>.3) and over all pixels with m<.5, per image."""
    Mk = np.load(VD / '_leak_masks.npz')
    for k in ('glass', 'IMGP1322', 'IMGP2139'):
        x = C.load(k); m, _ = C.rng(x, C.eyedropper(k)); e = np.log2(lum(fn(x, m)) / lum(C.apply_current(x, m))); g = Mk[k]
        print(f'   leakstat {k}: extra stops on lseed3-gained px mean {e[g].mean():.3f} p90 {np.quantile(e[g], .9):.3f} | all m<.5: mean {e[m < .5].mean():.4f} share>.25 {(e[m < .5] > .25).mean():.4f} | m>.9 mean {e[m > .9].mean():.3f}')


def glassinv():
    """Is the glass 'leak' (window frame centre) itself an inversion of the current result, like the yellow notch?"""
    k = 'glass'; f = feats(k); x, m, m3 = f['x'], f['m'], f['m3']; g = m3 - m > .3; L = f['L']; Lc = C.L_of(C.apply_current(x, m))
    Yg, Xg = np.mgrid[0:m.shape[0], 0:m.shape[1]]; fr = g & (((Xg >= 600) & (Xg < 800)) | (Xg >= 975)); ot = g & ~fr
    inr = m > .8; d, (iy, ix) = distance_transform_edt(~inr, return_indices=True)
    for nm, s in (('frame part', fr), ('other (chandelier, reflected window)', ot)):
        inv = (L[s] > L[iy, ix][s] + .005) & (Lc[s] < Lc[iy, ix][s] - .005)
        print(f'{nm}: n {int(s.sum())} ({s.sum() / g.sum():.2f} of gained) dL_seed {Q(f["dL_seed"][s])} C {Q(f["C"][s])} zc {Q(f["zc"][s])} dh {Q(f["dh"][s])} dist {Q(d[s])} path_gradL {Q(f["path_gradL"][s])}')
        print(f'    L_in {Q(L[s])} nearest in-range L_in {Q(L[iy, ix][s])} | L_cur {Q(Lc[s])} nearest in-range L_cur {Q(Lc[iy, ix][s])} | inverted vs nearest in-range px: {inv.mean():.3f}')
    crop(x, 'glass_before', (150, 684, 560, 820), 1); crop(C.apply_current(x, m), 'glass_current', (150, 684, 560, 820), 1)
    fn = fill_fns()['slope08']; crop(fn(x, m), 'glass_slope08', (150, 684, 560, 820), 1); crop(C.apply_current(x, m3), 'glass_full3', (150, 684, 560, 820), 1)
    px = C.eyedropper(k); print('seed', np.round(np.median(f['q'][px[1] - 3:px[1] + 4, px[0] - 3:px[0] + 4].reshape(-1, 3), 0), 3), 'px', px)


def isoleak():
    wide = lambda x, m, ret=False: EO.isos(x, m, sig=8., gs=6., r=64, delta=.2, rb=96, mix=None, ret=ret)
    out = {}
    for k in ('yellow', 'glass', 'IMGP1322'):
        f = feats(k, m3=np.zeros(1)); x, m = f['x'], f['m']; y, g = wide(x, m, ret=True)
        d = distance_transform_edt(m <= .5); f['dist5'] = d; f['g'] = g; out[k] = f
        if k == 'yellow':
            Yg, Xg = np.mgrid[0:m.shape[0], 0:m.shape[1]]; f['set'] = (Xg >= 460) & (Xg < 640) & (Yg >= 230) & (Yg < 470) & (g > .1) & (m < .6)
        else:
            f['set'] = (m < .05) & (d <= 12) & (g > .1)
        st = np.log2(lum(y) / lum(x)); o = (m < .05) & (d <= 12)
        print(k, 'out 0-12 mean/p99', round(float(st[o].mean()), 3), round(float(np.quantile(st[o], .99)), 3), ' set n', int(f['set'].sum()), ' g in set', Q(g[f['set']]))
        # is the lifted out-of-range pixel a real inversion of the current edit? (input brighter than the nearest in-range px, output darker)
        yc = lum(C.apply_current(x, m)); inr = m > .8; _, (iy, ix) = distance_transform_edt(~inr, return_indices=True); s = f['set']
        print('   share of set where input was brighter than nearest in-range px but current output is darker:', round(float(((f['Y'] > f['Y'][iy, ix]) & (yc < yc[iy, ix]))[s].mean()), 3))
    a = out['yellow']
    print(f'{"feature":17s}' + ''.join(f'{n:>26s}' for n in out) + '   AUC(yellow vs glass, 1322)')
    for fe in FE[:-1] + ['m', 'g']:
        print(f'{fe:17s}' + ''.join(f'{str(Q(out[k][fe][out[k]["set"]])):>26s}' for k in out) + '   ' + ' '.join(f'{auc(a[fe][a["set"]], out[k][fe][out[k]["set"]]):.2f}' for k in ('glass', 'IMGP1322')))




def isogate():
    """Do the out-of-range pixels lifted by wide isos pass a lightness-free colour gate (range with l_weight 0 / lseed3)?"""
    wide = lambda x, m: EO.isos(x, m, sig=8., gs=6., r=64, delta=.2, rb=96, mix=None, ret=True)
    for k in ('yellow', 'glass', 'IMGP1322', 'IMGP2139'):
        x = C.load(k); px = C.eyedropper(k); m, q = C.rng(x, px); y, g = wide(x, m); d = distance_transform_edt(m <= .5)
        mn = np.clip(C.guided_multi(q * np.array([1, 2, 2]), RM.spot_full(q.astype(np.float32), px, l_weight=0.).astype(np.float64)[..., None], 8, 1e-3)[..., 0], 0, 1)
        m3 = LS.lseed3(q, px, m); o = (m < .05) & (d <= 12); st = np.log2(lum(y) / lum(x)); sc = np.log2(lum(C.apply_current(x, m)) / lum(x))
        if k == 'yellow': s = band()['B']; print(k, 'band B: g', Q(g[s]), ' gate m_noL', Q(mn[s]), ' m3', Q(m3[s]), ' share m_noL>.5', round(float((mn[s] > .5).mean()), 3), 'm3>.5', round(float((m3[s] > .5).mean()), 3))
        s = o & (g > .1)
        print(k, 'out 0-12 lifted (g>.1): n', int(s.sum()), ' gate m_noL', Q(mn[s]), ' m3', Q(m3[s]), ' share m_noL>.5', round(float((mn[s] > .5).mean()), 3), 'm3>.5', round(float((m3[s] > .5).mean()), 3))
        for gn, gt in (('m_noL', mn), ('m3', m3), ('none', np.ones_like(m))):
            stg = sc + g * np.maximum(gt, m)   # gated lift (m itself always passes)
            print(f'    gate {gn}: out 0-12 mean/p99 {stg[o].mean():.3f}/{np.quantile(stg[o], .99):.3f}' + (f"  band B lift kept {(g * np.maximum(gt, m))[band()['B']].mean() / g[band()['B']].mean():.2f}" if k == 'yellow' else ''))


def round2(only=None):
    """Round 2: every member's candidate on one yardstick (audit ring/leak, stops_eval, band_metrics). JSON + crops in verify/r2."""
    import json
    from . import r90c_audit as A, r90c_theory as TH, r90c_reframeA as RA, r90c_reframeB as RB, stops_eval as SE
    R2D = VD / 'r2'; R2D.mkdir(parents=True, exist_ok=True)
    kid = lambda x: [k for k in C.RAW if C.load(k).shape == x.shape and np.array_equal(C.load(k)[:4, :4], x[:4, :4])][0]
    iso0 = EO.isos; ic = {}
    def isos_memo(x, m, ret=False, **kw):                       # in-process memo only (shared file untouched)
        if kw: return iso0(x, m, ret=ret, **kw)
        k = kid(x)
        if k not in ic: ic[k] = iso0(x, m, ret=True)
        return ic[k] if ret else ic[k][0]
    EO.isos = isos_memo; RB.E.isos = isos_memo
    os085 = fill_fns()['os085']; st = lambda x, y: np.log2(lum(y) / lum(x))
    def mx(f):
        return lambda x, m: x * (2 ** np.maximum(st(x, f(x, m)), st(x, isos_memo(x, m))))[..., None]
    cands = {'current': C.apply_current, 'isos': isos_memo,
             'olip': lambda x, m: TH.olip(x, m, kappa=.9), 'olip+isos': lambda x, m: TH.olip(x, m, kappa=.9, base=isos_memo),
             'tone_extra': lambda x, m: RA.tone_extra(x, m, kappa=0.), 'tone_extra+isos': lambda x, m: RA.tone_extra_isos(x, m, kappa=0.),
             'ramp': lambda x, m: RB.f_ramp(x, m, kappa=.10), 'ramp+isos': lambda x, m: RB.f_ramp_isos(x, m, kappa=.10),
             'os085': os085, 'os085+isos': mx(os085)}
    P = A._prep(); res = {}
    for name, f in cands.items():
        if only and name not in only: continue
        mem = {}
        def fn(x, m, f=f, mem=mem):
            k = kid(x)
            if k not in mem: mem[k] = f(x, m)
            return mem[k]
        r = dict(ring=A.ring(fn, None), leak=A.leak(fn, verbose=False), se=SE.evaluate(fn, verbose=False), band=band_metrics(fn, verbose=False))
        y = fn(P['x'], P['m']); q = A.shown_lab(y); v, rg = A.vr(q[..., 0], P['qi'][..., 0], P['qf'][..., 0], A.FINE)
        vc, _ = A.vr(A.shown_lab(C.apply_current(P['x'], P['m']))[..., 0], P['qi'][..., 0], P['qf'][..., 0], A.FINE)
        Yg, Xg = np.mgrid[0:v.shape[0], 0:v.shape[1]]; parts = dict(hook=P['B0'] & (Xg < 700) & (Yg >= 215), corner=P['B0'] & (Xg < 700) & (Yg < 215), top=P['B0'] & (Xg >= 700))
        r['parts'] = {k: dict(px=int(s.sum()), left=float(v[s].mean() / vc[s].mean()), still=float((v[s] > .01).mean())) for k, s in parts.items()}
        # flattening of modelling in the flare-lit zone: local contrast (std of log2 Y, sigma 12) after / before, and zone stops
        Z = band()['Z']; lo, li = np.log2(lum(y)), np.log2(lum(P['x'])); sd = lambda l: np.sqrt(np.maximum(gf(l * l, 12) - gf(l, 12) ** 2, 0))
        r['flat'] = float((sd(lo)[Z] / np.maximum(sd(li)[Z], 1e-4)).mean())
        res[name] = r; print(name, json.dumps(r, default=float)[:3000], flush=True)
        tag = name.replace('+', '_')
        Image.fromarray(C.display(y)[150:500, 440:1024]).resize((1168, 700), Image.LANCZOS).save(R2D / f'yellow_band_{tag}.jpg', quality=93)
        g = np.stack([gf(q[..., 0], 1)] * 3, -1) * .35; g[..., 0] += np.clip(v / .05, 0, 1) * .65; g[..., 2] += np.clip(rg / .05, 0, 1) * .65
        Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)[150:500, 440:1024]).save(R2D / f'yellow_map_{tag}.png')
        for k, (y0, y1, x0, x1) in (('glass', (150, 684, 560, 820)), ('IMGP1322', (180, 520, 340, 720))):
            xx = C.load(k); mm, _ = C.rng(xx, C.eyedropper(k)); yy = fn(xx, mm)
            Image.fromarray(C.display(yy)[y0:y1, x0:x1]).save(R2D / f'{k}_side_{tag}.jpg', quality=93)
            Image.fromarray(C.display(yy)).save(R2D / f'{k}_full_{tag}.jpg', quality=88)
        json.dump(res, open(R2D / ('results.json' if not only else 'results_part.json'), 'w'), default=float, indent=1)
    EO.isos = iso0; RB.E.isos = iso0
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]; globals()[cmd](*([sys.argv[2:]] if cmd in ('fill', 'round2') and len(sys.argv) > 2 else []))
