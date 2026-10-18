"""Diffraction PSF restoration effect estimate (2D frequency-domain analysis).

System MTF = diffraction(polychromatic, per channel) x pixel aperture(sinc) x demosaic(gauss) x lens residual(gauss)
Restoration = Wiener with diffraction-only model (what EXIF lets us know), gain capped.
Reports: MTF50 (cy/px) before/after, MTF@Nyquist, noise std gain, equivalent F-number.
"""
import numpy as np

N_GRID = 257
f = np.linspace(-0.5, 0.5, N_GRID)
FX, FY = np.meshgrid(f, f)
FR = np.hypot(FX, FY)

# channel wavelength samples (nm) with weights (rough camera spectral response)
CH = {
    'R': ([580, 600, 620, 640], [0.25, 0.35, 0.25, 0.15]),
    'G': ([490, 515, 540, 565], [0.15, 0.35, 0.35, 0.15]),
    'B': ([430, 450, 470, 490], [0.2, 0.35, 0.3, 0.15]),
}


def mtf_diff_mono(fr, lam_um, N, pitch_um):
    s = fr * lam_um * N / pitch_um
    s = np.clip(s, 0, 1)
    return (2 / np.pi) * (np.arccos(s) - s * np.sqrt(1 - s * s))


def mtf_diff(fr, ch, N, pitch_um):
    lams, ws = CH[ch]
    return sum(w * mtf_diff_mono(fr, l / 1000, N, pitch_um) for l, w in zip(lams, ws))


def mtf_pixel(fx, fy):
    return np.abs(np.sinc(fx) * np.sinc(fy))


def mtf_gauss(fr, sigma_px):
    return np.exp(-2 * (np.pi * sigma_px * fr) ** 2)


def system(ch, N, pitch, demosaic_sigma=0.35, lens_sigma=0.0):
    return mtf_diff(FR, ch, N, pitch) * mtf_pixel(FX, FY) * mtf_gauss(FR, demosaic_sigma) * mtf_gauss(FR, lens_sigma)


def wiener(Hmodel, K, gain_cap):
    W = Hmodel / (Hmodel ** 2 + K)
    return np.minimum(W, gain_cap)


def mtf50(H):
    # radial profile along x axis
    c = N_GRID // 2
    prof = H[c, c:]
    fr = f[c:]
    idx = np.where(prof < 0.5)[0]
    if len(idx) == 0:
        return 0.5
    i = idx[0]
    return fr[i - 1] + (prof[i - 1] - 0.5) / (prof[i - 1] - prof[i]) * (fr[i] - fr[i - 1])


def at_nyq(H):
    c = N_GRID // 2
    return H[c, -1]


def equiv_F(target_mtf50, pitch, ch, ds, ls):
    Fs = np.linspace(1.4, 64, 2000)
    vals = np.array([mtf50(system(ch, F, pitch, ds, ls)) for F in Fs[::20]])
    Fc = Fs[::20]
    # mtf50 decreases with F
    if target_mtf50 >= vals[0]:
        return Fc[0]
    i = np.where(vals < target_mtf50)[0]
    if len(i) == 0:
        return Fc[-1]
    i = i[0]
    return Fc[i - 1] + (vals[i - 1] - target_mtf50) / (vals[i - 1] - vals[i]) * (Fc[i] - Fc[i - 1])


def run(label, pitch, lens_sigma, K, cap, Fs=(5.6, 8, 11, 16, 22)):
    print(f"\n=== {label}: pitch={pitch}um lens_sigma={lens_sigma}px K={K} gain_cap={cap} (G channel) ===")
    print(" F    MTF50 before->after [cy/px]  MTF@Nyq before->after  noise_gain  equivF")
    ds = 0.35
    for F in Fs:
        H = system('G', F, pitch, ds, lens_sigma)
        Hm = mtf_diff(FR, 'G', F, pitch)  # model: diffraction only (pixel/demosaic left to sharpening)
        W = wiener(Hm, K, cap)
        Hr = H * W
        ng = np.sqrt(np.mean(W ** 2))
        b, a = mtf50(H), mtf50(Hr)
        eF = equiv_F(a, pitch, 'G', ds, lens_sigma)
        print(f"{F:4.1f}   {b:.3f} -> {a:.3f} ({a/b:4.2f}x)       {at_nyq(H):.3f} -> {at_nyq(Hr):.3f}        {ng:4.2f}x     F{eF:4.1f}")


if __name__ == '__main__':
    # cutoff info
    for p in (3.04, 3.76, 5.9):
        for F in (8, 11, 16, 22):
            s = 0.5 * 0.54 * F / p
            print(f"pitch {p}um F{F}: Nyquist / cutoff(G 540nm) = {s:.2f}{'  (beyond cutoff!)' if s >= 1 else ''}")
    run("APS-C 40MP (X-T5)", 3.04, 0.3, 1e-3, 4.0)
    run("APS-C 40MP (X-T5) noisy ISO3200", 3.04, 0.3, 1e-2, 4.0)
    run("FF 61MP", 3.76, 0.3, 1e-3, 4.0)
    run("FF 24MP", 5.9, 0.3, 1e-3, 4.0)
    # model mismatch: true pitch 3% different / F rounding
    print("\n=== model mismatch sensitivity (X-T5 F16, K=1e-3): estimate F used in model ===")
    H = system('G', 16, 3.04, 0.35, 0.3)
    for Fm in (11, 14, 16, 18, 22):
        W = wiener(mtf_diff(FR, 'G', Fm, 3.04), 1e-3, 4.0)
        Hr = H * W
        c = N_GRID // 2
        overshoot = Hr[c, c:].max()
        print(f" model F{Fm}: MTF50={mtf50(Hr):.3f} max MTF(>1 = overshoot/halo)={overshoot:.2f}")


def wiener_target(Hm, Ht, K, cap):
    return np.minimum(Hm * Ht / (Hm ** 2 + K), cap)


def run_target(label, pitch, K, cap=4.0, lens_sigma=0.3, Fs=(8, 11, 16, 22)):
    dla = 0.82 * pitch / 0.54
    print(f"\n=== TARGET-F mode {label}: pitch={pitch}um DLA~F{dla:.1f} K={K} ===")
    print(" F   target  MTF50 before->after        Nyq before->after  noise_gain  equivF(after)")
    for F in Fs:
        H = system('G', F, pitch, 0.35, lens_sigma)
        Hm = mtf_diff(FR, 'G', F, pitch)
        for Ft in sorted({max(dla, F / 2), max(dla, F / 1.41)}):
            Ht = mtf_diff(FR, 'G', Ft, pitch)
            W = wiener_target(Hm, Ht, K, cap)
            Hr = H * W
            ng = np.sqrt(np.mean(W ** 2))
            b, a = mtf50(H), mtf50(Hr)
            print(f"{F:4.1f}  F{Ft:4.1f}   {b:.3f} -> {a:.3f} ({a/b:4.2f}x)   {at_nyq(H):.3f} -> {at_nyq(Hr):.3f}     {ng:4.2f}x     F{equiv_F(a, pitch, 'G', 0.35, lens_sigma):4.1f}")


def spatial_test():
    """2D: HDR specular (clipped) next to fine texture. Measure ringing & negatives."""
    from numpy.fft import fft2, ifft2, fftfreq
    rng = np.random.default_rng(0)
    n = 512
    pitch, F = 3.04, 16
    fy = fftfreq(n)[:, None]; fx = fftfreq(n)[None, :]
    fr = np.hypot(fx, fy)
    Hm = mtf_diff(fr, 'G', F, pitch)
    H = Hm * np.abs(np.sinc(fx) * np.sinc(fy)) * mtf_gauss(fr, 0.35)
    scene = 0.18 + 0.05 * rng.standard_normal((n, n)).cumsum(1).cumsum(0) * 0  # flat gray
    yy, xx = np.mgrid[:n, :n]
    scene = np.where(xx > n // 2, 0.05, 0.18).astype(np.float64)           # edge
    scene += 0.02 * np.sin(2 * np.pi * xx * 0.2) * (yy < n // 4)            # fine texture 0.2cy/px
    disk = (xx - 380) ** 2 + (yy - 380) ** 2 < 6 ** 2
    scene[disk] = 40.0                                                     # HDR specular (~+8EV)
    blurred = np.real(ifft2(fft2(scene) * H))
    noisy = blurred + rng.normal(0, 0.003, blurred.shape) * np.sqrt(np.maximum(blurred, 0) / 0.18 + 0.2)
    clipped = np.minimum(noisy, 16.0)                                      # sensor clip (highlight)
    dla = 0.82 * pitch / 0.54
    Ht = mtf_diff(fr, 'G', max(dla, F / 2), pitch)
    W = np.minimum(Hm * Ht / (Hm ** 2 + 1e-3), 4.0)

    def deconv(img):
        return np.real(ifft2(fft2(img) * W))

    def report(name, out):
        ring = out[(np.hypot(xx - 380, yy - 380) > 9) & (np.hypot(xx - 380, yy - 380) < 25)]
        ref = blurred[(np.hypot(xx - 380, yy - 380) > 9) & (np.hypot(xx - 380, yy - 380) < 25)]
        tex_amp = out[40:100, 64:200].std()
        print(f" {name:34s} min={out.min():+.3f}  halo(max dev around specular)={np.abs(ring - 0.05).max():.3f} (blurred:{np.abs(ref-0.05).max():.3f})  texture std={tex_amp:.4f}")

    print("\n=== spatial test X-T5 F16, specular 40.0 clipped at 16.0 ===")
    print(f" texture std: scene={scene[40:100,64:200].std():.4f}")
    report("blurred (input)", clipped)
    out_naive = deconv(clipped)
    report("linear Wiener (naive)", out_naive)
    # log-domain gain approach: deconv in linear but limit by luminance-adaptive blend near clipped
    clipmask = (clipped >= 16.0 * 0.98).astype(float)
    from scipy.ndimage import binary_dilation, gaussian_filter
    m = gaussian_filter(binary_dilation(clipmask > 0, iterations=12).astype(float), 4)
    out_mask = out_naive * (1 - m) + clipped * m
    report("Wiener + clip-region feather mask", out_mask)
    # HDR range compression: deconvolve in a compressed domain? (shown as caution)
    # dynamic local clamp: limit result to [k*localmin, localmax*k]
    from scipy.ndimage import minimum_filter, maximum_filter
    lo = minimum_filter(clipped, 5); hi = maximum_filter(clipped, 5)
    out_clamp = np.clip(out_mask, lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    report("+ local min/max soft clamp", out_clamp)


run_target("APS-C 40MP (X-T5)", 3.04, 1e-3)
run_target("APS-C 40MP (X-T5) ISO3200", 3.04, 1e-2)
run_target("FF 24MP", 5.9, 1e-3)
spatial_test()
