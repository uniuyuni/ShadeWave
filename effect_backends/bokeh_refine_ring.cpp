// 輪型玉ボケの補正（cores/bokeh_refine/ring.py の ring_correct と ball_texture）の C++ 版。Python の行の順にそのまま移してある。
// numpy の型に合わせる：候補の cx, cy, R と近傍の座標は np.float64（座標の計算は double）。
// float32 の配列は float のまま計算する（-ffp-contract=off）。lstsq・行列の積は numpy と同じ Accelerate を呼ぶ。
// 等張回帰は scipy の pava（積和は fma にコンパイルされている）。
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

typedef std::vector<double> V;
typedef std::vector<float> Vf;
typedef std::vector<unsigned char> B;
const float LUMA[3] = {0.2880f, 0.7119f, 0.0001f};
inline double F(double x) { return (double)(float)x; }
inline double clip(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
inline float clipf(float x, float a, float b) { return std::min(std::max(x, a), b); }
inline double ss(double x) { double c = clip(x, 0, 1); return c * c * (3 - 2 * c); }
inline float ssf(float x) { float c = clipf(x, 0.f, 1.f); return c * c * (3.f - 2.f * c); }

// numpy の pairwise 和（8 本、128 で分割）
template <typename T>
T pw_sum(const T *a, size_t n) {
    if (n < 8) { T r = 0; for (size_t i = 0; i < n; i++) r += a[i]; return r; }
    if (n <= 128) {
        T r[8]; for (int j = 0; j < 8; j++) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
        T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    size_t n2 = n / 2; n2 -= n2 % 8;
    return pw_sum(a, n2) + pw_sum(a + n2, n - n2);
}
double sum(const V &v) { return pw_sum(v.data(), v.size()); }
float sum(const Vf &v) { return pw_sum(v.data(), v.size()); }
float mean(const Vf &v) { return sum(v) / (float)v.size(); }

double median(V v) {
    size_t n = v.size(); if (!n) return NAN;
    size_t k = n / 2; std::nth_element(v.begin(), v.begin() + k, v.end()); double hi = v[k];
    if (n % 2) return hi;
    return (*std::max_element(v.begin(), v.begin() + k) + hi) / 2;
}
float median(Vf v) {
    size_t n = v.size(); if (!n) return NAN;
    size_t k = n / 2; std::nth_element(v.begin(), v.begin() + k, v.end()); float hi = v[k];
    if (n % 2) return hi;
    return (*std::max_element(v.begin(), v.begin() + k) + hi) / 2;
}

// np.interp（numpy の C は積和を融合しているので fma）
double interp1(double x, const V &xp, const V &fp) {
    size_t n = xp.size();
    if (x > xp[n - 1]) return fp[n - 1];
    if (x < xp[0]) return fp[0];
    if (x == xp[n - 1]) return fp[n - 1];
    size_t j = std::upper_bound(xp.begin(), xp.end(), x) - xp.begin() - 1;
    if (j >= n - 1) return fp[n - 1];
    if (xp[j] == x) return fp[j];
    double sl = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double r = std::fma(sl, x - xp[j], fp[j]);
    if (std::isnan(r)) { r = std::fma(sl, x - xp[j + 1], fp[j + 1]); if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j]; }
    return r;
}
// np.arange（float）。fill は start + i*delta を fma で
V arange(double a, double b, double st) {
    long n = (long)std::ceil((b - a) / st); if (n < 0) n = 0;
    V r(n); if (n > 0) r[0] = a;
    if (n > 1) { r[1] = a + st; double d = r[1] - a; for (long i = 2; i < n; i++) r[i] = std::fma((double)i, d, a); }
    return r;
}
template <typename T> V toV(const std::vector<T> &a) { return V(a.begin(), a.end()); }

// np.linalg.lstsq：Accelerate の dgelsd（rcond = eps * max(m, n)）。A は行優先 (m, n)
V lstsq(const V &A, const V &b, int m, int n) {
    int nrhs = 1, lda = std::max(1, m), ldb = std::max(1, std::max(m, n)), rank, info, lwork = -1, iw = 0;
    V Af(m * n), bf(ldb, 0.0), S(std::min(m, n)); double rc = 2.220446049250313e-16 * std::max(m, n), wq;
    for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) Af[j * m + i] = A[i * n + j];
    for (int i = 0; i < m; i++) bf[i] = b[i];
    dgelsd_(&m, &n, &nrhs, Af.data(), &lda, bf.data(), &ldb, S.data(), &rc, &rank, &wq, &lwork, &iw, &info);
    lwork = (int)wq; V work(std::max(lwork, 1)); std::vector<int> iwork(std::max(iw, 1));
    dgelsd_(&m, &n, &nrhs, Af.data(), &lda, bf.data(), &ldb, S.data(), &rc, &rank, work.data(), &lwork, iwork.data(), &info);
    return V(bf.begin(), bf.begin() + n);
}
V matvec(const V &A, const V &x, int m, int n) { V y(m); cblas_dgemv(CblasRowMajor, CblasNoTrans, m, n, 1.0, A.data(), n, x.data(), 1, 0.0, y.data(), 1); return y; }

// scipy.optimize.isotonic_regression(y, increasing=False).x（中で逆順にして pava）
V iso_dec(const V &y) {
    long n = y.size(); V x(y.rbegin(), y.rend()), w(n, 1.0); std::vector<long> r(n + 1);
    r[0] = 0; r[1] = 1; long b = 0; double xp = x[0], wp = w[0];
    for (long i = 1; i < n; ++i) {
        b++; double xb = x[i], wb = w[i], sb = 0;
        if (xp >= xb) {
            b--; sb = std::fma(wp, xp, wb * xb); wb += wp; xb = sb / wb;
            while (i < n - 1 && xb >= x[i + 1]) { i++; sb = std::fma(w[i], x[i], sb); wb += w[i]; xb = sb / wb; }
            while (b > 0 && x[b - 1] >= xb) { b--; sb = std::fma(w[b], x[b], sb); wb += w[b]; xb = sb / wb; }
        }
        x[b] = xp = xb; w[b] = wp = wb; r[b + 1] = i + 1;
    }
    long f = n - 1;
    for (long k = b; k >= 0; --k) { long t = r[k]; double xk = x[k]; for (long i = f; i >= t; --i) x[i] = xk; f = t - 1; }
    return V(x.rbegin(), x.rend());
}

// cv2 の呼び出し（float32 の配列）
Vf gblur(const Vf &v, int h, int w, double sx, double sy = 0, int border = cv::BORDER_DEFAULT) {
    Vf o(v.size()); cv::Mat s(h, w, CV_32F, (void *)v.data()), d(h, w, CV_32F, o.data());
    cv::GaussianBlur(s, d, cv::Size(0, 0), sx, sy, border); return o;
}
Vf remap(const Vf &src, int h, int w, const Vf &mx, const Vf &my, int nh, int nw, int border) {
    Vf o(nh * nw); cv::Mat s(h, w, CV_32F, (void *)src.data()), X(nh, nw, CV_32F, (void *)mx.data()), Y(nh, nw, CV_32F, (void *)my.data()), d(nh, nw, CV_32F, o.data());
    cv::remap(s, d, X, Y, cv::INTER_LINEAR, border, cv::Scalar(0)); return o;
}
Vf sobel(const Vf &g, int h, int w, int dx, int dy) {
    Vf o(g.size()); cv::Mat s(h, w, CV_32F, (void *)g.data()), d(h, w, CV_32F, o.data());
    cv::Sobel(s, d, CV_32F, dx, dy, 3); return o;
}
// _circ_blur：周期的に pad してから 1 行のガウス
Vf circ_blur(const Vf &a, double sg) {
    long n = a.size(), pad = (long)(4 * sg) + 1; Vf p(n + 2 * pad);
    for (long i = 0; i < n + 2 * pad; i++) p[i] = a[((i - pad) % n + n) % n];
    Vf b = gblur(p, 1, n + 2 * pad, sg);
    return Vf(b.begin() + pad, b.begin() + pad + n);
}

// ---------------------------------------------------------------- 偏心した年輪（ball_texture）
// _radial_avg：区間ごとに値を並べ、累積和（float64）の差で中央値（真ん中 1〜2 個の平均）か刈り込み平均
void radial_avg(const V &r, const Vf &v, const B &valid, double binw, int minc, bool med, V &prof, V &cen, double trim = 0.3) {
    size_t N = r.size(); std::vector<long> k(N); long km = 0;
    for (size_t i = 0; i < N; i++) { k[i] = (long)(r[i] / binw); km = std::max(km, k[i]); }
    long nb = km + 2;
    std::vector<std::pair<long, float>> kv;
    for (size_t i = 0; i < N; i++) if (valid[i]) kv.push_back({k[i], v[i]});
    std::sort(kv.begin(), kv.end());
    long nv = kv.size(); V cs(nv + 1, 0.0);
    for (long i = 0; i < nv; i++) cs[i + 1] = cs[i] + (double)kv[i].second;
    std::vector<long> cuts(nb + 1, 0);
    for (auto &p : kv) cuts[p.first + 1]++;
    for (long j = 0; j < nb; j++) cuts[j + 1] += cuts[j];
    prof.assign(nb, NAN); cen.resize(nb);
    for (long j = 0; j < nb; j++) {
        cen[j] = (j + 0.5) * binw;
        long a = cuts[j], b = cuts[j + 1], n = b - a, lo, hi;
        if (n < minc) continue;
        if (med) { lo = a + (n - 1) / 2; hi = a + n / 2 + 1; } else { long t = (long)(n * trim); lo = a + t; hi = b - t; }
        lo = std::min(std::max(lo, 0L), nv); hi = std::min(std::max(hi, 0L), nv);
        prof[j] = (cs[hi] - cs[lo]) / (double)std::max(hi - lo, 1L);
    }
}
void good(const V &prof, const V &cen, V &cg, V &pg) {
    cg.clear(); pg.clear();
    for (size_t j = 0; j < prof.size(); j++) if (!std::isnan(prof[j])) { cg.push_back(cen[j]); pg.push_back(prof[j]); }
}
// flatten._ring_score（rv は float32 の値）
struct Score {
    const Vf &xv, &yv; const Vf &rv; std::vector<long> k; V sm, tmp; std::vector<long> n;
    Score(const Vf &x, const Vf &y, const Vf &r) : xv(x), yv(y), rv(r), k(x.size()) {}
    double operator()(double cx, double cy) {
        size_t m = xv.size(); long km = -1;
        for (size_t i = 0; i < m; i++) { k[i] = (long)(std::hypot((double)xv[i] - cx, (double)yv[i] - cy) / 0.7); km = std::max(km, k[i]); }
        n.assign(km + 1, 0); sm.assign(km + 1, 0.0);
        for (size_t i = 0; i < m; i++) { n[k[i]]++; sm[k[i]] += (double)rv[i]; }
        tmp.resize(km + 1);
        for (long j = 0; j <= km; j++) tmp[j] = n[j] > 3 ? sm[j] * sm[j] / (double)std::max(n[j], 1L) : 0.0;
        return sum(tmp);
    }
    double tot() { Vf q(rv.size()); for (size_t i = 0; i < rv.size(); i++) q[i] = rv[i] * rv[i]; return (double)sum(q) + 1e-12; }
};
// flatten._search_center
void search_center(Score &S, double cx0, double cy0, double R, double rad, double step, double pen, const double *pc, double &bx, double &by, double &bs) {
    double tot = S.tot(); double st = step * R; int n = (int)std::nearbyint(rad / step);
    double best = -1; bx = cx0; by = cy0;
    for (int iy = -n; iy <= n; iy++) for (int ix = -n; ix <= n; ix++) {
        double x = cx0 + ix * st, y = cy0 + iy * st;
        if (std::hypot((double)ix, (double)iy) > n + 0.5) continue;
        double sc = S(x, y) / tot;
        if (pc) { double a = x - pc[0], b = y - pc[1]; sc -= pen * (a * a + b * b) / (R * R); }
        if (sc > best) { best = sc; bx = x; by = y; }
    }
    bs = S(bx, by) / tot;
}
void refine_center(Score &S, double &x, double &y, double &expl) {
    double tot = S.tot();
    for (double st : {0.8, 0.4, 0.2}) {
        double b = S(x, y), bx = x, by = y;
        for (int iy = -1; iy <= 1; iy++) for (int ix = -1; ix <= 1; ix++) {
            double sc = S(x + ix * st, y + iy * st);
            if (sc > b) { b = sc; bx = x + ix * st; by = y + iy * st; }
        }
        x = bx; y = by;
    }
    expl = S(x, y) / tot;
}
// 1 行の補間 → float32 → ガウス（REPLICATE）
Vf prof_blur(const V &cen, const V &cg, const V &pg, double sg) {
    Vf p(cen.size()); for (size_t j = 0; j < cen.size(); j++) p[j] = (float)interp1(cen[j], cg, pg);
    return gblur(p, 1, p.size(), sg, 0, cv::BORDER_REPLICATE);
}
Vf hp_row(const Vf &p, double sg) { Vf b = gblur(p, 1, p.size(), sg, 0, cv::BORDER_REPLICATE), o(p.size()); for (size_t j = 0; j < p.size(); j++) o[j] = p[j] - b[j]; return o; }

struct Tex { bool skip; V ring; double xe, ye; };
enum { T_hp2d, T_search_r, T_wide_r, T_wide_trust, T_ring_pen, T_min_expl, T_ring_min_R, T_pip_rad, T_cen_iter, T_cen_clip, T_N };

// ball_texture。s: 円の正規化半径（float64）、Yc: 輝度（float32）、ctr: 切り出しの中の中心
Tex ball_texture(const V &s, const B &other, double L, double R, double cxl, double cyl, double h_, double ux, double uy, const Vf &Ycur, int h, int w,
                 const double *t, double pk0, double pk1, bool trust_wide) {
    int N = h * w; Tex out{true, {}, 0, 0};
    Vf Yc = Ycur; B vm(N); long nvm = 0;
    for (int i = 0; i < N; i++) { vm[i] = s[i] < 0.93; nvm += vm[i]; }
    if (nvm < 60) return out;
    const int nbp = 24; V r24(N), prof, cenp, cg, pg; B v1(N);
    for (int i = 0; i < N; i++) { r24[i] = s[i] * nbp; v1[i] = s[i] < 1.0; }
    radial_avg(r24, Yc, v1, 1.0, 8, true, prof, cenp); good(prof, cenp, cg, pg);
    if (cg.size() >= 5) {
        Vf pp = prof_blur(cenp, cg, pg, 0.8); V ppd = toV(pp);
        for (int i = 0; i < N; i++) Yc[i] = Yc[i] - (float)interp1(r24[i], cenp, ppd);
    }
    double sg = std::max(2.5, t[T_hp2d] * R);
    Vf m(N), Ym(N); for (int i = 0; i < N; i++) { m[i] = vm[i] ? 1.f : 0.f; Ym[i] = Yc[i] * m[i]; }
    Vf b1 = gblur(Ym, h, w, sg), b2 = gblur(m, h, w, sg), rel(N); float Lf = (float)L;
    for (int i = 0; i < N; i++) { float lp = b1[i] / std::max(b2[i], 1e-3f); rel[i] = clipf((Yc[i] - lp) / Lf, -0.5f, 0.5f); }
    B vme(N); long ne = 0; for (int i = 0; i < N; i++) { vme[i] = vm[i] && !other[i]; ne += vme[i]; }
    if (ne < 0.2 * nvm || ne < 80) vme = vm;
    Vf rb = gblur(rel, h, w, 0.8), xv, yv, rv;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (vme[y * w + x]) { xv.push_back((float)x); yv.push_back((float)y); rv.push_back(clipf(rb[y * w + x], -0.25f, 0.25f)); }
    double e = pk0 * h_ + pk1;
    double px = cxl + e * R * ux, py = cyl + e * R * uy;
    Score S(xv, yv, rv); double xe, ye, expl;
    if (trust_wide) {
        double wx, wy, wsc; search_center(S, cxl, cyl, R, t[T_wide_r], 0.11, 0, nullptr, wx, wy, wsc);
        if (wsc >= t[T_wide_trust]) { px = wx; py = wy; }
    }
    double pc[2] = {px, py};
    search_center(S, px, py, R, t[T_search_r], 0.06, t[T_ring_pen], pc, xe, ye, expl);
    refine_center(S, xe, ye, expl);
    out.ring.assign(N, 0.0);
    if (expl >= t[T_min_expl] && R >= t[T_ring_min_R]) {
        // _shift_refine
        V dx(N), dy(N), re(N);
        for (int it = 0; it < (int)t[T_cen_iter]; it++) {
            B okm(N);
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; dx[i] = (double)x - xe; dy[i] = (double)y - ye; re[i] = std::hypot(dx[i], dy[i]); okm[i] = vme[i] && re[i] > t[T_pip_rad] + 1.0; }
            V pr, cen; radial_avg(re, rel, okm, 0.5, 8, false, pr, cen); good(pr, cen, cg, pg);
            if (cg.size() < 6) break;
            Vf pf = hp_row(prof_blur(cen, cg, pg, 0.8), 4.0 / 0.5); long nb = pf.size();
            Vf dpf(nb); dpf[0] = (pf[1] - pf[0]) / 0.5f; dpf[nb - 1] = (pf[nb - 1] - pf[nb - 2]) / 0.5f;
            for (long j = 1; j < nb - 1; j++) dpf[j] = (pf[j + 1] - pf[j - 1]) / 1.0f;
            V pfd = toV(pf), dpd = toV(dpf), ev, G;
            for (int i = 0; i < N; i++) if (okm[i]) {
                double a = interp1(re[i], cen, pfd), da = interp1(re[i], cen, dpd), rr = std::max(re[i], 1e-3);
                ev.push_back((double)rel[i] - a); G.push_back(-da * (dx[i] / rr)); G.push_back(-da * (dy[i] / rr));
            }
            int mm = ev.size(); V wgt(mm, 1.0), A(2 * mm), c(2);
            for (int q = 0; q < 4; q++) {
                for (int i = 0; i < mm; i++) { A[2 * i] = G[2 * i] * wgt[i]; A[2 * i + 1] = G[2 * i + 1] * wgt[i]; }
                V AtG(4), Ate(2);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 2, 2, mm, 1.0, A.data(), 2, G.data(), 2, 0.0, AtG.data(), 2);
                cblas_dgemv(CblasRowMajor, CblasTrans, mm, 2, 1.0, A.data(), 2, ev.data(), 1, 0.0, Ate.data(), 1);
                AtG[0] += 1e-9; AtG[1] += 0.0; AtG[2] += 0.0; AtG[3] += 1e-9;
                c = lstsq(AtG, Ate, 2, 2);
                V Gc = matvec(G, c, mm, 2), ar(mm);
                for (int i = 0; i < mm; i++) ar[i] = std::abs(ev[i] - Gc[i]);
                double sd = 1.4826 * median(ar) + 1e-4;
                for (int i = 0; i < mm; i++) wgt[i] = 1 / std::max(1.0, ar[i] / (1.5 * sd));
            }
            double step = std::hypot(c[0], c[1]);
            if (step > t[T_cen_clip]) { c[0] = c[0] * (t[T_cen_clip] / step); c[1] = c[1] * (t[T_cen_clip] / step); }
            xe += c[0]; ye += c[1];
            if (step < 0.05) break;
        }
        // _ring_field
        B vr(N);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; re[i] = std::hypot((double)x - xe, (double)y - ye); vr[i] = vme[i] && re[i] > t[T_pip_rad] + 1.0; }
        V pr, cen; radial_avg(re, rel, vr, 0.5, 8, false, pr, cen); good(pr, cen, cg, pg);
        if (cg.size() >= 4) {
            V pfd = toV(hp_row(prof_blur(cen, cg, pg, 0.6), 4.0 / 0.5)); double last = cg.back();
            for (int i = 0; i < N; i++) {
                float A = (float)interp1(re[i], cen, pfd); double fade = clip((last + 1.0 - re[i]) / 2.0, 0, 1);
                out.ring[i] = (double)(float)((double)A * fade) * clip((re[i] - 3.0) / 3.0, 0, 1);
            }
        }
    }
    out.skip = false; out.xe = xe; out.ye = ye;
    return out;
}

// ---------------------------------------------------------------- 補正
enum { L_floor, clip_k, trms_max, arc_px, iso_r1, soft_px, hp_sig, sup0, sup_w, gate_k, gate_w, gate_arc, gate_r0, d_arc_bins, gain_s1, gain_max, ecc_max,
       pip_sig, pip_rel, pip_rmin, pip_vm_s, pip_apply_s, halo_k, dome_s0, dome_r, al0, al1, al2, al3, val_min, P_N };

// _profile_fn の prof_s：方位の中央値の動径プロファイル（46 区間）。足りなければ false
const int NB = 46; const double BW = 0.03;
bool prof_s(const V &s_, const Vf &Ys, const B &other, Vf &out) {
    size_t N = s_.size(); std::vector<int> idx(N);
    for (size_t i = 0; i < N; i++) idx[i] = std::min((int)(s_[i] / BW), NB - 1);
    auto prof = [&](bool excl, V &o) {
        std::vector<Vf> bins(NB);
        for (size_t i = 0; i < N; i++) if (s_[i] < 1.4 && !(excl && other[i])) bins[idx[i]].push_back(Ys[i]);
        o.assign(NB, NAN);
        for (int j = 0; j < NB; j++) { Vf &b = bins[j]; size_t n = b.size(); if (n < 8) continue; std::sort(b.begin(), b.end()); o[j] = (double)((b[(n - 1) / 2] + b[n / 2]) / 2.f); }
    };
    V p1, p2, sg, pg; prof(true, p1); prof(false, p2);
    for (int j = 0; j < NB; j++) { double p = std::isnan(p1[j]) ? p2[j] : p1[j]; if (!std::isnan(p)) { sg.push_back((j + 0.5) * BW); pg.push_back(p); } }
    if (sg.size() < 20) return false;
    Vf p(NB); for (int j = 0; j < NB; j++) p[j] = (float)interp1((j + 0.5) * BW, sg, pg);
    out = gblur(p, 1, NB, 1.0, 0, cv::BORDER_REPLICATE);
    return true;
}
// 内部の加重平均 M（sb < 0.95）と縁の山 max(0.6 < sb < 1.0)
void prof_M(const Vf &p, double &M, float &pmax) {
    V a, b; pmax = -INFINITY;
    for (int j = 0; j < NB; j++) { double sb = (j + 0.5) * BW; if (sb < 0.95) { a.push_back((double)p[j] * sb); b.push_back(sb); } if (sb > 0.6 && sb < 1.0) pmax = std::max(pmax, p[j]); }
    M = sum(a) / sum(b);
}

// _hess → _rv_strength
double rv_strength(const Vf &Y, const B &mask, int h, int w) {
    Vf g = gblur(Y, h, w, 2.0), xx = sobel(g, h, w, 2, 0), yy = sobel(g, h, w, 0, 2), xy = sobel(g, h, w, 1, 1), v;
    for (int i = 0; i < h * w; i++) if (mask[i]) {
        float a = xx[i] / 4 * 4.f, b = yy[i] / 4 * 4.f, c = xy[i] / 4 * 4.f, m = 0.5f * (a + b), dd = a - b, d = std::sqrt(0.25f * (dd * dd) + c * c);
        v.push_back(std::max(-(m - d), 0.f) + std::max(m + d, 0.f));
    }
    if (v.size() < 50) return 0.0;
    size_t k = std::max((size_t)(0.2 * v.size()), (size_t)5); std::sort(v.begin(), v.end());
    return (double)mean(Vf(v.end() - k, v.end()));
}

// 戻り 0: 補正あり、1 edge、2 profile、3 noimp、4 trms。box = (y0, y1, x0, x1)、dout は (y1-y0)*(x1-x0)。
// info: c_med, pip の x, y, rpix, pip の有無, 却下の値（noimp の比・trms）
int ring_correct(const float *img, int H, int W, double cx, double cy, double R, const double *nbr, int nn, double pk0, double pk1, bool trust,
                 double nm0, double nm1, const double *P, const double *T, int *box, float *dout, double *info) {
    double ext = 1.5 * R + 8;
    int x0 = (int)std::floor(cx - ext), x1 = (int)std::ceil(cx + ext) + 1, y0 = (int)std::floor(cy - ext), y1 = (int)std::ceil(cy + ext) + 1;
    if (x0 < 0 || y0 < 0 || x1 > W || y1 > H) return 1;
    int h = y1 - y0, w = x1 - x0, N = h * w;
    box[0] = y0; box[1] = y1; box[2] = x0; box[3] = x1;
    Vf Ys(N), X(N), Y(N);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const float *p = img + ((size_t)(y0 + y) * W + x0 + x) * 3; int i = y * w + x;
        Ys[i] = (LUMA[0] * p[0] + LUMA[1] * p[1]) + LUMA[2] * p[2]; X[i] = (float)(x0 + x); Y[i] = (float)(y0 + y);
    }
    B other(N, 0); std::vector<const double *> nbm;
    for (int q = 0; q < nn; q++) {
        const double *b = nbr + 3 * q;
        if (std::hypot(b[0] - cx, b[1] - cy) < R + b[2] + 8) {
            for (int i = 0; i < N; i++) other[i] |= std::hypot((double)X[i] - b[0], (double)Y[i] - b[1]) < b[2] + 3.0;
            nbm.push_back(b);
        }
    }
    // 円の中心を ±2px で微調整
    Vf p, p_; V s_(N); bool have = false; double bestA = 0; int bdx = 0, bdy = 0;
    for (int ddx = -2; ddx <= 2; ddx++) for (int ddy = -2; ddy <= 2; ddy++) {
        for (int i = 0; i < N; i++) s_[i] = std::hypot((double)X[i] - (cx + ddx), (double)Y[i] - (cy + ddy)) / R;
        if (!prof_s(s_, Ys, other, p_)) continue;
        double M_; float pm; prof_M(p_, M_, pm); double a_ = (double)(pm - (float)M_);
        if (!have || a_ > bestA) { have = true; bestA = a_; bdx = ddx; bdy = ddy; p = p_; }
    }
    if (!have) return 2;
    cx += bdx; cy += bdy;
    V s(N); for (int i = 0; i < N; i++) s[i] = std::hypot((double)X[i] - cx, (double)Y[i] - cy) / R;
    // 縁の尾根の半径を方位ごとに追う（ridge_norm(sub, 1.5)）
    {
        Vf Lg(N); float a = (float)(0.3 * (double)median(Ys));
        for (int i = 0; i < N; i++) Lg[i] = std::log((Ys[i] + a) + 1e-4f);
        Vf g = gblur(Lg, h, w, 1.5), gxx = sobel(g, h, w, 2, 0), gyy = sobel(g, h, w, 0, 2), gxy = sobel(g, h, w, 1, 1), sr(N);
        for (int i = 0; i < N; i++) {
            float A = gxx[i] / 4, Bq = gyy[i] / 4, C = gxy[i] / 4, m = 0.5f * (A + Bq), dd = A - Bq, d = std::sqrt(0.25f * (dd * dd) + C * C);
            sr[i] = std::max(-(m - d), 0.f) * 2.25f;
        }
        Vf loc = gblur(sr, h, w, 20.0), sn(N); float a2 = (float)(0.3 * (double)median(sr));
        for (int i = 0; i < N; i++) sn[i] = sr[i] / ((loc[i] + a2) + 1e-6f);
        const int nA = 72; double rn = R - 3.0; V rr = arange(rn - 4, rn + 4.01, 0.5), thA(nA); int nr = rr.size();
        for (int a_ = 0; a_ < nA; a_++) thA[a_] = (double)(a_ * 2) * M_PI / nA;
        Vf mx(nr * nA), my(nr * nA);
        for (int k = 0; k < nr; k++) for (int a_ = 0; a_ < nA; a_++) { mx[k * nA + a_] = (float)((cx - x0) + rr[k] * std::cos(thA[a_])); my[k * nA + a_] = (float)((cy - y0) + rr[k] * std::sin(thA[a_])); }
        Vf Vm = remap(sn, h, w, mx, my, nr, nA, cv::BORDER_REPLICATE);
        V rp(nA); B ok(nA); int nok = 0;
        for (int a_ = 0; a_ < nA; a_++) { int km = 0; for (int k = 1; k < nr; k++) if (Vm[k * nA + a_] > Vm[km * nA + a_]) km = k; rp[a_] = rr[km]; ok[a_] = Vm[km * nA + a_] > 0.6f; nok += ok[a_]; }
        if (nok >= 24) {
            V Bm(nA * 5), wt(nA), cf;
            for (int a_ = 0; a_ < nA; a_++) { double t = thA[a_]; double r5[5] = {1, std::cos(t), std::sin(t), std::cos(2 * t), std::sin(2 * t)}; for (int q = 0; q < 5; q++) Bm[a_ * 5 + q] = r5[q]; wt[a_] = ok[a_] ? 1.0 : 0.0; }
            for (int it = 0; it < 4; it++) {
                V Bw(nA * 5), bw(nA);
                for (int a_ = 0; a_ < nA; a_++) { for (int q = 0; q < 5; q++) Bw[a_ * 5 + q] = Bm[a_ * 5 + q] * wt[a_]; bw[a_] = (ok[a_] ? rp[a_] : 0.0) * wt[a_]; }
                cf = lstsq(Bw, bw, nA, 5);
                V Bc = matvec(Bm, cf, nA, 5), res(nA), ar;
                for (int a_ = 0; a_ < nA; a_++) { res[a_] = ok[a_] ? rp[a_] - Bc[a_] : 0.0; if (ok[a_]) ar.push_back(std::abs(res[a_])); }
                double sd = 1.4826 * median(ar) + 0.3;
                for (int a_ = 0; a_ < nA; a_++) { double q = res[a_] / (2 * sd); wt[a_] = (ok[a_] ? 1.0 : 0.0) / (1 + q * q); }
            }
            if (std::abs(cf[0] - rn) < 3.0 && std::hypot(cf[1], cf[2]) < 3.0 && std::hypot(cf[3], cf[4]) < 2.0) {
                V sw(N);
                for (int i = 0; i < N; i++) {
                    double dx = (double)X[i] - cx, dy = (double)Y[i] - cy, an = std::atan2(dy, dx);
                    double rho = cf[0] + cf[1] * std::cos(an) + cf[2] * std::sin(an) + cf[3] * std::cos(2 * an) + cf[4] * std::sin(2 * an);
                    sw[i] = std::hypot(dx, dy) / std::max(rho + 3.0, 1.0);
                }
                Vf q; if (prof_s(sw, Ys, other, q)) { p = q; s = sw; }
            }
        }
    }
    double M; float pm; prof_M(p, M, pm); double amp = (double)(pm - (float)M);
    double L = std::max(std::max(amp, P[L_floor] * std::abs(M)), 1e-4);
    // 極座標
    const int nT = 360; const double dr = 0.5; int nR = (int)((1.5 * R + 4) / dr);
    V rg(nR), thg(nT); for (int j = 0; j < nR; j++) rg[j] = (j + 0.5) * dr; for (int t = 0; t < nT; t++) thg[t] = (double)(t * 2) * M_PI / nT;
    Vf mx(nR * nT), my(nR * nT);
    for (int j = 0; j < nR; j++) for (int t = 0; t < nT; t++) { mx[j * nT + t] = (float)((cx - x0) + rg[j] * std::cos(thg[t])); my[j * nT + t] = (float)((cy - y0) + rg[j] * std::sin(thg[t])); }
    Vf of(N); for (int i = 0; i < N; i++) of[i] = other[i] ? 1.f : 0.f;
    Vf PY = remap(Ys, h, w, mx, my, nR, nT, cv::BORDER_REPLICATE), POf = remap(of, h, w, mx, my, nR, nT, cv::BORDER_REPLICATE);
    int NP = nR * nT; B PO(NP); for (int k = 0; k < NP; k++) PO[k] = POf[k] > 0.01f;
    V sbv(NB), pd = toV(p); for (int j = 0; j < NB; j++) sbv[j] = (j + 0.5) * BW;
    Vf PYf(NP);
    for (int j = 0; j < nR; j++) { float pref = (float)interp1(rg[j] / R, sbv, pd); for (int t = 0; t < nT; t++) PYf[j * nT + t] = PO[j * nT + t] ? pref : PY[j * nT + t]; }
    for (int j = 0; j < nR; j++) {
        Vf row(PYf.begin() + j * nT, PYf.begin() + (j + 1) * nT);
        row = circ_blur(row, std::max(P[arc_px] / std::max(rg[j], 3.0) * nT / (2 * M_PI), 0.8));
        std::copy(row.begin(), row.end(), PYf.begin() + j * nT);
    }
    // 傾き平面
    V s0(N); B vv(N); V Ad, bd;
    for (int i = 0; i < N; i++) { s0[i] = std::hypot((double)X[i] - cx, (double)Y[i] - cy) / R; vv[i] = s0[i] < 0.8 && !other[i]; if (vv[i]) { Ad.push_back(1.0); Ad.push_back((double)X[i] - cx); Ad.push_back((double)Y[i] - cy); bd.push_back(Ys[i]); } }
    V co(3); int nv = bd.size();
    if (nv > 30) {
        co = lstsq(Ad, bd, nv, 3);
        for (int it = 0; it < 2; it++) {
            V Ac = matvec(Ad, co, nv, 3), ar(nv), Aw(3 * nv), bw(nv);
            for (int i = 0; i < nv; i++) ar[i] = std::abs(bd[i] - Ac[i]);
            double sd = 1.4826 * median(ar) + 1e-9;
            for (int i = 0; i < nv; i++) { double wq = 1 / std::max(1.0, ar[i] / (2 * sd)); for (int q = 0; q < 3; q++) Aw[3 * i + q] = Ad[3 * i + q] * wq; bw[i] = bd[i] * wq; }
            co = lstsq(Aw, bw, nv, 3);
        }
    } else { co[0] = (double)median(Ys); co[1] = co[2] = 0.0; }
    Vf planeI(N); for (int i = 0; i < N; i++) planeI[i] = (float)(co[0] + co[1] * ((double)X[i] - cx) + co[2] * ((double)Y[i] - cy));
    Vf PL = remap(planeI, h, w, mx, my, nR, nT, cv::BORDER_REPLICATE), resid(NP);
    for (int k = 0; k < NP; k++) resid[k] = PYf[k] - PL[k];
    int i1 = std::min((int)(P[iso_r1] * R / dr), nR); Vf tgt = resid;
    for (int t = 0; t < nT; t++) { V col(i1); for (int j = 0; j < i1; j++) col[j] = resid[j * nT + t]; V x = iso_dec(col); for (int j = 0; j < i1; j++) tgt[j * nT + t] = (float)x[j]; }
    tgt = gblur(tgt, nR, nT, 0.01, P[soft_px] / dr, cv::BORDER_REPLICATE);
    Vf Dm(NP); for (int k = 0; k < NP; k++) Dm[k] = k < i1 * nT ? resid[k] - tgt[k] : 0.f;
    Vf rb = gblur(resid, nR, nT, 0.01, P[hp_sig] / dr, cv::BORDER_REFLECT), Db = gblur(Dm, nR, nT, 0.01, P[hp_sig] / dr, cv::BORDER_REFLECT);
    for (int j = 0; j < nR; j++) {
        float ws = (float)(1 - ss((rg[j] / R - P[sup0]) / P[sup_w]));
        for (int t = 0; t < nT; t++) {
            int k = j * nT + t; float E = resid[k] - rb[k], Dh = Dm[k] - Db[k];
            Dm[k] = (E > 0 ? clipf(Dh, 0.f, std::max(E, 0.f)) : clipf(Dh, std::min(E, 0.f), 0.f)) * ws;
        }
    }
    Vf ym; for (int i = 0; i < N; i++) if (s0[i] < 0.8 && !other[i]) ym.push_back(Ys[i]);
    double Mlev = ym.empty() ? 1e-2 : std::max(std::abs((double)median(ym)), 1e-4);
    // 案 A の門の c_med
    int i108 = std::min((int)(1.08 * R / dr), nR); V c_(nT);
    for (int t = 0; t < nT; t++) { V col(i108); for (int j = 0; j < i108; j++) col[j] = resid[j * nT + t]; V x = iso_dec(col); c_[t] = std::abs(col[i108 - 1] - x[i108 - 1]) / Mlev; }
    info[0] = median(c_);
    // 方位ごとの門
    int a0 = (int)(0.3 * R / dr), a1 = (int)(0.7 * R / dr), b0 = (int)(1.02 * R / dr), b1 = std::min((int)(1.15 * R / dr), nR);
    Vf gate(nT); float gk = (float)(P[gate_k] * Mlev), gw = (float)(P[gate_w] * Mlev);
    for (int t = 0; t < nT; t++) {
        float qi = 0, qo = 0;
        for (int j = a0; j < a1; j++) qi = j == a0 ? resid[j * nT + t] : qi + resid[j * nT + t];
        for (int j = b0; j < b1; j++) qo = j == b0 ? resid[j * nT + t] : qo + resid[j * nT + t];
        qi = (float)((double)qi / (a1 - a0)); qo = (float)((double)qo / (b1 - b0));
        gate[t] = 1.f - ssf(((qo - qi) - gk) / gw);
    }
    gate = circ_blur(gate, std::max(P[gate_arc] / R * nT / (2 * M_PI), 1.0));
    int padA = (int)(4 * P[d_arc_bins]) + 1, nTp = nT + 2 * padA; Vf Dp(nR * nTp);
    for (int j = 0; j < nR; j++) for (int t = 0; t < nTp; t++) Dp[j * nTp + t] = Dm[j * nT + ((t - padA) % nT + nT) % nT];
    Dp = gblur(Dp, nR, nTp, P[d_arc_bins], 0.01);
    int nTc = nT + 4; Vf HPc(nR * nTc);
    for (int j = 0; j < nR; j++) {
        float wr = (float)ss((rg[j] / R - P[gate_r0]) / 0.15);
        for (int t = 0; t < nT; t++) { int k = j * nT + t; float gm = 1.f - (1.f - gate[t]) * wr; HPc[j * nTc + t + 2] = PO[k] ? 0.f : Dp[j * nTp + t + padA] * gm; }
        for (int q = 0; q < 2; q++) { HPc[j * nTc + q] = HPc[j * nTc + nT + q]; HPc[j * nTc + nT + 2 + q] = HPc[j * nTc + 2 + q]; }
    }
    Vf mpx(N), mpy(N);
    for (int i = 0; i < N; i++) {
        double dx = (double)X[i] - cx, dy = (double)Y[i] - cy, an = std::fmod(std::atan2(dy, dx), 2 * M_PI);
        if (an != 0 && an < 0) an += 2 * M_PI; else if (an == 0) an = 0.0;
        mpx[i] = (float)(an / (2 * M_PI) * nT - 0.5) + 2.f; mpy[i] = (float)(std::hypot(dx, dy) / dr - 0.5);
    }
    Vf D1(N); { cv::Mat s_m(nR, nTc, CV_32F, HPc.data()), X_(h, w, CV_32F, mpx.data()), Y_(h, w, CV_32F, mpy.data()), d_(h, w, CV_32F, D1.data());
                cv::remap(s_m, d_, X_, Y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0)); }
    // 隣との重なり
    Vf guard(N, 1.f), dmin(N, 1e3f);
    for (auto b : nbm) for (int i = 0; i < N; i++) dmin[i] = std::min(dmin[i], (float)(std::hypot((double)X[i] - b[0], (double)Y[i] - b[1]) - (b[2] + 3.0)));
    if (!nbm.empty()) for (int i = 0; i < N; i++) guard[i] = ssf(dmin[i] / 4.f);
    Vf Y2(N); for (int i = 0; i < N; i++) Y2[i] = Ys[i] - D1[i] * guard[i];
    double hn = std::hypot(W / 2.0, H / 2.0), fx = (cx - W / 2.0) / hn, fy = (cy - H / 2.0) / hn, hh = std::hypot(fx, fy);
    Tex r = ball_texture(s, other, L, R, cx - x0, cy - y0, hh, fx / std::max(hh, 1e-6), fy / std::max(hh, 1e-6), Y2, h, w, T, pk0, pk1, trust);
    // 偏心した年輪のゲイン
    Vf wv(N); for (int i = 0; i < N; i++) wv[i] = (float)(1 - ss((s[i] - 0.9) / 0.12));
    Vf Tring(N, 0.f); double gain = 1.0;
    if (!r.skip) {
        Vf rraw(N); for (int i = 0; i < N; i++) rraw[i] = (float)(L * r.ring[i]);
        B vm(N); long nvm = 0; Vf vmf(N), Yv(N);
        for (int i = 0; i < N; i++) { vm[i] = s[i] < P[gain_s1] && s[i] > 0.25 && !other[i] && dmin[i] > 3.0f; nvm += vm[i]; vmf[i] = vm[i] ? 1.f : 0.f; Yv[i] = Y2[i] * vmf[i]; }
        if (nvm > 150) {
            double sgm = std::max(4.0, 0.3 * R);
            Vf b1 = gblur(Yv, h, w, sgm), b2 = gblur(vmf, h, w, sgm), D2, x;
            float lo = (float)(-0.5 * L * 4), hi = (float)(0.5 * L * 4);
            for (int i = 0; i < N; i++) if (vm[i]) { D2.push_back(clipf(Y2[i] - b1[i] / std::max(b2[i], 1e-3f), lo, hi)); x.push_back(rraw[i]); }
            size_t n = x.size(); Vf wf(n, 1.f), rs(n), ar(n);
            for (int it = 0; it < 4; it++) {
                if (it == 0) { V a(n), b(n); for (size_t i = 0; i < n; i++) { a[i] = (1.0 * x[i]) * D2[i]; b[i] = (1.0 * x[i]) * x[i]; } gain = sum(a) / std::max(sum(b), 1e-12); }
                else { Vf a(n), b(n); for (size_t i = 0; i < n; i++) { a[i] = (wf[i] * x[i]) * D2[i]; b[i] = (wf[i] * x[i]) * x[i]; } float sa = sum(a), sb = sum(b); gain = sb >= 1e-12f ? (double)(sa / sb) : (double)(sa / 1e-12f); }
                float gf = (float)gain;
                for (size_t i = 0; i < n; i++) { rs[i] = D2[i] - gf * x[i]; ar[i] = std::abs(rs[i]); }
                float sd = 1.4826f * median(ar) + 1e-9f, s15 = 1.5f * sd;
                for (size_t i = 0; i < n; i++) wf[i] = 1.f / std::max(1.f, ar[i] / s15);
            }
            gain = clip(gain, 0.8, P[gain_max]);
        }
        float cl = (float)(P[clip_k] * std::abs(M)), gf = (float)gain;
        for (int i = 0; i < N; i++) Tring[i] = clipf(gf * rraw[i], -cl, cl) * wv[i] * guard[i];
    }
    // 核（pip）
    Vf PIP(N, 0.f), wh(N, 1.f); info[4] = 0;
    if (!r.skip) {
        double xe = r.xe, ye = r.ye, gx = cx - x0, gy = cy - y0;
        if (std::hypot(xe - gx, ye - gy) > P[ecc_max] * R) { xe = gx; ye = gy; }
        Vf Yq(N); B vm2(N); for (int i = 0; i < N; i++) { Yq[i] = Y2[i] - Tring[i]; vm2[i] = !other[i] && s[i] < P[pip_vm_s]; }
        double rmax = 0.3 * R, zk = 0.3 * R;
        Vf g1 = gblur(Yq, h, w, 1.5), g2 = gblur(Yq, h, w, 4.5);
        bool anyz = false; long kk = 0; float vk = -1;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int i = y * w + x;
            bool z = (std::hypot((double)x - xe, (double)y - ye) < zk || std::hypot((double)x - gx, (double)y - gy) < zk) && vm2[i] && dmin[i] > 6.0f;
            anyz |= z; float v = z ? std::abs(g1[i] - g2[i]) : 0.f;
            if (v > vk) { vk = v; kk = i; }
        }
        if (anyz) {
            int py_ = kk / w, px_ = kk % w; double sign = (g1[kk] - g2[kk]) >= 0 ? 1.0 : -1.0;
            V rq(N); std::vector<Vf> bins(41);
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; rq[i] = std::hypot((double)x - px_, (double)y - py_); int j = std::min((int)(rq[i] / 0.5), 40); if (vm2[i]) bins[j].push_back(Yq[i]); }
            V rr(41), pf, rg2, pg2; for (int j = 0; j < 41; j++) { rr[j] = (j + 0.5) * 0.5; if (bins[j].size() >= 3) { rg2.push_back(rr[j]); pg2.push_back((double)median(bins[j])); } }
            if (rg2.size() > 10) {
                pf.resize(41); for (int j = 0; j < 41; j++) pf[j] = interp1(rr[j], rg2, pg2);
                double rpix = 3.0, raw = 0, base = 0, pk = 0;
                auto meas = [&]() {
                    V sel; for (int j = 0; j < 41; j++) if (rr[j] > rpix + 1.0 && rr[j] < rpix + 3.5) sel.push_back(pf[j]);
                    base = median(sel); V e(41); for (int j = 0; j < 41; j++) e[j] = sign * (pf[j] - base); pk = ((e[0] + e[1]) + e[2]) / 3; return e;
                };
                for (int it = 0; it < 3; it++) {
                    V e = meas(); double mk = pk; if (1e-9 > mk || std::isnan(mk)) mk = std::isnan(mk) ? mk : 1e-9;
                    int bl = -1; for (int j = 0; j < 40; j++) if (e[j] < 0.15 * mk) { bl = j; break; }
                    rpix = bl >= 0 ? rr[bl] : 8.0; raw = rpix; rpix = clip(rpix, 1.5, rmax);
                }
                meas();
                double nz = 0.75 * std::sqrt(std::max(nm0 + nm1 * std::max(M, 1e-4), 1e-12));
                bool acc = pk > std::max(P[pip_sig] * nz, P[pip_rel] * std::abs(M)) && P[pip_rmin] <= rpix && rpix <= rmax && !(raw > rmax);
                if (acc) {
                    V fb(41); for (int j = 0; j < 41; j++) fb[j] = pf[j] - base;
                    for (int i = 0; i < N; i++) {
                        float wp = (float)(1 - ss((rq[i] - 0.5 * rpix) / (rpix + 1.5 - 0.5 * rpix)));
                        PIP[i] = PIP[i] + ((float)(interp1(rq[i], rr, fb) * (double)wp) * guard[i]) * (s[i] < P[pip_apply_s] ? 1.f : 0.f);
                        wh[i] = (float)ss((rq[i] - P[halo_k] * rpix) / (0.4 * rpix));
                    }
                    info[1] = px_ + x0; info[2] = py_ + y0; info[3] = rpix; info[4] = 1;
                }
            }
        }
    }
    Vf d(N); for (int i = 0; i < N; i++) d[i] = ((D1[i] * guard[i]) * wh[i] + Tring[i]) + PIP[i];
    // 光量補償
    Vf wc(N); B din(N);
    for (int i = 0; i < N; i++) { wc[i] = (float)(1 - ss((s[i] - P[dome_s0]) / (P[dome_r] - P[dome_s0]))); wc[i] = (wc[i] * guard[i]) * (other[i] ? 0.f : 1.f); din[i] = s[i] < 1.1 && !other[i]; }
    auto comp = [&]() {
        Vf a, b; for (int i = 0; i < N; i++) if (din[i]) { a.push_back(d[i]); b.push_back(wc[i]); }
        float k = (float)((double)sum(a) / std::max((double)sum(b), 1e-9));
        for (int i = 0; i < N; i++) d[i] = d[i] - k * wc[i];
    };
    comp();
    Vf Yloc = gblur(Ys, h, w, 3.0);
    for (int i = 0; i < N; i++) { Yloc[i] = std::max(Yloc[i], 1e-4f); d[i] = clipf(d[i], -0.6f * Yloc[i], 0.6f * Yloc[i]); }
    comp();
    // 検証
    B vmask(N); for (int i = 0; i < N; i++) vmask[i] = s[i] < 1.1 && !other[i] && dmin[i] > 2.0f;
    double S0 = rv_strength(Ys, vmask, h, w), Sv[4], bestS = INFINITY; const double al[4] = {P[al0], P[al1], P[al2], P[al3]};
    for (int q = 0; q < 4; q++) { Vf Yt(N); float a = (float)al[q]; for (int i = 0; i < N; i++) Yt[i] = Ys[i] - a * d[i]; Sv[q] = rv_strength(Yt, vmask, h, w); bestS = std::min(bestS, Sv[q]); }
    int qa = 3; for (int q = 0; q < 4; q++) if (Sv[q] <= bestS * 1.02) { qa = q; break; }
    if (Sv[qa] >= S0 * P[val_min]) { info[5] = Sv[qa] / std::max(S0, 1e-9); return 3; }
    float af = (float)al[qa]; Vf q2;
    for (int i = 0; i < N; i++) { d[i] = d[i] * af; if (s[i] < 0.8) { float v = d[i] / Yloc[i]; q2.push_back(v * v); } }
    double t_rms = (double)std::sqrt(mean(q2));
    if (t_rms > P[trms_max]) { info[5] = t_rms; return 4; }
    std::memcpy(dout, d.data(), sizeof(float) * N);
    return 0;
}

}  // namespace

extern "C" int br_ring_correct(const float *img, int H, int W, double cx, double cy, double R, const double *nb, int nn, double pk0, double pk1, int trust,
                               double nm0, double nm1, const double *P, const double *T, int *box, float *dout, double *info) {
    return ring_correct(img, H, W, cx, cy, R, nb, nn, pk0, pk1, trust != 0, nm0, nm1, P, T, box, dout, info);
}
