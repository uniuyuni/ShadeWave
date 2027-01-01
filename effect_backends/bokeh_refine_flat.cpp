// 玉ボケ補正の段階 1（cores/bokeh_refine/flatten.py の stage1）の玉ごとの計算の C++ 版。
// prep_ball・finish_ball・_new_edge をそのまま移す。段の並び（stage1 の繰り返し・KD 木・calibrate_k・noise_model）は Python に残す。
// numpy の型に合わせる：float32 の演算は F() で丸める（+−×÷ と sqrt は double で計算して丸めれば float32 の演算と同じ値）。
// 玉の中心 cx, cy は np.float64 なので、座標の計算は double。
// lstsq・行列とベクトルの積・3 個の内積は numpy と同じ Accelerate（dgelsd・dgemv・sdot）を呼ぶ。numpy の C は積和を融合しているので interp と arange は fma で計算する。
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
typedef std::vector<unsigned char> B;
inline double F(double x) { return (double)(float)x; }
inline double clip(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
inline double smooth(double x) { double c = clip(x, 0, 1); return c * c * (3 - 2 * c); }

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
double sum_d(const V &v) { return pw_sum(v.data(), v.size()); }
double sum_f(const V &v) { std::vector<float> f(v.begin(), v.end()); return pw_sum(f.data(), f.size()); }
double mean_f(const V &v) { return F(sum_f(v) / (double)v.size()); }

// np.median：f32 は偶数個で float32 の (a+b)/2、f64 は double の (a+b)/2
double median(V v, bool f32) {
    size_t n = v.size();
    if (!n) return NAN;
    size_t k = n / 2;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    double hi = v[k];
    if (n % 2) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + k);
    return f32 ? F(F(lo + hi) / 2) : (lo + hi) / 2;
}

// np.interp（double）。numpy の C は積和を融合してコンパイルされているので fma で同じ値にする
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

// np.arange(start, stop, step)（float）。numpy の fill は start + i*delta を fma で計算する
V arange(double a, double b, double st) {
    long n = (long)std::ceil((b - a) / st); if (n < 0) n = 0;
    V r(n); if (n > 0) r[0] = a;
    if (n > 1) { r[1] = a + st; double d = r[1] - a; for (long i = 2; i < n; i++) r[i] = std::fma((double)i, d, a); }
    return r;
}

// np.linalg.lstsq と同じ：numpy が使う Accelerate の dgelsd（rcond = eps * max(m, n)）。A は行優先 (m, n)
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
// A (m, n) 行優先 @ x：numpy の matmul と同じ dgemv
V matvec(const V &A, const V &x, int m, int n) { V y(m); cblas_dgemv(CblasRowMajor, CblasNoTrans, m, n, 1.0, A.data(), n, x.data(), 1, 0.0, y.data(), 1); return y; }

cv::Mat matF(const V &v, int h, int w) { cv::Mat m(h, w, CV_32F); for (int i = 0; i < h * w; i++) m.ptr<float>()[i] = (float)v[i]; return m; }
cv::Mat matD(const V &v, int h, int w) { cv::Mat m(h, w, CV_64F); std::memcpy(m.data, v.data(), sizeof(double) * h * w); return m; }
V toV(const cv::Mat &m) {
    V r(m.total());
    if (m.depth() == CV_32F) for (size_t i = 0; i < r.size(); i++) r[i] = m.ptr<float>()[i];
    else for (size_t i = 0; i < r.size(); i++) r[i] = m.ptr<double>()[i];
    return r;
}
// cv2.GaussianBlur(x, (0, 0), sg)：f32 なら CV_32F、f64 なら CV_64F で
V blur(const V &v, int h, int w, double sg, bool f32, int border = cv::BORDER_DEFAULT) {
    cv::Mat s = f32 ? matF(v, h, w) : matD(v, h, w), d;
    cv::GaussianBlur(s, d, cv::Size(0, 0), sg, 0, border);
    return toV(d);
}

struct Ctx {
    const float *img; int H, W; const unsigned char *clipm; double nm0, nm1; const double *P;
};
// config.FlatParams の並び（flat_native.py の _FP と同じ）
enum { bg_gap, bg_w, nt_, out_a0_lo, out_a0_hi, out_m1, out_m2, out_rms, rim_max, arc_min, shade_strength, pip_k0, pip_k1, search_r, wide_r,
       wide_trust, ring_pen, ring_min_R, ring_min_expl, pip_zone, pip_rad, pip_sg, pip_k_sig, rim_strength, rim_in0, rim_in1, sg_t, fade_px,
       lp_sigma, loose_taper, fmax, prot_k, prot_cap, prot_frac, prot_sigma, prot_dilate, prot_min_area, max_prot_frac, trms_max, gate_iter,
       refine_passes, trms_res, trms_expl, rim_w_min, rim_max_hi, rim_big_R, rim_edge_min, rim_arc_min, NP };

enum { OK = 0, S_EDGE, S_ANN, S_HIDDEN, S_LVL, S_OUTLINE, S_EDGE_W, S_RIM, S_ARC, S_DETAIL, S_TRMS };

const float LUMA[3] = {0.2880f, 0.7119f, 0.0001f};

struct St {
    int x0, x1, y0, y1, h, w;
    double cx, cy, R, ctrx, ctry;
    std::vector<float> sub; V Ysub, Yb, dx, dy, s, M0, plane, rel, neg, sb, p, arcA, rv;
    std::vector<float> xv, yv;
    B other, core, vm, clipw;
    bool has_neg = false, has_clipw = false, donut = false;
    double L, s_c, a0, edge_w, c5[5], hh, ux, uy, wide[3];
    bool has_rc = false, has_wpip = false;
    double xe, ye, expl;
    V ring, wpip, ringM;
};

// ---------------------------------------------------------------- 外形
bool r50_fit(const V &Yb, const B &other, int h, int w, double cx0, double cy0, double R, double L0, int nt, double c[5], double &okf, double &rms) {
    V rr = arange(0.4 * R, 1.6 * R, 0.5); int nr = rr.size();
    V th(nt); for (int j = 0; j < nt; j++) th[j] = j * (2 * M_PI / nt);
    cv::Mat X(nr, nt, CV_32F), Y(nr, nt, CV_32F);
    for (int i = 0; i < nr; i++) for (int j = 0; j < nt; j++) {
        X.at<float>(i, j) = (float)(cx0 + rr[i] * std::cos(th[j])); Y.at<float>(i, j) = (float)(cy0 + rr[i] * std::sin(th[j]));
    }
    cv::Mat Pm, Om, Ybm = matF(Yb, h, w), Yg, ot(h, w, CV_32F);
    cv::GaussianBlur(Ybm, Yg, cv::Size(0, 0), 1.0);
    cv::remap(Yg, Pm, X, Y, cv::INTER_LINEAR);
    for (int i = 0; i < h * w; i++) ot.ptr<float>()[i] = other[i] ? 1.f : 0.f;
    cv::remap(ot, Om, X, Y, cv::INTER_LINEAR);
    float hl = (float)(0.5 * L0), t01 = (float)0.01;
    int start = std::lower_bound(rr.begin(), rr.end(), 0.55 * R) - rr.begin();
    V r50(nt, NAN);
    for (int j = 0; j < nt; j++) {
        int k = -1;
        for (int i = start; i < nr; i++) if (Pm.at<float>(i, j) < hl) { k = i; break; }
        if (k < 0 || k == 0) continue;
        bool hid = false;
        for (int i = 0; i < std::min(k + 3, nr); i++) if (Om.at<float>(i, j) > t01) { hid = true; break; }
        if (hid) continue;
        double a = Pm.at<float>(k - 1, j), bb = Pm.at<float>(k, j);
        double num = F(0.5 * F(a - hl)), den = F(a - bb);
        double q = den > 1e-9 ? F(num / den) : F(num / F(1e-9));
        r50[j] = rr[k - 1] + q;
    }
    int nok = 0; for (double v : r50) nok += !std::isnan(v);
    okf = (double)nok / nt;
    if (okf < 0.4) return false;
    std::vector<V> Bc(nt, V(5)); V Bf(nt * 5);
    for (int j = 0; j < nt; j++) { Bc[j] = {1.0, std::cos(th[j]), std::sin(th[j]), std::cos(2 * th[j]), std::sin(2 * th[j])}; for (int q = 0; q < 5; q++) Bf[j * 5 + q] = Bc[j][q]; }
    V wv(nt), res(nt), cc;
    for (int j = 0; j < nt; j++) wv[j] = std::isnan(r50[j]) ? 0 : 1;
    for (int it = 0; it < 4; it++) {
        V A(nt * 5), bv(nt);
        for (int j = 0; j < nt; j++) { for (int q = 0; q < 5; q++) A[j * 5 + q] = Bc[j][q] * wv[j]; bv[j] = (std::isnan(r50[j]) ? 0 : r50[j]) * wv[j]; }
        cc = lstsq(A, bv, nt, 5);
        V ar, Bcv = matvec(Bf, cc, nt, 5);
        for (int j = 0; j < nt; j++) {
            double bc = Bcv[j];
            res[j] = std::isnan(r50[j]) ? 0 : r50[j] - bc;
            if (!std::isnan(r50[j])) ar.push_back(std::fabs(res[j]));
        }
        double sd = 1.4826 * median(ar, false) + 0.2;
        for (int j = 0; j < nt; j++) { double z = res[j] / (2 * sd); wv[j] = (std::isnan(r50[j]) ? 0.0 : 1.0) / (1 + z * z); }
    }
    V wr(nt); for (int j = 0; j < nt; j++) wr[j] = wv[j] * (res[j] * res[j]);
    rms = std::sqrt(sum_d(wr) / std::max(sum_d(wv), 1e-9)) / R;
    for (int q = 0; q < 5; q++) c[q] = cc[q];
    return true;
}

bool r50_fit_ridge(const V &Yb, const B &other, int h, int w, double cx0, double cy0, double R, double L0, int nt, double c[5], double &okf, double &rms, double lam = 25.0) {
    V rr = arange(0.55 * R, 1.45 * R, 0.5); int nr = rr.size();
    V th(nt); for (int j = 0; j < nt; j++) th[j] = j * (2 * M_PI / nt);
    cv::Mat X(nr, nt, CV_32F), Y(nr, nt, CV_32F);
    for (int i = 0; i < nr; i++) for (int j = 0; j < nt; j++) {
        X.at<float>(i, j) = (float)(cx0 + rr[i] * std::cos(th[j])); Y.at<float>(i, j) = (float)(cy0 + rr[i] * std::sin(th[j]));
    }
    cv::Mat Pm, Om, Ybm = matF(Yb, h, w), Yg, ou(h, w, CV_8U), od, odf;
    cv::GaussianBlur(Ybm, Yg, cv::Size(0, 0), 1.0);
    cv::remap(Yg, Pm, X, Y, cv::INTER_LINEAR);
    for (int i = 0; i < h * w; i++) ou.data[i] = other[i];
    cv::dilate(ou, od, cv::Mat::ones(3, 3, CV_8U)); od.convertTo(odf, CV_32F);
    cv::remap(odf, Om, X, Y, cv::INTER_LINEAR);
    const int st = 3; int nd = nr - 2 * st;
    if (nd < 3) { okf = 0; return false; }
    float t01 = (float)0.01, lo = (float)(0.2 * L0), hi = (float)(1.6 * L0);
    V r50(nt); std::vector<bool> ok(nt);
    auto dif = [&](int i, int j) { return F((double)Pm.at<float>(i, j) - Pm.at<float>(i + 2 * st, j)); };
    for (int j = 0; j < nt; j++) {
        int k = 0; double best = dif(0, j);
        for (int i = 1; i < nd; i++) { double d = dif(i, j); if (d > best) { best = d; k = i; } }
        int kk = k + st; double pos = rr[kk];
        bool o = best > lo && best < hi && k > 0 && k < nd - 1;
        for (int dk = -3; dk <= 3; dk++) { int r = std::min(std::max(kk + dk, 0), nr - 1); if (Om.at<float>(r, j) > t01) o = false; }
        int km = std::min(std::max(k, 1), nd - 2);
        double y0 = dif(km - 1, j), y1 = dif(km, j), y2 = dif(km + 1, j);
        double den = F(F(y0 - F(2 * y1)) + y2);
        double off = std::fabs(den) > (double)(float)1e-12 ? F(F(0.5 * F(y0 - y2)) / den) : 0.0;
        r50[j] = pos + F(clip(off, -1, 1) * 0.5);
        ok[j] = o && std::isfinite(r50[j]);
    }
    int nok = 0; for (bool v : ok) nok += v;
    okf = (double)nok / nt;
    if (okf < 0.2) return false;
    std::vector<V> Bc(nt, V(5)); V Bf(nt * 5);
    for (int j = 0; j < nt; j++) { Bc[j] = {1.0, std::cos(th[j]), std::sin(th[j]), std::cos(2 * th[j]), std::sin(2 * th[j])}; for (int q = 0; q < 5; q++) Bf[j * 5 + q] = Bc[j][q]; }
    double sc = std::pow(nt / 180.0, 0.5), pen[5] = {0 * sc, lam * 0.2 * sc, lam * 0.2 * sc, lam * sc, lam * sc};
    V wv(nt), res(nt), cc;
    for (int j = 0; j < nt; j++) wv[j] = ok[j];
    for (int it = 0; it < 4; it++) {
        V A((nt + 5) * 5, 0.0), bv(nt + 5, 0.0);
        for (int j = 0; j < nt; j++) { for (int q = 0; q < 5; q++) A[j * 5 + q] = Bc[j][q] * wv[j]; bv[j] = (ok[j] ? r50[j] : 0) * wv[j]; }
        for (int q = 0; q < 5; q++) A[(nt + q) * 5 + q] = pen[q];
        cc = lstsq(A, bv, nt + 5, 5);
        V ar, Bcv = matvec(Bf, cc, nt, 5);
        for (int j = 0; j < nt; j++) {
            double bc = Bcv[j];
            res[j] = ok[j] ? r50[j] - bc : 0;
            if (ok[j]) ar.push_back(std::fabs(res[j]));
        }
        double sd = 1.4826 * median(ar, false) + 0.2;
        for (int j = 0; j < nt; j++) { double z = res[j] / (2 * sd); wv[j] = (ok[j] ? 1.0 : 0.0) / (1 + z * z); }
    }
    V wr(nt); for (int j = 0; j < nt; j++) wr[j] = wv[j] * (res[j] * res[j]);
    rms = std::sqrt(sum_d(wr) / std::max(sum_d(wv), 1e-9)) / R;
    for (int q = 0; q < 5; q++) c[q] = cc[q];
    return true;
}

// ---------------------------------------------------------------- 偏心中心まわりの動径波
struct Score {
    const std::vector<float> &xv, &yv; const V &rv; std::vector<long> k; V sm; std::vector<long> n; V tmp;
    Score(const std::vector<float> &x, const std::vector<float> &y, const V &r) : xv(x), yv(y), rv(r), k(x.size()) {}
    double operator()(double cx, double cy, double binw = 0.7) {
        size_t m = xv.size(); long km = -1;
        for (size_t i = 0; i < m; i++) { k[i] = (long)(std::hypot((double)xv[i] - cx, (double)yv[i] - cy) / binw); km = std::max(km, k[i]); }
        n.assign(km + 1, 0); sm.assign(km + 1, 0.0);
        for (size_t i = 0; i < m; i++) { n[k[i]]++; sm[k[i]] += rv[i]; }
        tmp.resize(km + 1);
        for (long j = 0; j <= km; j++) tmp[j] = n[j] > 3 ? sm[j] * sm[j] / (double)std::max(n[j], 1L) : 0.0;
        return sum_d(tmp);
    }
};
double tot_rv(const V &rv) { V q(rv.size()); for (size_t i = 0; i < rv.size(); i++) q[i] = rv[i] * rv[i]; return sum_d(q) + 1e-12; }

void search_center(Score &S, double cx0, double cy0, double R, double rad, double step, double pen, const double *pc, double &bx, double &by, double &bs) {
    double tot = tot_rv(S.rv), st = step * R; int n = (int)std::nearbyint(rad / step);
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
    double tot = tot_rv(S.rv);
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

// _ring_profile（r_img は double）。戻りは float32 の値
V ring_profile(const V &rimg, const V &rel, const B &valid, double taper, int h, int w, double binw = 0.5, int minc = 5, double hp = 4.0) {
    size_t N = rimg.size(); long kmax = 0;
    std::vector<long> k(N);
    for (size_t i = 0; i < N; i++) { k[i] = (long)(rimg[i] / binw); kmax = std::max(kmax, k[i]); }
    long nb = kmax + 2;
    std::vector<V> bins(nb);
    for (size_t i = 0; i < N; i++) if (valid[i]) bins[k[i]].push_back(rel[i]);
    V prof(nb, NAN); V cg, pg;
    for (long j = 0; j < nb; j++) if ((long)bins[j].size() >= minc) prof[j] = median(bins[j], false);
    V cen(nb); for (long j = 0; j < nb; j++) cen[j] = (j + 0.5) * binw;
    for (long j = 0; j < nb; j++) if (!std::isnan(prof[j])) { cg.push_back(cen[j]); pg.push_back(prof[j]); }
    if (cg.size() < 4) return V(N, 0.0);
    double hi = cg.back();
    V pf(nb); for (long j = 0; j < nb; j++) pf[j] = F(interp1(cen[j], cg, pg));
    V p1 = blur(pf, 1, nb, 0.6, true, cv::BORDER_REPLICATE), p2 = blur(p1, 1, nb, hp / binw, true, cv::BORDER_REPLICATE);
    for (long j = 0; j < nb; j++) pf[j] = F(p1[j] - p2[j]);
    V ring(N);
    for (size_t i = 0; i < N; i++) {
        double r = interp1(rimg[i], cen, pf), fade = clip((hi + 1.0 - rimg[i]) / 2.0, 0, 1);
        if (taper > 0) fade = fade * clip((hi - rimg[i]) / taper, 0, 1);
        ring[i] = F(r * fade);
    }
    return ring;
}

V soft(const B &bad, int h, int w, double sg) {
    V n(h * w); bool any = false;
    for (int i = 0; i < h * w; i++) { n[i] = bad[i] ? 0.0 : 1.0; any |= (bool)bad[i]; }
    if (!any) return n;
    cv::Mat m = matF(n, h, w), e, g;
    cv::erode(m, e, cv::Mat::ones(3, 3, CV_8U));
    cv::GaussianBlur(e, g, cv::Size(0, 0), sg);
    V r = toV(g); for (auto &v : r) { v = clip(v, 0, 1); v = F(v * v); }
    return r;
}

// ---------------------------------------------------------------- 玉ボケ 1 個の解析（prep_ball）
int prep_ball(const Ctx &c, St &t, double cx, double cy, double R, const double *nb, int nn, bool loose, bool lenient, const float *NF, const St *own,
              double fx, double fy, double fh) {
    const double *P = c.P; int H = c.H, W = c.W;
    double ext = R + P[bg_gap] + P[bg_w] + 2;
    int x0 = (int)std::floor(cx - ext), x1 = (int)std::ceil(cx + ext) + 1, y0 = (int)std::floor(cy - ext), y1 = (int)std::ceil(cy + ext) + 1;
    if (x0 < 0 || y0 < 0 || x1 > W || y1 > H) return S_EDGE;
    int h = y1 - y0, w = x1 - x0, N = h * w;
    t.x0 = x0; t.x1 = x1; t.y0 = y0; t.y1 = y1; t.h = h; t.w = w; t.cx = cx; t.cy = cy; t.R = R;
    t.sub.resize(N * 3);
    for (int y = 0; y < h; y++) std::memcpy(&t.sub[y * w * 3], c.img + ((size_t)(y0 + y) * W + x0) * 3, sizeof(float) * w * 3);
    t.dx.resize(N); t.dy.resize(N); V dist(N); t.other.assign(N, 0);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int i = y * w + x; t.dx[i] = (double)(x0 + x) - cx; t.dy[i] = (double)(y0 + y) - cy; dist[i] = std::hypot(t.dx[i], t.dy[i]);
    }
    t.has_clipw = false;
    if (c.clipm) {
        cv::Mat cm(h, w, CV_8U); bool any = false;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { cm.at<uchar>(y, x) = c.clipm[(size_t)(y0 + y) * W + x0 + x]; any |= (bool)cm.at<uchar>(y, x); }
        if (any) { cv::Mat d; cv::dilate(cm, d, cv::Mat::ones(5, 5, CV_8U)); t.clipw.assign(d.data, d.data + N); for (auto &v : t.clipw) v = v != 0; t.has_clipw = true; }
    }
    for (int q = 0; q < nn; q++) {
        double nx = nb[3 * q], ny = nb[3 * q + 1], nr = nb[3 * q + 2];
        if (std::hypot(nx - cx, ny - cy) < R + nr + P[bg_gap] + P[bg_w] + 4)
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
                if (std::hypot((double)(x0 + x) - nx, (double)(y0 + y) - ny) < nr + 3.0) t.other[y * w + x] = 1;
    }
    B ann(N); int nann = 0;
    for (int i = 0; i < N; i++) { ann[i] = dist[i] > R + P[bg_gap] && dist[i] < R + P[bg_gap] + P[bg_w] && !t.other[i]; nann += ann[i]; }
    if (nann < 40) return S_ANN;
    t.Ysub.resize(N);
    for (int i = 0; i < N; i++) { const float *s = &t.sub[3 * i]; t.Ysub[i] = (double)((s[0] * LUMA[0] + s[1] * LUMA[1]) + s[2] * LUMA[2]); }
    bool useNF = false;
    if (NF) for (int y = 0; y < h && !useNF; y++) for (int x = 0; x < w; x++) {
        double v = (double)NF[(size_t)(y0 + y) * W + x0 + x] - (own ? own->M0[y * w + x] : 0.0);
        if (v != 0) { useNF = true; break; }
    }
    double bgY; V Yeff(N);
    t.has_neg = useNF;
    if (useNF) {
        t.neg.resize(N); V a;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int i = y * w + x; double v = NF[(size_t)(y0 + y) * W + x0 + x];
            if (own) v = F(v - own->M0[i]);
            t.neg[i] = v; Yeff[i] = F(t.Ysub[i] - v);
        }
        for (int i = 0; i < N; i++) if (ann[i]) a.push_back(Yeff[i]);
        bgY = median(a, true);
    } else {
        float bg[3];
        for (int ch = 0; ch < 3; ch++) { V a; for (int i = 0; i < N; i++) if (ann[i]) a.push_back(t.sub[3 * i + ch]); bg[ch] = (float)median(a, true); }
        Yeff = t.Ysub; bgY = (double)cblas_sdot(3, bg, 1, LUMA, 1);      // bg @ LUMA（numpy は Accelerate の sdot）
    }
    t.Yb.resize(N); for (int i = 0; i < N; i++) t.Yb[i] = F(Yeff[i] - F(bgY));
    t.core.assign(N, 0); int nc = 0;
    for (double fr : {0.6, 0.8, 1.0}) {
        nc = 0; for (int i = 0; i < N; i++) { t.core[i] = dist[i] < fr * R && !t.other[i]; nc += t.core[i]; }
        if (nc >= 30 || !loose) break;
    }
    if (nc < 30) return S_HIDDEN;
    V a; for (int i = 0; i < N; i++) if (t.core[i]) a.push_back(t.Yb[i]);
    double L0 = median(a, true);
    if (L0 <= 1e-5) return S_LVL;
    t.ctrx = cx - x0; t.ctry = cy - y0;
    double okf, orms; double *c5 = t.c5;
    bool fit = loose ? r50_fit_ridge(t.Yb, t.other, h, w, t.ctrx, t.ctry, R, L0, (int)P[nt_], c5, okf, orms)
                     : r50_fit(t.Yb, t.other, h, w, t.ctrx, t.ctry, R, L0, (int)P[nt_], c5, okf, orms);
    if (!fit) return S_OUTLINE;
    if (!(P[out_a0_lo] < c5[0] / R && c5[0] / R < P[out_a0_hi]) || std::hypot(c5[1], c5[2]) > P[out_m1] * R || std::hypot(c5[3], c5[4]) > P[out_m2] * R ||
        orms > (loose ? 0.18 : P[out_rms])) return S_OUTLINE;
    t.s.resize(N);
    for (int i = 0; i < N; i++) {
        double an = std::atan2(t.dy[i], t.dx[i]);
        double r50 = c5[0] + c5[1] * std::cos(an) + c5[2] * std::sin(an) + c5[3] * std::cos(2 * an) + c5[4] * std::sin(2 * an);
        t.s[i] = dist[i] / std::max(r50, 1.0);
    }
    double a0 = c5[0], ds = 0.5 / a0; int nb_ = (int)(1.5 / ds) + 1;
    t.a0 = a0; t.sb.resize(nb_); for (int j = 0; j < nb_; j++) t.sb[j] = (j + 0.5) * ds;
    std::vector<std::vector<float>> bins(nb_);
    for (int i = 0; i < N; i++) if (!t.other[i] && t.s[i] < 1.5) bins[std::min((int)(t.s[i] / ds), nb_ - 1)].push_back((float)t.Yb[i]);
    V pr(nb_), sg, pg;
    for (int j = 0; j < nb_; j++) {
        auto &b = bins[j]; size_t n = b.size();
        if (!n) { pr[j] = NAN; continue; }
        std::sort(b.begin(), b.end());
        pr[j] = F(0.5 * F((double)b[(n - 1) / 2] + b[n / 2]));
        sg.push_back(t.sb[j]); pg.push_back(pr[j]);
    }
    V p(nb_); for (int j = 0; j < nb_; j++) p[j] = F(interp1(t.sb[j], sg, pg));
    p = blur(p, 1, nb_, 1.0 / 0.5, true, cv::BORDER_REPLICATE);
    t.p = p; const V &sb = t.sb;
    a.clear(); for (int j = 0; j < nb_; j++) if (sb[j] < 0.6) a.push_back(p[j]);
    double L = median(a, true); t.L = L;
    int kc = -1;
    for (int j = 0; j < nb_; j++) if (p[j] >= F(L) && sb[j] > 0.5 && sb[j] < 1.1) kc = j + 1;
    if (kc < 0) { kc = 0; for (int j = 0; j < nb_; j++) if (sb[j] > 0.5 && p[j] < F(0.97 * L)) { kc = j; break; } }
    double s_c = sb[std::min(kc, nb_ - 1)]; t.s_c = s_c;
    int o = -1, i8 = -1;
    for (int j = 0; j < nb_; j++) if (sb[j] > s_c && p[j] < F(0.2 * L)) { o = j; break; }
    for (int j = 0; j < nb_; j++) if (sb[j] >= s_c && p[j] < F(0.8 * L)) { i8 = j; break; }
    double edge_w = (o >= 0 && i8 >= 0) ? (sb[o] - sb[i8]) * a0 : 0.0; t.edge_w = edge_w;
    if (edge_w < 1.2) return S_EDGE_W;
    double pmx = -INFINITY; bool anyr = false;
    for (int j = 0; j < nb_; j++) if (sb[j] > 0.5 && sb[j] <= s_c) { pmx = std::max(pmx, p[j]); anyr = true; }
    double rimv = anyr ? F(pmx / F(L)) : 1.0;
    bool donut = rimv > P[rim_max]; t.donut = donut;
    if (donut && !lenient) return S_RIM;
    if (donut) {
        double pk_ = anyr ? pmx : L; int cnt = 0;
        for (int j = 0; j < nb_; j++) if (p[j] > F(L + 0.5 * (pk_ - L)) && sb[j] > 0.5 && sb[j] <= s_c + 0.05) cnt++;
        double rim_w = cnt * ds * a0;
        if (!(rim_w >= std::max(P[rim_w_min], 0.1 * R) && (edge_w >= P[rim_edge_min] || (R >= P[rim_big_R] && edge_w >= 1.4)) && rimv <= P[rim_max_hi])) return S_RIM;
    }
    // 傾き平面
    std::vector<int> mi; for (int i = 0; i < N; i++) if (t.s[i] < 0.8 && !t.other[i]) mi.push_back(i);
    int m = mi.size(); V rel0(m), G(m * 3), wv(m, 1.0), ab, rs(m);
    for (int q = 0; q < m; q++) {
        int i = mi[q]; rel0[q] = t.Yb[i] / std::max(interp1(t.s[i], sb, p), 1e-6) - 1;
        G[3 * q] = t.dx[i] / a0; G[3 * q + 1] = t.dy[i] / a0; G[3 * q + 2] = 1.0;
    }
    for (int it = 0; it < 3; it++) {
        V A(m * 3), bv(m);
        for (int q = 0; q < m; q++) { for (int z = 0; z < 3; z++) A[3 * q + z] = G[3 * q + z] * wv[q]; bv[q] = rel0[q] * wv[q]; }
        ab = lstsq(A, bv, m, 3);
        V ar(m), Gab = matvec(G, ab, m, 3);
        for (int q = 0; q < m; q++) { rs[q] = rel0[q] - Gab[q]; ar[q] = std::fabs(rs[q]); }
        double sd = 1.4826 * median(ar, false) + 1e-4;
        for (int q = 0; q < m; q++) { double z = rs[q] / (2 * sd); wv[q] = 1 / (1 + z * z); }
    }
    t.plane.resize(N); t.M0.resize(N); t.rel.resize(N);
    double lim = 1e-6 * std::max(L, 1e-6);
    for (int i = 0; i < N; i++) {
        t.plane[i] = clip(P[shade_strength] * (ab[0] * t.dx[i] + ab[1] * t.dy[i]) / a0, -0.5, 0.5);
        t.M0[i] = F(interp1(t.s[i], sb, p)) * (1 + t.plane[i]);
        t.rel[i] = clip(t.Yb[i] / std::max(t.M0[i], lim) - 1, -1.5, 1.5);
    }
    t.vm.assign(N, 0);
    for (int i = 0; i < N; i++) {
        bool v = t.s[i] < 0.93 && !t.other[i] && t.M0[i] > 0.35 * L;
        if (t.has_neg) v = v && t.M0[i] > 0.75 * (t.M0[i] + std::max(t.neg[i], 0.0));
        t.vm[i] = v;
    }
    V rb = blur(t.rel, h, w, 0.8, false);
    t.xv.clear(); t.yv.clear(); t.rv.clear();
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (t.vm[y * w + x]) { t.xv.push_back((float)x); t.yv.push_back((float)y); t.rv.push_back(rb[y * w + x]); }
    t.hh = fh; t.ux = fx / std::max(fh, 1e-6); t.uy = fy / std::max(fh, 1e-6);
    // 外形の弧の支持
    const int nA = 72; V thA(nA), r50A(nA);
    for (int j = 0; j < nA; j++) { thA[j] = j * (2 * M_PI / nA); r50A[j] = c5[0] + c5[1] * std::cos(thA[j]) + c5[2] * std::sin(thA[j]) + c5[3] * std::cos(2 * thA[j]) + c5[4] * std::sin(2 * thA[j]); }
    cv::Mat Yg1, Ybm = matF(t.Yb, h, w); cv::GaussianBlur(Ybm, Yg1, cv::Size(0, 0), 1.0);
    auto smp = [&](double dr) {
        cv::Mat X(1, nA, CV_32F), Y(1, nA, CV_32F), o;
        for (int j = 0; j < nA; j++) { double rr = r50A[j] + dr; X.at<float>(0, j) = (float)(t.ctrx + rr * std::cos(thA[j])); Y.at<float>(0, j) = (float)(t.ctry + rr * std::sin(thA[j])); }
        cv::remap(Yg1, o, X, Y, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        return toV(o);
    };
    V s1 = smp(-2.0), s2 = smp(2.0), Sa0(nA), Sa(nA);
    for (int j = 0; j < nA; j++) Sa0[j] = F(s1[j] - s2[j]);
    for (int j = 0; j < nA; j++) { double q[3] = {Sa0[(j + 1) % nA], Sa0[j], Sa0[(j + nA - 1) % nA]}; std::sort(q, q + 3); Sa[j] = q[1]; }
    double Eh; V e1, e2;
    for (int j = 0; j < nb_; j++) { if (sb[j] > 0.7 && sb[j] < 1.0) e1.push_back(p[j]); if (sb[j] > 1.15 && sb[j] < 1.3) e2.push_back(p[j]); }
    if (!e2.empty()) Eh = std::max(F(*std::max_element(e1.begin(), e1.end()) - mean_f(e2)), 1e-6); else Eh = L;
    Eh = std::max(Eh, 0.5 * L);
    V Aq3(3 * nA);
    for (int j = 0; j < nA; j++) {
        double q = clip(F(F(F(Sa[j] / F(Eh)) - F(0.25)) / F(0.35)), 0, 1);
        q = F(F(q * q) * F(3 - F(2 * q)));
        Aq3[j] = Aq3[j + nA] = Aq3[j + 2 * nA] = q;
    }
    V Ab = blur(Aq3, 1, 3 * nA, 2.0, true);
    t.arcA.assign(Ab.begin() + nA, Ab.begin() + 2 * nA);
    double arc_frac = mean_f(t.arcA);
    if (loose && arc_frac < P[arc_min]) return S_ARC;
    if (donut && arc_frac < P[rim_arc_min]) return S_RIM;
    if (loose) { t.wide[0] = t.wide[1] = t.wide[2] = 0; }
    else {
        Score S(t.xv, t.yv, t.rv); double wx, wy, ws;
        search_center(S, t.ctrx, t.ctry, R, P[wide_r], 0.11, 0.0, nullptr, wx, wy, ws);
        t.wide[0] = wx - t.ctrx; t.wide[1] = wy - t.ctry; t.wide[2] = ws;
    }
    return OK;
}

// ---------------------------------------------------------------- finish_ball
int finish_ball(const Ctx &c, St &t, int phase, double pk0, double pk1, bool trust, bool clean, const float *RF, const float *NF2, bool lenient, double *fout, double *ce) {
    const double *P = c.P; int h = t.h, w = t.w, N = h * w, nb_ = t.sb.size();
    const V &sb = t.sb, &p = t.p; double L = t.L, s_c = t.s_c, a0 = t.a0, R = t.R;
    bool loose = !clean;
    V g(nb_), pt(nb_);
    for (int j = 0; j < nb_; j++) { double q = clip((sb[j] - P[rim_in0]) / (P[rim_in1] - P[rim_in0]), 0, 1); g[j] = q * q * (3 - 2 * q); }
    double wf = P[loose_taper];
    auto wgs = [&](double x) { return 1 - smooth((x - (s_c - wf)) / (wf + P[fade_px] / a0)); };
    for (int j = 0; j < nb_; j++) {
        if (loose) { double ptf = L + (1 - P[rim_strength]) * g[j] * F(p[j] - F(L)); pt[j] = F(p[j] - (p[j] - ptf) * wgs(sb[j])); }
        else pt[j] = sb[j] < s_c ? F(L + (1 - P[rim_strength]) * g[j] * F(p[j] - F(L))) : p[j];
    }
    V M(N); for (int i = 0; i < N; i++) M[i] = F(interp1(t.s[i], sb, pt)) * (1 + t.plane[i]);
    if (!t.has_rc) {
        double e = pk0 * t.hh + pk1, px = t.ctrx + e * R * t.ux, py = t.ctry + e * R * t.uy;
        if (trust && t.wide[2] >= P[wide_trust]) { px = t.ctrx + t.wide[0]; py = t.ctry + t.wide[1]; }
        Score S(t.xv, t.yv, t.rv); double pc[2] = {px, py}, xe, ye, expl;
        search_center(S, px, py, R, P[search_r], 0.06, P[ring_pen], pc, xe, ye, expl);
        refine_center(S, xe, ye, expl);
        t.xe = xe; t.ye = ye; t.expl = expl;
        t.ring.assign(N, 0.0);
        if (expl >= P[ring_min_expl] && R >= P[ring_min_R]) {
            V re(N); B valid(N);
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; re[i] = std::hypot((double)x - xe, (double)y - ye); valid[i] = t.vm[i] && re[i] > P[pip_rad] + 1.0; }
            t.ring = ring_profile(re, t.rel, valid, (clean && !t.has_neg) ? 0.0 : 6.0, h, w);
            for (int i = 0; i < N; i++) t.ring[i] = t.ring[i] * clip((re[i] - 3.0) / 3.0, 0, 1);
        }
        t.has_wpip = false;
        if (R >= P[ring_min_R]) {
            V rel2(N);
            for (int i = 0; i < N; i++) rel2[i] = clip(t.Yb[i] / std::max(t.M0[i] * (1 + t.ring[i]), 1e-6 * L) - 1, -1.5, 1.5);
            V sm2 = blur(rel2, h, w, 1.0, false);
            int am = 0; double amv = -INFINITY; bool anyz = false;          // np.argmax(np.where(zone, sm2, -9))：最初の最大
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                int i = y * w + x;
                bool z = std::hypot((double)x - xe, (double)y - ye) < P[pip_zone] * R && t.s[i] < 0.9 && !t.other[i];
                double v = z ? sm2[i] : -9; anyz |= z; if (v > amv) { amv = v; am = i; }
            }
            if (anyz) {
                int py_ = am / w, px_ = am % w;
                double nz = 0.75 * std::sqrt(c.nm0 + c.nm1 * L) / L;
                if (amv > P[pip_k_sig] * nz + 0.03) {
                    V offs = arange(-2, 2.01, 0.5);
                    double best = -1, qx = px_, qy = py_;
                    std::vector<long> n; V sm, tmp;
                    for (double iy : offs) for (double ix : offs) {
                        double cxq = px_ + ix, cyq = py_ + iy; long km = -1;
                        std::vector<long> kk; V vv;
                        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                            int i = y * w + x; double rr = std::hypot((double)x - cxq, (double)y - cyq);
                            if (rr < P[pip_rad] && !t.other[i]) { long k = (long)(rr / 0.5); kk.push_back(k); vv.push_back(rel2[i]); km = std::max(km, k); }
                        }
                        n.assign(km + 1, 0); sm.assign(km + 1, 0.0);
                        for (size_t q = 0; q < kk.size(); q++) { n[kk[q]]++; sm[kk[q]] += vv[q]; }
                        tmp.resize(km + 1);
                        for (long j = 0; j <= km; j++) tmp[j] = n[j] > 2 ? sm[j] * sm[j] / (double)std::max(n[j], 1L) : 0.0;
                        double sc = sum_d(tmp);
                        if (sc > best) { best = sc; qx = cxq; qy = cyq; }
                    }
                    t.wpip.resize(N); t.has_wpip = true;
                    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
                        t.wpip[y * w + x] = F(clip((P[pip_rad] + 1.5 - std::hypot((double)x - qx, (double)y - qy)) / 1.5, 0, 1));
                }
            }
        }
        t.has_rc = true;
    }
    if (phase == 1) return OK;
    if (clean && !t.has_neg) RF = NF2 = nullptr;      // stage1：孤立で引き算なしの玉は RFneg・NF2 を使わない
    const V &ring = t.ring, &M0 = t.M0, &s = t.s;
    bool d64 = RF != nullptr;                       // RFneg（float64）を引くと Dres は float64
    V D(N);
    for (int i = 0; i < N; i++) D[i] = F(t.Yb[i] - M0[i] * (1 + ring[i]));
    if (RF) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; D[i] = D[i] - ((double)RF[(size_t)(t.y0 + y) * c.W + t.x0 + x] - t.ringM[i]); }
    if (NF2) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int i = y * w + x; D[i] = D[i] * (M0[i] * M0[i] / (double)std::max(NF2[(size_t)(t.y0 + y) * c.W + t.x0 + x], (float)1e-12)); }
    if (NF2) d64 = true;
    auto R32 = [&](V &v) { if (!d64) for (auto &q : v) q = F(q); };
    V Ytot = blur(t.Ysub, h, w, P[sg_t], true); for (auto &q : Ytot) q = std::max(q, F(1e-4));
    V hb = blur(D, h, w, P[prot_sigma], !d64), hf(N);
    for (int i = 0; i < N; i++) hf[i] = D[i] - hb[i];
    R32(hf);
    V sig_nm(N); for (int i = 0; i < N; i++) sig_nm[i] = F(0.75 * F(std::sqrt(F(F(c.nm0) + F(F(c.nm1) * Ytot[i])))));
    V hc; for (int i = 0; i < N; i++) if (t.core[i]) hc.push_back(hf[i]);
    double mh = median(hc, !d64); for (auto &q : hc) q = d64 ? std::fabs(q - mh) : std::fabs(F(q - mh));
    double sig_loc = 1.4826 * median(hc, !d64);
    V thr(N);
    for (int i = 0; i < N; i++) thr[i] = std::max(std::min(F(F(P[prot_k]) * std::min(sig_nm[i], F(sig_loc))), F(P[prot_cap] * L)), F(P[prot_frac] * L));
    V wedge(N), warc;
    for (int i = 0; i < N; i++) { double q = 1 - clip((s[i] - s_c) * a0 / P[fade_px], 0, 1); wedge[i] = q * q * (3 - 2 * q); }
    if (loose) {
        warc.resize(N); const int nA = t.arcA.size(); V xp(nA + 1), fp(nA + 1);
        for (int j = 0; j < nA; j++) { xp[j] = j * (2 * M_PI / nA); fp[j] = t.arcA[j]; }
        xp[nA] = 2 * M_PI; fp[nA] = t.arcA[0];
        for (int i = 0; i < N; i++) {
            wedge[i] = F(wgs(s[i]));
            double an = std::fmod(std::atan2(t.dy[i], t.dx[i]), 2 * M_PI); if (an != 0 && an < 0) an += 2 * M_PI; if (an == 0) an = 0.0;
            double Ath = interp1(an, xp, fp);
            warc[i] = F(1 - (1 - Ath) * smooth((s[i] - 0.45) / 0.5));
            wedge[i] = F(wedge[i] * warc[i]);
        }
    }
    cv::Mat prot(h, w, CV_8U);
    for (int i = 0; i < N; i++) prot.data[i] = std::fabs(hf[i]) > thr[i] && s[i] < s_c + P[fade_px] / a0;
    if (cv::countNonZero(prot)) {
        cv::Mat lab, stt, cen; int n_ = cv::connectedComponentsWithStats(prot, lab, stt, cen, 8);
        std::vector<char> big(n_, 0); for (int q = 1; q < n_; q++) big[q] = stt.at<int>(q, cv::CC_STAT_AREA) >= (int)P[prot_min_area];
        for (int i = 0; i < N; i++) prot.data[i] = big[lab.ptr<int>()[i]];
    }
    int npc = 0, ncore = 0; for (int i = 0; i < N; i++) if (t.core[i]) { ncore++; npc += prot.data[i]; }
    if ((double)npc / ncore > P[max_prot_frac]) return S_DETAIL;
    int k = 2 * (int)P[prot_dilate] + 1; cv::Mat pd, pdf, pg;
    cv::dilate(prot, pd, cv::Mat::ones(k, k, CV_8U)); pd.convertTo(pdf, CV_32F); cv::GaussianBlur(pdf, pg, cv::Size(0, 0), 1.0);
    V protf = toV(pg), wprot(N); for (int i = 0; i < N; i++) wprot[i] = F(1 - clip(F(protf[i] * F(1.5)), 0, 1));
    B clipb = t.has_clipw ? t.clipw : B(N, 0);
    V nono_m = soft(clipb, h, w, clean ? 1.5 : 4.0);
    B oth(N); bool anyo = false; for (int i = 0; i < N; i++) { oth[i] = t.other[i] || clipb[i]; anyo |= (bool)oth[i]; }
    V nono = soft(oth, h, w, 1.5);
    for (int i = 0; i < N; i++) D[i] = D[i] * (oth[i] ? 0.0 : 1.0);
    if (!clean && !t.has_neg && anyo) {
        cv::Mat om(h, w, CV_8U), wm; for (int i = 0; i < N; i++) om.data[i] = oth[i];
        cv::dilate(om, wm, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
        B wide(wm.data, wm.data + N); for (auto &q : wide) q = q != 0;
        nono = soft(wide, h, w, 1.5);
        V wok(N), Dw(N); for (int i = 0; i < N; i++) { wok[i] = wide[i] ? 0.0 : 1.0; Dw[i] = D[i] * wok[i]; }
        V b1 = blur(Dw, h, w, P[lp_sigma], !d64), b2 = blur(wok, h, w, P[lp_sigma], true);
        for (int i = 0; i < N; i++) { double low = b1[i] / std::max(b2[i], F(1e-3)); if (!d64) low = F(low); D[i] = (d64 ? (D[i] - low) : F(D[i] - low)) * wok[i]; }
    }
    // 補正量（wedge は loose なら float32、そうでなければ float64）
    bool w32 = loose;
    V ww(N); for (int i = 0; i < N; i++) ww[i] = w32 ? F(F(wedge[i] * wprot[i]) * nono[i]) : wedge[i] * wprot[i] * nono[i];
    V bD = blur(D, h, w, P[sg_t], !d64), bW = blur(ww, h, w, 0.7, w32), bP;
    if (t.has_wpip) bP = blur(D, h, w, P[pip_sg], !d64);
    V C(N), tt(N); V tc, tr;
    bool r32 = !d64 && w32;
    for (int i = 0; i < N; i++) {
        double cr = ((M0[i] * ring[i]) * wedge[i]) * nono_m[i];
        double cm = ((M0[i] - M[i]) * (loose ? warc[i] : wedge[i])) * nono_m[i];
        double cs = r32 ? F(bD[i] * bW[i]) : bD[i] * bW[i];
        if (t.has_wpip) {
            double wl = w32 ? F(F(t.wpip[i] * wedge[i]) * nono[i]) : (t.wpip[i] * wedge[i]) * nono[i];
            double a = cs * (w32 ? F(1 - wl) : 1 - wl), b = wl * bP[i];
            cs = r32 ? F(F(a) + F(b)) : a + b;
        }
        C[i] = (cr + cm) + cs; tt[i] = C[i] / Ytot[i];
        if (t.core[i]) { tc.push_back(tt[i] * tt[i]); double q = cs / Ytot[i]; tr.push_back(q * q); }
    }
    double t_rms = std::sqrt(sum_d(tc) / tc.size());
    if (t_rms > P[trms_max]) {
        if (!lenient) return S_TRMS;
        double t_res = std::sqrt(sum_d(tr) / tr.size());
        if (t_res > P[trms_res] || t_rms > P[trms_expl]) return S_TRMS;
    }
    for (int i = 0; i < N; i++) fout[i] = clip(tt[i], -P[fmax], P[fmax]);
    if (t.donut) {
        V wint(N), fy(N), yw(N);
        for (int i = 0; i < N; i++) { wint[i] = w32 ? F(wedge[i] * nono[i]) : wedge[i] * nono[i]; fy[i] = fout[i] * t.Ysub[i]; yw[i] = w32 ? F(t.Ysub[i] * wint[i]) : t.Ysub[i] * wint[i]; }
        double net = sum_d(fy), tot = w32 ? sum_f(yw) : sum_d(yw);
        double q = net / std::max(tot, 1e-9);
        for (int i = 0; i < N; i++) fout[i] = fout[i] - (w32 ? F(q * wint[i]) : q * wint[i]) * (s[i] < s_c ? 1.0 : 0.0);
    }
    ce[0] = t.xe - t.ctrx; ce[1] = t.ye - t.ctry;
    return OK;
}

// ---------------------------------------------------------------- 仕上げの門（_new_edge）
const double RHOS[] = {1.2, 1.1, 1.05, 1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2};

int new_edge(const float *Yi, const float *Yo, int H, int W, double cx, double cy, double R, const double *c5, const double *ce) {
    const int nw = 8; const double rel_thr = 0.01, ksig = 3.0, wS = 1.5, wG = 2.5, ratio = 3.0;
    double tol = std::max(3.0, std::hypot(ce[0], ce[1]) + 1.0);
    int ext = (int)(1.3 * R + 10), x0 = (int)cx - ext, y0 = (int)cy - ext, n = 2 * ext + 1;
    if (x0 < 0 || y0 < 0 || x0 + n > W || y0 + n > H) return -1;
    cv::Mat a(n, n, CV_32F), o(n, n, CV_32F);
    for (int y = 0; y < n; y++) { std::memcpy(a.ptr<float>(y), Yi + (size_t)(y0 + y) * W + x0, 4 * n); std::memcpy(o.ptr<float>(y), Yo + (size_t)(y0 + y) * W + x0, 4 * n); }
    double ox = cx - x0, oy = cy - y0;
    V ain, hpin; cv::Mat ab; cv::GaussianBlur(a, ab, cv::Size(0, 0), 1.2);
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++)
        if (std::hypot((double)x - ox, (double)y - oy) < 0.9 * R) { ain.push_back(a.at<float>(y, x)); hpin.push_back(F((double)a.at<float>(y, x) - ab.at<float>(y, x))); }
    double Yloc = std::max(median(ain, true), 1e-5);
    double mh = median(hpin, true); for (auto &q : hpin) q = std::fabs(F(q - mh));
    double sig = 1.4826 * median(hpin, true) * 1.25;
    int nth = std::max(96, (int)(2 * M_PI * R));
    V th(nth), r50(nth), cth(nth), sth(nth);
    for (int j = 0; j < nth; j++) {
        th[j] = (j + 0.5) * (2 * M_PI / nth); cth[j] = std::cos(th[j]); sth[j] = std::sin(th[j]);
        r50[j] = c5[0] + c5[1] * std::cos(th[j]) + c5[2] * std::sin(th[j]) + c5[3] * std::cos(2 * th[j]) + c5[4] * std::sin(2 * th[j]);
    }
    std::vector<std::vector<int>> win(nw);
    for (int q = 0; q < nw; q++) {
        double cq = q * (2 * M_PI / nw);
        for (int j = 0; j < nth; j++) {
            double v = std::fmod(th[j] - cq + M_PI, 2 * M_PI); if (v < 0) v += 2 * M_PI;
            if (std::fabs(v - M_PI) < M_PI / 4) win[q].push_back(j);
        }
    }
    double n_eff = win[0].size() / 2.0;
    double noise_w = ksig * sig * std::sqrt(2) / std::sqrt(std::max(n_eff, 1.0)) / Yloc;
    // meas：半径の並び rcs（各 nth）→ S, G の窓中央値（len(rcs) × nw）
    auto meas = [&](const cv::Mat &A, const std::vector<V> &rcs, std::vector<V> &Sm, std::vector<V> &Gm) {
        int m = rcs.size(); cv::Mat X(5 * m, nth, CV_32F), Y(5 * m, nth, CV_32F), Pm;
        const double dr[5] = {-wS, wS, 0, -wG, wG};
        for (int q = 0; q < m; q++) for (int z = 0; z < 5; z++) for (int j = 0; j < nth; j++) {
            double rr = z == 2 ? rcs[q][j] : rcs[q][j] + dr[z];
            X.at<float>(5 * q + z, j) = (float)(ox + rr * cth[j]); Y.at<float>(5 * q + z, j) = (float)(oy + rr * sth[j]);
        }
        cv::remap(A, Pm, X, Y, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        Sm.assign(m, V(nw)); Gm.assign(m, V(nw));
        for (int q = 0; q < m; q++) {
            const float *p0 = Pm.ptr<float>(5 * q), *p1 = Pm.ptr<float>(5 * q + 1), *p2 = Pm.ptr<float>(5 * q + 2), *p3 = Pm.ptr<float>(5 * q + 3), *p4 = Pm.ptr<float>(5 * q + 4);
            for (int u = 0; u < nw; u++) {
                V sv, gv;
                for (int j : win[u]) { sv.push_back(F((double)p0[j] - p1[j])); gv.push_back(F(F(F(2.0 * p2[j]) - p3[j]) - p4[j])); }
                Sm[q][u] = median(sv, true); Gm[q][u] = median(gv, true);
            }
        }
    };
    int nd = 2 * (int)std::ceil(tol / 1.5) + 1;
    V dd(nd); double step = (2 * tol) / (nd - 1);
    for (int q = 0; q < nd; q++) dd[q] = q * step + (-tol);
    dd[nd - 1] = tol;
    double best = 0.0;
    for (double rho : RHOS) {
        V rc(nth); for (int j = 0; j < nth; j++) rc[j] = rho * r50[j];
        std::vector<V> Smo, Gmo, Smi, Gmi, rcs(nd, V(nth));
        meas(o, {rc}, Smo, Gmo);
        for (int q = 0; q < nd; q++) for (int j = 0; j < nth; j++) rcs[q][j] = rc[j] + dd[q];
        meas(a, rcs, Smi, Gmi);
        for (int kq = 0; kq < 2; kq++) {
            const V &mo = kq ? Gmo[0] : Smo[0]; const std::vector<V> &mi = kq ? Gmi : Smi;
            double bn = -1; int bj = 0;
            for (int u = 0; u < nw; u++) {
                double ref = 0; for (int q = 0; q < nd; q++) ref = std::max(ref, std::fabs(mi[q][u]));
                double am = std::fabs(mo[u]);
                double nv = am > F(ratio * ref) ? std::max(0.0, F(am - ref)) : 0.0;
                nv = F(nv / F(Yloc));
                if (nv > bn) { bn = nv; bj = u; }
            }
            (void)bj;
            if (bn > best) best = bn;
        }
    }
    return best > std::max(rel_thr, noise_w);
}

}  // namespace

// ---------------------------------------------------------------- C API（flat_native.py から ctypes で呼ぶ）
extern "C" {
void *br_flat_ctx(const float *img, int H, int W, const unsigned char *clipm, double nm0, double nm1, const double *P) {
    return new Ctx{img, H, W, clipm, nm0, nm1, P};
}
void br_flat_ctx_free(void *c) { delete (Ctx *)c; }
// 戻り 0 = 成功（*out に St）、それ以外は skip の理由
int br_flat_prep(void *c, double cx, double cy, double R, const double *nb, int nn, int loose, int lenient, const float *NF, void *own,
                 double fx, double fy, double fh, void **out) {
    St *t = new St; int r = prep_ball(*(Ctx *)c, *t, cx, cy, R, nb, nn, loose, lenient, NF, (St *)own, fx, fy, fh);
    if (r) { delete t; *out = nullptr; } else *out = t;
    return r;
}
void br_flat_free(void *t) { delete (St *)t; }
// x0, x1, y0, y1, wide0, wide1, wide2, h, ux, uy, R, c5[5]
void br_flat_get(void *tp, double *o) {
    St &t = *(St *)tp; double v[16] = {(double)t.x0, (double)t.x1, (double)t.y0, (double)t.y1, t.wide[0], t.wide[1], t.wide[2], t.hh, t.ux, t.uy, t.R,
                                       t.c5[0], t.c5[1], t.c5[2], t.c5[3], t.c5[4]};
    std::memcpy(o, v, sizeof v);
}
// NF[箱] += sign * M0（float64 で足して float32 に）
void br_flat_put(void *tp, float *NF, int W, int sign) {
    St &t = *(St *)tp;
    for (int y = 0; y < t.h; y++) for (int x = 0; x < t.w; x++) { float &q = NF[(size_t)(t.y0 + y) * W + t.x0 + x]; q = (float)((double)q + sign * t.M0[y * t.w + x]); }
}
int br_flat_finish(void *c, void *t, int phase, double pk0, double pk1, int trust, int clean, const float *RF, const float *NF2, int lenient, double *f, double *ce) {
    return finish_ball(*(Ctx *)c, *(St *)t, phase, pk0, pk1, trust, clean, RF, NF2, lenient, f, ce);
}
// phase 1 の後：ringM = M0 * ring を残し、RF[箱] += ringM、NF2[箱] += M0**2
void br_flat_accum(void *tp, float *RF, float *NF2, int W) {
    St &t = *(St *)tp; int N = t.h * t.w; t.ringM.resize(N);
    for (int y = 0; y < t.h; y++) for (int x = 0; x < t.w; x++) {
        int i = y * t.w + x; t.ringM[i] = t.M0[i] * t.ring[i]; size_t g = (size_t)(t.y0 + y) * W + t.x0 + x;
        RF[g] = (float)((double)RF[g] + t.ringM[i]); NF2[g] = (float)((double)NF2[g] + t.M0[i] * t.M0[i]);
    }
}
int br_flat_new_edge(const float *Yi, const float *Yo, int H, int W, double cx, double cy, double R, const double *c5, const double *ce) {
    return new_edge(Yi, Yo, H, W, cx, cy, R, c5, ce);
}
}

