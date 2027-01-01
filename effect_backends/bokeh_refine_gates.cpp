// 玉ボケ補正の取り消し（gates.veto_balls）と段階 1 の門（gates.stage1_features）の玉ごとの計算の C++ 版。
// coherence・fine_rough・evidence.prep_ball4・_best/_sup・stage1_features の one をそのまま移す。KD 木・乱数・stage1_reject は Python に残す。
// numpy の値に合わせる：float32 の演算は F() で丸める。numpy の C は積和を融合しているので、複素数の積・絶対値と arange は fma。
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
const float LUMA[3] = {0.2880f, 0.7119f, 0.0001f};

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
double sum_f(const V &v) { std::vector<float> f(v.begin(), v.end()); return pw_sum(f.data(), f.size()); }
double mean_f(const V &v) { return F(sum_f(v) / (double)v.size()); }

// numpy の complex64 の pairwise 和（実部・虚部をそれぞれ 4 本の部分和、64 個で分割）
void cpw_sum(const float *re, const float *im, size_t n, float &sr, float &si) {
    if (n < 4) { sr = -0.0f; si = -0.0f; for (size_t i = 0; i < n; i++) { sr += re[i]; si += im[i]; } return; }
    if (n <= 64) {
        float r[4], q[4]; for (int j = 0; j < 4; j++) { r[j] = re[j]; q[j] = im[j]; }
        size_t i = 4;
        for (; i < n - (n % 4); i += 4) for (int j = 0; j < 4; j++) { r[j] += re[i + j]; q[j] += im[i + j]; }
        sr = (r[0] + r[1]) + (r[2] + r[3]); si = (q[0] + q[1]) + (q[2] + q[3]);
        for (; i < n; i++) { sr += re[i]; si += im[i]; }
        return;
    }
    size_t n2 = n; n2 -= n2 % 8; n2 /= 2;              // numpy は float の個数 2n で n2 = n - n % 8（float）→ 複素数 (n - n % 8) / 2 個
    float a, b, c, d; cpw_sum(re, im, n2, a, b); cpw_sum(re + n2, im + n2, n - n2, c, d); sr = a + c; si = b + d;
}
// np.abs（complex64）：大きい方 × sqrt(fma(r, r, 1))
float cabs32(float x, float y) {
    float ax = std::fabs(x), ay = std::fabs(y), l = std::max(ax, ay), s = std::min(ax, ay);
    if (l == 0) return 0.0f;
    if (std::isinf(l)) return INFINITY;
    float r = s / l; return l * std::sqrt(std::fmaf(r, r, 1.0f));
}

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
V arange(double a, double b, double st) {
    long n = (long)std::ceil((b - a) / st); if (n < 0) n = 0;
    V r(n); if (n > 0) r[0] = a;
    if (n > 1) { r[1] = a + st; double d = r[1] - a; for (long i = 2; i < n; i++) r[i] = std::fma((double)i, d, a); }
    return r;
}
cv::Mat blurM(const cv::Mat &s, double sg) { cv::Mat d; cv::GaussianBlur(s, d, cv::Size(0, 0), sg); return d; }

// Yf(img[y0:y0+h, x0:x0+w])（float32）
cv::Mat Yf(const float *img, int W, int x0, int y0, int h, int w) {
    cv::Mat Y(h, w, CV_32F);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const float *p = img + ((size_t)(y0 + y) * W + x0 + x) * 3; Y.at<float>(y, x) = (LUMA[0] * p[0] + LUMA[1] * p[1]) + LUMA[2] * p[2];
    }
    return Y;
}

// ---------------------------------------------------------------- veto
bool win(const float *img, int H, int W, double cx, double cy, double R, cv::Mat &Y, V &d) {
    int h = (int)(1.3 * R) + 4, x0 = (int)cx - h, y0 = (int)cy - h;
    if (x0 < 0 || y0 < 0 || x0 + 2 * h > W || y0 + 2 * h > H) return false;
    Y = Yf(img, W, x0, y0, 2 * h, 2 * h); d.resize(4 * h * h);
    for (int y = 0; y < 2 * h; y++) for (int x = 0; x < 2 * h; x++) d[y * 2 * h + x] = std::hypot((double)x - (cx - x0), (double)y - (cy - y0)) / R;
    return true;
}

double coherence(const float *img, int H, int W, double cx, double cy, double R, double sg = 1.2) {
    cv::Mat Y; V d;
    if (!win(img, H, W, cx, cy, R, Y, d)) return NAN;
    cv::Mat g = blurM(Y, sg), gx, gy; cv::Sobel(g, gx, CV_32F, 1, 0, 3); cv::Sobel(g, gy, CV_32F, 0, 1, 3);
    std::vector<float> mag, qr, qi;
    for (size_t i = 0; i < d.size(); i++) {
        if (!(d[i] < 1.15)) continue;
        float x = gx.ptr<float>()[i], y = gy.ptr<float>()[i];
        mag.push_back((float)std::hypot((double)x, (double)y));
        float zr = std::fmaf(x, x, -(y * y)), zi = std::fmaf(x, y, y * x);      // z * z
        float den = std::max(cabs32(x, y), 1e-9f); den = den * den;            // np.maximum(np.abs(z), 1e-9) ** 2
        float sc = 1.0f / den; zr = zr * sc; zi = zi * sc;                     // 複素数 ÷ 実数は逆数を掛ける
        qr.push_back(zr * mag.back()); qi.push_back(zi * mag.back());
    }
    float ms = pw_sum(mag.data(), mag.size());
    if (!(ms > 0)) return NAN;
    float sr, si; cpw_sum(qr.data(), qi.data(), qr.size(), sr, si);
    return (double)(cabs32(sr, si) / ms);                                  // float32 どうしの割り算
}

double fine_rough(const float *img, int H, int W, double cx, double cy, double R) {
    cv::Mat Y; V d;
    if (!win(img, H, W, cx, cy, R, Y, d)) return NAN;
    cv::Mat a = blurM(Y, 0.7), b = blurM(Y, 2.5); V h2, ym;
    for (size_t i = 0; i < d.size(); i++) if (d[i] < 0.9) { double q = F((double)a.ptr<float>()[i] - b.ptr<float>()[i]); h2.push_back(F(q * q)); ym.push_back(Y.ptr<float>()[i]); }
    return (double)(std::sqrt((float)mean_f(h2)) / (float)std::max(median(ym, true), 1e-4));     // float32 の割り算（np.float32 ÷ Python の float）
}

// evidence.prep_ball4（clipm なし）。戻り 0 = 通過（cons, srough を返す）、1 以上 = skip
int prep_ball4(const float *img, int H, int W, double cx, double cy, double R, const double *nb, int nn, double nm0, double nm1, const double *gate,
               double &cons, double &srough) {
    double ext = 1.5 * R + 8;
    int x0 = (int)std::floor(cx - ext), x1 = (int)std::ceil(cx + ext) + 1, y0 = (int)std::floor(cy - ext), y1 = (int)std::ceil(cy + ext) + 1;
    if (x0 < 0 || y0 < 0 || x1 > W || y1 > H) return 1;
    int h = y1 - y0, w = x1 - x0, N = h * w;
    cv::Mat Ys(h, w, CV_32F), ot(h, w, CV_32F, cv::Scalar(0));
    V s(N);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const float *p = img + ((size_t)(y0 + y) * W + x0 + x) * 3; Ys.at<float>(y, x) = (p[0] * LUMA[0] + p[1] * LUMA[1]) + p[2] * LUMA[2];
        s[y * w + x] = std::hypot((double)(x0 + x) - cx, (double)(y0 + y) - cy) / R;
    }
    for (int q = 0; q < nn; q++) {
        double nx = nb[3 * q], ny = nb[3 * q + 1], nr = nb[3 * q + 2];
        if (std::hypot(nx - cx, ny - cy) < R + nr + 8)
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (std::hypot((double)(x0 + x) - nx, (double)(y0 + y) - ny) < nr + 3.0) ot.at<float>(y, x) = 1.f;
    }
    double cxl = cx - x0, cyl = cy - y0; const int nth = 72; V th(nth);
    for (int j = 0; j < nth; j++) th[j] = j * (2 * M_PI / nth);
    cv::Mat Yg = blurM(Ys, 1.0);
    auto samp = [&](const cv::Mat &A, double rr) {
        cv::Mat X(1, nth, CV_32F), Y(1, nth, CV_32F), o;
        for (int j = 0; j < nth; j++) { X.at<float>(0, j) = (float)(cxl + rr * std::cos(th[j])); Y.at<float>(0, j) = (float)(cyl + rr * std::sin(th[j])); }
        cv::remap(A, o, X, Y, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        return std::vector<float>(o.ptr<float>(), o.ptr<float>() + nth);
    };
    double ro[3] = {R + 3, R + 5, R + 7}, ri[3] = {R - 7, R - 5, R - 3};
    std::vector<double> rs = {ro[0], ro[1], ro[2], ri[0], ri[1], ri[2], R - 2, R + 2};
    std::vector<int> any_(nth, 0), all_(nth, 1);
    for (double rr : rs) { auto v = samp(ot, rr); for (int j = 0; j < nth; j++) { bool b = v[j] > 0.5f; any_[j] |= b; all_[j] &= b; } }
    std::vector<float> pin(nth, 0), pout(nth, 0);
    { auto a = samp(Ys, ri[0]), b = samp(Ys, ri[1]), c = samp(Ys, ri[2]); for (int j = 0; j < nth; j++) pin[j] = ((a[j] + b[j]) + c[j]) / 3.0f; }
    { auto a = samp(Ys, ro[0]), b = samp(Ys, ro[1]), c = samp(Ys, ro[2]); for (int j = 0; j < nth; j++) pout[j] = ((a[j] + b[j]) + c[j]) / 3.0f; }
    std::vector<int> kn; V stk, pk;
    for (int j = 0; j < nth; j++) if (!(any_[j] && !all_[j])) { kn.push_back(j); stk.push_back(pin[j] - pout[j]); pk.push_back(pin[j]); }
    if (kn.size() < 10) return 2;
    double L = median(stk, true);
    if (L <= 1e-5 || L < 8 * 0.75 * std::sqrt(nm0 + nm1 * std::max(L, 0.0))) return 3;
    auto s1 = samp(Yg, R - 2.0), s2 = samp(Yg, R + 2.0); V aq;
    float Lf = (float)L;
    for (int j : kn) {
        float q = std::min(std::max(((s1[j] - s2[j]) / Lf - 0.25f) / 0.35f, 0.0f), 1.0f); aq.push_back(q * q * (3 - 2 * q));
    }
    double arc_frac = mean_f(aq);
    double nz_s = 0.75 * std::sqrt(nm0 + nm1 * std::max(median(pk, true), 0.0));
    float lo = (float)(0.55 * L - 2 * nz_s), hi = (float)(1.8 * L + 2 * nz_s); int nc = 0;
    for (double v : stk) nc += (float)v > lo && (float)v < hi;
    cons = (double)nc / stk.size();
    if (gate[0] > 0 && arc_frac < gate[0]) return 4;
    if (cons < gate[1]) return 5;
    cv::Mat b3 = blurM(Ys, 3.0); V dg;
    for (int i = 0; i < N; i++) if (s[i] > 1.15 && s[i] < 1.6 && !ot.ptr<float>()[i]) dg.push_back(std::fabs(F((double)Yg.ptr<float>()[i] - b3.ptr<float>()[i])));
    srough = dg.size() > 40 ? (double)(float)(1.4826f * (float)median(dg, true)) / L : 0.0;
    if (srough > gate[2]) return 6;
    // 縁だけ明るい輪の除外
    const int nb_ = 20; std::vector<V> bins(nb_); V p(nb_, NAN), sc(nb_);
    for (int i = 0; i < N; i++) if (!ot.ptr<float>()[i] && s[i] < 1.5) bins[std::min((int)(s[i] / 1.5 * nb_), nb_ - 1)].push_back(Ys.ptr<float>()[i]);
    for (int j = 0; j < nb_; j++) { if (bins[j].size() >= 8) p[j] = median(bins[j], true); sc[j] = (j + 0.5) * 1.5 / nb_; }
    auto nanmed = [&](double a, double b) { V v; for (int j = 0; j < nb_; j++) if (sc[j] > a && sc[j] < b && !std::isnan(p[j])) v.push_back(p[j]); return v.empty() ? NAN : median(v, false); };
    double bgv = nanmed(1.2, 1.5), cor = nanmed(-1, 0.6), mx = NAN;
    for (int j = 0; j < nb_; j++) if (sc[j] > 0.7 && sc[j] < 1.0 && !std::isnan(p[j])) mx = std::isnan(mx) ? p[j] : std::max(mx, p[j]);
    if (std::isfinite(bgv) && std::isfinite(cor) && cor - bgv > 1e-6 && !std::isnan(mx))
        if ((mx - bgv) / (cor - bgv) > gate[3]) return 7;
    return 0;
}

// ---------------------------------------------------------------- 段階 1 の門
const int NTH = 48;
struct Tab { double C[NTH], S[NTH]; Tab() { for (int a = 0; a < NTH; a++) { double t = (double)(a * 2) * M_PI / NTH; C[a] = std::cos(t); S[a] = std::sin(t); } } } TAB;
const double OFF[3] = {-1.5, 0, 1.5};

V sup(const cv::Mat &Yg, const V &X, const V &Y, double r, double noise) {
    V rr = arange(r - 8, r + 9, 1.0); int N = X.size(), M = rr.size();
    cv::Mat mx(N, NTH * M, CV_32F), my(N, NTH * M, CV_32F), P;
    for (int n = 0; n < N; n++) for (int a = 0; a < NTH; a++) for (int j = 0; j < M; j++) {
        mx.at<float>(n, a * M + j) = (float)(X[n] + rr[j] * TAB.C[a]); my.at<float>(n, a * M + j) = (float)(Y[n] + rr[j] * TAB.S[a]);
    }
    cv::remap(Yg, P, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    float thr = (float)(3 * noise); V out(N);
    for (int n = 0; n < N; n++) {
        const float *p = P.ptr<float>(n); int cnt = 0;
        for (int a = 0; a < NTH; a++) {
            const float *q = p + a * M; float best = q[0] - q[2]; int kb = 0;
            if (!std::isnan(best))
                for (int j = 1; j < M - 2; j++) { float v = q[j] - q[j + 2]; if (std::isnan(v)) { best = v; kb = j; break; } if (v > best) { best = v; kb = j; } }
            if (std::fabs(rr[1 + kb] - r) <= 2.5 && best > thr) cnt++;
        }
        out[n] = (double)cnt / NTH;
    }
    return out;
}

V best9(const cv::Mat &Yg, const V &X, const V &Y, double R, double noise) {
    int N = X.size(); V o(N, 0.0), Xs, Ys;
    for (double dx : OFF) for (double dy : OFF) for (int n = 0; n < N; n++) { Xs.push_back(X[n] + dx); Ys.push_back(Y[n] + dy); }
    for (double r : {R - 1.5, R, R + 1.5}) {
        V s = sup(Yg, Xs, Ys, r, noise);
        for (int j = 0; j < 9; j++) for (int n = 0; n < N; n++) o[n] = std::max(o[n], s[j * N + n]);
    }
    return o;
}

void s1_one(const float *img, int H, int W, const double *Bb, int nB, const double *A, int nA, int i, const double *ang, const double *dd, int nr, double &zi, double &hpi) {
    zi = hpi = NAN; double cx = Bb[3 * i], cy = Bb[3 * i + 1], R = Bb[3 * i + 2];
    int h = (int)(5 * R + 14), ix = (int)std::nearbyint(cx), iy = (int)std::nearbyint(cy);
    if (!(h < ix && ix < W - h && h < iy && iy < H - h)) return;
    int n_ = 2 * h + 1;
    cv::Mat Y = Yf(img, W, ix - h, iy - h, n_, n_), Yg = blurM(Y, 1.0), Yg3 = blurM(Yg, 3);
    V ad(n_ * n_); for (int q = 0; q < n_ * n_; q++) ad[q] = std::fabs(F((double)Yg.ptr<float>()[q] - Yg3.ptr<float>()[q]));
    double noise = 1.4826 * median(ad, true) + 1e-5, ox = (cx - ix) + h, oy = (cy - iy) + h;
    double s0 = best9(Yg, {ox}, {oy}, R, noise)[0];
    V Xn, Yn;
    for (int k = 0; k < nr; k++) {
        double X = ox + dd[k] * std::cos(ang[k]), Yc = oy + dd[k] * std::sin(ang[k]), gx = (X + ix) - h, gy = (Yc + iy) - h; bool near = false;
        for (int b = 0; b < nB && !near; b++) near = std::hypot(Bb[3 * b] - gx, Bb[3 * b + 1] - gy) < 0.35 * Bb[3 * b + 2];
        if (!near) { Xn.push_back(X); Yn.push_back(Yc); }
    }
    if (Xn.size() > 50) {
        V v = best9(Yg, Xn, Yn, R, noise); double med = median(v, false); V ab(v.size());
        for (size_t k = 0; k < v.size(); k++) ab[k] = std::fabs(v[k] - med);
        zi = (s0 - med) / (1.4826 * median(ab, false) + 0.02);
    }
    std::vector<unsigned char> rim(n_ * n_, 0);
    for (int b = 0; b < nA; b++) {
        double nx = A[3 * b], ny = A[3 * b + 1], nr2 = A[3 * b + 2];
        if (!(std::fabs(nx - cx) < h + 40 && std::fabs(ny - cy) < h + 40)) continue;
        double qx = nx - ix + h, qy = ny - iy + h, tw = std::max(3.0, 0.18 * nr2), e = nr2 + tw;
        int ya = std::max((int)std::floor(qy - e), 0), yb = std::min((int)std::ceil(qy + e) + 1, n_), xa = std::max((int)std::floor(qx - e), 0), xb = std::min((int)std::ceil(qx + e) + 1, n_);
        for (int y = ya; y < yb; y++) for (int x = xa; x < xb; x++) if (std::fabs(std::hypot((double)x - qx, (double)y - qy) - nr2) < tw) rim[y * n_ + x] = 1;
    }
    std::vector<int> m;
    for (int y = 0; y < n_; y++) for (int x = 0; x < n_; x++) {
        double d = std::hypot((double)x - ox, (double)y - oy) / R; if (d > 1.2 && d < 3.0 && !rim[y * n_ + x]) m.push_back(y * n_ + x);
    }
    if (m.size() >= 30) {
        cv::Mat Yl = blurM(Y, 0.5 * R), a = blurM(Y, 0.7), b = blurM(Y, 2.5); V q;
        for (int k : m) {
            float yl = std::max(Yl.ptr<float>()[k], 1e-5f);
            q.push_back(F((double)std::fabs(a.ptr<float>()[k] - b.ptr<float>()[k]) / yl));
        }
        hpi = median(q, true);
    }
}

}  // namespace

extern "C" {
// veto の玉 1 個。gate = EvidenceGate (arc_min, cons_min, srough_max, rim_max)、vc = VetoConfig (coh_min, rough_min, cons_min, sr_max)。
// vals に coh, rough, cons, srough, skip を返す（測らなかった所は NaN）。戻り 1 = 取り消す
int br_veto_one(const float *img, int H, int W, double cx, double cy, double R, const double *nb, int nn, double nm0, double nm1,
                const double *gate, const double *vc, double *vals) {
    for (int k = 0; k < 5; k++) vals[k] = NAN;
    double coh = coherence(img, H, W, cx, cy, R); vals[0] = coh;
    if (!(coh >= vc[0])) return 0;
    double fr = fine_rough(img, H, W, cx, cy, R); vals[1] = fr;
    if (!(fr >= vc[1])) return 0;
    double cons = NAN, sr = NAN; int sk = prep_ball4(img, H, W, cx, cy, R, nb, nn, nm0, nm1, gate, cons, sr);
    vals[2] = cons; vals[3] = sr; vals[4] = sk;
    return sk != 0 || cons < vc[2] || sr > vc[3];
}
// stage1_features の玉 i 個。B (nB, 3)、A (nA, 3) = B と others。ang, dd = 乱数で選んだ周りの中心（Python の default_rng(1) から）
void br_s1_one(const float *img, int H, int W, const double *B, int nB, const double *A, int nA, int i, const double *ang, const double *dd, int nr, double *out) {
    s1_one(img, H, W, B, nB, A, nA, i, ang, dd, nr, out[0], out[1]);
}
}
