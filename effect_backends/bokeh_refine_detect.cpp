// 検出の円の当てはめ（geometry.edge_points と、circle.ransac_circle の乱数を引いた後）の C++ 版。
// numpy と同じ値にする（ビット一致）：
//  - float32 の配列の演算は float のまま（-ffp-contract=off）。
//  - geometry の step が np.float64（強い型）なら np.gradient の割り算と dl*step は float64 で計算される（NEP 50。勾配は float32 の配列に入る）。Python 側から strong で渡す。
//  - 中央値は numpy と同じ（偶数個なら float32 で (a+b)/2）。和は numpy の pairwise。
//  - ndi.gaussian_filter1d の重みは Python（scipy の _gaussian_kernel1d）から受け取り、scipy の correlate1d（対称の核、mode nearest、double で計算して float32 へ）と同じ順で足す。
//  - A.T @ A は numpy と同じ cblas_dsyrk（上三角を写す）、A.T @ y は cblas_dgemv、np.linalg.solve は dgesv、失敗時の lstsq は dgelsd（Accelerate）。
//  - 乱数（rng.integers）は Python で引いて添字で渡す。
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
typedef std::vector<double> V;
typedef std::vector<float> Vf;

template <typename T>
T pw_sum(const T *a, size_t n) {                        // numpy の pairwise 和（8 本、128 で分割）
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

float median_f(Vf v) {                                   // np.median（float32）
    size_t n = v.size(), k = n / 2; std::nth_element(v.begin(), v.begin() + k, v.end()); float hi = v[k];
    if (n % 2) return hi;
    return (*std::max_element(v.begin(), v.begin() + k) + hi) / 2.0f;
}

double nan2num(double x) { return std::isnan(x) ? 0.0 : (std::isinf(x) ? (x > 0 ? DBL_MAX : -DBL_MAX) : x); }

// linalg.solve_small(A, y)：A は行優先 (m, 3)
bool solve_small(const V &A, const V &y, int m, double out[3]) {
    double M[9], v[3];
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, 3, m, 1.0, A.data(), 3, 0.0, M, 3);
    for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) M[j * 3 + i] = M[i * 3 + j];
    cblas_dgemv(CblasRowMajor, CblasTrans, m, 3, 1.0, A.data(), 3, y.data(), 1, 0.0, v, 1);
    double s = 1e-12 * ((M[0] + M[4]) + M[8]) + 1e-300;
    for (int i = 0; i < 3; i++) M[i * 4] = M[i * 4] + s;
    // safe_solve：np.linalg.solve（dgesv、列優先）
    {
        int n = 3, nrhs = 1, lda = 3, ldb = 3, ipiv[3], info; double Af[9], b[3] = {v[0], v[1], v[2]};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Af[j * 3 + i] = M[i * 3 + j];
        dgesv_(&n, &nrhs, Af, &lda, ipiv, b, &ldb, &info);
        if (info == 0 && std::isfinite(b[0]) && std::isfinite(b[1]) && std::isfinite(b[2])) { out[0] = b[0]; out[1] = b[1]; out[2] = b[2]; return true; }
    }
    {   // np.linalg.lstsq(nan_to_num(M), nan_to_num(v), rcond=None)
        int mm = 3, n = 3, nrhs = 1, lda = 3, ldb = 3, rank, info, lwork = -1, iw = 0; double Af[9], b[3], S[3], rc = 2.220446049250313e-16 * 3, wq;
        for (int i = 0; i < 3; i++) { b[i] = nan2num(v[i]); for (int j = 0; j < 3; j++) Af[j * 3 + i] = nan2num(M[i * 3 + j]); }
        dgelsd_(&mm, &n, &nrhs, Af, &lda, b, &ldb, S, &rc, &rank, &wq, &lwork, &iw, &info);
        lwork = (int)wq; V work(std::max(lwork, 1)); std::vector<int> iwork(std::max(iw, 1));
        dgelsd_(&mm, &n, &nrhs, Af, &lda, b, &ldb, S, &rc, &rank, work.data(), &lwork, iwork.data(), &info);
        if (info != 0) { out[0] = out[1] = out[2] = 0.0; return true; }
        out[0] = b[0]; out[1] = b[1]; out[2] = b[2]; return true;
    }
}

void kasa(const V &px, const V &py, double c[3]) {
    size_t n = px.size(); double mx = pw_sum(px.data(), n) / (double)n, my = pw_sum(py.data(), n) / (double)n;
    V A(n * 3), y(n);
    for (size_t i = 0; i < n; i++) { double x = px[i] - mx, yy = py[i] - my; A[i * 3] = 2 * x; A[i * 3 + 1] = 2 * yy; A[i * 3 + 2] = 1.0; y[i] = x * x + yy * yy; }
    double s[3]; solve_small(A, y, (int)n, s);
    double a = s[0], cc = s[1], k = s[2], q = k + a * a + cc * cc;
    c[0] = a + mx; c[1] = cc + my; c[2] = std::sqrt(q > 1e-12 || std::isnan(q) ? q : 1e-12);
}

void geom_refine(const V &px, const V &py, double c[3]) {
    size_t n = px.size(); double cx = c[0], cy = c[1], R = c[2]; V J(n * 3), r(n);
    for (int it = 0; it < 4; it++) {
        for (size_t i = 0; i < n; i++) {
            double dx = px[i] - cx, dy = py[i] - cy, d = std::max(std::hypot(dx, dy), 1e-9);
            r[i] = -(d - R); J[i * 3] = -dx / d; J[i * 3 + 1] = -dy / d; J[i * 3 + 2] = -1.0;
        }
        double s[3]; solve_small(J, r, (int)n, s);
        cx = cx + s[0]; cy = cy + s[1]; R = R + s[2];
        if (std::fabs(s[0]) < 1e-4 && std::fabs(s[1]) < 1e-4 && std::fabs(s[2]) < 1e-4) break;      // np.abs(step).max() < 1e-4（NaN なら偽）
    }
    c[0] = cx; c[1] = cy; c[2] = R;
}

void sel(const double *pts, const unsigned char *mask, int n, V &px, V &py) {
    px.clear(); py.clear();
    for (int i = 0; i < n; i++) if (mask[i]) { px.push_back(pts[2 * i]); py.push_back(pts[2 * i + 1]); }
}
int count(const unsigned char *m, int n) { int c = 0; for (int i = 0; i < n; i++) c += m[i]; return c; }
}  // namespace

extern "C" {

// geometry.edge_points。戻り 0 = None。出力は n_rays 個：xs, ys, valid, re, g0neg（-g0、float32 の値）
int br_edge_points(const float *P, int h, int w, double cx, double cy, double r_lo, double r_hi, double step, int strong, const double *wts, int nw,
                   double drop_w, int n_rays, double min_drop, double *xs, double *ys, unsigned char *valid, double *re_o, double *gneg) {
    const int ns = (int)std::ceil((r_hi - r_lo) / step) + 1, lo = 2, hi = ns - 2;
    V th(n_rays), rs(ns);
    const double dth = 2.0 * M_PI / n_rays;
    for (int i = 0; i < n_rays; i++) th[i] = ((double)i + 0.5) * dth;
    for (int j = 0; j < ns; j++) rs[j] = r_lo + step * (double)j;
    cv::Mat mx(n_rays, ns, CV_32F), my(n_rays, ns, CV_32F), prof;
    for (int i = 0; i < n_rays; i++) {
        double c = std::cos(th[i]), s = std::sin(th[i]);
        float *a = mx.ptr<float>(i), *b = my.ptr<float>(i);
        for (int j = 0; j < ns; j++) { a[j] = (float)(cx + c * rs[j]); b[j] = (float)(cy + s * rs[j]); }
    }
    cv::Mat Pm(h, w, CV_32F, (void *)P);
    cv::remap(Pm, prof, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    if (hi - lo < 3) return 0;
    const int q = std::max(2, ns / 5), r = nw / 2;
    const float fw = (float)(w - 1), fh = (float)(h - 1), f2s = (float)(2. * step), f1s = (float)step, fmd = (float)min_drop;
    const int off = std::max(1, (int)std::nearbyint(drop_w / step));
    auto rays = [&](int i0, int i1) {                    // 放射線ごとに独立：まとまりごとに並列（GCD）
    std::vector<double> buf(ns + 2 * r); Vf nn(ns), sm(ns), g(ns);
    for (int i = i0; i < i1; i++) {
        const float *p = prof.ptr<float>(i), *a = mx.ptr<float>(i), *b = my.ptr<float>(i);
        float inner = median_f(Vf(p, p + q)), outer = median_f(Vf(p + ns - q, p + ns)), span = inner - outer;
        bool good = span > 1e-6f + 0.05f * std::fabs(inner);
        float den_ = good ? span : 1.0f;
        for (int j = 0; j < ns; j++) nn[j] = (p[j] - outer) / den_;
        // ndi.gaussian_filter1d（mode nearest）：scipy の correlate1d（対称の核）
        for (int j = 0; j < ns + 2 * r; j++) buf[j] = (double)nn[std::clamp(j - r, 0, ns - 1)];
        const double *fwc = wts + r;
        for (int j = 0; j < ns; j++) {
            const double *il = buf.data() + r + j; double o = il[0] * fwc[0];
            for (int jj = -r; jj < 0; jj++) o += (il[jj] + il[-jj]) * fwc[jj];
            sm[j] = (float)o;
        }
        // np.gradient(sm, step)：出力は float32（out は sm と同じ型）。step が np.float64 なら割り算は float64 でしてから float32 へ
        if (strong) {
            g[0] = (float)((double)(sm[1] - sm[0]) / step); g[ns - 1] = (float)((double)(sm[ns - 1] - sm[ns - 2]) / step);
            for (int j = 1; j < ns - 1; j++) g[j] = (float)((double)(sm[j + 1] - sm[j - 1]) / (2. * step));
        } else {
            g[0] = (sm[1] - sm[0]) / f1s; g[ns - 1] = (sm[ns - 1] - sm[ns - 2]) / f1s;
            for (int j = 1; j < ns - 1; j++) g[j] = (sm[j + 1] - sm[j - 1]) / f2s;
        }
        int k = lo; for (int j = lo + 1; j < hi; j++) if (g[j] < g[k]) k = j;
        float g0 = g[k], gm = g[k - 1], gp = g[k + 1], den = (gm - 2.0f * g0) + gp;
        float dl = den > 1e-12f ? 0.5f * (gm - gp) / den : 0.0f; dl = std::min(std::max(dl, -1.0f), 1.0f);
        double re = rs[k] + (strong ? (double)dl * step : (double)(dl * f1s));    // dl*step：np.float64 の step なら float64
        gneg[i] = (double)(-g0);
        int i_in = std::clamp(k - off, 0, ns - 1), i_out = std::clamp(k + off, 0, ns - 1);
        float drop = sm[i_in] - sm[i_out];
        auto inb = [&](int j) { return a[j] >= 0.0f && a[j] <= fw && b[j] >= 0.0f && b[j] <= fh; };
        valid[i] = good && drop >= fmd && inb(k) && inb(i_out) && k > lo && k < hi - 1;
        re_o[i] = re; xs[i] = cx + std::cos(th[i]) * re; ys[i] = cy + std::sin(th[i]) * re;
    }
    };
    struct Job { decltype(rays) *f; int n, ch; } job{&rays, n_rays, 15};
    dispatch_apply_f((size_t)((n_rays + job.ch - 1) / job.ch), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job,
                     [](void *c, size_t t) { Job *j = (Job *)c; int i0 = (int)t * j->ch; (*j->f)(i0, std::min(i0 + j->ch, j->n)); });
    return 1;
}

// circle.ransac_circle の乱数を引いた後。pts (n, 2)、idx (m, 3)。戻り 0 = None。c[3]、mask[n]
int br_ransac(const double *pts, int n, const int64_t *idx, int m, double r_hint, double tol, int hint, double hx, double hy, double rr0, double rr1,
              double *c, unsigned char *mask) {
    V ux, uy, R;
    for (int t = 0; t < m; t++) {
        const double *A = pts + 2 * idx[3 * t], *B = pts + 2 * idx[3 * t + 1], *C = pts + 2 * idx[3 * t + 2];
        double ax = A[0], ay = A[1], bx = B[0], by = B[1], cx = C[0], cy = C[1];
        double d = 2.0 * ((ax * (by - cy) + bx * (cy - ay)) + cx * (ay - by));
        double a2 = ax * ax + ay * ay, b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
        double x = ((a2 * (by - cy) + b2 * (cy - ay)) + c2 * (ay - by)) / d, y = ((a2 * (cx - bx) + b2 * (ax - cx)) + c2 * (bx - ax)) / d;
        double r = std::hypot(ax - x, ay - y);
        bool ok = std::fabs(d) > 1e-6 && std::isfinite(r) && r > rr0 * r_hint && r < rr1 * r_hint;
        if (hint) ok = ok && std::hypot(x - hx, y - hy) < 0.6 * r_hint;
        if (ok) { ux.push_back(x); uy.push_back(y); R.push_back(r); }
    }
    if (ux.empty()) return 0;
    int best = 0; double bs = 0; V mn(n); std::vector<unsigned char> inl(n);
    for (size_t a = 0; a < ux.size(); a++) {
        long cnt = 0;
        for (int b = 0; b < n; b++) { double r = std::fabs(std::hypot(pts[2 * b] - ux[a], pts[2 * b + 1] - uy[a]) - R[a]); cnt += r < tol; mn[b] = std::min(r, tol); }
        double s = (double)cnt - 1e-3 * pw_sum(mn.data(), (size_t)n) / tol;
        if (a == 0 || s > bs) { bs = s; best = (int)a; }
    }
    for (int b = 0; b < n; b++) mask[b] = std::fabs(std::hypot(pts[2 * b] - ux[best], pts[2 * b + 1] - uy[best]) - R[best]) < tol;
    double cc[3] = {ux[best], uy[best], R[best]}; V px, py;
    auto remask = [&]() { for (int b = 0; b < n; b++) mask[b] = std::fabs(std::hypot(pts[2 * b] - cc[0], pts[2 * b + 1] - cc[1]) - cc[2]) < tol; };
    for (int it = 0; it < 3; it++) {
        if (count(mask, n) < 6) return 0;
        sel(pts, mask, n, px, py); kasa(px, py, cc); geom_refine(px, py, cc); remask();
    }
    if (count(mask, n) < 6) return 0;
    sel(pts, mask, n, px, py); geom_refine(px, py, cc); remask();
    c[0] = cc[0]; c[1] = cc[1]; c[2] = cc[2];
    return 1;
}
}
