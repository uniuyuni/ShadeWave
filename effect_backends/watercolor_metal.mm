// Watercolor (水彩画調) の Metal バックエンド。
//
// 表示段 S1 + S2 (cores/watercolor.py の make_view / compose) を GPU の上で一続きに行う。入力 (画・S0 の結果・パラメータ) を渡し、
// 出力を 1 回受け取る。中間結果は GPU のバッファに置いたまま (S2 用の中間結果も View に持つ)。
// 処理は numba / OpenCV の CPU 実装と同じ式・同じ境界・同じ丸めにそろえてある:
//   形態演算 (erode / dilate は窓の外を無視)・Sobel (BORDER_REFLECT_101)・ガウス (カーネルは cv2.getGaussianKernel と同じ)・
//   メディアン (真の中央値)・cv2.resize (INTER_AREA の重み表、INTER_LINEAR、8bit は OpenCV 5 の arm64 と同じ整数式)・
//   cv2.remap / warpAffine (float 座標のまま線形補間)・乱数と value noise (painterly.coord_noise と同じ整数ハッシュ)。
// 画は「領域」(グローバル座標の左上と大きさ) を持ち、大きな画 (書き出し) はタイルに分けて、ぼかし半径分の余白をつけて描く。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

typedef unsigned int uint;

// C++ と Metal で同じ並びの引数の構造体 (int と float だけ)
#define WC_STRUCTS \
    struct Rg { int x0, y0, w, h, gw, gh; }; \
    struct Col { float p2x[9]; float x2p[9]; float wn[3]; float paper[3]; float tint[9]; float cap[3]; float penc[3]; }; \
    struct NoiseA { int w, h; uint sc; int select; float inv_std; float rng; float scale; int lut_n; int mode; float k; int lw; int lh; int lx0; int ly0; }; \
    struct RsA { int sx0, sy0, sw, sh, dw, dh, ch, maxn, gsw, gsh, maxn_y; }; \
    struct GaussA { int x0, y0, w, h, gw, gh, r, ch, border; }; \
    struct RectA { int x0, y0, w, h, gw, gh, lo, hi, dilate, ch; }; \
    struct MedA { int x0, y0, w, h, gw, gh, k; }; \
    struct WarpA { int sw, sh, dw, dh, ch; }; \
    struct FlatA { int w, h, lw, lh, rad, step, has_far; }; \
    struct RetakeA { int w, h, lw; };
#define WC_STR2(...) #__VA_ARGS__
#define WC_STR(...) WC_STR2(__VA_ARGS__)

namespace {

struct Dim { int w; int h; };
WC_STRUCTS

constexpr const char* kMetalSource = R"METAL(

#include <metal_stdlib>
using namespace metal;

struct Dim { int w; int h; };

static inline int reflect101(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p; else p = 2 * len - 2 - p;
    }
    return p;
}
static inline int clampi(int p, int len) { return min(max(p, 0), len - 1); }
static inline float clip01(float x) { return min(max(x, 0.0f), 1.0f); }
static inline float smooth01(float x) { x = clip01(x); return x * x * (3.0f - 2.0f * x); }

// Sobel 3x3 (cv2.Sobel ksize=3、BORDER_REFLECT_101)
kernel void wc_sobel(const device float* src [[buffer(0)]], device float* gx [[buffer(1)]], device float* gy [[buffer(2)]],
                     constant Dim& d [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    int xm = reflect101(x - 1, d.w), xp = reflect101(x + 1, d.w);
    int ym = reflect101(y - 1, d.h), yp = reflect101(y + 1, d.h);
    float a = src[ym * d.w + xm], b = src[ym * d.w + x], c = src[ym * d.w + xp];
    float dd = src[y * d.w + xm], f = src[y * d.w + xp];
    float gg = src[yp * d.w + xm], hh = src[yp * d.w + x], ii = src[yp * d.w + xp];
    gx[y * d.w + x] = (c + 2.0f * f + ii) - (a + 2.0f * dd + gg);
    gy[y * d.w + x] = (gg + 2.0f * hh + ii) - (a + 2.0f * b + c);
}

kernel void wc_products(const device float* gx [[buffer(0)]], const device float* gy [[buffer(1)]],
                        device float* pxx [[buffer(2)]], device float* pyy [[buffer(3)]], device float* pxy [[buffer(4)]],
                        constant int& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float a = gx[i], b = gy[i];
    pxx[i] = a * a; pyy[i] = b * b; pxy[i] = a * b;
}

// 分離ガウス (BORDER_REPLICATE)。dir 0 = 横、1 = 縦
kernel void wc_gauss(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant float* ker [[buffer(2)]],
                     constant int& r [[buffer(3)]], constant int& dir [[buffer(4)]], constant Dim& d [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    float acc = 0.0f;
    if (dir == 0) {
        for (int k = -r; k <= r; ++k) acc += ker[k + r] * src[y * d.w + clampi(x + k, d.w)];
    } else {
        for (int k = -r; k <= r; ++k) acc += ker[k + r] * src[clampi(y + k, d.h) * d.w + x];
    }
    dst[y * d.w + x] = acc;
}

// 構造テンソルから向きのそろい coh と まっすぐな縁 straight
kernel void wc_coh(const device float* jxx [[buffer(0)]], const device float* jyy [[buffer(1)]], const device float* jxy [[buffer(2)]],
                   device float* coh [[buffer(3)]], device float* straight [[buffer(4)]], constant int& n [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float a = jxx[i], b = jyy[i], c = jxy[i];
    float tr = a + b;
    float co = sqrt((a - b) * (a - b) + 4.0f * c * c) / (tr + 1e-3f);
    float strong = clip01(sqrt(tr) / 25.0f);
    coh[i] = co;
    straight[i] = clip01((co - 0.5f) / 0.3f) * strong;
}

// 形態演算 (erode / dilate)。窓の外は無視。窓は (dx, dy) の一覧 (アンカーからの相対位置、src(x + dx, y + dy))
kernel void wc_morph(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int2* offs [[buffer(2)]],
                     constant int& n [[buffer(3)]], constant int& is_dilate [[buffer(4)]], constant Dim& d [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    float v = is_dilate ? -INFINITY : INFINITY;
    for (int k = 0; k < n; ++k) {
        int xx = x + offs[k].x, yy = y + offs[k].y;
        if (xx < 0 || xx >= d.w || yy < 0 || yy >= d.h) continue;
        float s = src[yy * d.w + xx];
        v = is_dilate ? max(v, s) : min(v, s);
    }
    dst[y * d.w + x] = v;
}

// 線の候補: blackhat = close - L、tophat = L - open。(強さ - 10) / 14 を 0..1 に切って、向きのそろい coh を掛ける
kernel void wc_line_cand(const device float* L [[buffer(0)]], const device float* closeL [[buffer(1)]], const device float* openL [[buffer(2)]],
                         const device float* coh [[buffer(3)]], device float* md [[buffer(4)]], device float* mb [[buffer(5)]],
                         constant int& n [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float cw = clip01(coh[i] * 1.5f);
    md[i] = clip01(((closeL[i] - L[i]) - 10.0f) / 14.0f) * cw;
    mb[i] = clip01(((L[i] - openL[i]) - 10.0f) / 14.0f) * cw;
}

// 2x2 の最大で半分の大きさへ (h2 = h / 2、w2 = w / 2)
kernel void wc_halfmax(const device float* m [[buffer(0)]], device float* sm [[buffer(1)]], constant Dim& d [[buffer(2)]], constant Dim& d2 [[buffer(3)]],
                       uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d2.w || y >= d2.h) return;
    float a = m[(2 * y) * d.w + 2 * x], b = m[(2 * y) * d.w + 2 * x + 1];
    float c = m[(2 * y + 1) * d.w + 2 * x], e = m[(2 * y + 1) * d.w + 2 * x + 1];
    sm[y * d2.w + x] = max(max(a, b), max(c, e));
}

kernel void wc_copy(const device float* a [[buffer(0)]], device float* dst [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    dst[i] = a[i];
}

kernel void wc_max_acc(const device float* a [[buffer(0)]], device float* acc [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    acc[i] = max(acc[i], a[i]);
}

// cv2.resize (INTER_LINEAR、半画素ずらし、端は複製)
kernel void wc_resize_linear(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant Dim& ds [[buffer(2)]], constant Dim& dd [[buffer(3)]],
                             uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= dd.w || y >= dd.h) return;
    float fx = (float(x) + 0.5f) * (float(ds.w) / float(dd.w)) - 0.5f;
    float fy = (float(y) + 0.5f) * (float(ds.h) / float(dd.h)) - 0.5f;
    int x0 = int(floor(fx)), y0 = int(floor(fy));
    float tx = fx - float(x0), ty = fy - float(y0);
    int xa = clampi(x0, ds.w), xb = clampi(x0 + 1, ds.w), ya = clampi(y0, ds.h), yb = clampi(y0 + 1, ds.h);
    float top = src[ya * ds.w + xa] * (1.0f - tx) + src[ya * ds.w + xb] * tx;
    float bot = src[yb * ds.w + xa] * (1.0f - tx) + src[yb * ds.w + xb] * tx;
    dst[y * dd.w + x] = top * (1.0f - ty) + bot * ty;
}

// 長い線だけ残す: min(m, 太らせた長い線)。さらに (x - 0.5) / 0.3 を 0..1 に切る (線の判定の最後)
kernel void wc_line_final(const device float* m [[buffer(0)]], const device float* grown [[buffer(1)]], device float* out [[buffer(2)]],
                          constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = clip01((min(m[i], grown[i]) - 0.5f) / 0.3f);
}

// 細部: 暗い小さな形 dk と明るい小さな形 br (median の前)。local = L のゆるいぼかし
kernel void wc_detail_cand(const device float* bh_s [[buffer(0)]], const device float* bh_m [[buffer(1)]], const device float* th_s [[buffer(2)]],
                           const device float* local [[buffer(3)]], device float* dk [[buffer(4)]], device float* br [[buffer(5)]],
                           constant int& n [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float t0 = 5.0f - 2.5f * smooth01((local[i] - 60.0f) / 25.0f);
    dk[i] = max(clip01((bh_s[i] - t0) / 10.0f), 0.8f * clip01((bh_m[i] - 8.0f) / 14.0f));
    br[i] = clip01((th_s[i] - 8.0f) / 12.0f);
}

// blackhat / tophat の前処理 (close - L、L - open) を足す
kernel void wc_sub(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]], device float* out [[buffer(2)]],
                   constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = a[i] - b[i];
}

// (x * 255) を 8bit に切り捨てて 3x3 メディアン (BORDER_REPLICATE)、255 で割って戻す
kernel void wc_median3_u8(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant Dim& d [[buffer(2)]],
                          uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    uint v[9];
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            v[k++] = uint(src[clampi(y + dy, d.h) * d.w + clampi(x + dx, d.w)] * 255.0f);
    for (int i = 1; i < 9; ++i) {
        uint t = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > t) { v[j + 1] = v[j]; --j; }
        v[j + 1] = t;
    }
    dst[y * d.w + x] = float(v[4]) / 255.0f;
}

kernel void wc_green(const device float* a [[buffer(0)]], device float* out [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = smooth01((-a[i] - 3.0f) / 6.0f);
}
)METAL";
constexpr const char* kMetalSource2 = R"METAL(

// ===========================================================================
// ここから下は S1+S2 を GPU で一続きにするための kernel (cores/watercolor.py の numba / OpenCV の処理と同じ式)。
// 画は「領域」(グローバル座標の左上 x0, y0 と大きさ w, h、グローバルの大きさ gw, gh) を持つ。境界処理はグローバルの端で行い、
// 領域の外を読むときは領域の端に寄せる (タイル分割したときの縁は呼び出し側の余白で捨てる)。
// ===========================================================================

static inline int bord_mode(int p, int len, int mode) {
    if (len <= 1) return 0;
    if (mode == 0) return min(max(p, 0), len - 1);                    // BORDER_REPLICATE
    if (mode == 1) {                                                  // BORDER_REFLECT_101
        while (p < 0 || p >= len) { if (p < 0) p = -p; else p = 2 * len - 2 - p; }
        return p;
    }
    while (p < 0 || p >= len) { if (p < 0) p = -p - 1; else p = 2 * len - 1 - p; }   // BORDER_REFLECT
    return p;
}
static inline int rcx(constant Rg& r, int X) { return min(max(X, r.x0), r.x0 + r.w - 1) - r.x0; }
static inline int rcy(constant Rg& r, int Y) { return min(max(Y, r.y0), r.y0 + r.h - 1) - r.y0; }

static inline float oetf(float x) {
    if (x <= 0.0f) return 0.0f;
    float t = x * 4096.0f;
    int i = int(t);
    if (i >= 4096) return OETF_LUT[4096];
    float f = t - float(i);
    return OETF_LUT[i] * (1.0f - f) + OETF_LUT[i + 1] * f;
}
static inline float eotf(float e) {
    if (e <= 0.0f) return 0.0f;
    float t = e * 4096.0f;
    int i = int(t);
    if (i >= 4096) return EOTF_LUT[4096];
    float f = t - float(i);
    return EOTF_LUT[i] * (1.0f - f) + EOTF_LUT[i + 1] * f;
}
static inline float lab_f(float t) { return t > 0.008856451679035631f ? pow(t, 0.33333334f) : (903.2962962962963f * t + 16.0f) / 116.0f; }
static inline float lab_f_inv(float f) { float f3 = f * f * f; return f3 > 0.008856451679035631f ? f3 : (116.0f * f - 16.0f) / 903.2962962962963f; }

// ---- 色 ----
kernel void wc2_lab(const device float* rgb [[buffer(0)]], device float* Lo [[buffer(1)]], device float* Ao [[buffer(2)]],
                    constant Col& c [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float r = max(rgb[3 * i], 0.0f), g = max(rgb[3 * i + 1], 0.0f), b = max(rgb[3 * i + 2], 0.0f);
    float fx = lab_f((c.p2x[0] * r + c.p2x[1] * g + c.p2x[2] * b) / c.wn[0]);
    float fy = lab_f((c.p2x[3] * r + c.p2x[4] * g + c.p2x[5] * b) / c.wn[1]);
    Lo[i] = 116.0f * fy - 16.0f;
    Ao[i] = 500.0f * (fx - fy);
}

kernel void wc2_chroma(const device float* rgb [[buffer(0)]], device float* out [[buffer(1)]], constant Col& c [[buffer(2)]],
                       constant float& chroma [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float r = max(rgb[3 * i], 0.0f), g = max(rgb[3 * i + 1], 0.0f), b = max(rgb[3 * i + 2], 0.0f);
    float fx = lab_f((c.p2x[0] * r + c.p2x[1] * g + c.p2x[2] * b) / c.wn[0]);
    float fy = lab_f((c.p2x[3] * r + c.p2x[4] * g + c.p2x[5] * b) / c.wn[1]);
    float fz = lab_f((c.p2x[6] * r + c.p2x[7] * g + c.p2x[8] * b) / c.wn[2]);
    float a = 500.0f * (fx - fy) * chroma;
    float bb = 200.0f * (fy - fz) * chroma;
    float x = c.wn[0] * lab_f_inv(fy + a / 500.0f);
    float y = c.wn[1] * lab_f_inv(fy);
    float z = c.wn[2] * lab_f_inv(fy - bb / 200.0f);
    for (int k = 0; k < 3; ++k) out[3 * i + k] = clip01(c.x2p[3 * k] * x + c.x2p[3 * k + 1] * y + c.x2p[3 * k + 2] * z);
}

kernel void wc2_faces(const device float* f [[buffer(0)]], device float* out [[buffer(1)]], constant Col& c [[buffer(2)]],
                      constant float* a [[buffer(3)]] /* chroma, white_l, ramp */, constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float r = max(f[3 * i], 0.0f), g = max(f[3 * i + 1], 0.0f), b = max(f[3 * i + 2], 0.0f);
    float fx = lab_f((c.p2x[0] * r + c.p2x[1] * g + c.p2x[2] * b) / c.wn[0]);
    float fy = lab_f((c.p2x[3] * r + c.p2x[4] * g + c.p2x[5] * b) / c.wn[1]);
    float fz = lab_f((c.p2x[6] * r + c.p2x[7] * g + c.p2x[8] * b) / c.wn[2]);
    float L = 116.0f * fy - 16.0f;
    float aa = 500.0f * (fx - fy) * a[0];
    float bb = 200.0f * (fy - fz) * a[0];
    float pw = smooth01((L - a[1]) / a[2]);
    float fy2 = (L + 16.0f) / 116.0f;
    float x = c.wn[0] * lab_f_inv(fy2 + aa / 500.0f);
    float y = c.wn[1] * lab_f_inv(fy2);
    float z = c.wn[2] * lab_f_inv(fy2 - bb / 200.0f);
    for (int k = 0; k < 3; ++k) {
        float v = clip01(c.x2p[3 * k] * x + c.x2p[3 * k + 1] * y + c.x2p[3 * k + 2] * z);
        out[3 * i + k] = v * (1.0f - pw) + c.paper[k] * pw;
    }
}

// 線の色: 符号化値にして濃さ dens を掛ける (_k_density_enc)
kernel void wc2_enc_density(const device float* rgb [[buffer(0)]], device float* out [[buffer(1)]], constant float& dens [[buffer(2)]],
                            constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    for (int k = 0; k < 3; ++k) {
        float v = clip01(oetf(clip01(rgb[3 * i + k])));
        out[3 * i + k] = clip01(v * (1.0f - (1.0f - v) * (dens - 1.0f)));
    }
}

kernel void wc2_enc(const device float* rgb [[buffer(0)]], device float* out [[buffer(1)]], constant int& n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = oetf(clip01(rgb[i]));
}

// 線形 -> sRGB の符号化 8bit (メディアンの前)
kernel void wc2_enc8(const device float* rgb [[buffer(0)]], device uchar* out [[buffer(1)]], constant int& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = uchar(oetf(clip01(rgb[i])) * 255.0f + 0.5f);
}
kernel void wc2_dec8(const device uchar* u8 [[buffer(0)]], device float* out [[buffer(1)]], constant int& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = eotf(float(u8[i]) / 255.0f);
}

// ---- 面を塗る ----
kernel void wc2_warp(const device float* img [[buffer(0)]], const device float* n1x [[buffer(1)]], const device float* n2x [[buffer(2)]],
                     const device float* n1y [[buffer(3)]], const device float* n2y [[buffer(4)]], const device float* calm [[buffer(5)]],
                     device float* out [[buffer(6)]], constant Rg& r [[buffer(7)]], constant float* a [[buffer(8)]] /* a1, a2 */,
                     uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= r.w || int(g.y) >= r.h) return;
    int i = int(g.y) * r.w + int(g.x);
    float k = 1.0f - calm[i];
    float x = float(r.x0 + int(g.x)) + (n1x[i] * a[0] + n2x[i] * a[1]) * k;
    float y = float(r.y0 + int(g.y)) + (n1y[i] * a[0] + n2y[i] * a[1]) * k;
    float W = float(r.gw), H = float(r.gh);
    if (x < 0.0f) x = -x - 1.0f;
    if (x > W - 1.0f) x = 2.0f * W - 1.0f - x;
    if (y < 0.0f) y = -y - 1.0f;
    if (y > H - 1.0f) y = 2.0f * H - 1.0f - y;
    x = min(max(x, 0.0f), W - 1.0f);
    y = min(max(y, 0.0f), H - 1.0f);
    int x0 = int(x), y0 = int(y);
    int x1 = min(x0 + 1, r.gw - 1), y1 = min(y0 + 1, r.gh - 1);
    float fx = x - float(x0), fy = y - float(y0);
    int xa = rcx(r, x0), xb = rcx(r, x1), ya = rcy(r, y0), yb = rcy(r, y1);
    for (int c = 0; c < 3; ++c) {
        float top = img[(ya * r.w + xa) * 3 + c] * (1.0f - fx) + img[(ya * r.w + xb) * 3 + c] * fx;
        float bot = img[(yb * r.w + xa) * 3 + c] * (1.0f - fx) + img[(yb * r.w + xb) * 3 + c] * fx;
        out[i * 3 + c] = top * (1.0f - fy) + bot * fy;
    }
}

kernel void wc2_blur_lost(const device float* in [[buffer(0)]], const device float* soft [[buffer(1)]], const device float* sel [[buffer(2)]],
                          const device float* calm [[buffer(3)]], device float* out [[buffer(4)]], constant int& n [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float t = min(max((sel[i] - 0.3f) / 0.6f, 0.0f), 1.0f);
    float lost = t * t * (3.0f - 2.0f * t) * 0.8f * (1.0f - calm[i]);
    for (int c = 0; c < 3; ++c) out[3 * i + c] = in[3 * i + c] * (1.0f - lost) + soft[3 * i + c] * lost;
}

kernel void wc2_two_layer(const device float* t1 [[buffer(0)]], const device float* t2 [[buffer(1)]], device float* out [[buffer(2)]],
                          constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    for (int c = 0; c < 3; ++c) {
        float a = oetf(clip01(t1[3 * i + c]));
        float b = oetf(clip01(t2[3 * i + c]));
        float lift_a = 1.0f - (1.0f - a) * 0.5f;
        float lift_b = 1.0f - (1.0f - b) * 0.5f;
        float v = lift_b * clip01(a / max(lift_a, 1.0e-3f));
        out[3 * i + c] = eotf(clip01(v));
    }
}

// 顔料の前の L* (⑤)
kernel void wc2_lum(const device float* rgb [[buffer(0)]], device float* Lo [[buffer(1)]], constant Col& c [[buffer(2)]],
                    constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float r = max(rgb[3 * i], 0.0f), g = max(rgb[3 * i + 1], 0.0f), b = max(rgb[3 * i + 2], 0.0f);
    Lo[i] = 116.0f * lab_f((c.p2x[3] * r + c.p2x[4] * g + c.p2x[5] * b) / c.wn[1]) - 16.0f;
}

kernel void wc2_pigment(const device float* t [[buffer(0)]], const device float* bl [[buffer(1)]], const device float* g [[buffer(2)]],
                        const device float* wnz [[buffer(3)]], const device float* sky [[buffer(4)]], device float* out [[buffer(5)]],
                        constant Col& c [[buffer(6)]], constant float* a [[buffer(7)]] /* rim, gran, wash */, constant int& n [[buffer(8)]],
                        uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float r = max(t[3 * i], 0.0f), gg = max(t[3 * i + 1], 0.0f), b = max(t[3 * i + 2], 0.0f);
    float L = 116.0f * lab_f((c.p2x[3] * r + c.p2x[4] * gg + c.p2x[5] * b) / c.wn[1]) - 16.0f;
    float edge_dark = clip01((bl[i] - L) / 8.0f);
    float dark = min(1.0f - L / 100.0f, 0.45f);
    float sk = sky[i];
    float dens = 1.0f + a[0] * edge_dark + a[1] * g[i] * dark * (1.0f - 0.5f * sk) + a[2] * (1.0f - 0.7f * sk) * wnz[i];
    for (int k = 0; k < 3; ++k) {
        float e = oetf(clip01(t[3 * i + k]));
        out[3 * i + k] = eotf(clip01(e * (1.0f - (1.0f - e) * (dens - 1.0f))));
    }
}

// ---- 重ね ----
// first なら下は空。const_color なら色は 3 要素 (c0..c2)、そうでなければ color の画素ごとの値
kernel void wc2_over(const device float* alpha [[buffer(0)]], const device float* cpre [[buffer(1)]], const device float* a [[buffer(2)]],
                     const device float* color [[buffer(3)]], device float* oa [[buffer(4)]], device float* oc [[buffer(5)]],
                     constant float* p [[buffer(6)]] /* first, const_color, c0, c1, c2 */, constant int& n [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    bool first = p[0] > 0.5f, cst = p[1] > 0.5f;
    float la = a[i];
    float prev = first ? 0.0f : alpha[i];
    oa[i] = 1.0f - (1.0f - prev) * (1.0f - la);
    for (int c = 0; c < 3; ++c) {
        float col = cst ? p[2 + c] : color[3 * i + c];
        float before = first ? 0.0f : cpre[3 * i + c] * (1.0f - la);
        oc[3 * i + c] = before + col * la;
    }
}

kernel void wc2_over_base(const device float* base [[buffer(0)]], const device float* alpha [[buffer(1)]], const device float* cpre [[buffer(2)]],
                          device float* out [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    for (int c = 0; c < 3; ++c) out[3 * i + c] = oetf(clip01(base[3 * i + c])) * (1.0f - alpha[i]) + cpre[3 * i + c];
}

kernel void wc2_detail_color(const device float* oe [[buffer(0)]], const device float* se [[buffer(1)]], device float* out [[buffer(2)]],
                             constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    for (int c = 0; c < 3; ++c) {
        float v = clip01(oe[3 * i + c]);
        float u = clip01(se[3 * i + c]);
        out[3 * i + c] = 0.5f * clip01(v * (1.0f - (1.0f - v) * 0.7f)) + 0.5f * clip01(u * (1.0f - (1.0f - u) * 0.2f));
    }
}

kernel void wc2_finish(const device float* base [[buffer(0)]], const device float* alpha [[buffer(1)]], const device float* cpre [[buffer(2)]],
                       device float* out [[buffer(3)]], constant Col& c [[buffer(4)]], constant int& n [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float a = alpha[i];
    float v[3];
    for (int k = 0; k < 3; ++k) v[k] = eotf(clip01(oetf(clip01(base[3 * i + k])) * (1.0f - a) + cpre[3 * i + k]));
    for (int k = 0; k < 3; ++k) {
        float s = c.tint[3 * k] * v[0] + c.tint[3 * k + 1] * v[1] + c.tint[3 * k + 2] * v[2];
        out[3 * i + k] = min(max(s, 0.0f), c.cap[k]);
    }
}

// ---- 手描きの線 ----
kernel void wc2_press_zones(const device float* press [[buffer(0)]], device float* fat [[buffer(1)]], device float* thin [[buffer(2)]],
                            constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float p = press[i];
    float a = min(max((p - 0.45f) / 0.3f, 0.0f), 1.0f);
    float b = min(max((-0.45f - p) / 0.3f, 0.0f), 1.0f);
    fat[i] = a * a * (3.0f - 2.0f * a);
    thin[i] = b * b * (3.0f - 2.0f * b);
}

// 揺らす先の座標 = 画素の位置 + 揺れ (グローバル座標)
kernel void wc2_add_coord(device float* m [[buffer(0)]], constant Rg& r [[buffer(1)]], constant int& axis [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= r.w || int(g.y) >= r.h) return;
    int i = int(g.y) * r.w + int(g.x);
    m[i] = m[i] + float(axis == 0 ? r.x0 + int(g.x) : r.y0 + int(g.y));
}

// cv2.remap (INTER_LINEAR、BORDER_REFLECT)。座標は float32 のまま (OpenCV 5 は量子化しない)
kernel void wc2_remap(const device float* src [[buffer(0)]], const device float* mx [[buffer(1)]], const device float* my [[buffer(2)]],
                      device float* dst [[buffer(3)]], constant Rg& r [[buffer(4)]], constant int& ch [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= r.w || int(g.y) >= r.h) return;
    int i = int(g.y) * r.w + int(g.x);
    float X = mx[i], Y = my[i];
    float fxl = floor(X), fyl = floor(Y);
    int ix = int(fxl), iy = int(fyl);
    float fx = X - fxl, fy = Y - fyl;
    int xa = rcx(r, bord_mode(ix, r.gw, 2)), xb = rcx(r, bord_mode(ix + 1, r.gw, 2));
    int ya = rcy(r, bord_mode(iy, r.gh, 2)), yb = rcy(r, bord_mode(iy + 1, r.gh, 2));
    for (int c = 0; c < ch; ++c) {
        float v = src[(ya * r.w + xa) * ch + c] * ((1.0f - fy) * (1.0f - fx)) + src[(ya * r.w + xb) * ch + c] * ((1.0f - fy) * fx)
                + src[(yb * r.w + xa) * ch + c] * (fy * (1.0f - fx)) + src[(yb * r.w + xb) * ch + c] * (fy * fx);
        dst[i * ch + c] = v;
    }
}

kernel void wc2_hand_post(const device float* a [[buffer(0)]], const device float* fatd [[buffer(1)]], const device float* fatz [[buffer(2)]],
                          const device float* thin [[buffer(3)]], const device float* gap [[buffer(4)]], device float* out [[buffer(5)]],
                          constant float* p [[buffer(6)]] /* thin_gain, has_gap */, constant int& n [[buffer(7)]],
                          uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float v = a[i] + (fatd[i] - a[i]) * fatz[i];
    v = v * (1.0f - thin[i] * (1.0f - p[0]));
    if (p[1] > 0.5f) v = v * gap[i];
    out[i] = v;
}

// ---- 小さな画素ごとの式 ----
kernel void wc2_scale_clip(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], constant float& k [[buffer(2)]],
                           constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = clip01(in[i] * k);
}
kernel void wc2_mul(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]], device float* out [[buffer(2)]],
                    constant float& k [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = a[i] * b[i] * k;
}
// 線の判定に S0 の領域と強さを掛ける: (x * allow) * k
kernel void wc2_mul_allow(device float* x [[buffer(0)]], const device float* allow [[buffer(1)]], constant float& k [[buffer(2)]],
                          constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    x[i] = (x[i] * allow[i]) * k;
}
kernel void wc2_max2(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]], device float* out [[buffer(2)]],
                     constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = max(a[i], b[i]);
}
kernel void wc2_clip01(device float* x [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    x[i] = clip01(x[i]);
}
kernel void wc2_smooth_aff(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], constant float* p [[buffer(2)]] /* off, inv */,
                           constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = smooth01((in[i] - p[0]) * p[1]);
}
// bright_gate の元: smooth01((blur - L0) / ramp)
kernel void wc2_bright_src(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], constant float* p [[buffer(2)]] /* L0, ramp */,
                           constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = smooth01((in[i] - p[0]) / p[1]);
}
// 筆圧のむら: LINE_PRESSURE_MIN + (1 - LINE_PRESSURE_MIN) * smooth01((n + 1) / 2)
kernel void wc2_wob(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], constant float& pmin [[buffer(2)]],
                    constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = pmin + (1.0f - pmin) * smooth01((in[i] + 1.0f) / 2.0f);
}
// ab * wob * 0.8、ad * wob
kernel void wc2_wobmul(const device float* a [[buffer(0)]], const device float* wob [[buffer(1)]], device float* out [[buffer(2)]],
                       constant float& k [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = (a[i] * wob[i]) * k;
}
kernel void wc2_axpy2(const device float* x [[buffer(0)]], const device float* y [[buffer(1)]], device float* out [[buffer(2)]],
                      constant float* p [[buffer(3)]] /* a, b */, constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = x[i] * p[0] + y[i] * p[1];
}
kernel void wc2_crop(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant Rg& rs [[buffer(2)]], constant Rg& rd [[buffer(3)]],
                     constant int& ch [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= rd.w || int(g.y) >= rd.h) return;
    int xs = rcx(rs, rd.x0 + int(g.x)), ys = rcy(rs, rd.y0 + int(g.y));
    for (int c = 0; c < ch; ++c) dst[(int(g.y) * rd.w + int(g.x)) * ch + c] = src[(ys * rs.w + xs) * ch + c];
}
kernel void wc2_zero_u32(device uint* a [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    a[i] = 0;
}

// ---- 細部の S2 の元 ----
// keep = max(smooth01((noise + 0.9) / 0.6), smooth01((coh - 0.55) / 0.2)); free = keep * (1 - sky);
// bright_ok = free * 0.7 * smooth01((55 - local) / 15) * (1 - green)
kernel void wc2_detail_maps(const device float* nz [[buffer(0)]], const device float* coh [[buffer(1)]], const device float* sky [[buffer(2)]],
                            const device float* local [[buffer(3)]], const device float* green [[buffer(4)]], device float* freeo [[buffer(5)]],
                            device float* okay [[buffer(6)]], constant int& n [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float keep = smooth01((nz[i] + 0.9f) / 0.6f);
    keep = max(keep, smooth01((coh[i] - 0.55f) / 0.2f));
    float fr = keep * (1.0f - sky[i]);
    freeo[i] = fr;
    okay[i] = fr * 0.7f * smooth01((55.0f - local[i]) / 15.0f) * (1.0f - green[i]);
}
// a = smooth01((m - th) / 0.15) * w
kernel void wc2_detail_alpha(const device float* m [[buffer(0)]], const device float* w [[buffer(1)]], device float* out [[buffer(2)]],
                             constant float* p [[buffer(3)]] /* th */, constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = smooth01((m[i] - p[0]) / 0.15f) * w[i];
}

// ---- ノイズ (painterly.coord_noise と同じ値) ----
static inline float lat_val(int ix, int iy, uint sc) {
    uint x = (uint(ix) * 0x8DA6B343u) ^ (uint(iy) * 0xD8163841u);
    x ^= sc;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return float(x) * 2.3283064365386963e-10f - 0.5f;
}
kernel void wc2_noise(device float* out [[buffer(0)]], const device int* tix [[buffer(1)]], const device float* tsx [[buffer(2)]],
                      const device int* tiy [[buffer(3)]], const device float* tsy [[buffer(4)]], const device float* lut [[buffer(5)]],
                      constant NoiseA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= a.w || int(g.y) >= a.h) return;
    int ix = tix[g.x], iy = tiy[g.y];
    float tx = tsx[g.x], ty = tsy[g.y];
    float v00 = lat_val(ix, iy, a.sc), v10 = lat_val(ix + 1, iy, a.sc), v01 = lat_val(ix, iy + 1, a.sc), v11 = lat_val(ix + 1, iy + 1, a.sc);
    float r0 = v00 * (1.0f - ty) + v01 * ty;
    float r1 = v10 * (1.0f - ty) + v11 * ty;
    float val = (r0 * (1.0f - tx) + r1 * tx) / a.inv_std;
    if (a.select != 0) {
        float t = (val + a.rng) * a.scale;
        int last = a.lut_n - 1;
        if (t <= 0.0f) val = lut[0];
        else if (t >= float(last)) val = lut[last];
        else { int k = int(t); float f = t - float(k); val = lut[k] * (1.0f - f) + lut[k + 1] * f; }
    }
    int i = int(g.y) * a.w + int(g.x);
    if (a.mode == 0) out[i] = val; else out[i] = (out[i] - val) * a.k;
}

// ---- 再標本化 (OpenCV の INTER_AREA / INTER_LINEAR と同じ表を使う) ----
// 表: info[2 * d] = 最初の元の添字 (グローバル)、info[2 * d + 1] = 個数、wt[d * maxn + k] = 重み
kernel void wc2_rs_h_f(const device float* src [[buffer(0)]], device float* tmp [[buffer(1)]], const device int* info [[buffer(2)]],
                       const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.sh) return;
    int first = info[2 * xi], cnt = info[2 * xi + 1];
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            int xx = min(max(min(max(first + k, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
            acc += wt[xi * a.maxn + k] * src[(yi * a.sw + xx) * a.ch + c];
        }
        tmp[(yi * a.dw + xi) * a.ch + c] = acc;
    }
}
kernel void wc2_rs_v_f(const device float* tmp [[buffer(0)]], device float* dst [[buffer(1)]], const device int* info [[buffer(2)]],
                       const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int first = info[2 * yi], cnt = info[2 * yi + 1];
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            int yy = min(max(min(max(first + k, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
            acc += wt[yi * a.maxn + k] * tmp[(yy * a.dw + xi) * a.ch + c];
        }
        dst[(yi * a.dw + xi) * a.ch + c] = acc;
    }
}
// 8bit の入力 (面積平均: 浮動小数で足して四捨五入)
kernel void wc2_rs_h_u(const device uchar* src [[buffer(0)]], device float* tmp [[buffer(1)]], const device int* info [[buffer(2)]],
                       const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.sh) return;
    int first = info[2 * xi], cnt = info[2 * xi + 1];
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            int xx = min(max(min(max(first + k, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
            acc += wt[xi * a.maxn + k] * float(src[(yi * a.sw + xx) * a.ch + c]);
        }
        tmp[(yi * a.dw + xi) * a.ch + c] = acc;
    }
}
kernel void wc2_rs_v_fu(const device float* tmp [[buffer(0)]], device uchar* dst [[buffer(1)]], const device int* info [[buffer(2)]],
                        const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int first = info[2 * yi], cnt = info[2 * yi + 1];
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            int yy = min(max(min(max(first + k, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
            acc += wt[yi * a.maxn + k] * tmp[(yy * a.dw + xi) * a.ch + c];
        }
        dst[(yi * a.dw + xi) * a.ch + c] = uchar(min(max(rint(acc), 0.0f), 255.0f));
    }
}
// 8bit の線形補間 (OpenCV 5 の arm64: 横は 11bit の整数、縦は SIMD の (x >> 4) * b >> 16 の式)
kernel void wc2_rs_h_ui(const device uchar* src [[buffer(0)]], device int* tmp [[buffer(1)]], const device int* info [[buffer(2)]],
                        const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.sh) return;
    int first = info[2 * xi], cnt = info[2 * xi + 1];
    for (int c = 0; c < a.ch; ++c) {
        int acc = 0;
        for (int k = 0; k < cnt; ++k) {
            int xx = min(max(min(max(first + k, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
            acc += int(wt[xi * a.maxn + k]) * int(src[(yi * a.sw + xx) * a.ch + c]);
        }
        tmp[(yi * a.dw + xi) * a.ch + c] = acc;
    }
}
kernel void wc2_rs_v_iu(const device int* tmp [[buffer(0)]], device uchar* dst [[buffer(1)]], const device int* info [[buffer(2)]],
                        const device float* wt [[buffer(3)]], constant RsA& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int first = info[2 * yi], b0 = int(wt[yi * a.maxn]), b1 = int(wt[yi * a.maxn + 1]);
    int ya = min(max(min(max(first, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
    int yb = min(max(min(max(first + 1, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
    for (int c = 0; c < a.ch; ++c) {
        int s0 = tmp[(ya * a.dw + xi) * a.ch + c] >> 4;
        int s1 = tmp[(yb * a.dw + xi) * a.ch + c] >> 4;
        int v = ((s0 * b0) >> 16) + ((s1 * b1) >> 16);
        dst[(yi * a.dw + xi) * a.ch + c] = uchar(min(max((v + 2) >> 2, 0), 255));
    }
}

// ---- ガウス・矩形の形態演算・メディアン (領域の中で。境界はグローバルの端) ----
kernel void wc2_gauss_h(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device float* ker [[buffer(2)]],
                        constant GaussA& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int X = a.x0 + x;
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = -a.r; k <= a.r; ++k) {
            int xx = min(max(bord_mode(X + k, a.gw, a.border) - a.x0, 0), a.w - 1);
            acc += ker[k + a.r] * src[(y * a.w + xx) * a.ch + c];
        }
        dst[(y * a.w + x) * a.ch + c] = acc;
    }
}
kernel void wc2_gauss_v(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device float* ker [[buffer(2)]],
                        constant GaussA& a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int Y = a.y0 + y;
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int k = -a.r; k <= a.r; ++k) {
            int yy = min(max(bord_mode(Y + k, a.gh, a.border) - a.y0, 0), a.h - 1);
            acc += ker[k + a.r] * src[(yy * a.w + x) * a.ch + c];
        }
        dst[(y * a.w + x) * a.ch + c] = acc;
    }
}
// 矩形の膨張 / 収縮 (窓の外は無視)。窓は dx = lo..hi
kernel void wc2_rect_h(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant RectA& a [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int X = a.x0 + x;
    for (int c = 0; c < a.ch; ++c) {
    float v = a.dilate ? -INFINITY : INFINITY;
    for (int d = a.lo; d <= a.hi; ++d) {
        int XX = X + d;
        if (XX < 0 || XX >= a.gw) continue;
        float s = src[(y * a.w + min(max(XX - a.x0, 0), a.w - 1)) * a.ch + c];
        v = a.dilate ? max(v, s) : min(v, s);
    }
    dst[(y * a.w + x) * a.ch + c] = v;
    }
}
kernel void wc2_rect_v(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant RectA& a [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int Y = a.y0 + y;
    for (int c = 0; c < a.ch; ++c) {
    float v = a.dilate ? -INFINITY : INFINITY;
    for (int d = a.lo; d <= a.hi; ++d) {
        int YY = Y + d;
        if (YY < 0 || YY >= a.gh) continue;
        float s = src[(min(max(YY - a.y0, 0), a.h - 1) * a.w + x) * a.ch + c];
        v = a.dilate ? max(v, s) : min(v, s);
    }
    dst[(y * a.w + x) * a.ch + c] = v;
    }
}
kernel void wc2_dil_cross(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant RectA& a [[buffer(2)]],
                          uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int X = a.x0 + x, Y = a.y0 + y;
    float v = src[y * a.w + x];
    if (X > 0) v = max(v, src[y * a.w + min(max(X - 1 - a.x0, 0), a.w - 1)]);
    if (X < a.gw - 1) v = max(v, src[y * a.w + min(max(X + 1 - a.x0, 0), a.w - 1)]);
    if (Y > 0) v = max(v, src[min(max(Y - 1 - a.y0, 0), a.h - 1) * a.w + x]);
    if (Y < a.gh - 1) v = max(v, src[min(max(Y + 1 - a.y0, 0), a.h - 1) * a.w + x]);
    dst[y * a.w + x] = v;
}

// 8bit 3ch の K x K メディアン (BORDER_REPLICATE)。値の二分探索で、真の中央値 (小さい方から N / 2 番目) を求める
template <int K>
static inline void median_body(const device uchar* src, device uchar* dst, constant MedA& a, uint2 g) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int X = a.x0 + x, Y = a.y0 + y;
    constexpr int R = K / 2;
    constexpr int N = K * K;
    constexpr int RANK = N / 2;
    int xs[K], ys[K];
    for (int i = 0; i < K; ++i) {
        xs[i] = min(max(min(max(X + i - R, 0), a.gw - 1) - a.x0, 0), a.w - 1);
        ys[i] = min(max(min(max(Y + i - R, 0), a.gh - 1) - a.y0, 0), a.h - 1);
    }
    for (int c = 0; c < 3; ++c) {
        uchar v[N];
        for (int j = 0; j < K; ++j)
            for (int i = 0; i < K; ++i) v[j * K + i] = src[(ys[j] * a.w + xs[i]) * 3 + c];
        int lo = 0, hi = 255;
        for (int it = 0; it < 8; ++it) {
            int mid = (lo + hi) >> 1;
            int cnt = 0;
            for (int i = 0; i < N; ++i) cnt += (int(v[i]) <= mid) ? 1 : 0;
            if (cnt > RANK) hi = mid; else lo = mid + 1;
        }
        dst[(y * a.w + x) * 3 + c] = uchar(lo);
    }
}
kernel void wc2_median_u8_3(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant MedA& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) { median_body<3>(src, dst, a, g); }
kernel void wc2_median_u8_5(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant MedA& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) { median_body<5>(src, dst, a, g); }
kernel void wc2_median_u8_7(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant MedA& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) { median_body<7>(src, dst, a, g); }
kernel void wc2_median_u8_9(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant MedA& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) { median_body<9>(src, dst, a, g); }

// cv2.warpAffine (INTER_LINEAR、BORDER_REPLICATE): 元は画像全体。座標は dst の列・行ごとの表 (cx, cy) で float32 のまま使う。
// ここでは OpenCV 5 の warpAffine が float 座標のまま補間することに合わせ、元の位置 = ax * x + bx を倍精度で求めた (整数部, 小数部)
kernel void wc2_warp_aff(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device int* tix [[buffer(2)]],
                         const device float* tfx [[buffer(3)]], const device int* tiy [[buffer(4)]], const device float* tfy [[buffer(5)]],
                         constant WarpA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= a.dw || int(g.y) >= a.dh) return;
    int ix = tix[g.x], iy = tiy[g.y];
    float fx = tfx[g.x], fy = tfy[g.y];
    int xa = min(max(ix, 0), a.sw - 1), xb = min(max(ix + 1, 0), a.sw - 1);
    int ya = min(max(iy, 0), a.sh - 1), yb = min(max(iy + 1, 0), a.sh - 1);
    int o = int(g.y) * a.dw + int(g.x);
    for (int c = 0; c < a.ch; ++c) {
        float v = src[(ya * a.sw + xa) * a.ch + c] * ((1.0f - fy) * (1.0f - fx)) + src[(ya * a.sw + xb) * a.ch + c] * ((1.0f - fy) * fx)
                + src[(yb * a.sw + xa) * a.ch + c] * (fy * (1.0f - fx)) + src[(yb * a.sw + xb) * a.ch + c] * (fy * fx);
        dst[o * a.ch + c] = v;
    }
}

// ---- 面のラベルを今の解像度へ引く (重みの多数決) + 面の色 ----
kernel void wc2_uniform(const device int* labels [[buffer(0)]], device int* uni [[buffer(1)]], constant Dim& d [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    int lab = labels[y * d.w + x];
    bool same = true;
    for (int a = 0; a < 4; ++a) {
        int ya = clampi(y - 1 + a, d.h);
        for (int b = 0; b < 4; ++b) if (labels[ya * d.w + clampi(x - 1 + b, d.w)] != lab) same = false;
    }
    uni[y * d.w + x] = same ? lab : -1;
}

// 重みの合計は倍精度の CPU と同じ順位になるよう、float を 2 つ使った誤差なしの足し算 (TwoSum) で数える
static inline int vote_label(const device int* labels, const device int* uni, int lw, int lh, int rad, int i0, int j0,
                             const device float* wyr, const device float* wxr) {
    int u = (uni != labels) ? uni[clampi(i0, lh) * lw + clampi(j0, lw)] : -1;
    if (u >= 0) return u;
    int n2 = 2 * rad;
    int cand[36];
    float hi[36], lo[36];
    int n = 0;
    for (int a = 0; a < n2; ++a) {
        int row = clampi(i0 + a - rad + 1, lh);
        for (int b = 0; b < n2; ++b) {
            float wt = wyr[a] * wxr[b];
            int lab = labels[row * lw + clampi(j0 + b - rad + 1, lw)];
            int k = 0;
            while (k < n && cand[k] != lab) ++k;
            if (k == n) { cand[n] = lab; hi[n] = wt; lo[n] = 0.0f; ++n; }
            else {
                float sum = hi[k] + wt;
                float bb = sum - hi[k];
                float err = (hi[k] - (sum - bb)) + (wt - bb);
                hi[k] = sum;
                lo[k] += err;
            }
        }
    }
    for (int k = 0; k < n; ++k) { float t = hi[k] + lo[k]; lo[k] = lo[k] - (t - hi[k]); hi[k] = t; }
    int best = 0;
    for (int k = 1; k < n; ++k) if (hi[k] > hi[best] || (hi[k] == hi[best] && lo[k] > lo[best])) best = k;
    return cand[best];
}

// 窓の中の 1 つのラベルの重みの合計 (窓の走査順に足す)
static inline float label_weight(const device int* labels, int lw, int lh, int rad, int i0, int j0, int target,
                                 const device float* wyr, const device float* wxr) {
    int n2 = 2 * rad;
    float sum = 0.0f;
    for (int a = 0; a < n2; ++a) {
        int row = clampi(i0 + a - rad + 1, lh);
        for (int b = 0; b < n2; ++b)
            if (labels[row * lw + clampi(j0 + b - rad + 1, lw)] == target) sum += wyr[a] * wxr[b];
    }
    return sum;
}

// 近い画素のラベルが、窓の重みの半分を超えていれば、それが多数決の勝者 (確実なときだけ使う)。決まらなければ -1
static inline int vote_fast(const device int* labels, const device int* uni, int lw, int lh, int rad, int i0, int j0, int ca, int cb,
                            const device float* wyr, const device float* wxr) {
    int u = uni[clampi(i0, lh) * lw + clampi(j0, lw)];
    if (u >= 0) return u;
    int n2 = 2 * rad;
    int lc = labels[clampi(i0 + ca - rad + 1, lh) * lw + clampi(j0 + cb - rad + 1, lw)];
    float sy = 0.0f, sx = 0.0f, sc = 0.0f;
    for (int a = 0; a < n2; ++a) {
        sy += wyr[a]; sx += wxr[a];
        int row = clampi(i0 + a - rad + 1, lh);
        for (int b = 0; b < n2; ++b)
            if (labels[row * lw + clampi(j0 + b - rad + 1, lw)] == lc) sc += wyr[a] * wxr[b];
    }
    if (sc > 0.5f * (sy * sx) * 1.0001f) return lc;
    return -1;
}

kernel void wc2_vote_fast(const device int* labels [[buffer(0)]], const device int* uni [[buffer(1)]], device int* out [[buffer(2)]],
                          const device int* tiy [[buffer(3)]], const device float* twy [[buffer(4)]], const device int* tix [[buffer(5)]],
                          const device float* twx [[buffer(6)]], const device int* tcy [[buffer(7)]], const device int* tcx [[buffer(8)]],
                          device atomic_uint* cnt [[buffer(9)]], device uint* lst [[buffer(10)]],
                          constant FlatA& a [[buffer(11)]], uint2 g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int x = int(g.x), y = int(g.y);
    bool valid = x < a.w && y < a.h;
    int lab = -1;
    if (valid) {
        int xb = (x / a.step) * a.step, yb = (y / a.step) * a.step;
        lab = vote_fast(labels, uni, a.lw, a.lh, a.rad, tiy[yb], tix[xb], tcy[yb], tcx[xb], twy + yb * (2 * a.rad), twx + xb * (2 * a.rad));
        out[y * a.w + x] = lab;
    }
    // 決まらなかった画素を、simdgroup ごとにまとめて 1 回の atomic で一覧へ足す
    uint need = (valid && lab < 0) ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(need);
    uint total = simd_sum(need);
    uint base = 0;
    if (lane == 0 && total > 0) base = atomic_fetch_add_explicit(cnt, total, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (need != 0u) lst[base + rank] = uint(y * a.w + x);
}
// 一覧の個数から、決まらなかった画素を処理する threadgroup (64 スレッド) の数を作る
kernel void wc2_vote_args(const device uint* cnt [[buffer(0)]], device uint* ind [[buffer(1)]]) {
    ind[0] = (cnt[0] + 63u) / 64u;
    ind[1] = 1u;
    ind[2] = 1u;
}
// 窓 (6x6) の各位置が、窓の中で最初に同じラベルが現れる位置 (0..35) を、ラベルの画素 (i0, j0) ごとに前もって数えておく。
// 表の添字は (i0 + 1) * (lw + 1) + (j0 + 1) で、各 36 バイト。ラベルは S0 の結果なので、S0 ごとに 1 回だけ作る
kernel void wc2_group_cells(const device int* labels [[buffer(0)]], device uchar* grp [[buffer(1)]], constant Dim& d [[buffer(2)]],
                            uint2 g [[thread_position_in_grid]]) {
    int j0 = int(g.x) - 1, i0 = int(g.y) - 1;
    if (j0 >= d.w || i0 >= d.h) return;
    int L[36];
    for (int a = 0; a < 6; ++a) {
        int row = clampi(i0 + a - 2, d.h);
        for (int b = 0; b < 6; ++b) L[a * 6 + b] = labels[row * d.w + clampi(j0 + b - 2, d.w)];
    }
    device uchar* o = grp + ((i0 + 1) * (d.w + 1) + (j0 + 1)) * 36;
    for (int p = 0; p < 36; ++p) {
        int q = 0;
        while (L[q] != L[p]) ++q;
        o[p] = uchar(q);
    }
}

// 決まらなかった画素だけ、重みの多数決で決める (窓の位置の分け方は前もって数えた表から読む)
kernel void wc2_vote_slow(const device int* labels [[buffer(0)]], device int* io [[buffer(1)]], const device int* tiy [[buffer(2)]],
                          const device float* twy [[buffer(3)]], const device int* tix [[buffer(4)]], const device float* twx [[buffer(5)]],
                          const device uint* cnt [[buffer(6)]], const device uint* lst [[buffer(7)]], const device uchar* grp [[buffer(8)]],
                          constant FlatA& a [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (i >= cnt[0]) return;
    int p = int(lst[i]);
    int x = p % a.w, y = p / a.w;
    int xb = (x / a.step) * a.step, yb = (y / a.step) * a.step;
    int i0 = tiy[yb], j0 = tix[xb];
    const device float* wyr = twy + yb * 6;
    const device float* wxr = twx + xb * 6;
    const device uchar* gp = grp + ((i0 + 1) * (a.lw + 1) + (j0 + 1)) * 36;
    float hi[36], lo[36];
    for (int k = 0; k < 36; ++k) { hi[k] = 0.0f; lo[k] = 0.0f; }
    float wx[6];
    for (int b = 0; b < 6; ++b) wx[b] = wxr[b];
    for (int r = 0; r < 6; ++r) {
        float wy = wyr[r];
        for (int b = 0; b < 6; ++b) {
            int k = gp[r * 6 + b];
            float wt = wy * wx[b];
            float sum = hi[k] + wt;
            float bb = sum - hi[k];
            float err = (hi[k] - (sum - bb)) + (wt - bb);
            hi[k] = sum;
            lo[k] += err;
        }
    }
    int best = 0;
    float bh = -1.0f, bl = 0.0f;
    for (int k = 0; k < 36; ++k) {
        if (gp[k] != k) continue;                       // その位置のラベルの最初の位置だけが候補
        float t = hi[k] + lo[k];
        float l2 = lo[k] - (t - hi[k]);
        if (t > bh || (t == bh && l2 > bl)) { bh = t; bl = l2; best = k; }
    }
    int row = clampi(i0 + best / 6 - 2, a.lh);
    io[p] = labels[row * a.lw + clampi(j0 + best % 6 - 2, a.lw)];
}
kernel void wc2_flat_color(const device int* l1 [[buffer(0)]], const device int* l2 [[buffer(1)]], const device float* colors [[buffer(2)]],
                           const device float* colors_f [[buffer(3)]], const device float* fm [[buffer(4)]], device float* out [[buffer(5)]],
                           constant FlatA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int o = y * a.w + x;
    int a1 = l1[o];
    if (a.has_far == 0) {
        for (int c = 0; c < 3; ++c) out[3 * o + c] = colors[3 * a1 + c];
    } else {
        int a2 = l2[o];
        float f = fm[o];
        for (int c = 0; c < 3; ++c) out[3 * o + c] = colors[3 * a1 + c] * (1.0f - f) + colors_f[3 * a2 + c] * f;
    }
}

// ---- 色の取り直し: 面ごとの (今の d - S0 の基準 d) の平均 ----
// 1 つのスレッドが同じ行の連続する RUN 画素を受け持ち、ラベルが同じ間は足してから 1 回だけ atomic に書く。
// 値は 2^-22 刻みの整数 (+2^22 して 8bit x 3 に分ける) で足すので、足す順序に依らず結果が決まる
kernel void wc2_retake_acc(const device float* cur [[buffer(0)]], const device float* base [[buffer(1)]], const device int* rows [[buffer(2)]],
                           const device int* cols [[buffer(3)]], const device int* labels [[buffer(4)]], device atomic_uint* acc [[buffer(5)]],
                           constant RetakeA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    int y = int(g.y);
    if (y >= a.h) return;
    int x0 = int(g.x) * 32;
    if (x0 >= a.w) return;
    int x1 = min(x0 + 32, a.w);
    int row = rows[y];
    int cur_l = -1;
    uint s[9];
    uint cnt = 0;
    for (int x = x0; x < x1; ++x) {
        int l = labels[row * a.lw + cols[x]];
        if (l != cur_l) {
            if (cur_l >= 0) {
                for (int k = 0; k < 9; ++k) if (s[k] != 0) atomic_fetch_add_explicit(&acc[cur_l * 10 + k], s[k], memory_order_relaxed);
                atomic_fetch_add_explicit(&acc[cur_l * 10 + 9], cnt, memory_order_relaxed);
            }
            cur_l = l;
            for (int k = 0; k < 9; ++k) s[k] = 0;
            cnt = 0;
        }
        int i = y * a.w + x;
        for (int c = 0; c < 3; ++c) {
            int q = int(rint((cur[3 * i + c] - base[3 * i + c]) * 4194304.0f)) + 4194304;
            q = max(q, 0);
            s[3 * c] += uint(q & 255);
            s[3 * c + 1] += uint((q >> 8) & 255);
            s[3 * c + 2] += uint(q >> 16);
        }
        cnt += 1;
    }
    if (cur_l >= 0) {
        for (int k = 0; k < 9; ++k) if (s[k] != 0) atomic_fetch_add_explicit(&acc[cur_l * 10 + k], s[k], memory_order_relaxed);
        atomic_fetch_add_explicit(&acc[cur_l * 10 + 9], cnt, memory_order_relaxed);
    }
}
kernel void wc2_retake_fin(const device float* colors [[buffer(0)]], const device uint* acc [[buffer(1)]], device float* out [[buffer(2)]],
                           constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    long cnt = long(acc[i * 10 + 9]);
    for (int c = 0; c < 3; ++c) {
        long sum = long(acc[i * 10 + 3 * c]) + (long(acc[i * 10 + 3 * c + 1]) << 8) + (long(acc[i * 10 + 3 * c + 2]) << 16) - cnt * 4194304L;
        float mean = cnt > 0 ? (float(sum) / float(cnt)) / 4194304.0f : 0.0f;
        out[3 * i + c] = clip01(colors[3 * i + c] + mean);
    }
}

kernel void wc2_oneminus(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], constant int& n [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = 1.0f - in[i];
}

// ---- 脚が短いガウスは、タイルを threadgroup メモリに読んでから足す (threadgroup は 32 x 8 スレッド) ----
// 1 スレッドが連続する 4 つの出力を受け持ち、窓の値を 1 回読むごとに 4 つの出力へ足す。核の値は 1 つずつ送って使う
// (出力ごとに窓の先頭から順に足すので、足す順序は素直な実装と同じ)。タイルはチャンネルごとに分けて 8192 float まで
// 横: 8 行 x (128 + 2r + 4) 列。縦: (32 + 2r + 4) 行 x 32 列
kernel void wc2_gauss_h_t(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant float* ker [[buffer(2)]],
                          constant GaussA& a [[buffer(3)]], uint2 lid [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
    threadgroup float4 tv[2048];
    threadgroup float* tf = (threadgroup float*)tv;
    const int r = a.r, ch = a.ch;
    const int spanP = ((128 + 2 * r + 4) + 3) / 4 * 4;
    const int gx0 = int(gid.x) * 128;
    const int ly = int(lid.y), lx = int(lid.x);
    const int y = min(int(gid.y) * 8 + ly, a.h - 1);
    for (int idx = lx; idx < spanP; idx += 32) {
        int xx = min(max(bord_mode(a.x0 + gx0 + idx - r, a.gw, a.border) - a.x0, 0), a.w - 1);
        for (int c = 0; c < ch; ++c) tf[(c * 8 + ly) * spanP + idx] = src[(y * a.w + xx) * ch + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int gy = int(gid.y) * 8 + ly;
    if (gy >= a.h) return;
    const int ox = gx0 + lx * 4;
    if (ox >= a.w) return;
    const int Q = (2 * r + 4 + 3) / 4;               // 窓の 4 個ずつの組の数 (核は 0 で埋めてあるので余りは 0 を掛ける)
    for (int c = 0; c < ch; ++c) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        const int base4 = ((c * 8 + ly) * spanP + lx * 4) / 4;
        for (int q = 0; q < Q; ++q) {
            float4 v = tv[base4 + q];
            float4 kk = *((constant float4*)(ker + q * 4));
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.x;
            acc0 += k0 * v.x; acc1 += k1 * v.x; acc2 += k2 * v.x; acc3 += k3 * v.x;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.y;
            acc0 += k0 * v.y; acc1 += k1 * v.y; acc2 += k2 * v.y; acc3 += k3 * v.y;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.z;
            acc0 += k0 * v.z; acc1 += k1 * v.z; acc2 += k2 * v.z; acc3 += k3 * v.z;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.w;
            acc0 += k0 * v.w; acc1 += k1 * v.w; acc2 += k2 * v.w; acc3 += k3 * v.w;
        }
        float accs[4] = {acc0, acc1, acc2, acc3};
        for (int j = 0; j < 4; ++j) if (ox + j < a.w) dst[(gy * a.w + ox + j) * ch + c] = accs[j];
    }
}
kernel void wc2_gauss_v_t(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant float* ker [[buffer(2)]],
                          constant GaussA& a [[buffer(3)]], uint2 lid [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
    threadgroup float tile[8192];
    const int r = a.r, ch = a.ch;
    const int rowsP = 32 + 2 * r + 4;
    const int lx = int(lid.x), ly = int(lid.y);
    const int gx = int(gid.x) * 32 + lx, gy0 = int(gid.y) * 32;
    const int x = min(gx, a.w - 1);
    for (int idx = ly; idx < rowsP; idx += 8) {
        int yy = min(max(bord_mode(a.y0 + gy0 + idx - r, a.gh, a.border) - a.y0, 0), a.h - 1);
        for (int c = 0; c < ch; ++c) tile[(c * rowsP + idx) * 32 + lx] = src[(yy * a.w + x) * ch + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gx >= a.w) return;
    const int oy = gy0 + ly * 4;
    if (oy >= a.h) return;
    const int Q = (2 * r + 4 + 3) / 4;
    for (int c = 0; c < ch; ++c) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        const int rowb = (c * rowsP + ly * 4) * 32 + lx;
        for (int q = 0; q < Q; ++q) {
            float4 kk = *((constant float4*)(ker + q * 4));
            float v0 = tile[rowb + (q * 4) * 32], v1 = tile[rowb + (q * 4 + 1) * 32], v2 = tile[rowb + (q * 4 + 2) * 32], v3 = tile[rowb + (q * 4 + 3) * 32];
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.x;
            acc0 += k0 * v0; acc1 += k1 * v0; acc2 += k2 * v0; acc3 += k3 * v0;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.y;
            acc0 += k0 * v1; acc1 += k1 * v1; acc2 += k2 * v1; acc3 += k3 * v1;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.z;
            acc0 += k0 * v2; acc1 += k1 * v2; acc2 += k2 * v2; acc3 += k3 * v2;
            k3 = k2; k2 = k1; k1 = k0; k0 = kk.w;
            acc0 += k0 * v3; acc1 += k1 * v3; acc2 += k2 * v3; acc3 += k3 * v3;
        }
        float accs[4] = {acc0, acc1, acc2, acc3};
        for (int j = 0; j < 4; ++j) if (oy + j < a.h) dst[((oy + j) * a.w + gx) * ch + c] = accs[j];
    }
}

// ---- 線形補間の再標本化 (横と縦を 1 回で。OpenCV と同じ順序で足す) ----
kernel void wc2_rs_lin_f(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device int* infox [[buffer(2)]],
                         const device float* wtx [[buffer(3)]], const device int* infoy [[buffer(4)]], const device float* wty [[buffer(5)]],
                         constant RsA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int fx = infox[2 * xi], fy = infoy[2 * yi];
    float ax0 = wtx[2 * xi], ax1 = wtx[2 * xi + 1], by0 = wty[2 * yi], by1 = wty[2 * yi + 1];
    int xa = min(max(min(max(fx, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1), xb = min(max(min(max(fx + 1, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
    int ya = min(max(min(max(fy, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1), yb = min(max(min(max(fy + 1, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
    for (int c = 0; c < a.ch; ++c) {
        float h0 = ax0 * src[(ya * a.sw + xa) * a.ch + c] + ax1 * src[(ya * a.sw + xb) * a.ch + c];
        float h1 = ax0 * src[(yb * a.sw + xa) * a.ch + c] + ax1 * src[(yb * a.sw + xb) * a.ch + c];
        dst[(yi * a.dw + xi) * a.ch + c] = by0 * h0 + by1 * h1;
    }
}

// 楕円など「行ごとに左右対称な連続した窓」の形態演算の最後: 行 dy の窓は、横に ±w(dy) 広げた画 H[widx] の y + dy 行
kernel void wc2_ell_combine(const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]], const device float* h2 [[buffer(2)]],
                            const device float* h3 [[buffer(3)]], const device float* h4 [[buffer(4)]], const device float* h5 [[buffer(5)]],
                            const device float* h6 [[buffer(6)]], const device float* h7 [[buffer(7)]], const device float* h8 [[buffer(8)]],
                            const device float* h9 [[buffer(9)]], const device float* h10 [[buffer(10)]], const device float* h11 [[buffer(11)]],
                            device float* out [[buffer(12)]], const device int2* rows [[buffer(13)]], constant int& nrows [[buffer(14)]],
                            constant int& dilate [[buffer(15)]], constant Dim& d [[buffer(16)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    const device float* hs[12] = {h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11};
    float v = dilate ? -INFINITY : INFINITY;
    for (int k = 0; k < nrows; ++k) {
        int yy = y + rows[k].x;
        if (yy < 0 || yy >= d.h) continue;
        float s = hs[rows[k].y][yy * d.w + x];
        v = dilate ? max(v, s) : min(v, s);
    }
    out[y * d.w + x] = v;
}
// 水平の窓 ±w (画像全体)
kernel void wc2_hwin(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int& w [[buffer(2)]],
                     constant int& dilate [[buffer(3)]], constant Dim& d [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    float v = dilate ? -INFINITY : INFINITY;
    int a = max(x - w, 0), b = min(x + w, d.w - 1);
    for (int xx = a; xx <= b; ++xx) {
        float s = src[y * d.w + xx];
        v = dilate ? max(v, s) : min(v, s);
    }
    dst[y * d.w + x] = v;
}
// 任意の窓 (線) の形態演算。窓が画像の中に収まる画素は境界の判定を省く。accum なら dst との max (dilate のみ)
kernel void wc2_morph_line(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int2* offs [[buffer(2)]],
                           constant int& n [[buffer(3)]], constant int& dilate [[buffer(4)]], constant Dim& d [[buffer(5)]],
                           constant int4& ext [[buffer(6)]] /* rx, ry, accum, _ */, uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    float v = dilate ? -INFINITY : INFINITY;
    if (x >= ext.x && x < d.w - ext.x && y >= ext.y && y < d.h - ext.y) {
        for (int k = 0; k < n; ++k) {
            float s = src[(y + offs[k].y) * d.w + x + offs[k].x];
            v = dilate ? max(v, s) : min(v, s);
        }
    } else {
        for (int k = 0; k < n; ++k) {
            int xx = x + offs[k].x, yy = y + offs[k].y;
            if (xx < 0 || xx >= d.w || yy < 0 || yy >= d.h) continue;
            float s = src[yy * d.w + xx];
            v = dilate ? max(v, s) : min(v, s);
        }
    }
    if (ext.z != 0) v = max(v, dst[y * d.w + x]);
    dst[y * d.w + x] = v;
}


// 2 枚の画に同じ線の窓の形態演算を同時に掛ける (窓の座標の計算を共有する)
kernel void wc2_morph_line2(const device float* srcA [[buffer(0)]], const device float* srcB [[buffer(1)]], device float* dstA [[buffer(2)]],
                            device float* dstB [[buffer(3)]], constant int2* offs [[buffer(4)]], constant int& n [[buffer(5)]],
                            constant int& dilate [[buffer(6)]], constant Dim& d [[buffer(7)]], constant int4& ext [[buffer(8)]],
                            uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= d.w || y >= d.h) return;
    float va = dilate ? -INFINITY : INFINITY, vb = va;
    if (x >= ext.x && x < d.w - ext.x && y >= ext.y && y < d.h - ext.y) {
        for (int k = 0; k < n; ++k) {
            int o = (y + offs[k].y) * d.w + x + offs[k].x;
            float sa = srcA[o], sb = srcB[o];
            va = dilate ? max(va, sa) : min(va, sa);
            vb = dilate ? max(vb, sb) : min(vb, sb);
        }
    } else {
        for (int k = 0; k < n; ++k) {
            int xx = x + offs[k].x, yy = y + offs[k].y;
            if (xx < 0 || xx >= d.w || yy < 0 || yy >= d.h) continue;
            int o = yy * d.w + xx;
            float sa = srcA[o], sb = srcB[o];
            va = dilate ? max(va, sa) : min(va, sa);
            vb = dilate ? max(vb, sb) : min(vb, sb);
        }
    }
    int o = y * d.w + x;
    if (ext.z != 0) { va = max(va, dstA[o]); vb = max(vb, dstB[o]); }
    dstA[o] = va;
    dstB[o] = vb;
}

// 面積平均の再標本化を横と縦を 1 回で (窓が小さいとき。OpenCV と同じ順序で足す)
kernel void wc2_rs_area_f(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device int* infox [[buffer(2)]],
                          const device float* wtx [[buffer(3)]], const device int* infoy [[buffer(4)]], const device float* wty [[buffer(5)]],
                          constant RsA& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int fx = infox[2 * xi], nx = infox[2 * xi + 1], fy = infoy[2 * yi], ny = infoy[2 * yi + 1];
    for (int c = 0; c < a.ch; ++c) {
        float acc = 0.0f;
        for (int ky = 0; ky < ny; ++ky) {
            int yy = min(max(min(max(fy + ky, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
            float h = 0.0f;
            for (int kx = 0; kx < nx; ++kx) {
                int xx = min(max(min(max(fx + kx, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
                h += wtx[xi * a.maxn + kx] * src[(yy * a.sw + xx) * a.ch + c];
            }
            acc += wty[yi * a.maxn_y + ky] * h;
        }
        dst[(yi * a.dw + xi) * a.ch + c] = acc;
    }
}

// 手描きの線の仕上げ (揺らして引いた線 a と太らせた fatd の混ぜ・細くなる所・途切れ) に、続く掛け算をまとめる:
//   p = {thin_gain, has_gap, use_bright, use_wob, pmin, k, clip}。bright は紙の白を重ねてよい所、wobn は筆圧のむらのノイズ
kernel void wc2_hand_post2(const device float* a [[buffer(0)]], const device float* fatd [[buffer(1)]], const device float* press [[buffer(2)]],
                           const device float* gap [[buffer(3)]], const device float* bright [[buffer(4)]],
                           const device float* wobn [[buffer(5)]], device float* out [[buffer(6)]], constant float* p [[buffer(7)]],
                           constant int& n [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    // 筆圧のノイズから、太い領域 (0.45 から 0.75 で 0 -> 1) と細い領域 (-0.45 から -0.75 で 0 -> 1)
    float pr = press[i];
    float za = min(max((pr - 0.45f) / 0.3f, 0.0f), 1.0f);
    float zb = min(max((-0.45f - pr) / 0.3f, 0.0f), 1.0f);
    float fatz = za * za * (3.0f - 2.0f * za);
    float thin = zb * zb * (3.0f - 2.0f * zb);
    float v = a[i] + (fatd[i] - a[i]) * fatz;
    v = v * (1.0f - thin * (1.0f - p[0]));
    if (p[1] > 0.5f) v = v * gap[i];
    if (p[2] > 0.5f) v = v * bright[i];
    if (p[3] > 0.5f) v = v * (p[4] + (1.0f - p[4]) * smooth01((wobn[i] + 1.0f) / 2.0f));
    v = v * p[5];
    if (p[6] > 0.5f) v = clip01(v);
    out[i] = v;
}

// ③ 面の揺れ (warp) と 8bit への符号化をまとめる
kernel void wc2_warp_enc8(const device float* img [[buffer(0)]], const device float* n1x [[buffer(1)]], const device float* n2x [[buffer(2)]],
                          const device float* n1y [[buffer(3)]], const device float* n2y [[buffer(4)]], const device float* calm [[buffer(5)]],
                          device uchar* out [[buffer(6)]], constant Rg& r [[buffer(7)]], constant float* a [[buffer(8)]] /* a1, a2 */,
                          uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= r.w || int(g.y) >= r.h) return;
    int i = int(g.y) * r.w + int(g.x);
    float k = 1.0f - calm[i];
    float x = float(r.x0 + int(g.x)) + (n1x[i] * a[0] + n2x[i] * a[1]) * k;
    float y = float(r.y0 + int(g.y)) + (n1y[i] * a[0] + n2y[i] * a[1]) * k;
    float W = float(r.gw), H = float(r.gh);
    if (x < 0.0f) x = -x - 1.0f;
    if (x > W - 1.0f) x = 2.0f * W - 1.0f - x;
    if (y < 0.0f) y = -y - 1.0f;
    if (y > H - 1.0f) y = 2.0f * H - 1.0f - y;
    x = min(max(x, 0.0f), W - 1.0f);
    y = min(max(y, 0.0f), H - 1.0f);
    int x0 = int(x), y0 = int(y);
    int x1 = min(x0 + 1, r.gw - 1), y1 = min(y0 + 1, r.gh - 1);
    float fx = x - float(x0), fy = y - float(y0);
    int xa = rcx(r, x0), xb = rcx(r, x1), ya = rcy(r, y0), yb = rcy(r, y1);
    for (int c = 0; c < 3; ++c) {
        float top = img[(ya * r.w + xa) * 3 + c] * (1.0f - fx) + img[(ya * r.w + xb) * 3 + c] * fx;
        float bot = img[(yb * r.w + xa) * 3 + c] * (1.0f - fx) + img[(yb * r.w + xb) * 3 + c] * fx;
        out[i * 3 + c] = uchar(oetf(clip01(top * (1.0f - fy) + bot * fy)) * 255.0f + 0.5f);
    }
}

// 滲む縁 (blur_lost) と、彩度・紙の白 (faces) をまとめる
kernel void wc2_lost_faces(const device float* in [[buffer(0)]], const device float* soft [[buffer(1)]], const device float* sel [[buffer(2)]],
                           const device float* calm [[buffer(3)]], device float* res [[buffer(4)]], constant Col& c [[buffer(5)]],
                           constant float* a [[buffer(6)]] /* chroma, white_l, ramp */, constant int& n [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float t = min(max((sel[i] - 0.3f) / 0.6f, 0.0f), 1.0f);
    float lost = t * t * (3.0f - 2.0f * t) * 0.8f * (1.0f - calm[i]);
    float f[3];
    for (int k = 0; k < 3; ++k) f[k] = in[3 * i + k] * (1.0f - lost) + soft[3 * i + k] * lost;
    float r = max(f[0], 0.0f), g = max(f[1], 0.0f), b = max(f[2], 0.0f);
    float fx = lab_f((c.p2x[0] * r + c.p2x[1] * g + c.p2x[2] * b) / c.wn[0]);
    float fy = lab_f((c.p2x[3] * r + c.p2x[4] * g + c.p2x[5] * b) / c.wn[1]);
    float fz = lab_f((c.p2x[6] * r + c.p2x[7] * g + c.p2x[8] * b) / c.wn[2]);
    float L = 116.0f * fy - 16.0f;
    float aa = 500.0f * (fx - fy) * a[0];
    float bb = 200.0f * (fy - fz) * a[0];
    float pw = smooth01((L - a[1]) / a[2]);
    float fy2 = (L + 16.0f) / 116.0f;
    float x = c.wn[0] * lab_f_inv(fy2 + aa / 500.0f);
    float y = c.wn[1] * lab_f_inv(fy2);
    float z = c.wn[2] * lab_f_inv(fy2 - bb / 200.0f);
    for (int k = 0; k < 3; ++k) {
        float v = clip01(c.x2p[3 * k] * x + c.x2p[3 * k + 1] * y + c.x2p[3 * k + 2] * z);
        res[3 * i + k] = v * (1.0f - pw) + c.paper[k] * pw;
    }
}

// 小さな矩形窓 (最大 4x4 くらい) の膨張 / 収縮を 1 回で
kernel void wc2_rect_2d(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant RectA& a [[buffer(2)]],
                        constant int4& yr [[buffer(3)]] /* loy, hiy */, uint2 g [[thread_position_in_grid]]) {
    int x = int(g.x), y = int(g.y);
    if (x >= a.w || y >= a.h) return;
    int X = a.x0 + x, Y = a.y0 + y;
    for (int c = 0; c < a.ch; ++c) {
        float v = a.dilate ? -INFINITY : INFINITY;
        for (int dy = yr.x; dy <= yr.y; ++dy) {
            int YY = Y + dy;
            if (YY < 0 || YY >= a.gh) continue;
            int yy = min(max(YY - a.y0, 0), a.h - 1);
            for (int dx = a.lo; dx <= a.hi; ++dx) {
                int XX = X + dx;
                if (XX < 0 || XX >= a.gw) continue;
                float s = src[(yy * a.w + min(max(XX - a.x0, 0), a.w - 1)) * a.ch + c];
                v = a.dilate ? max(v, s) : min(v, s);
            }
        }
        dst[(y * a.w + x) * a.ch + c] = v;
    }
}

// value noise の格子点の値 (画素ごとの補間より先に、格子点だけ数える)
kernel void wc2_lattice(device float* lat [[buffer(0)]], constant NoiseA& a [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= a.lw || int(g.y) >= a.lh) return;
    lat[int(g.y) * a.lw + int(g.x)] = lat_val(a.lx0 + int(g.x), a.ly0 + int(g.y), a.sc);
}
kernel void wc2_noise_interp(device float* out [[buffer(0)]], const device float* lat [[buffer(1)]], const device int* tix [[buffer(2)]],
                             const device float* tsx [[buffer(3)]], const device int* tiy [[buffer(4)]], const device float* tsy [[buffer(5)]],
                             const device float* lut [[buffer(6)]], constant NoiseA& a [[buffer(7)]], uint2 g [[thread_position_in_grid]]) {
    if (int(g.x) >= a.w || int(g.y) >= a.h) return;
    int ix = tix[g.x], iy = tiy[g.y];
    float tx = tsx[g.x], ty = tsy[g.y];
    float v00 = lat[iy * a.lw + ix], v10 = lat[iy * a.lw + ix + 1], v01 = lat[(iy + 1) * a.lw + ix], v11 = lat[(iy + 1) * a.lw + ix + 1];
    float r0 = v00 * (1.0f - ty) + v01 * ty;
    float r1 = v10 * (1.0f - ty) + v11 * ty;
    float val = (r0 * (1.0f - tx) + r1 * tx) / a.inv_std;
    if (a.select != 0) {
        float t = (val + a.rng) * a.scale;
        int last = a.lut_n - 1;
        if (t <= 0.0f) val = lut[0];
        else if (t >= float(last)) val = lut[last];
        else { int k = int(t); float f = t - float(k); val = lut[k] * (1.0f - f) + lut[k + 1] * f; }
    }
    int i = int(g.y) * a.w + int(g.x);
    if (a.mode == 0) out[i] = val; else out[i] = (out[i] - val) * a.k;
}

// 線形補間の再標本化 + 画素の位置 (グローバル座標) を足す (手描きの揺らす先の座標 = 画素の位置 + 揺れ)
kernel void wc2_rs_lin_coord(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], const device int* infox [[buffer(2)]],
                             const device float* wtx [[buffer(3)]], const device int* infoy [[buffer(4)]], const device float* wty [[buffer(5)]],
                             constant RsA& a [[buffer(6)]], constant Rg& r [[buffer(7)]], constant int& axis [[buffer(8)]],
                             uint2 g [[thread_position_in_grid]]) {
    int xi = int(g.x), yi = int(g.y);
    if (xi >= a.dw || yi >= a.dh) return;
    int fx = infox[2 * xi], fy = infoy[2 * yi];
    float ax0 = wtx[2 * xi], ax1 = wtx[2 * xi + 1], by0 = wty[2 * yi], by1 = wty[2 * yi + 1];
    int xa = min(max(min(max(fx, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1), xb = min(max(min(max(fx + 1, 0), a.gsw - 1) - a.sx0, 0), a.sw - 1);
    int ya = min(max(min(max(fy, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1), yb = min(max(min(max(fy + 1, 0), a.gsh - 1) - a.sy0, 0), a.sh - 1);
    float h0 = ax0 * src[ya * a.sw + xa] + ax1 * src[ya * a.sw + xb];
    float h1 = ax0 * src[yb * a.sw + xa] + ax1 * src[yb * a.sw + xb];
    float v = by0 * h0 + by1 * h1;
    dst[yi * a.dw + xi] = v + float(axis == 0 ? r.x0 + xi : r.y0 + yi);
}

// S1 の線の重ね: 暗い線 (色は画素ごと) の上に明るい線 (紙の白)。alpha と前掛け済みの色を返す
kernel void wc2_s1_over(const device float* ada [[buffer(0)]], const device float* col [[buffer(1)]], const device float* abl [[buffer(2)]],
                        device float* oa [[buffer(3)]], device float* oc [[buffer(4)]], constant Col& c [[buffer(5)]], constant int& n [[buffer(6)]],
                        uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float la = ada[i];
    float al = 1.0f - (1.0f - 0.0f) * (1.0f - la);
    float cp[3];
    for (int k = 0; k < 3; ++k) cp[k] = 0.0f + col[3 * i + k] * la;
    float lb = abl[i];
    oa[i] = 1.0f - (1.0f - al) * (1.0f - lb);
    for (int k = 0; k < 3; ++k) oc[3 * i + k] = cp[k] * (1.0f - lb) + c.penc[k] * lb;
}
// S2 の仕上げ: S1 の線の重ねに、小筆の暗い形 (色は画素ごと) と明るい点 (紙の白) を重ね、紙の色を掛ける
kernel void wc2_s2_final(const device float* base [[buffer(0)]], const device float* alpha [[buffer(1)]], const device float* cpre [[buffer(2)]],
                         const device float* a [[buffer(3)]], const device float* col [[buffer(4)]], const device float* bb [[buffer(5)]],
                         device float* out [[buffer(6)]], constant Col& c [[buffer(7)]], constant int& n [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float la = a[i];
    float al = 1.0f - (1.0f - alpha[i]) * (1.0f - la);
    float cp[3];
    for (int k = 0; k < 3; ++k) cp[k] = cpre[3 * i + k] * (1.0f - la) + col[3 * i + k] * la;
    float lb = bb[i];
    float al2 = 1.0f - (1.0f - al) * (1.0f - lb);
    float v[3];
    for (int k = 0; k < 3; ++k) {
        float c2 = cp[k] * (1.0f - lb) + c.penc[k] * lb;
        v[k] = eotf(clip01(oetf(clip01(base[3 * i + k])) * (1.0f - al2) + c2));
    }
    for (int k = 0; k < 3; ++k) {
        float s = c.tint[3 * k] * v[0] + c.tint[3 * k + 1] * v[1] + c.tint[3 * k + 2] * v[2];
        out[3 * i + k] = min(max(s, 0.0f), c.cap[k]);
    }
}
)METAL";

// ---------------------------------------------------------------------------
// ホスト側 (C++ / Objective-C++)
// ---------------------------------------------------------------------------

struct Pipelines {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::unordered_map<std::string, id<MTLComputePipelineState>> table;
    std::mutex mutex;
    id<MTLComputePipelineState> get(const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = table.find(name);
        if (it != table.end()) return it->second;
        id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (!fn) throw std::runtime_error("Metal function not found: " + name);
        NSError* error = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!p) throw std::runtime_error(error ? [[error localizedDescription] UTF8String] : "unknown Metal pipeline error");
        table.emplace(name, p);
        return p;
    }
};

// sRGB のトーンカーブの表 (cores/watercolor.py の _OETF_LUT / _EOTF_LUT と同じ値)。ソースに埋め込む
std::string lut_source() {
    std::string s;
    char buf[64];
    for (int pass = 0; pass < 2; ++pass) {
        s += pass == 0 ? "constant float OETF_LUT[4097] = {" : "constant float EOTF_LUT[4097] = {";
        for (int i = 0; i <= 4096; ++i) {
            double x = double(i) / 4096.0, v;
            if (pass == 0) v = x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
            else v = x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4);
            std::snprintf(buf, sizeof(buf), "%.9g%s", v, i == 4096 ? "" : ",");
            s += buf;
            if (i % 16 == 15) s += "\n";
        }
        s += "};\n";
    }
    return s;
}

Pipelines& pipelines() {
    static Pipelines state{};
    static std::once_flag once;
    static std::string init_error;
    std::call_once(once, []() {
        @autoreleasepool {
            state.device = MTLCreateSystemDefaultDevice();
            if (!state.device) { init_error = "Metal device is unavailable"; return; }
            NSError* error = nil;
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            options.fastMathEnabled = NO;  // OpenCV / numba と同じ式の精度を保つ
            std::string src = std::string(kMetalSource) + "\n" + WC_STR(WC_STRUCTS) + "\n" + lut_source() + kMetalSource2;
            state.library = [state.device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:options error:&error];
            if (!state.library) { init_error = error ? [[error localizedDescription] UTF8String] : "unknown Metal library error"; return; }
            state.queue = [state.device newCommandQueue];
        }
    });
    if (!init_error.empty()) throw std::runtime_error(init_error);
    return state;
}

// 確認用: kernel ごとの GPU 時間を測る (1 つずつコマンドバッファを分けて実行するので遅くなる)
bool g_profile = false;
std::atomic<double> g_gpu_ms{0.0};      // 直近の finish までの GPU 時間の合計 (ms)
int g_dispatches = 0;
std::map<std::string, std::pair<double, int>> g_prof;

// 作業用の GPU バッファの使い回し。大きな画の確保 (ページの 0 埋め) が毎回かかると、処理そのものより遅くなる。
struct BufferPool {
    std::mutex mutex;
    std::vector<id<MTLBuffer>> free_list;
    size_t total = 0;
    static constexpr size_t kLimit = 1500ull * 1024 * 1024;
};

BufferPool& buffer_pool() {
    static BufferPool pool;
    return pool;
}

struct Rc {
    int x0, y0, x1, y1;
    int w() const { return x1 - x0; }
    int h() const { return y1 - y0; }
};

// GPU の上の 1 枚の画 (領域つき)
struct Img {
    id<MTLBuffer> buf = nil;
    int ch = 1;
    int esz = 4;                 // 1 要素のバイト数 (float / int = 4、uchar = 1)
    Rg r{0, 0, 0, 0, 0, 0};      // 領域 (グローバル座標) とグローバルの大きさ
    bool keep = false;           // 使い回しの置き場 (GpuCache) が持っている画。作業バッファとして使い回さない・書き換えない
    int n() const { return r.w * r.h; }
    Rc rc() const { return {r.x0, r.y0, r.x0 + r.w, r.y0 + r.h}; }
};

using Cn = std::vector<std::pair<const void*, size_t>>;

// 1 つのコマンドバッファに演算をつなぐ小さな道具
struct Graph {
    Pipelines& pl;
    id<MTLCommandBuffer> cb;
    std::vector<id<MTLBuffer>> keep;
    std::vector<id<MTLBuffer>> pooled;
    std::vector<id<MTLBuffer>> local_free;
    bool no_release = false;      // 確認用: 作業バッファを使い回さない
    Graph() : pl(pipelines()) { cb = [pl.queue commandBuffer]; }
    ~Graph() {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        for (auto b : pooled) {
            if (pool.total + b.length <= BufferPool::kLimit) { pool.free_list.push_back(b); pool.total += b.length; }
        }
    }

    id<MTLBuffer> alloc(size_t bytes) {
        bytes = std::max<size_t>(bytes, 16);
        for (size_t i = 0; i < local_free.size(); ++i) {
            if (local_free[i].length == bytes) {
                id<MTLBuffer> b = local_free[i];
                local_free.erase(local_free.begin() + i);
                return b;
            }
        }
        id<MTLBuffer> b = nil;
        {
            BufferPool& pool = buffer_pool();
            std::lock_guard<std::mutex> lock(pool.mutex);
            for (size_t i = 0; i < pool.free_list.size(); ++i) {
                if (pool.free_list[i].length == bytes) {
                    b = pool.free_list[i];
                    pool.free_list.erase(pool.free_list.begin() + i);
                    pool.total -= bytes;
                    break;
                }
            }
        }
        if (!b) b = [pl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("failed to allocate Metal buffer");
        pooled.push_back(b);
        return b;
    }
    // もう使わない作業バッファを、同じ大きさの確保に使い回す (コマンドは順に実行されるので安全)
    void release(Img& im) {
        if (im.keep) return;
        if (im.buf != nil && !no_release) local_free.push_back(im.buf);
        im.buf = nil;
    }
    // 呼び出し側が持ち続けるバッファは、プールに返さない
    void detach(id<MTLBuffer> b) {
        for (size_t i = 0; i < pooled.size(); ++i) if (pooled[i] == b) { pooled.erase(pooled.begin() + i); return; }
    }
    void detach(const Img& im) { detach(im.buf); }
    id<MTLBuffer> from(const void* ptr, size_t bytes) {
        id<MTLBuffer> b = [pl.device newBufferWithBytes:ptr length:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        keep.push_back(b);
        return b;
    }
    Img img(int ch, Rc rc, int gw, int gh, int esz = 4) {
        Img im;
        im.ch = ch;
        im.esz = esz;
        im.r = Rg{rc.x0, rc.y0, rc.w(), rc.h(), gw, gh};
        im.buf = alloc(static_cast<size_t>(rc.w()) * rc.h() * ch * esz);
        return im;
    }
    // buffers: 0.. に順に割り当て。constants は後ろの添字に setBytes
    void run(const char* name, std::vector<id<MTLBuffer>> bufs, Cn consts, int gw, int gh) {
        if (gw <= 0 || gh <= 0) return;
        id<MTLComputePipelineState> p = pl.get(name);
        ++g_dispatches;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        NSUInteger idx = 0;
        for (auto b : bufs) [enc setBuffer:b offset:0 atIndex:idx++];
        for (auto& c : consts) [enc setBytes:c.first length:c.second atIndex:idx++];
        if (gh <= 1) {
            NSUInteger tw = std::min<NSUInteger>(256, p.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(gw, 1, 1) threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        } else {
            NSUInteger tw = std::max<NSUInteger>(1, p.threadExecutionWidth);
            NSUInteger th = std::min<NSUInteger>(8, std::max<NSUInteger>(1, p.maxTotalThreadsPerThreadgroup / tw));
            [enc dispatchThreads:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
        }
        [enc endEncoding];
        if (g_profile) {
            [cb commit];
            [cb waitUntilCompleted];
            auto& e = g_prof[name];
            e.first += cb.GPUEndTime - cb.GPUStartTime;
            e.second += 1;
            cb = [pl.queue commandBuffer];
        }
    }
    // threadgroup の数と大きさを自分で決める dispatch
    void run_groups(const char* name, std::vector<id<MTLBuffer>> bufs, Cn consts, int gx, int gy, int tw, int th) {
        if (gx <= 0 || gy <= 0) return;
        id<MTLComputePipelineState> p = pl.get(name);
        ++g_dispatches;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        NSUInteger idx = 0;
        for (auto b : bufs) [enc setBuffer:b offset:0 atIndex:idx++];
        for (auto& c : consts) [enc setBytes:c.first length:c.second atIndex:idx++];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
        [enc endEncoding];
        if (g_profile) {
            [cb commit];
            [cb waitUntilCompleted];
            auto& e = g_prof[name];
            e.first += cb.GPUEndTime - cb.GPUStartTime;
            e.second += 1;
            cb = [pl.queue commandBuffer];
        }
    }
    // 個数を GPU の上で決める dispatch (indirect は threadgroup の数 3 つの uint)
    void run_indirect(const char* name, std::vector<id<MTLBuffer>> bufs, Cn consts, id<MTLBuffer> indirect, int tw) {
        id<MTLComputePipelineState> p = pl.get(name);
        ++g_dispatches;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        NSUInteger idx = 0;
        for (auto b : bufs) [enc setBuffer:b offset:0 atIndex:idx++];
        for (auto& c : consts) [enc setBytes:c.first length:c.second atIndex:idx++];
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        [enc endEncoding];
        if (g_profile) {
            [cb commit];
            [cb waitUntilCompleted];
            auto& e = g_prof[name];
            e.first += cb.GPUEndTime - cb.GPUStartTime;
            e.second += 1;
            cb = [pl.queue commandBuffer];
        }
    }
    // ここまでを GPU に渡して実行を始めさせ、続きの命令を新しいコマンドバッファに作る (同じキューなので順序は保たれる)
    void flush() {
        if (g_profile) return;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { g_gpu_ms = g_gpu_ms + (b.GPUEndTime - b.GPUStartTime) * 1000.0; }];
        [cb commit];
        cb = [pl.queue commandBuffer];
    }
    void recycle(id<MTLBuffer> b) { if (!no_release && b != nil) local_free.push_back(b); }
    void finish() {
        [cb commit];
        [cb waitUntilCompleted];
        g_gpu_ms = g_gpu_ms + (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSString* d = cb.error ? [cb.error localizedDescription] : @"unknown";
            throw std::runtime_error(std::string("Metal watercolor command buffer failed: ") + [d UTF8String]);
        }
    }
};

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

struct MorphKernel { id<MTLBuffer> buf; int n; int rx; int ry; };

// 窓の (dx, dy) の一覧を Python の配列から取り出す (GIL を離す前に行う)
std::vector<int> to_offsets(IntArray offs) {
    py::buffer_info b = offs.request();
    if (b.ndim != 2 || b.shape[1] != 2) throw std::invalid_argument("offsets must have shape (N, 2)");
    const int* p = static_cast<const int*>(b.ptr);
    return std::vector<int>(p, p + b.size);
}

MorphKernel make_kernel(Graph& g, const std::vector<int>& offs) {
    int rx = 0, ry = 0;
    for (size_t i = 0; i + 1 < offs.size(); i += 2) { rx = std::max(rx, std::abs(offs[i])); ry = std::max(ry, std::abs(offs[i + 1])); }
    return {g.from(offs.data(), offs.size() * sizeof(int)), static_cast<int>(offs.size() / 2), rx, ry};
}

void morph(Graph& g, id<MTLBuffer> src, id<MTLBuffer> dst, const MorphKernel& k, bool dilate, Dim d) {
    int dil = dilate ? 1 : 0;
    g.run("wc_morph", {src, dst, k.buf}, {{&k.n, 4}, {&dil, 4}, {&d, sizeof(Dim)}}, d.w, d.h);
}

// 線の窓: 窓が画像の中に収まる画素は境界の判定を省く。accum なら dst との max
void morph_line(Graph& g, id<MTLBuffer> src, id<MTLBuffer> dst, const MorphKernel& k, bool dilate, bool accum, Dim d) {
    int dil = dilate ? 1 : 0;
    int ext[4] = {k.rx, k.ry, accum ? 1 : 0, 0};
    g.run("wc2_morph_line", {src, dst, k.buf}, {{&k.n, 4}, {&dil, 4}, {&d, sizeof(Dim)}, {ext, 16}}, d.w, d.h);
}

void morph_line2(Graph& g, id<MTLBuffer> sa, id<MTLBuffer> sb, id<MTLBuffer> da, id<MTLBuffer> db, const MorphKernel& k, bool dilate, bool accum, Dim d) {
    int dil = dilate ? 1 : 0;
    int ext[4] = {k.rx, k.ry, accum ? 1 : 0, 0};
    g.run("wc2_morph_line2", {sa, sb, da, db, k.buf}, {{&k.n, 4}, {&dil, 4}, {&d, sizeof(Dim)}, {ext, 16}}, d.w, d.h);
}

// 脚が短いガウスは threadgroup メモリのタイルで、長いものは素直に足す
bool gauss_tiled_ok(int r, int ch) { return (36 + 2 * r) * ch <= 256 && 8 * (((128 + 2 * r + 4) + 3) / 4 * 4) * ch <= 8192; }

void gauss_pass(Graph& g, id<MTLBuffer> src, id<MTLBuffer> dst, id<MTLBuffer> ker, const GaussA& a, bool vertical) {
    if (gauss_tiled_ok(a.r, a.ch)) {
        if (!vertical) g.run_groups("wc2_gauss_h_t", {src, dst, ker}, {{&a, sizeof(GaussA)}}, (a.w + 127) / 128, (a.h + 7) / 8, 32, 8);
        else g.run_groups("wc2_gauss_v_t", {src, dst, ker}, {{&a, sizeof(GaussA)}}, (a.w + 31) / 32, (a.h + 31) / 32, 32, 8);
    } else {
        g.run(vertical ? "wc2_gauss_v" : "wc2_gauss_h", {src, dst, ker}, {{&a, sizeof(GaussA)}}, a.w, a.h);
    }
}

void gauss(Graph& g, id<MTLBuffer> src, id<MTLBuffer> tmp, id<MTLBuffer> dst, id<MTLBuffer> ker, int r, Dim d) {
    GaussA a{0, 0, d.w, d.h, d.w, d.h, r, 1, 0};
    gauss_pass(g, src, tmp, ker, a, false);
    gauss_pass(g, tmp, dst, ker, a, true);
}

// 楕円など「行ごとに左右対称で連続した窓」の形態演算を、横に広げる画を少しずつ作る形に分けて行う (窓の全画素を数えるより速い)。
// 同じ結果 (最大 / 最小は順序に依らない)。分けられない窓は素直に数える
void morph(Graph& g, id<MTLBuffer> src, id<MTLBuffer> dst, const MorphKernel& k, bool dilate, Dim d);
void ell_morph(Graph& g, id<MTLBuffer> src, id<MTLBuffer> dst, const std::vector<int>& offs, const MorphKernel& k, bool dilate, Dim d) {
    std::map<int, std::pair<int, int>> row;          // dy -> (最小 dx, 最大 dx)
    std::map<int, int> cnt;
    for (size_t i = 0; i + 1 < offs.size(); i += 2) {
        int dx = offs[i], dy = offs[i + 1];
        auto it = row.find(dy);
        if (it == row.end()) row[dy] = {dx, dx}; else { it->second.first = std::min(it->second.first, dx); it->second.second = std::max(it->second.second, dx); }
        cnt[dy]++;
    }
    std::vector<int> widths;
    bool ok = true;
    for (auto& kv : row) {
        int lo = kv.second.first, hi = kv.second.second;
        if (cnt[kv.first] != hi - lo + 1 || lo != -hi) ok = false;
        if (std::find(widths.begin(), widths.end(), hi) == widths.end()) widths.push_back(hi);
    }
    std::sort(widths.begin(), widths.end());
    if (!ok || widths.size() > 12) { morph(g, src, dst, k, dilate, d); return; }
    const size_t fb = size_t(d.w) * d.h * sizeof(float);
    std::vector<id<MTLBuffer>> hs;
    std::vector<id<MTLBuffer>> made;
    id<MTLBuffer> prev = src;
    int prevw = 0;
    int dil = dilate ? 1 : 0;
    for (int w : widths) {
        if (w == 0) { hs.push_back(src); continue; }
        id<MTLBuffer> b = g.alloc(fb);
        int step = w - prevw;
        g.run("wc2_hwin", {prev, b}, {{&step, 4}, {&dil, 4}, {&d, sizeof(Dim)}}, d.w, d.h);
        hs.push_back(b);
        made.push_back(b);
        prev = b;
        prevw = w;
    }
    std::vector<int> rows;
    for (auto& kv : row) {
        rows.push_back(kv.first);
        rows.push_back(int(std::find(widths.begin(), widths.end(), kv.second.second) - widths.begin()));
    }
    id<MTLBuffer> rb = g.from(rows.data(), rows.size() * 4);
    int nrows = int(row.size());
    while (hs.size() < 12) hs.push_back(src);
    std::vector<id<MTLBuffer>> bufs = hs;
    bufs.push_back(dst);
    bufs.push_back(rb);
    g.run("wc2_ell_combine", bufs, {{&nrows, 4}, {&dil, 4}, {&d, sizeof(Dim)}}, d.w, d.h);
    for (auto b : made) g.recycle(b);
}

py::array_t<float> new_out(int h, int w) { return py::array_t<float>({h, w}); }

void read_back(id<MTLBuffer> b, py::array_t<float>& out) {
    std::memcpy(out.mutable_data(), [b contents], static_cast<size_t>(out.size()) * sizeof(float));
}

// ---------------------------------------------------------------------------
// 線・細部の判定 (_analyze_lines / _analyze_details)。GPU の上のバッファを返す
// ---------------------------------------------------------------------------

struct LinesOut { id<MTLBuffer> dl, bl, straight, coh; };

//   Lb: L* (h x w)、gauss_ker: 構造テンソルのガウス (1 次元)、ell_offs: blackhat / tophat の楕円の窓、line_offs: 長い線の opening の窓 (向きごと)
LinesOut lines_graph(Graph& g, id<MTLBuffer> Lb, int w, int h, const std::vector<float>& gauss_ker, const std::vector<int>& ell_offs,
                     const std::vector<std::vector<int>>& line_offs) {
    const int n = h * w;
    const int h2 = h / 2, w2 = w / 2, n2 = h2 * w2;
    if (h2 < 1 || w2 < 1) throw std::invalid_argument("image too small");
    const Dim d{w, h}, d2{w2, h2};
    const int gr = static_cast<int>(gauss_ker.size() / 2);
    std::vector<int> sq3_offs;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { sq3_offs.push_back(x); sq3_offs.push_back(y); }
    const size_t fb = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> gk_pad = gauss_ker;
    gk_pad.resize(gk_pad.size() + 8, 0.0f);
    id<MTLBuffer> ker = g.from(gk_pad.data(), gk_pad.size() * sizeof(float));
    id<MTLBuffer> gx = g.alloc(fb), gy = g.alloc(fb), pxx = g.alloc(fb), pyy = g.alloc(fb), pxy = g.alloc(fb);
    id<MTLBuffer> t0 = g.alloc(fb), jxx = g.alloc(fb), jyy = g.alloc(fb), jxy = g.alloc(fb);
    id<MTLBuffer> cohb = g.alloc(fb), strb = g.alloc(fb);
    g.run("wc_sobel", {Lb, gx, gy}, {{&d, sizeof(Dim)}}, w, h);
    g.run("wc_products", {gx, gy, pxx, pyy, pxy}, {{&n, 4}}, n, 1);
    gauss(g, pxx, t0, jxx, ker, gr, d);
    gauss(g, pyy, t0, jyy, ker, gr, d);
    gauss(g, pxy, t0, jxy, ker, gr, d);
    g.run("wc_coh", {jxx, jyy, jxy, cohb, strb}, {{&n, 4}}, n, 1);

    MorphKernel ell = make_kernel(g, ell_offs);
    id<MTLBuffer> a = gx, b = gy;                   // gx / gy はもう使わないので作業用に再利用
    id<MTLBuffer> closeL = pxx, openL = pyy;
    ell_morph(g, Lb, a, ell_offs, ell, true, d);                  // close = erode(dilate)
    ell_morph(g, a, closeL, ell_offs, ell, false, d);
    ell_morph(g, Lb, b, ell_offs, ell, false, d);                 // open = dilate(erode)
    ell_morph(g, b, openL, ell_offs, ell, true, d);
    id<MTLBuffer> md = pxy, mb = t0;
    g.run("wc_line_cand", {Lb, closeL, openL, cohb, md, mb}, {{&n, 4}}, n, 1);

    // 長い線: 半分の大きさで、3x3 に太らせてから向きごとの opening の最大を取る
    MorphKernel sq3 = make_kernel(g, sq3_offs);
    std::vector<MorphKernel> lk;
    for (auto& l : line_offs) lk.push_back(make_kernel(g, l));
    const size_t hb = static_cast<size_t>(n2) * sizeof(float);
    id<MTLBuffer> sm = g.alloc(hb), smd = g.alloc(hb), e1 = g.alloc(hb), best = g.alloc(hb);
    id<MTLBuffer> up = jxx, grown = jyy;            // jxx / jyy も作業用に再利用 (全画素の大きさ)
    id<MTLBuffer> outs[2] = {md, mb};
    id<MTLBuffer> results[2] = {g.alloc(fb), g.alloc(fb)};
    id<MTLBuffer> smb[2] = {sm, g.alloc(hb)}, smdb[2] = {smd, g.alloc(hb)}, e1b[2] = {e1, g.alloc(hb)}, bestb[2] = {best, g.alloc(hb)};
    for (int which = 0; which < 2; ++which) {
        g.run("wc_halfmax", {outs[which], smb[which]}, {{&d, sizeof(Dim)}, {&d2, sizeof(Dim)}}, w2, h2);
        morph(g, smb[which], smdb[which], sq3, true, d2);
    }
    bool first = true;
    for (auto& k : lk) {
        morph_line2(g, smdb[0], smdb[1], e1b[0], e1b[1], k, false, false, d2);              // 収縮
        morph_line2(g, e1b[0], e1b[1], bestb[0], bestb[1], k, true, !first, d2);             // 膨張 (2 本目からは best との max)
        first = false;
    }
    for (int which = 0; which < 2; ++which) {
        g.run("wc_resize_linear", {bestb[which], up}, {{&d2, sizeof(Dim)}, {&d, sizeof(Dim)}}, w, h);
        morph(g, up, grown, sq3, true, d);
        g.run("wc_line_final", {outs[which], grown, results[which]}, {{&n, 4}}, n, 1);
    }
    return {results[0], results[1], strb, cohb};
}

struct DetailsOut { id<MTLBuffer> dk, br, local, green; };

//   local_ker: L のゆるいぼかしのガウス、ks / km: 小さい・中くらいの楕円の窓
DetailsOut details_graph(Graph& g, id<MTLBuffer> Lb, id<MTLBuffer> Ab, int w, int h, const std::vector<float>& local_ker,
                         const std::vector<int>& small_offs, const std::vector<int>& mid_offs) {
    const int n = h * w;
    const Dim d{w, h};
    const int lr = static_cast<int>(local_ker.size() / 2);
    const size_t fb = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> lk_pad = local_ker;
    lk_pad.resize(lk_pad.size() + 8, 0.0f);
    id<MTLBuffer> ker = g.from(lk_pad.data(), lk_pad.size() * sizeof(float));
    MorphKernel ks = make_kernel(g, small_offs), km = make_kernel(g, mid_offs);
    id<MTLBuffer> t1 = g.alloc(fb), t2 = g.alloc(fb), loc = g.alloc(fb);
    id<MTLBuffer> bhs = g.alloc(fb), bhm = g.alloc(fb), ths = g.alloc(fb);
    gauss(g, Lb, t1, loc, ker, lr, d);
    // blackhat (小) = close - L
    ell_morph(g, Lb, t1, small_offs, ks, true, d); ell_morph(g, t1, t2, small_offs, ks, false, d);
    g.run("wc_sub", {t2, Lb, bhs}, {{&n, 4}}, n, 1);
    // blackhat (中)
    ell_morph(g, Lb, t1, mid_offs, km, true, d); ell_morph(g, t1, t2, mid_offs, km, false, d);
    g.run("wc_sub", {t2, Lb, bhm}, {{&n, 4}}, n, 1);
    // tophat (小) = L - open
    ell_morph(g, Lb, t1, small_offs, ks, false, d); ell_morph(g, t1, t2, small_offs, ks, true, d);
    g.run("wc_sub", {Lb, t2, ths}, {{&n, 4}}, n, 1);
    id<MTLBuffer> dkp = t1, brp = t2;
    g.run("wc_detail_cand", {bhs, bhm, ths, loc, dkp, brp}, {{&n, 4}}, n, 1);
    id<MTLBuffer> dkb = g.alloc(fb), brb = g.alloc(fb), grb = g.alloc(fb);
    g.run("wc_median3_u8", {dkp, dkb}, {{&d, sizeof(Dim)}}, w, h);
    g.run("wc_median3_u8", {brp, brb}, {{&d, sizeof(Dim)}}, w, h);
    g.run("wc_green", {Ab, grb}, {{&n, 4}}, n, 1);
    return {dkb, brb, loc, grb};
}

std::vector<float> to_floats(FloatArray a) {
    py::buffer_info b = a.request();
    const float* p = static_cast<const float*>(b.ptr);
    return std::vector<float>(p, p + b.size);
}

// ---------------------------------------------------------------------------
// 格子 (解像度と元画像座標の対応)
// ---------------------------------------------------------------------------

struct GridD {
    int h = 0, w = 0;
    double ox = 0, oy = 0, kx = 1, ky = 1, orig_long = 1, unit_long = 600;
    double upp() const { return 0.5 * (kx + ky) * unit_long / orig_long; }
    double ppu() const { return 1.0 / upp(); }
    GridD scaled(int nh, int nw) const {
        double sx = nw / double(w), sy = nh / double(h);
        GridD o = *this;
        o.h = nh; o.w = nw;
        o.ox = ox + kx * (0.5 / sx - 0.5);
        o.oy = oy + ky * (0.5 / sy - 0.5);
        o.kx = kx / sx; o.ky = ky / sy;
        return o;
    }
};

GridD parse_grid(const py::tuple& t, double unit_long) {
    GridD g;
    g.h = t[0].cast<int>(); g.w = t[1].cast<int>();
    g.ox = t[2].cast<double>(); g.oy = t[3].cast<double>();
    g.kx = t[4].cast<double>(); g.ky = t[5].cast<double>();
    g.orig_long = t[6].cast<double>();
    g.unit_long = unit_long;
    return g;
}

// ---------------------------------------------------------------------------
// 再標本化の表 (OpenCV の resize と同じ計算)
// ---------------------------------------------------------------------------

struct AxisTab {
    std::vector<int> info;      // 2 * d = 最初の元の添字 (グローバル)、2 * d + 1 = 個数
    std::vector<float> wt;      // d * maxn + k
    int maxn = 2;
    id<MTLBuffer> info_buf = nil, wt_buf = nil;
};

// INTER_AREA (縮小のみ)。d0 <= d < d1
AxisTab tab_area(int ssize, int dsize, int d0, int d1) {
    AxisTab t;
    const double scale = double(ssize) / dsize;
    int maxn = int(std::ceil(scale)) + 2;
    t.maxn = maxn;
    t.info.assign(2 * (d1 - d0), 0);
    t.wt.assign(size_t(d1 - d0) * maxn, 0.0f);
    for (int dx = d0; dx < d1; ++dx) {
        const int di = dx - d0;
        double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        double cell = std::min(scale, ssize - fsx1);
        int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        std::vector<std::pair<int, float>> e;
        if (sx1 - fsx1 > 1e-3) e.push_back({sx1 - 1, float((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) e.push_back({sx, float(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3) e.push_back({sx2, float(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)});
        if (e.empty()) e.push_back({std::min(sx1, ssize - 1), 1.0f});
        t.info[2 * di] = e[0].first;
        t.info[2 * di + 1] = int(e.size());
        for (size_t k = 0; k < e.size() && int(k) < maxn; ++k) t.wt[size_t(di) * maxn + k] = e[k].second;
    }
    return t;
}

// INTER_LINEAR。vertical なら OpenCV の縦方向と同じく端でも小数部をそのままにする (行は端に寄せて読む)。
// fixed なら 8bit 用の 11bit の整数の重み (2048 倍)
AxisTab tab_linear(int ssize, int dsize, int d0, int d1, bool vertical, bool fixed) {
    AxisTab t;
    t.maxn = 2;
    const double scale = double(ssize) / dsize;
    t.info.assign(2 * (d1 - d0), 0);
    t.wt.assign(size_t(d1 - d0) * 2, 0.0f);
    for (int d = d0; d < d1; ++d) {
        const int di = d - d0;
        float fx = float((d + 0.5) * scale - 0.5);
        int sx = int(std::floor(fx));
        fx -= float(sx);
        if (!vertical) {
            if (sx < 0) { fx = 0.0f; sx = 0; }
            if (sx >= ssize - 1) { fx = 0.0f; sx = ssize - 1; }
        }
        t.info[2 * di] = sx;
        t.info[2 * di + 1] = 2;
        float w0 = 1.0f - fx, w1 = fx;
        if (fixed) {
            w0 = float(int(std::nearbyint(w0 * 2048.0f)));
            w1 = float(int(std::nearbyint(w1 * 2048.0f)));
        }
        t.wt[size_t(di) * 2] = w0;
        t.wt[size_t(di) * 2 + 1] = w1;
    }
    return t;
}

void upload_tab(Graph& g, AxisTab& t) {
    t.info_buf = g.from(t.info.data(), t.info.size() * sizeof(int));
    t.wt_buf = g.from(t.wt.data(), t.wt.size() * sizeof(float));
}

// 小さい画 (大きさ sgw x sgh) のうち、元の領域 R (大きさ gw x gh の画) の中に足場が全部入るセルの範囲
Rc small_rc(Rc R, int gw, int gh, int sgw, int sgh) {
    auto range = [](int a0, int a1, int len, int slen, int& s0, int& s1) {
        const double scale = double(len) / slen;
        s0 = (a0 <= 0) ? 0 : int(std::ceil(a0 / scale - 1e-9));
        s1 = (a1 >= len) ? slen : int(std::floor(a1 / scale + 1e-9));
        if (s1 <= s0) { s0 = std::min(s0, slen - 1); s1 = s0 + 1; }
        s0 = std::max(0, std::min(s0, slen - 1));
        s1 = std::max(s0 + 1, std::min(s1, slen));
    };
    Rc o;
    range(R.x0, R.x1, gw, sgw, o.x0, o.x1);
    range(R.y0, R.y1, gh, sgh, o.y0, o.y1);
    return o;
}

// src (グローバルの大きさ src.r.gw x gh) を (dgw x dgh) の画の領域 drc へ再標本化する。area なら INTER_AREA、そうでなければ INTER_LINEAR。
// 8bit の入力は 8bit で返す (OpenCV の 8bit の丸めと同じ)。同じ大きさなら何もしない (領域が違えば切り出す)
Img resample(Graph& g, const Img& src, int dgw, int dgh, Rc drc, bool area, int coord_axis = -1) {
    if (src.r.gw == dgw && src.r.gh == dgh) {
        if (src.r.x0 == drc.x0 && src.r.y0 == drc.y0 && src.r.w == drc.w() && src.r.h == drc.h()) return src;
        Img out = g.img(src.ch, drc, dgw, dgh, src.esz);
        if (src.esz != 4) throw std::runtime_error("crop of 8bit images is not supported");
        g.run("wc2_crop", {src.buf, out.buf}, {{&src.r, sizeof(Rg)}, {&out.r, sizeof(Rg)}, {&src.ch, 4}}, out.r.w, out.r.h);
        return out;
    }
    const bool u8 = src.esz == 1;
    AxisTab tx = area ? tab_area(src.r.gw, dgw, drc.x0, drc.x1) : tab_linear(src.r.gw, dgw, drc.x0, drc.x1, false, u8);
    AxisTab ty = area ? tab_area(src.r.gh, dgh, drc.y0, drc.y1) : tab_linear(src.r.gh, dgh, drc.y0, drc.y1, true, u8);
    upload_tab(g, tx);
    upload_tab(g, ty);
    Img out = g.img(src.ch, drc, dgw, dgh, src.esz);
    RsA hx{src.r.x0, src.r.y0, src.r.w, src.r.h, drc.w(), drc.h(), src.ch, tx.maxn, src.r.gw, src.r.gh, ty.maxn};
    RsA vy = hx;
    vy.maxn = ty.maxn;
    const bool fused_area = !u8 && area && tx.maxn <= 6 && ty.maxn <= 6;
    const bool fused = (!u8 && !area) || fused_area;
    const size_t tmp_bytes = fused ? 16 : size_t(drc.w()) * src.r.h * src.ch * 4;
    id<MTLBuffer> tmp = g.alloc(tmp_bytes);
    if (coord_axis >= 0 && !u8 && !area && src.ch == 1) {
        g.run("wc2_rs_lin_coord", {src.buf, out.buf, tx.info_buf, tx.wt_buf, ty.info_buf, ty.wt_buf}, {{&hx, sizeof(RsA)}, {&out.r, sizeof(Rg)}, {&coord_axis, 4}},
              drc.w(), drc.h());
    } else if (fused_area) {
        g.run("wc2_rs_area_f", {src.buf, out.buf, tx.info_buf, tx.wt_buf, ty.info_buf, ty.wt_buf}, {{&hx, sizeof(RsA)}}, drc.w(), drc.h());
    } else if (!u8 && !area) {
        g.run("wc2_rs_lin_f", {src.buf, out.buf, tx.info_buf, tx.wt_buf, ty.info_buf, ty.wt_buf}, {{&hx, sizeof(RsA)}}, drc.w(), drc.h());
    } else if (!u8) {
        g.run("wc2_rs_h_f", {src.buf, tmp, tx.info_buf, tx.wt_buf}, {{&hx, sizeof(RsA)}}, drc.w(), src.r.h);
        g.run("wc2_rs_v_f", {tmp, out.buf, ty.info_buf, ty.wt_buf}, {{&vy, sizeof(RsA)}}, drc.w(), drc.h());
    } else if (area) {
        g.run("wc2_rs_h_u", {src.buf, tmp, tx.info_buf, tx.wt_buf}, {{&hx, sizeof(RsA)}}, drc.w(), src.r.h);
        g.run("wc2_rs_v_fu", {tmp, out.buf, ty.info_buf, ty.wt_buf}, {{&vy, sizeof(RsA)}}, drc.w(), drc.h());
    } else {
        g.run("wc2_rs_h_ui", {src.buf, tmp, tx.info_buf, tx.wt_buf}, {{&hx, sizeof(RsA)}}, drc.w(), src.r.h);
        g.run("wc2_rs_v_iu", {tmp, out.buf, ty.info_buf, ty.wt_buf}, {{&vy, sizeof(RsA)}}, drc.w(), drc.h());
    }
    if (!g.no_release) g.local_free.push_back(tmp);
    return out;
}

// ---------------------------------------------------------------------------
// ガウス・形態演算・メディアン
// ---------------------------------------------------------------------------

// cv2.getGaussianKernel(cv2.GaussianBlur の (0, 0) と同じ大きさ、float32)
std::vector<float> gauss_kernel(double sigma) {
    int n = int(std::nearbyint(sigma * 8 + 1)) | 1;
    std::vector<double> k(n);
    double sum = 0, sc = -0.5 / (sigma * sigma);
    for (int i = 0; i < n; ++i) { double x = i - (n - 1) * 0.5; k[i] = std::exp(sc * x * x); sum += k[i]; }
    std::vector<float> o(n);
    for (int i = 0; i < n; ++i) o[i] = float(k[i] / sum);
    return o;
}

// 領域の中でのガウスぼかし (sigma_x, sigma_y)。border 0 = replicate、1 = reflect101
Img gauss2(Graph& g, const Img& in, double sx, double sy, int border = 0) {
    std::vector<float> kx = gauss_kernel(sx), ky = gauss_kernel(sy);
    Img tmp = g.img(in.ch, in.rc(), in.r.gw, in.r.gh);
    Img out = g.img(in.ch, in.rc(), in.r.gw, in.r.gh);
    kx.resize(kx.size() + 8, 0.0f); ky.resize(ky.size() + 8, 0.0f);          // 0 で埋める (タイルの核は 4 個ずつ読む)
    id<MTLBuffer> bx = g.from(kx.data(), kx.size() * 4), by = g.from(ky.data(), ky.size() * 4);
    GaussA ax{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, int((kx.size() - 8) / 2), in.ch, border};
    GaussA ay = ax;
    ay.r = int((ky.size() - 8) / 2);
    gauss_pass(g, in.buf, tmp.buf, bx, ax, false);
    gauss_pass(g, tmp.buf, out.buf, by, ay, true);
    g.release(tmp);
    return out;
}

Img gauss1(Graph& g, const Img& in, double sigma, int border = 0) { return gauss2(g, in, sigma, sigma, border); }

// painterly._gaussian / watercolor._gaussian 相当: sigma <= 0.05 は何もしない
Img gauss_plain(Graph& g, const Img& in, double sigma) {
    if (sigma <= 0.05) return in;
    return gauss1(g, in, sigma, 0);
}

// watercolor._gaussian(img, sigma, work): σ が work になる解像度まで縮めて掛けて戻す
Img gauss_work(Graph& g, const Img& in, double sigma, double work) {
    if (sigma <= 0.05) return in;
    const int w = in.r.gw, h = in.r.gh;
    double gf = std::min(1.0, work / sigma);
    if (gf >= 1.0) return gauss1(g, in, sigma, 0);
    int sgw = std::max(1, int(std::nearbyint(w * gf))), sgh = std::max(1, int(std::nearbyint(h * gf)));
    Rc src = small_rc(in.rc(), w, h, sgw, sgh);
    Img small = resample(g, in, sgw, sgh, src, true);
    Img blurred = gauss2(g, small, sigma * sgw / w, sigma * sgh / h, 0);
    Img up = resample(g, blurred, w, h, in.rc(), false);
    return up;
}

Img rect_morph(Graph& g, const Img& in, int lox, int hix, int loy, int hiy, bool dilate) {
    if ((hix - lox + 1) * (hiy - loy + 1) <= 16 && lox != hix && loy != hiy) {        // 小さな窓は 1 回で
        Img o = g.img(in.ch, in.rc(), in.r.gw, in.r.gh);
        RectA a{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, lox, hix, dilate ? 1 : 0, in.ch};
        int yr[4] = {loy, hiy, 0, 0};
        g.run("wc2_rect_2d", {in.buf, o.buf}, {{&a, sizeof(RectA)}, {yr, 16}}, in.r.w, in.r.h);
        return o;
    }
    Img cur = in;
    if (lox != 0 || hix != 0) {
        Img o = g.img(in.ch, in.rc(), in.r.gw, in.r.gh);
        RectA a{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, lox, hix, dilate ? 1 : 0, in.ch};
        g.run("wc2_rect_h", {cur.buf, o.buf}, {{&a, sizeof(RectA)}}, in.r.w, in.r.h);
        cur = o;
    }
    if (loy != 0 || hiy != 0) {
        Img o = g.img(in.ch, in.rc(), in.r.gw, in.r.gh);
        RectA a{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, loy, hiy, dilate ? 1 : 0, in.ch};
        g.run("wc2_rect_v", {cur.buf, o.buf}, {{&a, sizeof(RectA)}}, in.r.w, in.r.h);
        if (cur.buf != in.buf) g.release(cur);
        cur = o;
    }
    return cur;
}

// 3x3 の正方形と十字を交互に n 回 (watercolor._dilate_round)
Img dilate_round(Graph& g, const Img& in, int n) {
    Img cur = in;
    for (int i = 0; i < n; ++i) {
        Img nx;
        if (i % 2 == 0) nx = rect_morph(g, cur, -1, 1, -1, 1, true);
        else {
            nx = g.img(1, in.rc(), in.r.gw, in.r.gh);
            RectA a{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, 0, 0, 1, 1};
            g.run("wc2_dil_cross", {cur.buf, nx.buf}, {{&a, sizeof(RectA)}}, in.r.w, in.r.h);
        }
        if (cur.buf != in.buf) g.release(cur);
        cur = nx;
    }
    return cur;
}

Img median_u8(Graph& g, const Img& in, int k) {
    Img out = g.img(3, in.rc(), in.r.gw, in.r.gh, 1);
    MedA a{in.r.x0, in.r.y0, in.r.w, in.r.h, in.r.gw, in.r.gh, k};
    const char* name = k <= 3 ? "wc2_median_u8_3" : k <= 5 ? "wc2_median_u8_5" : k <= 7 ? "wc2_median_u8_7" : "wc2_median_u8_9";
    if (k > 9) throw std::runtime_error("median window is too large");
    g.run(name, {in.buf, out.buf}, {{&a, sizeof(MedA)}}, in.r.w, in.r.h);
    return out;
}

// ---------------------------------------------------------------------------
// 画素ごとの小さな演算の呼び出し
// ---------------------------------------------------------------------------

Img like(Graph& g, const Img& a, int ch = -1) { return g.img(ch < 0 ? a.ch : ch, a.rc(), a.r.gw, a.r.gh, 4); }

#define N1(im) (im).n()

Img op_mul_allow(Graph& g, Img x, const Img& allow, float k) {      // x = (x * allow) * k (その場で)
    int n = N1(x);
    g.run("wc2_mul_allow", {x.buf, allow.buf}, {{&k, 4}, {&n, 4}}, n, 1);
    return x;
}
Img op_max2(Graph& g, const Img& a, const Img& b) {
    Img o = like(g, a);
    int n = N1(a);
    g.run("wc2_max2", {a.buf, b.buf, o.buf}, {{&n, 4}}, n, 1);
    return o;
}
Img op_scale_clip(Graph& g, const Img& a, float k) {
    Img o = like(g, a);
    int n = N1(a);
    g.run("wc2_scale_clip", {a.buf, o.buf}, {{&k, 4}, {&n, 4}}, n, 1);
    return o;
}
Img op_clip01(Graph& g, const Img& a) {           // 新しい画に clip(x, 0, 1)
    Img o = like(g, a);
    int n = N1(a);
    g.run("wc_copy", {a.buf, o.buf}, {{&n, 4}}, n, 1);
    g.run("wc2_clip01", {o.buf}, {{&n, 4}}, n, 1);
    return o;
}
Img op_smooth_aff(Graph& g, const Img& a, float off, float inv) {   // smooth01((x - off) * inv)
    Img o = like(g, a);
    float p[2] = {off, inv};
    int n = N1(a);
    g.run("wc2_smooth_aff", {a.buf, o.buf}, {{p, 8}, {&n, 4}}, n, 1);
    return o;
}
Img op_axpy2(Graph& g, const Img& x, const Img& y, float a, float b) {
    Img o = like(g, x);
    float p[2] = {a, b};
    int n = N1(x);
    g.run("wc2_axpy2", {x.buf, y.buf, o.buf}, {{p, 8}, {&n, 4}}, n, 1);
    return o;
}
Img op_mulk(Graph& g, const Img& a, const Img& b, float k) {        // a * b * k
    Img o = like(g, a);
    int n = N1(a);
    g.run("wc2_mul", {a.buf, b.buf, o.buf}, {{&k, 4}, {&n, 4}}, n, 1);
    return o;
}

// ---------------------------------------------------------------------------
// パラメータ (cores/watercolor.py の定数。Python から渡す)
// ---------------------------------------------------------------------------

struct Prm {
    double unit_long, label_sigma, vote_step_min_ratio, median_px_per_unit, soft_work_sigma;
    double bright_ground_l, bright_ground_ramp, map_up_sigma, paper_white_l, paper_white_ramp, chroma;
    double rim, gran, wash, line_pressure_min, line_thin_gain, line_strength, noise_std, detail_max;
    Col col;
    std::vector<float> gauss_lut;
    std::vector<float> ker_lines, ker_local;
    std::vector<int> ell_lines, ell_small, ell_mid;
    std::vector<std::vector<int>> line_offs;
};

std::vector<float> get_floats(const py::dict& d, const char* key) { return to_floats(d[key].cast<FloatArray>()); }

void fill_arr(float* dst, const py::dict& d, const char* key, size_t n) {
    std::vector<float> v = get_floats(d, key);
    if (v.size() != n) throw std::invalid_argument(std::string("bad size for ") + key);
    std::copy(v.begin(), v.end(), dst);
}

Prm parse_prm(const py::dict& d) {
    Prm p;
    auto D = [&](const char* k) { return d[k].cast<double>(); };
    p.unit_long = D("unit_long"); p.label_sigma = D("label_sigma"); p.vote_step_min_ratio = D("vote_step_min_ratio");
    p.median_px_per_unit = D("median_px_per_unit"); p.soft_work_sigma = D("soft_work_sigma");
    p.bright_ground_l = D("bright_ground_l"); p.bright_ground_ramp = D("bright_ground_ramp"); p.map_up_sigma = D("map_up_sigma");
    p.paper_white_l = D("paper_white_l"); p.paper_white_ramp = D("paper_white_ramp"); p.chroma = D("chroma");
    p.rim = D("rim"); p.gran = D("gran"); p.wash = D("wash"); p.line_pressure_min = D("line_pressure_min");
    p.line_thin_gain = D("line_thin_gain"); p.line_strength = D("line_strength"); p.noise_std = D("noise_std");
    p.detail_max = D("detail_max");
    fill_arr(p.col.p2x, d, "p2x", 9); fill_arr(p.col.x2p, d, "x2p", 9); fill_arr(p.col.wn, d, "white", 3);
    fill_arr(p.col.paper, d, "paper", 3); fill_arr(p.col.tint, d, "tint", 9); fill_arr(p.col.cap, d, "cap", 3);
    fill_arr(p.col.penc, d, "paper_enc", 3);
    p.gauss_lut = get_floats(d, "gauss_lut");
    p.ker_lines = get_floats(d, "ker_lines");
    p.ker_local = get_floats(d, "ker_local");
    p.ell_lines = to_offsets(d["ell_lines"].cast<IntArray>());
    p.ell_small = to_offsets(d["ell_small"].cast<IntArray>());
    p.ell_mid = to_offsets(d["ell_mid"].cast<IntArray>());
    for (auto item : d["line_offs"].cast<py::list>()) p.line_offs.push_back(to_offsets(item.cast<IntArray>()));
    return p;
}

// ---------------------------------------------------------------------------
// S0 の結果 (GPU 側)
// ---------------------------------------------------------------------------

struct StableGpu {
    uint64_t uid = 0;                 // 使い回しの鍵 (アドレスは解放後に別の物と同じになりうる)
    GridD grid0, gridm;
    int ncol = 0, ncol_far = 0;
    bool has_far = false, has_sky = false;
    id<MTLBuffer> labels = nil, uni = nil, colors = nil, labels_f = nil, uni_f = nil, colors_f = nil;
    id<MTLBuffer> far_ = nil, sky = nil, allow_line = nil, allow_detail = nil, d0 = nil;
    id<MTLBuffer> grp = nil, grp_f = nil;          // 窓の位置の分け方 (S0 のラベルごとに 1 回)
};

id<MTLBuffer> buf_from(const py::buffer_info& b, size_t esz) {
    return [pipelines().device newBufferWithBytes:b.ptr length:std::max<size_t>(size_t(b.size) * esz, 16) options:MTLResourceStorageModeShared];
}

std::shared_ptr<StableGpu> upload_stable(IntArray labels, FloatArray colors, py::object labels_far, py::object colors_far, py::object far_,
                                         py::object sky, FloatArray allow_line, FloatArray allow_detail, FloatArray d0,
                                         py::tuple grid0, py::tuple grid_m, double unit_long) {
    static uint64_t next_uid = 1;
    auto st = std::make_shared<StableGpu>();
    st->uid = next_uid++;
    st->grid0 = parse_grid(grid0, unit_long);
    st->gridm = parse_grid(grid_m, unit_long);
    py::buffer_info bl = labels.request();
    st->labels = buf_from(bl, 4);
    const int lh = int(bl.shape[0]), lw = int(bl.shape[1]);
    py::buffer_info bc = colors.request();
    st->colors = buf_from(bc, 4);
    st->ncol = int(bc.shape[0]);
    st->allow_line = buf_from(allow_line.request(), 4);
    st->allow_detail = buf_from(allow_detail.request(), 4);
    st->d0 = buf_from(d0.request(), 4);
    if (!labels_far.is_none()) {
        st->has_far = true;
        st->labels_f = buf_from(labels_far.cast<IntArray>().request(), 4);
        py::buffer_info bcf = colors_far.cast<FloatArray>().request();
        st->colors_f = buf_from(bcf, 4);
        st->ncol_far = int(bcf.shape[0]);
        st->far_ = buf_from(far_.cast<FloatArray>().request(), 4);
    }
    if (!sky.is_none()) {
        st->has_sky = true;
        st->sky = buf_from(sky.cast<FloatArray>().request(), 4);
    }
    Graph g;
    const size_t ib = size_t(lw) * lh * 4;
    st->uni = [g.pl.device newBufferWithLength:std::max<size_t>(ib, 16) options:MTLResourceStorageModeShared];
    Dim d{lw, lh};
    g.run("wc2_uniform", {st->labels, st->uni}, {{&d, sizeof(Dim)}}, lw, lh);
    const size_t gb = size_t(lw + 1) * (lh + 1) * 36;
    st->grp = [g.pl.device newBufferWithLength:std::max<size_t>(gb, 16) options:MTLResourceStorageModeShared];
    g.run("wc2_group_cells", {st->labels, st->grp}, {{&d, sizeof(Dim)}}, lw + 1, lh + 1);
    if (st->has_far) {
        st->uni_f = [g.pl.device newBufferWithLength:std::max<size_t>(ib, 16) options:MTLResourceStorageModeShared];
        g.run("wc2_uniform", {st->labels_f, st->uni_f}, {{&d, sizeof(Dim)}}, lw, lh);
        st->grp_f = [g.pl.device newBufferWithLength:std::max<size_t>(gb, 16) options:MTLResourceStorageModeShared];
        g.run("wc2_group_cells", {st->labels_f, st->grp_f}, {{&d, sizeof(Dim)}}, lw + 1, lh + 1);
    }
    g.finish();
    (void)lh;
    return st;
}

// ---------------------------------------------------------------------------
// 手描きの線
// ---------------------------------------------------------------------------

struct HandW {                      // 判定の解像度で作る部分 (領域に依らない)
    std::string key;                // 使い回しの鍵 (使い回さないときは空)
    Img dxw, dyw, pressw, gapw;
    bool has_gap = false, widen = false;
    double thin_gain = 0.75, grow = 1.0;
};
struct HandR {                      // 領域 (描く解像度) の部分
    Img mx, my, press, gap;
    bool has_gap = false, widen = false;
    double thin_gain = 0.75, grow = 1.0;
};

struct S1State {
    Img base, alpha, cpre, bright_gate, line_d, line_b;     // line_d / line_b: 暗い線 / 明るい線の描く強さ (line_alpha = その最大)
};
struct S2Prep {
    bool ready = false;
    Img col, free_f, okay_f, dk_f, br_f;
    HandR hand_dk, hand_br;
};

// 格子と引数だけで決まる GPU の画 (ノイズ・手描きの揺らし・ラベルの引き直し) の使い回し。画の中身には依らないので、上流だけが変わる間は
// 作り直さない (cores/watercolor.py の _Memo と同じ区切り)。大きな画 (書き出しのタイル) は入れない。古いものから捨てる
struct GpuCache {
    struct Entry { std::vector<Img> imgs; size_t bytes = 0; std::list<std::string>::iterator it; };
    std::mutex mutex;
    std::unordered_map<std::string, Entry> map;
    std::list<std::string> order;       // 先頭が新しい
    size_t total = 0;
    static constexpr size_t kLimit = 1200ull * 1024 * 1024;
    bool get(const std::string& key, std::vector<Img>& out) {
        std::lock_guard<std::mutex> lock(mutex);
        auto f = map.find(key);
        if (f == map.end()) return false;
        order.erase(f->second.it);
        order.push_front(key);
        f->second.it = order.begin();
        out = f->second.imgs;
        return true;
    }
    void put(const std::string& key, std::vector<Img> imgs) {
        size_t bytes = 0;
        for (auto& im : imgs) bytes += size_t(im.n()) * im.ch * im.esz;
        if (bytes > kLimit / 2) return;
        std::lock_guard<std::mutex> lock(mutex);
        auto f = map.find(key);
        if (f != map.end()) { total -= f->second.bytes; order.erase(f->second.it); map.erase(f); }
        while (total + bytes > kLimit && !order.empty()) {
            auto old = map.find(order.back());
            total -= old->second.bytes;
            map.erase(old);
            order.pop_back();
        }
        order.push_front(key);
        Entry e;
        e.imgs = std::move(imgs);
        e.bytes = bytes;
        e.it = order.begin();
        map.emplace(key, std::move(e));
        total += bytes;
    }
};
GpuCache& gpu_cache() {
    static GpuCache c;
    return c;
}

std::string key_of(const GridD& g) {
    char b[256];
    std::snprintf(b, sizeof(b), "%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g", g.h, g.w, g.ox, g.oy, g.kx, g.ky, g.orig_long, g.unit_long);
    return b;
}
std::string key_of(Rc r) {
    char b[96];
    std::snprintf(b, sizeof(b), "%d,%d,%d,%d", r.x0, r.y0, r.x1, r.y1);
    return b;
}

struct ViewGpu {
    std::shared_ptr<StableGpu> st;
    Prm P;
    GridD grid, gw;
    double s = 1, sw = 1;
    int seed = 60;
    bool debug = false;
    bool use_cache = false;                         // 使い回し (GpuCache) を使うか (タイルに分けた書き出しと確認用では使わない)
    id<MTLBuffer> lut_buf = nil;
    std::vector<id<MTLBuffer>> own;                 // 持ち続けるバッファ (破棄時にプールへ返す)
    std::map<std::string, Img> dbg;

    // 判定の解像度 (画像全体)
    bool work_ready = false;
    Img d_w, L_w, A_w, dl, bl, straight, coh, allow_detail_w, sky_w, calm_w, line_col_w, wob_w, bright_b, ad_b, ab_b;
    id<MTLBuffer> colors_near = nil, colors_far = nil;
    HandW hand70, hand80;
    bool s2_work_ready = false;
    Img dk_b, br_b, free_b, okay_b, src_enc_w;
    HandW hand90, hand95;
    // S1 の結果 (領域が画像全体のとき)
    bool s1_ready = false;
    Rc s1_rc{0, 0, 0, 0};
    S1State s1;
    S2Prep prep;
    int s2_seed = -1;

    ViewGpu() { lut_buf = nil; }
    ~ViewGpu() {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        std::vector<id<MTLBuffer>> done;
        for (auto b : own) {
            bool dup = false;
            for (auto x : done) if (x == b) dup = true;
            if (dup) continue;
            done.push_back(b);
            if (pool.total + b.length <= BufferPool::kLimit) { pool.free_list.push_back(b); pool.total += b.length; }
        }
    }

    void persist(Graph& g, Img& im) { if (im.buf != nil && !im.keep) { g.detach(im); own.push_back(im.buf); } }
    void persist(Graph& g, id<MTLBuffer> b) { g.detach(b); own.push_back(b); }
    void save(Graph& g, const char* name, const Img& im) { if (debug) { Img c = im; persist(g, c); dbg[name] = c; } }

    Rc whole_w() const { return Rc{0, 0, gw.w, gw.h}; }
    Rc whole() const { return Rc{0, 0, grid.w, grid.h}; }
    Img wimg(Graph& g, int ch) { return g.img(ch, whole_w(), gw.w, gw.h); }
    Img from_buf(id<MTLBuffer> b, int ch, const GridD& gd) {
        Img im; im.buf = b; im.ch = ch; im.r = Rg{0, 0, gd.w, gd.h, gd.w, gd.h};
        return im;
    }

    // ---- ノイズ (元画像座標に固定した value noise、標準偏差 1) ----
    Img noise_raw(Graph& g, const GridD& gd, Rc rc, double cell_units, int sd, bool select, bool band_second = false, Img* target = nullptr, float k = 1.0f) {
        Img o = target ? *target : g.img(1, rc, gd.w, gd.h);
        const double to_unit = P.unit_long / gd.orig_long / cell_units;
        std::vector<int> ix(rc.w()), iy(rc.h());
        std::vector<float> sx(rc.w()), sy(rc.h());
        auto fill = [&](std::vector<int>& ii, std::vector<float>& ss, int a0, double origin, double step) {
            for (size_t j = 0; j < ii.size(); ++j) {
                double gx = (origin + double(a0 + int(j)) * step) * to_unit;
                double fl = std::floor(gx);
                double t = std::min(std::max(gx - fl, 0.0), 1.0);
                ii[j] = int(fl);
                ss[j] = float(t * t * (3.0 - 2.0 * t));
            }
        };
        fill(ix, sx, rc.x0, gd.ox, gd.kx);
        fill(iy, sy, rc.y0, gd.oy, gd.ky);
        const int ixm = *std::min_element(ix.begin(), ix.end()), iym = *std::min_element(iy.begin(), iy.end());
        const int lw = *std::max_element(ix.begin(), ix.end()) - ixm + 2, lh = *std::max_element(iy.begin(), iy.end()) - iym + 2;
        for (auto& v : ix) v -= ixm;
        for (auto& v : iy) v -= iym;
        id<MTLBuffer> bix = g.from(ix.data(), ix.size() * 4), bsx = g.from(sx.data(), sx.size() * 4);
        id<MTLBuffer> biy = g.from(iy.data(), iy.size() * 4), bsy = g.from(sy.data(), sy.size() * 4);
        NoiseA a;
        a.w = rc.w(); a.h = rc.h();
        a.sc = uint((uint64_t(sd) * 0xCB1AB31FULL + 0x9E3779B9ULL) & 0xFFFFFFFFULL);
        a.select = select ? 1 : 0;
        a.inv_std = float(P.noise_std);
        a.rng = 2.6f;
        a.lut_n = int(P.gauss_lut.size());
        a.scale = float((a.lut_n - 1) / (2.0 * 2.6f));
        a.mode = band_second ? 1 : 0;
        a.k = k;
        a.lw = lw; a.lh = lh; a.lx0 = ixm; a.ly0 = iym;
        id<MTLBuffer> lat = g.alloc(size_t(lw) * lh * 4);
        g.run("wc2_lattice", {lat}, {{&a, sizeof(NoiseA)}}, lw, lh);
        g.run("wc2_noise_interp", {o.buf, lat, bix, bsx, biy, bsy, lut()}, {{&a, sizeof(NoiseA)}}, rc.w(), rc.h());
        g.recycle(lat);
        return o;
    }
    // 使い回しに入れる: 画を GPU のプールから切り離して置き場に渡す
    void cache_put(Graph& g, const std::string& key, std::vector<Img> imgs) {
        for (auto& im : imgs) { g.detach(im.buf); im.keep = true; }
        gpu_cache().put(key, imgs);
    }
    Img noise(Graph& g, const GridD& gd, Rc rc, double cell_units, int sd, bool select) {
        if (!use_cache) return noise_raw(g, gd, rc, cell_units, sd, select);
        char b[128];
        std::snprintf(b, sizeof(b), "N|%.17g|%d|%d|", cell_units, sd, select ? 1 : 0);
        std::string key = std::string(b) + key_of(gd) + "|" + key_of(rc);
        std::vector<Img> hit;
        if (gpu_cache().get(key, hit)) return hit[0];
        Img o = noise_raw(g, gd, rc, cell_units, sd, select);
        Img c = o;
        cache_put(g, key, {c});
        o.keep = true;
        return o;
    }
    id<MTLBuffer> lut() {
        if (lut_buf == nil) {
            lut_buf = [pipelines().device newBufferWithBytes:P.gauss_lut.data() length:std::max<size_t>(P.gauss_lut.size() * 4, 16)
                                                      options:MTLResourceStorageModeShared];
        }
        return lut_buf;
    }
    // 模様用: 格子 c と 3c の差で帯域を限ったノイズ (c = 2σ)
    Img band_noise(Graph& g, const GridD& gd, Rc rc, double sigma_units, int sd) {
        std::string key;
        if (use_cache) {
            char b[128];
            std::snprintf(b, sizeof(b), "B|%.17g|%d|", sigma_units, sd);
            key = std::string(b) + key_of(gd) + "|" + key_of(rc);
            std::vector<Img> hit;
            if (gpu_cache().get(key, hit)) return hit[0];
        }
        double c = 2.0 * sigma_units;
        Img o = noise_raw(g, gd, rc, c, sd, false);
        noise_raw(g, gd, rc, 3.0 * c, sd + 5000, false, true, &o, float(1.0 / std::sqrt(2.0)));
        if (use_cache) { Img cp = o; cache_put(g, key, {cp}); o.keep = true; }
        return o;
    }

    // ---- 格子の間の線形補間で引く (cv2.warpAffine。座標は倍精度で求めた整数部と小数部) ----
    Img warp_map(Graph& g, id<MTLBuffer> src, const GridD& sg, int ch, const GridD& dg, Rc drc) {
        double ax = dg.kx / sg.kx, ay = dg.ky / sg.ky, bx = (dg.ox - sg.ox) / sg.kx, by = (dg.oy - sg.oy) / sg.ky;
        if (dg.h == sg.h && dg.w == sg.w && std::fabs(ax - 1) < 1e-9 && std::fabs(ay - 1) < 1e-9 && std::fabs(bx) < 1e-9 && std::fabs(by) < 1e-9) {
            Img im = from_buf(src, ch, sg);
            return resample(g, im, sg.w, sg.h, drc, false);       // 同じ大きさ: そのまま (領域が違えば切り出す)
        }
        const double axf = double(float(ax)), ayf = double(float(ay)), bxf = double(float(bx)), byf = double(float(by));
        std::vector<int> ix(drc.w()), iy(drc.h());
        std::vector<float> fx(drc.w()), fy(drc.h());
        for (int j = 0; j < drc.w(); ++j) { float X = float(axf * (drc.x0 + j) + bxf); float fl = std::floor(X); ix[j] = int(fl); fx[j] = X - fl; }
        for (int i = 0; i < drc.h(); ++i) { float Y = float(ayf * (drc.y0 + i) + byf); float fl = std::floor(Y); iy[i] = int(fl); fy[i] = Y - fl; }
        id<MTLBuffer> bix = g.from(ix.data(), ix.size() * 4), bfx = g.from(fx.data(), fx.size() * 4);
        id<MTLBuffer> biy = g.from(iy.data(), iy.size() * 4), bfy = g.from(fy.data(), fy.size() * 4);
        Img o = g.img(ch, drc, dg.w, dg.h);
        WarpA a{sg.w, sg.h, drc.w(), drc.h(), ch};
        g.run("wc2_warp_aff", {src, o.buf, bix, bfx, biy, bfy}, {{&a, sizeof(WarpA)}}, drc.w(), drc.h());
        return o;
    }

    Img fresh(Graph& g, const Img& im) {
        Img o = like(g, im);
        int n = im.n() * im.ch;
        g.run("wc_copy", {im.buf, o.buf}, {{&n, 4}}, n, 1);
        return o;
    }

    // 判定の解像度の地図を今の解像度へ拡大する前のぼかし (watercolor._up_map の前半)
    Img up_blur(Graph& g, const Img& m) {
        if (gw.w == grid.w && gw.h == grid.h) return m;
        double sigma = P.map_up_sigma * std::min(std::max(double(grid.w) / double(gw.w) - 1.0, 0.0), 1.0);
        if (sigma >= 0.1) return gauss1(g, m, sigma, 0);
        return m;
    }

    // ---- 色の取り直し: 面の色 + (今の d の面ごとの平均 - S0 の基準 d を今の画素に引いたものの面ごとの平均) ----
    id<MTLBuffer> retake(Graph& g, id<MTLBuffer> labels, id<MTLBuffer> colors, int ncol) {
        const GridD& gm = st->gridm;
        double f = gm.kx / gw.kx;
        GridD gg = gw;
        Img cur = d_w;
        if (f > 1.01) {
            int gh_ = std::max(2, int(std::nearbyint(gw.h / f))), gw_ = std::max(2, int(std::nearbyint(gw.w / f)));
            gg = gw.scaled(gh_, gw_);
            cur = resample(g, d_w, gw_, gh_, Rc{0, 0, gw_, gh_}, true);
        }
        Img base = warp_map(g, st->d0, st->grid0, 3, gg, Rc{0, 0, gg.w, gg.h});
        std::vector<int> rows(gg.h), cols(gg.w);
        for (int y = 0; y < gg.h; ++y) {
            double v = std::nearbyint((gg.oy + y * gg.ky - gm.oy) / gm.ky);
            rows[y] = int(std::min(std::max(v, 0.0), double(gm.h - 1)));
        }
        for (int x = 0; x < gg.w; ++x) {
            double v = std::nearbyint((gg.ox + x * gg.kx - gm.ox) / gm.kx);
            cols[x] = int(std::min(std::max(v, 0.0), double(gm.w - 1)));
        }
        id<MTLBuffer> brows = g.from(rows.data(), rows.size() * 4), bcols = g.from(cols.data(), cols.size() * 4);
        id<MTLBuffer> acc = g.alloc(size_t(ncol) * 10 * 4);
        int na = ncol * 10;
        g.run("wc2_zero_u32", {acc}, {{&na, 4}}, na, 1);
        RetakeA a{gg.w, gg.h, gm.w};
        g.run("wc2_retake_acc", {cur.buf, base.buf, brows, bcols, labels, acc}, {{&a, sizeof(RetakeA)}}, (gg.w + 31) / 32, gg.h);
        id<MTLBuffer> out = g.alloc(size_t(ncol) * 3 * 4);
        g.run("wc2_retake_fin", {colors, acc, out}, {{&ncol, 4}}, ncol, 1);
        persist(g, out);
        return out;
    }

    // ---- 手描きの線 ----
    HandW hand_work(Graph& g, int sd, double bow, double tremor, double breaks, double press_units, double thin_gain, bool widen) {
        HandW h;
        Rc wr = whole_w();
        h.thin_gain = thin_gain;
        h.widen = widen;
        h.grow = std::max(1.0, s / sw);
        h.has_gap = breaks > 0;
        if (use_cache) {
            char b[200];
            std::snprintf(b, sizeof(b), "HW|%d|%.17g|%.17g|%.17g|%.17g|%.17g|%d|", sd, bow, tremor, breaks, press_units, thin_gain, widen ? 1 : 0);
            h.key = std::string(b) + key_of(grid) + "|" + key_of(gw);
            std::vector<Img> hit;
            if (gpu_cache().get(h.key, hit)) {
                h.dxw = hit[0]; h.dyw = hit[1]; h.pressw = hit[2];
                if (h.has_gap) h.gapw = hit[3];
                return h;
            }
        }
        const float fb = float(bow * s), ft = float(tremor * s);
        Img a = noise_raw(g, gw, wr, 2.0 * 25, sd, false), b = noise_raw(g, gw, wr, 2.0 * 6, sd + 2, false);
        h.dxw = op_axpy2(g, a, b, fb, ft);
        g.release(a); g.release(b);
        a = noise_raw(g, gw, wr, 2.0 * 25, sd + 1, false); b = noise_raw(g, gw, wr, 2.0 * 6, sd + 3, false);
        h.dyw = op_axpy2(g, a, b, fb, ft);
        g.release(a); g.release(b);
        h.pressw = noise_raw(g, gw, wr, 2.0 * press_units, sd + 4, true);
        if (h.has_gap) {
            Img sel = noise_raw(g, gw, wr, 2.0 * 7, sd + 5, true);
            Img t = op_smooth_aff(g, sel, float(1.9 - 4 * breaks), 4.0f);
            g.release(sel);
            h.gapw = like(g, t);
            int n = t.n();
            g.run("wc2_oneminus", {t.buf, h.gapw.buf}, {{&n, 4}}, n, 1);
            g.release(t);
        }
        if (use_cache) {
            std::vector<Img> v = {h.dxw, h.dyw, h.pressw};
            if (h.has_gap) v.push_back(h.gapw);
            cache_put(g, h.key, v);
            h.dxw.keep = h.dyw.keep = h.pressw.keep = true;
            if (h.has_gap) h.gapw.keep = true;
        } else {
            persist(g, h.dxw); persist(g, h.dyw); persist(g, h.pressw);
            if (h.has_gap) persist(g, h.gapw);
        }
        return h;
    }
    HandR hand_region(Graph& g, const HandW& hw, Rc R) {
        HandR h;
        h.thin_gain = hw.thin_gain; h.widen = hw.widen; h.grow = hw.grow; h.has_gap = hw.has_gap;
        std::string key;
        if (use_cache && !hw.key.empty()) {
            key = "HR|" + hw.key + "|" + key_of(R);
            std::vector<Img> hit;
            if (gpu_cache().get(key, hit)) {
                h.mx = hit[0]; h.my = hit[1]; h.press = hit[2];
                if (h.has_gap) h.gap = hit[3];
                return h;
            }
        }
        auto coord_map = [&](const Img& wsrc, int axis) -> Img {
            if (wsrc.r.gw == grid.w && wsrc.r.gh == grid.h) {           // 判定の解像度と同じ大きさなら補間はいらない (切り出して座標を足す)
                Img m = fresh(g, resample(g, wsrc, grid.w, grid.h, R, false));
                g.run("wc2_add_coord", {m.buf}, {{&m.r, sizeof(Rg)}, {&axis, 4}}, R.w(), R.h());
                return m;
            }
            return resample(g, wsrc, grid.w, grid.h, R, false, axis);
        };
        h.mx = coord_map(hw.dxw, 0);
        h.my = coord_map(hw.dyw, 1);
        h.press = resample(g, hw.pressw, grid.w, grid.h, R, false);
        if (hw.has_gap) { h.gap = resample(g, hw.gapw, grid.w, grid.h, R, false); h.has_gap = true; }
        if (!key.empty()) {
            std::vector<Img> v = {h.mx, h.my, h.press};
            if (h.has_gap) v.push_back(h.gap);
            for (auto& im : v) g.detach(im.buf);
            // gap はキャッシュ元 (HandW) の画を領域に切り出しただけのことがある。どちらも「持っているバッファ」として扱う
            std::vector<Img> store = v;
            for (auto& im : store) im.keep = true;
            gpu_cache().put(key, store);
            h.mx.keep = h.my.keep = h.press.keep = true;
            if (h.has_gap) h.gap.keep = true;
        }
        return h;
    }
    // hand_apply の最後に続けて掛ける物 (bright: 紙の白を重ねてよい所、wob: 筆圧のむらのノイズ、k: 係数、clip: 0..1 に切る)
    struct HandPost { const Img* bright = nullptr; const Img* wob = nullptr; float pmin = 0.0f, k = 1.0f; bool clip = false; };

    // 写真の線を手で引いた線にする。color があれば色も揺らして color_out に入れる
    Img hand_apply(Graph& g, const HandR& h, const Img& alpha, const Img* color = nullptr, Img* color_out = nullptr, const HandPost* hp = nullptr) {
        const double r = h.grow;
        Img a = alpha;
        if (h.widen) {
            if (r < 1.5) a = rect_morph(g, a, -1, 0, -1, 0, true);
            else a = dilate_round(g, a, int(std::nearbyint(r / 2)));
        }
        Img am = like(g, a);
        int ch1 = 1, ch3 = 3;
        g.run("wc2_remap", {a.buf, h.mx.buf, h.my.buf, am.buf}, {{&am.r, sizeof(Rg)}, {&ch1, 4}}, am.r.w, am.r.h);
        if (color && color_out) {
            Img cm = like(g, *color);
            g.run("wc2_remap", {color->buf, h.mx.buf, h.my.buf, cm.buf}, {{&cm.r, sizeof(Rg)}, {&ch3, 4}}, cm.r.w, cm.r.h);
            *color_out = cm;
        }
        Img fat = dilate_round(g, am, std::max(1, int(std::nearbyint(r))));
        Img out = like(g, am);
        HandPost none;
        const HandPost& q = hp ? *hp : none;
        float p[8] = {float(h.thin_gain), h.has_gap ? 1.0f : 0.0f, q.bright ? 1.0f : 0.0f, q.wob ? 1.0f : 0.0f, q.pmin, q.k, q.clip ? 1.0f : 0.0f, 0.0f};
        int n = am.n();
        g.run("wc2_hand_post2", {am.buf, fat.buf, h.press.buf, h.has_gap ? h.gap.buf : h.press.buf, q.bright ? q.bright->buf : h.press.buf,
                                 q.wob ? q.wob->buf : h.press.buf, out.buf}, {{p, 32}, {&n, 4}}, n, 1);
        return out;
    }

    // ---- 判定の解像度の作業 (画像全体で 1 回) ----
    void build_work(Graph& g, id<MTLBuffer> dbuf) {
        Rc wr = whole_w();
        Img d_full = from_buf(dbuf, 3, grid);
        d_w = resample(g, d_full, gw.w, gw.h, wr, true);
        const int n = gw.w * gw.h;
        L_w = wimg(g, 1); A_w = wimg(g, 1);
        g.run("wc2_lab", {d_w.buf, L_w.buf, A_w.buf}, {{&P.col, sizeof(Col)}, {&n, 4}}, n, 1);

        LinesOut lo = lines_graph(g, L_w.buf, gw.w, gw.h, P.ker_lines, P.ell_lines, P.line_offs);
        dl = from_buf(lo.dl, 1, gw); bl = from_buf(lo.bl, 1, gw); straight = from_buf(lo.straight, 1, gw); coh = from_buf(lo.coh, 1, gw);
        Img allow_l = warp_map(g, st->allow_line, st->grid0, 1, gw, wr);
        op_mul_allow(g, dl, allow_l, float(P.line_strength));
        op_mul_allow(g, bl, allow_l, float(P.line_strength));
        allow_detail_w = warp_map(g, st->allow_detail, st->grid0, 1, gw, wr);
        if (st->has_sky) sky_w = warp_map(g, st->sky, st->grid0, 1, gw, wr);
        else {
            sky_w = wimg(g, 1);
            g.run("wc2_zero_u32", {sky_w.buf}, {{&n, 4}}, n, 1);
        }

        g.flush();
        // 長い線とまっすぐな縁の所は、面の縁を揺らさない
        {
            Img lines = op_max2(g, dl, bl);
            Img cm = op_max2(g, lines, straight);
            int k = std::max(1, int(3 * sw) | 1);
            Img dil = rect_morph(g, cm, -(k / 2), k / 2, -(k / 2), k / 2, true);
            Img cl = op_clip01(g, dil);
            calm_w = gauss_plain(g, cl, 1.5 * sw);
        }

        g.flush();
        // 色の取り直し
        colors_near = retake(g, st->labels, st->colors, st->ncol);
        if (st->has_far) colors_far = retake(g, st->labels_f, st->colors_f, st->ncol_far);

        g.flush();
        // ⑥ 線の色: 周りで最も暗い所を取ってから軽くならし、彩度を上げて符号化値にする
        {
            Img er = rect_morph(g, d_w, -1, 1, -1, 1, false);       // 収縮 (erode)
            Img src = gauss_plain(g, er, 0.3 * sw);
            Img boosted = like(g, src);
            float chroma = float(P.chroma);
            int n3 = n;
            g.run("wc2_chroma", {src.buf, boosted.buf}, {{&P.col, sizeof(Col)}, {&chroma, 4}, {&n3, 4}}, n3, 1);
            line_col_w = like(g, src);
            float dens = 1.25f;
            g.run("wc2_enc_density", {boosted.buf, line_col_w.buf}, {{&dens, 4}, {&n3, 4}}, n3, 1);   // n 画素 (内部で 3 チャンネル)
        }
        wob_w = noise(g, gw, wr, 2.0 * 6, seed + 30, true);
        {
            Img blurred = gauss1(g, L_w, 0.4 * sw, 1);       // 既定の境界 (BORDER_REFLECT_101)
            float p[2] = {float(P.bright_ground_l), float(P.bright_ground_ramp)};
            Img br = like(g, blurred);
            g.run("wc2_bright_src", {blurred.buf, br.buf}, {{p, 8}, {&n, 4}}, n, 1);
            bright_b = up_blur(g, br);
        }
        ad_b = up_blur(g, op_scale_clip(g, dl, 1.3f));
        ab_b = up_blur(g, op_scale_clip(g, bl, 1.3f));
        hand70 = hand_work(g, seed + 70, 0.9, 0.3, 0.06, 8.0, P.line_thin_gain, true);
        hand80 = hand_work(g, seed + 80, 0.9, 0.3, 0.06, 8.0, P.line_thin_gain, true);

        for (Img* im : {&d_w, &L_w, &A_w, &dl, &bl, &straight, &coh, &allow_detail_w, &sky_w, &calm_w, &line_col_w, &wob_w, &bright_b, &ad_b, &ab_b})
            persist(g, *im);
        work_ready = true;
        save(g, "d_w", d_w); save(g, "dl", dl); save(g, "bl", bl); save(g, "straight", straight); save(g, "calm_w", calm_w);
        save(g, "line_col_w", line_col_w);
    }

    // ---- ③ 手で塗った面 (領域 R) ----
    Img paint_shapes(Graph& g, const Img& flat, const Img& calm, Rc R, int sd) {
        const int W = grid.w, H = grid.h;
        const int n = flat.n() * 3;
        Img n1x = noise(g, grid, R, 24, sd, false), n2x = noise(g, grid, R, 2.4, sd + 2, false);
        Img n1y = noise(g, grid, R, 24, sd + 1, false), n2y = noise(g, grid, R, 2.4, sd + 3, false);
        Img e8 = g.img(3, R, W, H, 1);
        float a[2] = {float(0.9 * s), float(0.7 * s)};
        g.run("wc2_warp_enc8", {flat.buf, n1x.buf, n2x.buf, n1y.buf, n2y.buf, calm.buf, e8.buf}, {{&e8.r, sizeof(Rg)}, {a, 8}}, R.w(), R.h());
        g.release(n1x); g.release(n2x); g.release(n1y); g.release(n2y);
        double m = std::min(1.0, P.median_px_per_unit / s);
        Img med;
        if (m < 0.99) {
            int sgw = std::max(2, int(std::nearbyint(W * m))), sgh = std::max(2, int(std::nearbyint(H * m)));
            Rc src = small_rc(R, W, H, sgw, sgh);
            Img sm = resample(g, e8, sgw, sgh, src, true);
            Img sm2 = median_u8(g, sm, std::max(3, int(1.5 * s * m) | 1));
            med = resample(g, sm2, W, H, R, false);
        } else {
            med = median_u8(g, e8, std::max(3, int(1.5 * s) | 1));
        }
        Img out = g.img(3, R, W, H);
        g.run("wc2_dec8", {med.buf, out.buf}, {{&n, 4}}, n, 1);
        Img soft = gauss_work(g, out, 2.5 * s, P.soft_work_sigma);
        Img sel = noise(g, grid, R, 20, sd + 7, true);
        Img res = like(g, out);
        float fa[3] = {float(P.chroma), float(P.paper_white_l), float(P.paper_white_ramp)};
        int n1 = flat.n();
        g.run("wc2_lost_faces", {out.buf, soft.buf, sel.buf, calm.buf, res.buf}, {{&P.col, sizeof(Col)}, {fa, 12}, {&n1, 4}}, n1, 1);
        return res;
    }

    // ---- 面の形 (ラベルを今の解像度へ引き、色を付ける) ----
    Img make_flat(Graph& g, Rc R) {
        const GridD& gm = st->gridm;
        const int rad = std::max(2, int(std::ceil(2.5 * P.label_sigma)));
        if (rad != 3) throw std::runtime_error("the label window must be 6x6");
        const int n2 = 2 * rad;
        const int step = std::min(gm.kx / grid.kx, gm.ky / grid.ky) >= P.vote_step_min_ratio ? 2 : 1;
        auto table = [&](int a0, int cnt, double origin, double kk, double gorigin, double gk, int size, std::vector<int>& i0v, std::vector<float>& wv,
                         std::vector<int>& cv) {
            i0v.resize(cnt); wv.resize(size_t(cnt) * n2); cv.resize(cnt);
            for (int j = 0; j < cnt; ++j) {
                double pos = (origin + double(a0 + j) * kk - gorigin) / gk;
                int i0 = int(std::min(std::max(std::floor(pos), -1.0), double(size - 1)));
                i0v[j] = i0;
                cv[j] = std::min(std::max(int(std::floor(pos + 0.5)) - i0 + rad - 1, 0), n2 - 1);     // 一番近いラベルの画素の窓の中の位置
                for (int a = 0; a < n2; ++a) {
                    double d = double(i0) + double(a - rad + 1) - pos;
                    wv[size_t(j) * n2 + a] = float(std::exp(-0.5 * (d / P.label_sigma) * (d / P.label_sigma)));
                }
            }
        };
        std::vector<int> iy, ix, cy, cx;
        std::vector<float> wy, wx;
        table(R.y0, R.h(), grid.oy, grid.ky, gm.oy, gm.ky, gm.h, iy, wy, cy);
        table(R.x0, R.w(), grid.ox, grid.kx, gm.ox, gm.kx, gm.w, ix, wx, cx);
        id<MTLBuffer> biy = g.from(iy.data(), iy.size() * 4), bwy = g.from(wy.data(), wy.size() * 4);
        id<MTLBuffer> bix = g.from(ix.data(), ix.size() * 4), bwx = g.from(wx.data(), wx.size() * 4);
        id<MTLBuffer> bcy = g.from(cy.data(), cy.size() * 4), bcx = g.from(cx.data(), cx.size() * 4);
        Img fm;
        if (st->has_far) fm = warp_map(g, st->far_, st->grid0, 1, grid, R);
        Img out = g.img(3, R, grid.w, grid.h);
        FlatA a{R.w(), R.h(), gm.w, gm.h, rad, step, st->has_far ? 1 : 0};
        std::string vkey;
        Img l1, l2;
        bool voted = false;
        if (use_cache) {
            char b[64];
            std::snprintf(b, sizeof(b), "V|%llu|", (unsigned long long)st->uid);
            vkey = std::string(b) + key_of(grid) + "|" + key_of(R);
            std::vector<Img> hit;
            if (gpu_cache().get(vkey, hit)) { l1 = hit[0]; if (st->has_far) l2 = hit[1]; voted = true; }
        }
        if (!voted) {
        l1 = g.img(1, R, grid.w, grid.h);
        const int npx = R.w() * R.h();
        id<MTLBuffer> lst = g.alloc(size_t(npx) * 4), cnt = g.alloc(16), ind = g.alloc(16);
        auto vote = [&](id<MTLBuffer> labels, id<MTLBuffer> uni, id<MTLBuffer> grp, Img& l) {
            int one = 1;
            g.run("wc2_zero_u32", {cnt}, {{&one, 4}}, 1, 1);
            g.run("wc2_vote_fast", {labels, uni, l.buf, biy, bwy, bix, bwx, bcy, bcx, cnt, lst}, {{&a, sizeof(FlatA)}}, R.w(), R.h());
            g.run("wc2_vote_args", {cnt, ind}, {}, 1, 1);
            g.run_indirect("wc2_vote_slow", {labels, l.buf, biy, bwy, bix, bwx, cnt, lst, grp}, {{&a, sizeof(FlatA)}}, ind, 64);
        };
        vote(st->labels, st->uni, st->grp, l1);
        if (st->has_far) {
            l2 = g.img(1, R, grid.w, grid.h);
            vote(st->labels_f, st->uni_f, st->grp_f, l2);
        }
        g.recycle(lst);
        if (use_cache) {
            std::vector<Img> v = {l1};
            if (st->has_far) v.push_back(l2);
            cache_put(g, vkey, v);
            l1.keep = true;
            if (st->has_far) l2.keep = true;
        }
        }
        id<MTLBuffer> l2b = st->has_far ? l2.buf : l1.buf, cf = st->has_far ? colors_far : colors_near, fmb = st->has_far ? fm.buf : out.buf;
        g.run("wc2_flat_color", {l1.buf, l2b, colors_near, cf, fmb, out.buf}, {{&a, sizeof(FlatA)}}, R.w(), R.h());
        g.release(l1);
        if (st->has_far) g.release(l2);
        return out;
    }

    // ---- S1: 領域 R を描く (面を塗る・顔料・手描きの線) ----
    S1State s1_region(Graph& g, Rc R) {
        S1State o;
        const int W = grid.w, H = grid.h;
        const int n = R.w() * R.h();
        Img calm = resample(g, calm_w, W, H, R, false);
        Img skyf = resample(g, sky_w, W, H, R, false);
        Img flat = make_flat(g, R);
        save(g, "flat", flat); save(g, "calm", calm);
        g.flush();
        Img t1 = paint_shapes(g, flat, calm, R, seed);
        g.flush();
        Img t2 = paint_shapes(g, flat, calm, R, seed + 100);
        g.flush();
        g.release(flat);
        save(g, "t1", t1); save(g, "t2", t2);
        Img t = like(g, t1);
        g.run("wc2_two_layer", {t1.buf, t2.buf, t.buf}, {{&n, 4}}, n, 1);
        g.release(t1); g.release(t2);
        save(g, "t", t);

        // ⑤ 顔料
        Img Lt = g.img(1, R, W, H);
        g.run("wc2_lum", {t.buf, Lt.buf}, {{&P.col, sizeof(Col)}, {&n, 4}}, n, 1);
        Img blt = gauss_work(g, Lt, 2.0 * s, P.soft_work_sigma);
        Img gr = op_axpy2(g, band_noise(g, grid, R, 0.7, seed + 20), band_noise(g, grid, R, 2.0, seed + 21), 0.6f, 0.4f);
        Img wn = band_noise(g, grid, R, 30, seed + 22);
        o.base = like(g, t);
        float pa[3] = {float(P.rim), float(P.gran), float(P.wash)};
        g.run("wc2_pigment", {t.buf, blt.buf, gr.buf, wn.buf, skyf.buf, o.base.buf}, {{&P.col, sizeof(Col)}, {pa, 12}, {&n, 4}}, n, 1);
        save(g, "base", o.base);
        g.release(t); g.release(Lt); g.release(blt); g.release(gr); g.release(wn);

        g.flush();
        // ⑥ 長い線を手描きの筆で描き戻す
        Img line_col = resample(g, line_col_w, W, H, R, false);
        Img wn_f = resample(g, wob_w, W, H, R, false);                  // 筆圧のむらのノイズ (wob は手描きの仕上げの中で求める)
        o.bright_gate = resample(g, bright_b, W, H, R, false);
        Img ad0 = resample(g, ad_b, W, H, R, false), ab0 = resample(g, ab_b, W, H, R, false);
        HandR h70 = hand_region(g, hand70, R), h80 = hand_region(g, hand80, R);
        Img lc2;
        HandPost pd;
        pd.wob = &wn_f; pd.pmin = float(P.line_pressure_min); pd.k = 1.0f;
        Img ad2 = hand_apply(g, h70, ad0, &line_col, &lc2, &pd);
        HandPost pb;
        pb.bright = &o.bright_gate; pb.wob = &wn_f; pb.pmin = float(P.line_pressure_min); pb.k = 0.8f;      // (ab * bright_gate * wob) * 0.8
        Img ab2 = hand_apply(g, h80, ab0, nullptr, nullptr, &pb);
        o.line_d = ad2; o.line_b = ab2;
        // 重ね: 暗い線 -> 明るい線 (紙の白)
        o.alpha = like(g, ad2);
        o.cpre = like(g, line_col);
        g.run("wc2_s1_over", {ad2.buf, lc2.buf, ab2.buf, o.alpha.buf, o.cpre.buf}, {{&P.col, sizeof(Col)}, {&n, 4}}, n, 1);
        if (debug) save(g, "line_alpha", op_max2(g, o.line_d, o.line_b));
        save(g, "alpha1", o.alpha); save(g, "cpre1", o.cpre);
        return o;
    }

    // ---- S2 の判定の解像度の準備 (Detail に依らない) ----
    void ensure_s2_work(Graph& g) {
        if (s2_work_ready) return;
        Rc wr = whole_w();
        const int n = gw.w * gw.h;
        DetailsOut dt = details_graph(g, L_w.buf, A_w.buf, gw.w, gw.h, P.ker_local, P.ell_small, P.ell_mid);
        Img dk = from_buf(dt.dk, 1, gw), br = from_buf(dt.br, 1, gw), local = from_buf(dt.local, 1, gw), green = from_buf(dt.green, 1, gw);
        float one = 1.0f;
        Img dk2 = like(g, dk), br2 = like(g, br);
        g.run("wc2_mul", {dk.buf, allow_detail_w.buf, dk2.buf}, {{&one, 4}, {&n, 4}}, n, 1);
        g.run("wc2_mul", {br.buf, allow_detail_w.buf, br2.buf}, {{&one, 4}, {&n, 4}}, n, 1);
        Img nz = noise(g, gw, wr, 2.0 * 1.5, seed + 60, true);
        Img fr = like(g, nz), ok = like(g, nz);
        g.run("wc2_detail_maps", {nz.buf, coh.buf, sky_w.buf, local.buf, green.buf, fr.buf, ok.buf}, {{&n, 4}}, n, 1);
        dk_b = up_blur(g, dk2); br_b = up_blur(g, br2); free_b = up_blur(g, fr); okay_b = up_blur(g, ok);
        // 小筆の色の元: d を軽くならして符号化値に
        Img sm = gauss_plain(g, d_w, 0.5 * sw);
        src_enc_w = like(g, sm);
        int n3 = n * 3;
        g.run("wc2_enc", {sm.buf, src_enc_w.buf}, {{&n3, 4}}, n3, 1);
        g.flush();
        hand90 = hand_work(g, seed + 90, 0.5, 0.3, 0.0, 2.0, 0.75, true);
        hand95 = hand_work(g, seed + 95, 0.5, 0.3, 0.0, 2.0, 0.75, true);
        for (Img* im : {&dk_b, &br_b, &free_b, &okay_b, &src_enc_w}) persist(g, *im);
        s2_work_ready = true;
    }

    S2Prep s2_prep(Graph& g, Rc R, const S1State& s1s) {
        S2Prep p;
        const int W = grid.w, H = grid.h;
        const int n = R.w() * R.h();
        Img out_enc = like(g, s1s.base);
        g.run("wc2_over_base", {s1s.base.buf, s1s.alpha.buf, s1s.cpre.buf, out_enc.buf}, {{&n, 4}}, n, 1);
        Img srcf = resample(g, src_enc_w, W, H, R, false);
        Img col = like(g, srcf);
        g.run("wc2_detail_color", {out_enc.buf, srcf.buf, col.buf}, {{&n, 4}}, n, 1);
        g.release(out_enc);
        p.hand_dk = hand_region(g, hand90, R);
        p.hand_br = hand_region(g, hand95, R);
        int ch3 = 3;
        p.col = like(g, col);
        g.run("wc2_remap", {col.buf, p.hand_dk.mx.buf, p.hand_dk.my.buf, p.col.buf}, {{&p.col.r, sizeof(Rg)}, {&ch3, 4}}, R.w(), R.h());
        p.free_f = resample(g, free_b, W, H, R, false);
        p.okay_f = resample(g, okay_b, W, H, R, false);
        p.dk_f = resample(g, dk_b, W, H, R, false);
        p.br_f = resample(g, br_b, W, H, R, false);
        p.ready = true;
        return p;
    }

    // ---- S2: ⑦ 小筆の描き足し + 仕上げ。out (3ch) と、描き足しの強さ (確認用、必要なら) を返す ----
    Img s2_region(Graph& g, Rc R, const S1State& s1s, const S2Prep& p, double amount, Img* detail_alpha) {
        const int n = R.w() * R.h();
        Img out = like(g, s1s.base);
        if (amount <= 0) {
            g.run("wc2_finish", {s1s.base.buf, s1s.alpha.buf, s1s.cpre.buf, out.buf}, {{&P.col, sizeof(Col)}, {&n, 4}}, n, 1);
            return out;
        }
        double th = 0.70 - 0.45 * std::min(amount, P.detail_max) / P.detail_max;
        float th_dk = float(th), th_br = float(th + 0.1);
        Img adk = like(g, p.dk_f), abr = like(g, p.br_f);
        g.run("wc2_detail_alpha", {p.dk_f.buf, p.free_f.buf, adk.buf}, {{&th_dk, 4}, {&n, 4}}, n, 1);
        g.run("wc2_detail_alpha", {p.br_f.buf, p.okay_f.buf, abr.buf}, {{&th_br, 4}, {&n, 4}}, n, 1);
        float am = float(std::min(amount, 1.0));
        HandPost pdk;
        pdk.k = am; pdk.clip = true;
        Img a = hand_apply(g, p.hand_dk, adk, nullptr, nullptr, &pdk);                  // clip(a_dk * min(amount, 1))
        HandPost pbr;
        pbr.bright = &s1s.bright_gate; pbr.k = am; pbr.clip = true;
        Img b = hand_apply(g, p.hand_br, abr, nullptr, nullptr, &pbr);                  // clip(a_br * bright_gate * min(amount, 1))
        if (detail_alpha) *detail_alpha = op_max2(g, a, b);
        g.run("wc2_s2_final", {s1s.base.buf, s1s.alpha.buf, s1s.cpre.buf, a.buf, p.col.buf, b.buf, out.buf}, {{&P.col, sizeof(Col)}, {&n, 4}}, n, 1);
        return out;
    }
};

// ---------------------------------------------------------------------------
// 入口
// ---------------------------------------------------------------------------

py::array_t<float> to_numpy(const Img& im) {
    std::vector<ssize_t> shape = {im.r.h, im.r.w};
    if (im.ch > 1) shape.push_back(im.ch);
    py::array_t<float> a(shape);
    std::memcpy(a.mutable_data(), [im.buf contents], size_t(im.r.w) * im.r.h * im.ch * sizeof(float));
    return a;
}

// 領域 im のうち core の部分を、画像全体の配列 dst (h, w, ch) の同じ位置へ写す
void copy_core(const Img& im, Rc core, float* dst, int W, int ch) {
    const float* src = static_cast<const float*>([im.buf contents]);
    for (int y = core.y0; y < core.y1; ++y) {
        std::memcpy(dst + (size_t(y) * W + core.x0) * ch, src + (size_t(y - im.r.y0) * im.r.w + (core.x0 - im.r.x0)) * ch,
                    size_t(core.w()) * ch * sizeof(float));
    }
}

std::shared_ptr<ViewGpu> new_view(std::shared_ptr<StableGpu> st, const py::dict& consts, py::tuple grid, py::tuple gridw, int seed, bool debug) {
    auto v = std::make_shared<ViewGpu>();
    v->st = st;
    v->P = parse_prm(consts);
    v->grid = parse_grid(grid, v->P.unit_long);
    v->gw = parse_grid(gridw, v->P.unit_long);
    v->s = v->grid.ppu();
    v->sw = v->gw.ppu();
    v->seed = seed;
    v->debug = debug;
    return v;
}

// S1 を画像全体で行い、GPU に保持する View を返す
double g_t_parse = 0, g_t_encode = 0, g_t_wait = 0;
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::shared_ptr<ViewGpu> make_view(std::shared_ptr<StableGpu> st, FloatArray d, py::tuple grid, py::tuple gridw, py::dict consts, int seed,
                                   bool debug) {
    double t0 = now_ms();
    auto v = new_view(st, consts, grid, gridw, seed, debug);
    v->use_cache = !debug;
    g_t_parse = now_ms() - t0;
    py::buffer_info in = d.request();
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            g.no_release = debug;
            id<MTLBuffer> dbuf = g.from(in.ptr, size_t(in.size) * 4);
            v->build_work(g, dbuf);
            v->s1_rc = v->whole();
            v->s1 = v->s1_region(g, v->s1_rc);
            v->persist(g, v->s1.base); v->persist(g, v->s1.alpha); v->persist(g, v->s1.cpre);
            v->persist(g, v->s1.bright_gate); v->persist(g, v->s1.line_d); v->persist(g, v->s1.line_b);
            double t1 = now_ms();
            g_t_encode = t1 - t0 - g_t_parse;
            g.finish();
            g_t_wait = now_ms() - t1;
            v->s1_ready = true;
        }
    }
    return v;
}

// S2。out (h, w, 3)、必要なら line_alpha / detail_alpha (h, w) も返す
py::tuple compose(ViewGpu& v, double amount, bool want_maps) {
    const int W = v.grid.w, H = v.grid.h;
    py::array_t<float> out_arr({H, W, 3}), line_arr, det_arr;
    if (want_maps) { line_arr = py::array_t<float>({H, W}); det_arr = py::array_t<float>({H, W}); }
    const bool det_on = want_maps && amount > 0;
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            g.no_release = v.debug;
            Img det;
            if (amount > 0 && !v.prep.ready) {
                v.ensure_s2_work(g);
                v.prep = v.s2_prep(g, v.s1_rc, v.s1);
                v.persist(g, v.prep.col); v.persist(g, v.prep.free_f); v.persist(g, v.prep.okay_f);
                v.persist(g, v.prep.dk_f); v.persist(g, v.prep.br_f);
                for (HandR* h : {&v.prep.hand_dk, &v.prep.hand_br}) {
                    v.persist(g, h->mx); v.persist(g, h->my); v.persist(g, h->press);
                    if (h->has_gap) v.persist(g, h->gap);
                }
            }
            Img out = v.s2_region(g, v.s1_rc, v.s1, v.prep, amount, det_on ? &det : nullptr);
            Img line;
            if (want_maps) line = op_max2(g, v.s1.line_d, v.s1.line_b);
            g.finish();
            std::memcpy(out_arr.mutable_data(), [out.buf contents], size_t(W) * H * 3 * sizeof(float));
            if (want_maps) {
                std::memcpy(line_arr.mutable_data(), [line.buf contents], size_t(W) * H * sizeof(float));
                if (det_on) std::memcpy(det_arr.mutable_data(), [det.buf contents], size_t(W) * H * sizeof(float));
            }
        }
    }
    if (!want_maps) return py::make_tuple(out_arr, py::none(), py::none());
    return py::make_tuple(out_arr, line_arr, det_on ? py::object(det_arr) : py::object(py::none()));
}

// 書き出し用: タイルに分けて S1 + S2 を行い、結果を返す (画像全体の中間結果は持たない)。tile = 芯の一辺 (0 なら分けない)
py::tuple render(std::shared_ptr<StableGpu> st, FloatArray d, py::tuple grid, py::tuple gridw, py::dict consts, int seed, double amount,
                 int tile, bool want_maps, bool debug) {
    auto v = new_view(st, consts, grid, gridw, seed, debug);
    py::buffer_info in = d.request();
    const int W = v->grid.w, H = v->grid.h;
    py::array_t<float> out_arr({H, W, 3});
    py::array_t<float> line_arr, det_arr;
    if (want_maps) { line_arr = py::array_t<float>({H, W}); det_arr = py::array_t<float>({H, W}); }
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            {
                Graph g;
                g.no_release = debug;
                id<MTLBuffer> dbuf = g.from(in.ptr, size_t(in.size) * 4);
                v->build_work(g, dbuf);
                g.finish();
            }
            int T = tile > 0 ? (tile + 1) / 2 * 2 : 0;
            int halo = 0;
            if (T > 0) halo = (int(std::ceil(32.0 * v->s)) + 8 + 1) / 2 * 2;
            if (T <= 0 || (T >= W && T >= H)) { T = std::max(W, H) + 2; halo = 0; }
            float* optr = out_arr.mutable_data();
            for (int cy = 0; cy < H; cy += T) {
                for (int cx = 0; cx < W; cx += T) {
                    Rc core{cx, cy, std::min(cx + T, W), std::min(cy + T, H)};
                    Rc R{std::max(0, core.x0 - halo), std::max(0, core.y0 - halo), std::min(W, core.x1 + halo), std::min(H, core.y1 + halo)};
                    Graph g;
                    S1State s1 = v->s1_region(g, R);
                    S2Prep prep;
                    Img det;
                    bool need_prep = amount > 0;
                    if (need_prep) {
                        v->ensure_s2_work(g);
                        prep = v->s2_prep(g, R, s1);
                    }
                    Img out = v->s2_region(g, R, s1, prep, amount, (want_maps && amount > 0) ? &det : nullptr);
                    Img line;
                    if (want_maps) line = op_max2(g, s1.line_d, s1.line_b);
                    g.finish();
                    copy_core(out, core, optr, W, 3);
                    if (want_maps) {
                        copy_core(line, core, line_arr.mutable_data(), W, 1);
                        if (amount > 0) copy_core(det, core, det_arr.mutable_data(), W, 1);
                        else std::memset(det_arr.mutable_data(), 0, size_t(W) * H * 4);
                    }
                }
            }
        }
    }
    if (!want_maps) return py::make_tuple(out_arr, py::none(), py::none());
    return py::make_tuple(out_arr, line_arr, amount > 0 ? py::object(det_arr) : py::object(py::none()));
}

py::array_t<float> debug_get(ViewGpu& v, const std::string& name) {
    auto it = v.dbg.find(name);
    if (it == v.dbg.end()) throw std::invalid_argument("no debug image: " + name);
    return to_numpy(it->second);
}

// 単体の部品を OpenCV と比べるためのもの
py::array_t<float> test_resample(FloatArray src, int dw, int dh, bool area) {
    py::buffer_info in = src.request();
    const int sh = int(in.shape[0]), sw = int(in.shape[1]), ch = in.ndim == 3 ? int(in.shape[2]) : 1;
    std::vector<ssize_t> shape = {dh, dw};
    if (ch > 1) shape.push_back(ch);
    py::array_t<float> out(shape);
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            Img im; im.ch = ch; im.r = Rg{0, 0, sw, sh, sw, sh};
            im.buf = g.from(in.ptr, size_t(in.size) * 4);
            Img o = resample(g, im, dw, dh, Rc{0, 0, dw, dh}, area);
            g.finish();
            std::memcpy(out.mutable_data(), [o.buf contents], size_t(dw) * dh * ch * 4);
        }
    }
    return out;
}

py::array_t<uint8_t> test_resample_u8(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> src, int dw, int dh, bool area) {
    py::buffer_info in = src.request();
    const int sh = int(in.shape[0]), sw = int(in.shape[1]);
    py::array_t<uint8_t> out({dh, dw, 3});
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            Img im; im.ch = 3; im.esz = 1; im.r = Rg{0, 0, sw, sh, sw, sh};
            im.buf = g.from(in.ptr, size_t(in.size));
            Img o = resample(g, im, dw, dh, Rc{0, 0, dw, dh}, area);
            g.finish();
            std::memcpy(out.mutable_data(), [o.buf contents], size_t(dw) * dh * 3);
        }
    }
    return out;
}

py::array_t<uint8_t> test_median(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> src, int k) {
    py::buffer_info in = src.request();
    const int h = int(in.shape[0]), w = int(in.shape[1]);
    py::array_t<uint8_t> out({h, w, 3});
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            Img im; im.ch = 3; im.esz = 1; im.r = Rg{0, 0, w, h, w, h};
            im.buf = g.from(in.ptr, size_t(in.size));
            Img o = median_u8(g, im, k);
            g.finish();
            std::memcpy(out.mutable_data(), [o.buf contents], size_t(w) * h * 3);
        }
    }
    return out;
}

py::array_t<float> test_gauss(FloatArray src, double sx, double sy, int border) {
    py::buffer_info in = src.request();
    const int h = int(in.shape[0]), w = int(in.shape[1]), ch = in.ndim == 3 ? int(in.shape[2]) : 1;
    py::array_t<float> out(std::vector<ssize_t>(in.shape.begin(), in.shape.end()));
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            Img im; im.ch = ch; im.r = Rg{0, 0, w, h, w, h};
            im.buf = g.from(in.ptr, size_t(in.size) * 4);
            Img o = gauss2(g, im, sx, sy, border);
            g.finish();
            std::memcpy(out.mutable_data(), [o.buf contents], size_t(w) * h * ch * 4);
        }
    }
    return out;
}

py::array_t<float> test_dilate_round(FloatArray src, int n) {
    py::buffer_info in = src.request();
    const int h = int(in.shape[0]), w = int(in.shape[1]);
    py::array_t<float> out({h, w});
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            Img im; im.ch = 1; im.r = Rg{0, 0, w, h, w, h};
            im.buf = g.from(in.ptr, size_t(in.size) * 4);
            Img o = dilate_round(g, im, n);
            g.finish();
            std::memcpy(out.mutable_data(), [o.buf contents], size_t(w) * h * 4);
        }
    }
    return out;
}

// 線・細部の判定だけを単独で行う (hybrid の CPU 経路用)
py::tuple analyze_lines(FloatArray L, FloatArray gauss_ker, IntArray ellipse, std::vector<IntArray> lines) {
    py::buffer_info in = L.request();
    if (in.ndim != 2) throw std::invalid_argument("L must have shape (H, W)");
    const int h = static_cast<int>(in.shape[0]), w = static_cast<int>(in.shape[1]);
    py::array_t<float> dl = new_out(h, w), bl = new_out(h, w), straight = new_out(h, w), coh = new_out(h, w);
    const std::vector<float> gk = to_floats(gauss_ker);
    const std::vector<int> ell_offs = to_offsets(ellipse);
    std::vector<std::vector<int>> line_offs;
    for (auto& l : lines) line_offs.push_back(to_offsets(l));
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            id<MTLBuffer> Lb = g.from(in.ptr, size_t(h) * w * sizeof(float));
            LinesOut lo = lines_graph(g, Lb, w, h, gk, ell_offs, line_offs);
            g.finish();
            read_back(lo.dl, dl);
            read_back(lo.bl, bl);
            read_back(lo.straight, straight);
            read_back(lo.coh, coh);
        }
    }
    return py::make_tuple(dl, bl, straight, coh);
}

py::tuple analyze_details(FloatArray L, FloatArray A, FloatArray local_ker, IntArray small, IntArray mid) {
    py::buffer_info in = L.request();
    py::buffer_info ina = A.request();
    if (in.ndim != 2 || ina.ndim != 2 || in.shape[0] != ina.shape[0] || in.shape[1] != ina.shape[1])
        throw std::invalid_argument("L and a must have shape (H, W)");
    const int h = static_cast<int>(in.shape[0]), w = static_cast<int>(in.shape[1]);
    py::array_t<float> dk = new_out(h, w), br = new_out(h, w), local = new_out(h, w), green = new_out(h, w);
    const std::vector<float> lk = to_floats(local_ker);
    const std::vector<int> small_offs = to_offsets(small), mid_offs = to_offsets(mid);
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Graph g;
            const size_t fb = size_t(h) * w * sizeof(float);
            id<MTLBuffer> Lb = g.from(in.ptr, fb), Ab = g.from(ina.ptr, fb);
            DetailsOut dt = details_graph(g, Lb, Ab, w, h, lk, small_offs, mid_offs);
            g.finish();
            read_back(dt.dk, dk); read_back(dt.br, br); read_back(dt.local, local); read_back(dt.green, green);
        }
    }
    return py::make_tuple(dk, br, local, green);
}

}  // namespace

bool metal_available() {
    static const bool ok = []() { @autoreleasepool { return MTLCreateSystemDefaultDevice() != nil; } }();
    return ok;
}

PYBIND11_MODULE(_watercolor_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("analyze_lines", &analyze_lines, py::arg("L"), py::arg("gauss_ker"), py::arg("ellipse"), py::arg("lines"));
    m.def("analyze_details", &analyze_details, py::arg("L"), py::arg("a"), py::arg("local_ker"), py::arg("small"), py::arg("mid"));
    py::class_<StableGpu, std::shared_ptr<StableGpu>>(m, "StableGpu");
    py::class_<ViewGpu, std::shared_ptr<ViewGpu>>(m, "ViewGpu")
        .def("compose", [](ViewGpu& v, double amount, bool want_maps) { return compose(v, amount, want_maps); },
             py::arg("amount"), py::arg("want_maps") = false)
        .def("debug", &debug_get);
    m.def("upload_stable", &upload_stable, py::arg("labels"), py::arg("colors"), py::arg("labels_far"), py::arg("colors_far"), py::arg("far"),
          py::arg("sky"), py::arg("allow_line"), py::arg("allow_detail"), py::arg("d0"), py::arg("grid0"), py::arg("grid_m"), py::arg("unit_long"));
    m.def("make_view", &make_view, py::arg("stable"), py::arg("d"), py::arg("grid"), py::arg("grid_w"), py::arg("consts"), py::arg("seed"),
          py::arg("debug") = false);
    m.def("render", &render, py::arg("stable"), py::arg("d"), py::arg("grid"), py::arg("grid_w"), py::arg("consts"), py::arg("seed"),
          py::arg("amount"), py::arg("tile") = 0, py::arg("want_maps") = false, py::arg("debug") = false);
    m.def("gpu_stats", [](bool reset) {
        auto r = py::make_tuple(double(g_gpu_ms), g_dispatches);
        if (reset) { g_gpu_ms = 0.0; g_dispatches = 0; }
        return r;
    }, py::arg("reset") = true);
    m.def("cpu_times", []() { return py::make_tuple(g_t_parse, g_t_encode, g_t_wait); });
    m.def("cache_stats", []() {
        auto& c = gpu_cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        return py::make_tuple(int(c.map.size()), double(c.total) / (1024.0 * 1024.0));
    });
    m.def("cache_clear", []() {
        auto& c = gpu_cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        c.map.clear(); c.order.clear(); c.total = 0;
    });
    m.def("set_profile", [](bool on) { g_profile = on; g_prof.clear(); });
    m.def("profile_report", []() {
        py::dict d;
        for (auto& e : g_prof) d[py::str(e.first)] = py::make_tuple(e.second.first * 1000.0, e.second.second);
        return d;
    });
    m.def("test_resample", &test_resample);
    m.def("test_resample_u8", &test_resample_u8);
    m.def("test_median", &test_median);
    m.def("test_gauss", &test_gauss);
    m.def("test_dilate_round", &test_dilate_round);
}
