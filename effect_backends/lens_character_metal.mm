// Lens Character（レンズ描写キャラクター）の Metal バックエンド。
// 数式の正本は cores/lens_character.py（numpy / OpenCV リファレンス）。
// 画素ごとの演算に加え、ブラー・リサイズ・平均集計も GPU で行う。
//
// OpenCV と同じ処理の再現:
// - INTER_AREA 縮小: computeResizeAreaTab と同じ重み表（ホストで double 計算）。
// - GaussianBlur: カーネルは Python 側が cv2.getGaussianKernel(float32) で作って渡す。境界は REFLECT_101。
// - INTER_CUBIC 拡大（A = -0.75, 境界は端の複製）: 重み表をホストで OpenCV と同じ式で作る。
//   拡大結果は C1 連続。bilinear は使わない（折れ線になりマッハバンドが出る）。
// - 平均: スレッドグループの木構造和（float）をホストで double 合算する。積分画像・累積和は使わない。
//
// 階調・精度の方針:
// - fastMathEnabled = NO（Metal の fast-math は log2/exp2/tanh の精度を落とし NaN 処理も変える）。
// - 超越関数は precise:: を明示する。
// - fp contract を切り、numpy の float32 演算順と合わせる（FMA による丸めの差を避ける）。
// - すべて float32。1.0 超・負値の入力を想定し、クランプは参照実装と同じ箇所だけで行う。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

// 新カーネル共通のパラメータ（ホスト側 KParams と同じ並び）
struct P {
    uint W;
    uint H;
    uint count;      // 画素数
    uint direct0;
    uint direct1;
    float wt0;
    float wt1;
    float k;
    float alpha;
    float a;
    float corr0;
    float corr1;
    float corr2;
    float gain;
    float d;
    float fade0;
    float fade_scale;  // float32(fade1 - fade0)
    float eps;
    float lw0;
    float lw1;
    float lw2;
};

struct DensityParams {
    uint count;
    float w0;
    float w1;
    float w2;
    float d_scaled;   // density/100*SMAX（float32）
    float smax_unused;
    float beta;
    float mid_grey;
    float eps;
    float low0;
    float low_scale;
    float high0;
    float high_scale;
};

// numpy 側 _smoothstep と同じ演算順
static inline float smoothstep_np(float e0, float scale, float x) {
    float t = clamp((x - e0) / scale, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// ---------------------------------------------------------------- リサンプリング

// cv::borderInterpolate(BORDER_REFLECT_101)。カーネルが画像より大きいときは反射を繰り返す
static inline int reflect101(int p, int n) {
    if (p >= 0 && p < n) return p;
    if (n == 1) return 0;
    int period = 2 * (n - 1);
    p = p % period;
    if (p < 0) p += period;
    return p < n ? p : period - p;
}

constant uint NC [[function_constant(0)]];

struct ResParams {
    uint in_w;
    uint out_w;
    uint out_h;
};

// INTER_AREA の縦方向（先に縦へ縮める。隣接スレッドが隣接画素を読むので結合アクセスになる）
// taps は画素ごとに (start, count, woff)。グリッドは (out_w * NC, out_h)
kernel void resample_v(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* taps [[buffer(2)]],
    device const float* wts [[buffer(3)]],
    constant ResParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_w * NC || gid.y >= p.out_h) return;
    uint x = gid.x / NC;
    uint c = gid.x - x * NC;
    int start = taps[gid.y * 3u];
    int cnt = taps[gid.y * 3u + 1u];
    int woff = taps[gid.y * 3u + 2u];
    float acc = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        acc += wts[woff + i] * src[((uint)(start + i) * p.in_w + x) * NC + c];
    }
    dst[gid.y * p.out_w * NC + gid.x] = acc;
}

// INTER_AREA の横方向。入力は out_h 行、各行 in_w 画素
kernel void resample_h(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* taps [[buffer(2)]],
    device const float* wts [[buffer(3)]],
    constant ResParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_w * NC || gid.y >= p.out_h) return;
    uint ox = gid.x / NC;
    uint c = gid.x - ox * NC;
    int start = taps[ox * 3u];
    int cnt = taps[ox * 3u + 1u];
    int woff = taps[ox * 3u + 2u];
    device const float* row = src + gid.y * p.in_w * NC;
    float acc = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        acc += wts[woff + i] * row[(uint)(start + i) * NC + c];
    }
    dst[gid.y * p.out_w * NC + gid.x] = acc;
}

struct GaussParams {
    uint w;
    uint h;
    uint r;       // 半径 (ksize - 1) / 2
};

// 反射の追跡（BORDER_REFLECT_101）。カーネルが画像より大きいときは反射を繰り返す
struct Fold {
    int idx;
    int dir;
};

static inline Fold fold_start(int p, int n) {
    Fold f;
    if (n == 1) { f.idx = 0; f.dir = 0; return f; }
    int period = 2 * (n - 1);
    int q = p % period;
    if (q < 0) q += period;
    if (q < n) { f.idx = q; f.dir = 1; } else { f.idx = period - q; f.dir = -1; }
    return f;
}

static inline void fold_step(thread Fold& f, int n) {
    if (n == 1) return;
    if (f.dir > 0) {
        if (f.idx == n - 1) { f.dir = -1; f.idx = n - 2; } else { f.idx += 1; }
    } else {
        if (f.idx == 0) { f.dir = 1; f.idx = 1; } else { f.idx -= 1; }
    }
}

kernel void gauss_h(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* ks [[buffer(2)]],
    constant GaussParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.w * NC || gid.y >= p.h) return;
    uint x = gid.x / NC;
    uint c = gid.x - x * NC;
    int r = (int)p.r;
    int w = (int)p.w;
    device const float* row = src + gid.y * p.w * NC;
    float acc = 0.0f;
    if ((int)x >= r && (int)x + r < w) {
        device const float* q = row + (uint)((int)x - r) * NC + c;
        for (int j = 0; j <= 2 * r; ++j) {
            acc += ks[j] * q[(uint)j * NC];
        }
    } else {
        Fold f = fold_start((int)x - r, w);
        for (int j = 0; j <= 2 * r; ++j) {
            acc += ks[j] * row[(uint)f.idx * NC + c];
            fold_step(f, w);
        }
    }
    dst[gid.y * p.w * NC + gid.x] = acc;
}

kernel void gauss_v(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* ks [[buffer(2)]],
    constant GaussParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.w * NC || gid.y >= p.h) return;
    int r = (int)p.r;
    int h = (int)p.h;
    uint stride = p.w * NC;
    float acc = 0.0f;
    if ((int)gid.y >= r && (int)gid.y + r < h) {
        device const float* q = src + (uint)((int)gid.y - r) * stride + gid.x;
        for (int j = 0; j <= 2 * r; ++j) {
            acc += ks[j] * q[(uint)j * stride];
        }
    } else {
        Fold f = fold_start((int)gid.y - r, h);
        for (int j = 0; j <= 2 * r; ++j) {
            acc += ks[j] * src[(uint)f.idx * stride + gid.x];
            fold_step(f, h);
        }
    }
    dst[gid.y * stride + gid.x] = acc;
}

// bicubic 拡大の横方向（INTER_CUBIC と同じ重み表）: small（sw x sh）-> 横だけ W に拡大した W x sh
struct CubicHParams {
    uint sw;
    uint W;
    uint sh;
};

kernel void cubic_h(
    device const float* small [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* ti [[buffer(2)]],
    device const float* tw [[buffer(3)]],
    constant CubicHParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.W * NC || gid.y >= p.sh) return;
    uint x = gid.x / NC;
    uint c = gid.x - x * NC;
    device const float* row = small + gid.y * p.sw * NC;
    device const int* ix = ti + x * 4u;
    device const float* wx = tw + x * 4u;
    float r = wx[0] * row[(uint)ix[0] * NC + c];
    r += wx[1] * row[(uint)ix[1] * NC + c];
    r += wx[2] * row[(uint)ix[2] * NC + c];
    r += wx[3] * row[(uint)ix[3] * NC + c];
    dst[gid.y * p.W * NC + gid.x] = r;
}

// ブラー結果の「場」。direct = 1: フル解像度の画像をそのまま読む。
// direct = 0: data は横だけ拡大済みの W x sh 画像で、縦は y 方向の bicubic 表（ti, tw）で補間する
struct FieldRef {
    device const float* data;
    device const int* ti;    // y ごとに 4 つの行インデックス
    device const float* tw;  // 同じ並びの重み
    uint direct;
};

static inline float fe1(FieldRef f, uint W, uint x, uint y) {
    if (f.direct) return f.data[y * W + x];
    device const int* iy = f.ti + y * 4u;
    device const float* wy = f.tw + y * 4u;
    float acc = wy[0] * f.data[(uint)iy[0] * W + x];
    acc += wy[1] * f.data[(uint)iy[1] * W + x];
    acc += wy[2] * f.data[(uint)iy[2] * W + x];
    acc += wy[3] * f.data[(uint)iy[3] * W + x];
    return acc;
}

static inline float3 fe3(FieldRef f, uint W, uint x, uint y) {
    if (f.direct) {
        uint i = (y * W + x) * 3u;
        return float3(f.data[i], f.data[i + 1u], f.data[i + 2u]);
    }
    device const int* iy = f.ti + y * 4u;
    device const float* wy = f.tw + y * 4u;
    float3 acc = float3(0.0f);
    for (int j = 0; j < 4; ++j) {
        uint i = ((uint)iy[j] * W + x) * 3u;
        float3 v = float3(f.data[i], f.data[i + 1u], f.data[i + 2u]);
        acc = (j == 0) ? (wy[0] * v) : (acc + wy[j] * v);
    }
    return acc;
}

// ---------------------------------------------------------------- 平均集計

// 1 スレッドグループ = 256 スレッド x 各 32 画素。木構造和の部分和をグループごとに書く（ホストで double 合算）
constant uint kRedPer = 32u;
constant uint kRedGroup = 256u * 32u;

kernel void reduce_plain(
    device const float* src [[buffer(0)]],
    device float* partials [[buffer(1)]],
    constant P& p [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]]
) {
    threadgroup float sh[768];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    uint base = tg * kRedGroup + t;
    for (uint j = 0; j < kRedPer; ++j) {
        uint pix = base + j * 256u;
        if (pix < p.count) {
            s0 += src[pix * 3u];
            s1 += src[pix * 3u + 1u];
            s2 += src[pix * 3u + 2u];
        }
    }
    sh[t] = s0; sh[256u + t] = s1; sh[512u + t] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (t < s) {
            sh[t] += sh[t + s];
            sh[256u + t] += sh[256u + t + s];
            sh[512u + t] += sh[512u + t + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        partials[tg * 3u] = sh[0];
        partials[tg * 3u + 1u] = sh[256u];
        partials[tg * 3u + 2u] = sh[512u];
    }
}

// ---------------------------------------------------------------- グレア

// b_low = ((0 + w0 * g0) + w1 * g1) + w2 * g2 + 平均項（参照実装の累積順）
kernel void glare_combine(
    device const float* g0 [[buffer(0)]],
    device const float* g1 [[buffer(1)]],
    device const float* g2 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant P& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count * 3u) return;
    uint ch = gid % 3u;
    float gm = (ch == 0u) ? p.corr0 : ((ch == 1u) ? p.corr1 : p.corr2);
    float b = 0.0f + p.lw0 * g0[gid];
    b = b + p.lw1 * g1[gid];
    b = b + p.lw2 * g2[gid];
    out[gid] = b + gm;
}

// グレア場 B = max(b + corr, 0)（エネルギー補正の加算と負値クランプ）
static inline float glare_field(float b, float c) {
    return max(b + c, 0.0f);
}

// 奇関数拡張の双曲線。(|c|-K) < 0 では共役形で桁落ちを避ける
static inline float glare_remove_one(float c, float K, float alpha) {
    float a = fabs(c);
    float d = a - K;
    float root = sqrt(d * d + (4.0f * alpha) * K * a);
    float f;
    if (d >= 0.0f) {
        f = (d + root) * 0.5f;
    } else {
        f = ((2.0f * alpha) * K * a) / (root - d);
    }
    float sg = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    return sg * f;
}

kernel void glare_remove_f(
    device const float* rgb [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* s0 [[buffer(2)]],
    device const int* ti0 [[buffer(3)]],
    device const float* tw0 [[buffer(4)]],
    constant P& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    FieldRef f0 = {s0, ti0, tw0, p.direct0};
    float3 b = fe3(f0, p.W, gid % p.W, gid / p.W);
    uint i = gid * 3u;
    out[i] = glare_remove_one(rgb[i], p.k * glare_field(b.x, p.corr0), p.alpha);
    out[i + 1u] = glare_remove_one(rgb[i + 1u], p.k * glare_field(b.y, p.corr1), p.alpha);
    out[i + 2u] = glare_remove_one(rgb[i + 2u], p.k * glare_field(b.z, p.corr2), p.alpha);
}

kernel void glare_add_f(
    device const float* rgb [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* s0 [[buffer(2)]],
    device const int* ti0 [[buffer(3)]],
    device const float* tw0 [[buffer(4)]],
    constant P& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    FieldRef f0 = {s0, ti0, tw0, p.direct0};
    float3 b = fe3(f0, p.W, gid % p.W, gid / p.W);
    uint i = gid * 3u;
    out[i] = (1.0f - p.k) * rgb[i] + p.k * glare_field(b.x, p.corr0);
    out[i + 1u] = (1.0f - p.k) * rgb[i + 1u] + p.k * glare_field(b.y, p.corr1);
    out[i + 2u] = (1.0f - p.k) * rgb[i + 2u] + p.k * glare_field(b.z, p.corr2);
}

// ---------------------------------------------------------------- 描写

static inline float luma_log2_one(float r, float g, float b, float w0, float w1, float w2, float eps) {
    float y = r * w0 + g * w1 + b * w2;
    return precise::log2(max(y, eps));
}

kernel void luma_log2(
    device const float* rgb [[buffer(0)]],
    device float* L [[buffer(1)]],
    constant P& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    uint i = gid * 3u;
    L[gid] = luma_log2_one(rgb[i], rgb[i + 1u], rgb[i + 2u], p.lw0, p.lw1, p.lw2, p.eps);
}

// f0 = 細かいブラー g1、f1 = 中帯域ブラー g2（どちらも log2 輝度のブラー）。
// 重み w_s の log2 輝度は入力から同じ式で再計算する（L の平面を保持しない）
kernel void rendering_apply_f(
    device const float* rgb [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* s0 [[buffer(2)]],
    device const int* ti0 [[buffer(3)]],
    device const float* tw0 [[buffer(4)]],
    device const float* s1 [[buffer(5)]],
    device const int* ti1 [[buffer(6)]],
    device const float* tw1 [[buffer(7)]],
    constant P& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    FieldRef f0 = {s0, ti0, tw0, p.direct0};
    FieldRef f1 = {s1, ti1, tw1, p.direct1};
    uint x = gid % p.W;
    uint y = gid / p.W;
    uint i = gid * 3u;
    float r = rgb[i], g = rgb[i + 1u], b = rgb[i + 2u];
    float L = luma_log2_one(r, g, b, p.lw0, p.lw1, p.lw2, p.eps);
    float mid = fe1(f0, p.W, x, y) - fe1(f1, p.W, x, y);
    float mid_c = p.d * precise::tanh(mid / p.d);
    float w_s = smoothstep_np(p.fade0, p.fade_scale, L);
    float delta = p.gain * mid_c * w_s;
    float e = precise::exp2(delta);
    out[i] = r * e;
    out[i + 1u] = g * e;
    out[i + 2u] = b * e;
}

// io をその場で更新する。glow = wt0 * f0 + wt1 * f1（アップスケール後）+ 平均補正
kernel void glow_mix_f(
    device float* io [[buffer(0)]],
    device const float* s0 [[buffer(1)]],
    device const int* ti0 [[buffer(2)]],
    device const float* tw0 [[buffer(3)]],
    device const float* s1 [[buffer(4)]],
    device const int* ti1 [[buffer(5)]],
    device const float* tw1 [[buffer(6)]],
    constant P& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    FieldRef f0 = {s0, ti0, tw0, p.direct0};
    FieldRef f1 = {s1, ti1, tw1, p.direct1};
    uint x = gid % p.W;
    uint y = gid / p.W;
    float3 glow = p.wt0 * fe3(f0, p.W, x, y) + p.wt1 * fe3(f1, p.W, x, y);
    uint i = gid * 3u;
    for (uint ch = 0; ch < 3u; ++ch) {
        float corr = (ch == 0u) ? p.corr0 : ((ch == 1u) ? p.corr1 : p.corr2);
        float o = io[i + ch];
        float gv = glow[ch] + corr;
        // 補正で非負入力から負値を作らない（参照実装と同じ規則）
        if (o >= 0.0f) gv = max(gv, 0.0f);
        io[i + ch] = (1.0f - p.a) * o + p.a * gv;
    }
}

// ---------------------------------------------------------------- 濃度

kernel void density(
    device const float* rgb [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DensityParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    uint i = gid * 3u;
    float r = rgb[i], g = rgb[i + 1], b = rgb[i + 2];
    float Y = r * p.w0 + g * p.w1 + b * p.w2;
    float wt = 0.0f;
    if (Y > 0.0f && Y < 1.0f) {
        float t = precise::log2(max(Y, p.eps) / p.mid_grey);
        wt = smoothstep_np(p.low0, p.low_scale, t) * (1.0f - smoothstep_np(p.high0, p.high_scale, t));
    }
    if (!(wt > 0.0f)) {
        // 重み 0 の画素は入力をビット一致で返す
        out[i] = r; out[i + 1] = g; out[i + 2] = b;
        return;
    }
    float q0 = (r - Y) / Y;
    float q1 = (g - Y) / Y;
    float q2 = (b - Y) / Y;
    float s = p.d_scaled * wt;

    if (p.d_scaled > 0.0f) {
        // 色域の限界: 各チャンネルが 0 に達する s の最小値
        float sg = INFINITY;
        if (q0 < 0.0f) sg = min(sg, -1.0f / q0 - 1.0f);
        if (q1 < 0.0f) sg = min(sg, -1.0f / q1 - 1.0f);
        if (q2 < 0.0f) sg = min(sg, -1.0f / q2 - 1.0f);
        if (sg <= 0.0f) {
            s = 0.0f;
        } else if (isfinite(sg) && s > 0.0f) {
            s = sg * precise::tanh(s / sg);
        }
    }

    float sat = min(1.0f, sqrt((q0 * q0 + q1 * q1) + q2 * q2));
    float y_new = Y * (1.0f - p.beta * s * sat);
    float k = 1.0f + s;
    out[i] = y_new * (1.0f + k * q0);
    out[i + 1] = y_new * (1.0f + k * q1);
    out[i + 2] = y_new * (1.0f + k * q2);
}
)METAL";

struct KParams {
    uint32_t W = 0, H = 0, count = 0;
    uint32_t direct0 = 1, direct1 = 1;
    float wt0 = 0, wt1 = 0;
    float k = 0, alpha = 0, a = 0;
    float corr0 = 0, corr1 = 0, corr2 = 0;
    float gain = 0, d = 1, fade0 = 0, fade_scale = 1, eps = 0;
    float lw0 = 0, lw1 = 0, lw2 = 0;
};
struct ResParams { uint32_t in_w, out_w, out_h; };
struct GaussParams { uint32_t w, h, r; };
struct CubicHParams { uint32_t sw, W, sh; };
struct DensityParams {
    uint32_t count;
    float w0, w1, w2;
    float d_scaled;
    float smax_unused;
    float beta;
    float mid_grey;
    float eps;
    float low0;
    float low_scale;
    float high0;
    float high_scale;
};

struct MetalState {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    // チャンネル数（1 / 3）ごとに特殊化したパイプライン（function constant NC）。添字 0: nc = 1, 1: nc = 3
    id<MTLComputePipelineState> resample_h[2], resample_v[2], gauss_h[2], gauss_v[2], cubic_h[2];
    id<MTLComputePipelineState> reduce_plain;
    id<MTLComputePipelineState> glare_combine, glare_remove_f, glare_add_f;
    id<MTLComputePipelineState> luma_log2, rendering_apply_f, glow_mix_f;
    id<MTLComputePipelineState> density;
    id<MTLBuffer> dummy;
};

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name, int nc = 0) {
    NSError* error = nil;
    id<MTLFunction> function = nil;
    if (nc > 0) {
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        uint32_t v = static_cast<uint32_t>(nc);
        [values setConstantValue:&v type:MTLDataTypeUInt atIndex:0];
        function = [library newFunctionWithName:name constantValues:values error:&error];
    } else {
        function = [library newFunctionWithName:name];
    }
    if (!function) {
        throw std::runtime_error("Metal function not found");
    }
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
        std::string message = error ? [[error localizedDescription] UTF8String] : "unknown Metal pipeline error";
        throw std::runtime_error(message);
    }
    return pipeline;
}

MetalState& metal_state() {
    static MetalState state{};
    static std::once_flag once;
    static std::string init_error;

    std::call_once(once, []() {
        @autoreleasepool {
            state.device = MTLCreateSystemDefaultDevice();
            if (!state.device) {
                init_error = "Metal device is unavailable";
                return;
            }
            NSError* error = nil;
            NSString* source = [NSString stringWithUTF8String:kMetalSource];
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.fastMathEnabled = NO;  // E10: fast-math 禁止
            state.library = [state.device newLibraryWithSource:source options:options error:&error];
            if (!state.library) {
                init_error = error ? [[error localizedDescription] UTF8String] : "unknown Metal library error";
                return;
            }
            state.queue = [state.device newCommandQueue];
            if (!state.queue) {
                init_error = "Metal command queue is unavailable";
                return;
            }
            state.dummy = [state.device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            try {
#define MK(name) state.name = make_pipeline(state.device, state.library, @#name)
#define MKNC(name) state.name[0] = make_pipeline(state.device, state.library, @#name, 1); \
                   state.name[1] = make_pipeline(state.device, state.library, @#name, 3)
                MKNC(resample_h); MKNC(resample_v); MKNC(gauss_h); MKNC(gauss_v); MKNC(cubic_h);
                MK(reduce_plain);
                MK(glare_combine); MK(glare_remove_f); MK(glare_add_f);
                MK(luma_log2); MK(rendering_apply_f); MK(glow_mix_f);
                MK(density);
#undef MK
#undef MKNC
            } catch (const std::exception& exc) {
                init_error = exc.what();
            }
        }
    });
    if (!init_error.empty()) {
        throw std::runtime_error(init_error);
    }
    return state;
}

bool metal_available() {
    try {
        metal_state();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

struct Buf {
    id<MTLBuffer> b = nil;
    NSUInteger off = 0;
};

// ---------------------------------------------------------------- 作業バッファのプール
// 40MP の平面を毎回確保するとページフォルトが重いので、確保済みのバッファを使い回す。
struct PoolEntry {
    id<MTLBuffer> buf;
    size_t size;
    bool busy;
};
std::vector<PoolEntry>& pool() {
    static std::vector<PoolEntry> p;
    return p;
}
std::mutex& op_mutex() {
    static std::mutex m;
    return m;
}

Buf pool_acquire(size_t bytes) {
    bytes = std::max<size_t>(bytes, 16);
    PoolEntry* best = nullptr;
    for (auto& e : pool()) {
        if (!e.busy && e.size >= bytes && (!best || e.size < best->size)) {
            best = &e;
        }
    }
    if (!best) {
        id<MTLBuffer> b = [metal_state().device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) {
            throw std::runtime_error("failed to allocate Metal scratch buffer");
        }
        pool().push_back({b, bytes, false});
        best = &pool().back();
    }
    best->busy = true;
    return Buf{best->buf, 0};
}

void pool_release_all() {
    for (auto& e : pool()) {
        e.busy = false;
    }
}

void pool_trim() {
    auto& p = pool();
    p.erase(std::remove_if(p.begin(), p.end(), [](const PoolEntry& e) { return !e.busy; }), p.end());
}

// ---------------------------------------------------------------- コマンド発行

struct Job {
    MetalState& st;
    id<MTLCommandBuffer> cb = nil;
    std::vector<id<MTLBuffer>> keep;  // 完了まで保持する小さな表バッファ

    Job() : st(metal_state()) { begin(); }

    void begin() { cb = [st.queue commandBuffer]; }

    id<MTLBuffer> table(const void* data, size_t bytes) {
        id<MTLBuffer> b = [st.device newBufferWithBytes:data length:std::max<size_t>(bytes, 16)
                                                options:MTLResourceStorageModeShared];
        if (!b) {
            throw std::runtime_error("failed to allocate Metal table buffer");
        }
        keep.push_back(b);
        return b;
    }

    // 1 次元グリッド（threads 個）または threadgroup 数指定（groups > 0、256 スレッド / グループ）
    template <typename T>
    void dispatch(id<MTLComputePipelineState> pso, const std::vector<Buf>& bufs, const T& params,
                  size_t threads, size_t groups = 0) {
        if (threads == 0 && groups == 0) {
            return;
        }
        if (threads > 0xFFFFFFFFull) {
            throw std::runtime_error("image is too large for the Metal backend");
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        NSUInteger idx = 0;
        for (const Buf& b : bufs) {
            [enc setBuffer:b.b offset:b.off atIndex:idx++];
        }
        [enc setBytes:&params length:sizeof(T) atIndex:idx];
        if (groups > 0) {
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            NSUInteger tpg = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc endEncoding];
    }

    // 2 次元グリッド（gx x gy）
    template <typename T>
    void dispatch2d(id<MTLComputePipelineState> pso, const std::vector<Buf>& bufs, const T& params,
                    size_t gx, size_t gy) {
        if (gx == 0 || gy == 0) {
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        NSUInteger idx = 0;
        for (const Buf& b : bufs) {
            [enc setBuffer:b.b offset:b.off atIndex:idx++];
        }
        [enc setBytes:&params length:sizeof(T) atIndex:idx];
        [enc dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
    }

    // 発行済みのコマンドを実行して完了を待ち、次のコマンドバッファを開く
    void flush() {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("Metal command buffer failed");
        }
        begin();
    }
};

// ---------------------------------------------------------------- 重み表（OpenCV と同じ式）

struct AreaTab {
    std::vector<int> taps;     // (start, count, woff) x out_n
    std::vector<float> wts;
};

// cv::computeResizeAreaTab（1 軸分）
AreaTab area_tab(int in_n, int out_n) {
    AreaTab t;
    t.taps.reserve(out_n * 3);
    double scale = static_cast<double>(in_n) / out_n;
    for (int dx = 0; dx < out_n; ++dx) {
        double fsx1 = dx * scale;
        double fsx2 = fsx1 + scale;
        double cell = std::min(scale, in_n - fsx1);
        int sx1 = static_cast<int>(std::ceil(fsx1));
        int sx2 = static_cast<int>(std::floor(fsx2));
        sx2 = std::min(sx2, in_n - 1);
        sx1 = std::min(sx1, sx2);
        int first = static_cast<int>(t.wts.size());
        int start = -1;
        int count = 0;
        auto push = [&](int si, float w) {
            if (start < 0) {
                start = si;
            }
            t.wts.push_back(w);
            ++count;
        };
        if (sx1 - fsx1 > 1e-3) {
            push(sx1 - 1, static_cast<float>((sx1 - fsx1) / cell));
        }
        for (int sx = sx1; sx < sx2; ++sx) {
            push(sx, static_cast<float>(1.0 / cell));
        }
        if (fsx2 - sx2 > 1e-3) {
            push(sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell));
        }
        t.taps.push_back(std::max(start, 0));
        t.taps.push_back(count);
        t.taps.push_back(first);
    }
    return t;
}

// INTER_CUBIC（A = -0.75）。1 軸分の (index x 4, weight x 4)。端は複製
struct CubicTab {
    std::vector<int> idx;
    std::vector<float> wts;
};

CubicTab cubic_tab(int in_n, int out_n) {
    CubicTab t;
    t.idx.reserve(out_n * 4);
    t.wts.reserve(out_n * 4);
    double scale = static_cast<double>(in_n) / out_n;
    const float A = -0.75f;
    for (int d = 0; d < out_n; ++d) {
        float fx = static_cast<float>((d + 0.5) * scale - 0.5);
        int sx = static_cast<int>(std::floor(fx));
        fx -= sx;
        float c[4];
        c[0] = ((A * (fx + 1) - 5 * A) * (fx + 1) + 8 * A) * (fx + 1) - 4 * A;
        c[1] = ((A + 2) * fx - (A + 3)) * fx * fx + 1;
        c[2] = ((A + 2) * (1 - fx) - (A + 3)) * (1 - fx) * (1 - fx) + 1;
        c[3] = 1.f - c[0] - c[1] - c[2];
        for (int k = 0; k < 4; ++k) {
            t.idx.push_back(std::min(std::max(sx - 1 + k, 0), in_n - 1));
            t.wts.push_back(c[k]);
        }
    }
    return t;
}

// 各入力画素が拡大後の軸で受ける重みの総和（拡大後の平均を縮小画像から厳密に求めるために使う）
std::vector<double> cubic_column_weight(const CubicTab& t, int in_n) {
    std::vector<double> c(in_n, 0.0);
    for (size_t i = 0; i < t.idx.size(); ++i) {
        c[t.idx[i]] += static_cast<double>(t.wts[i]);
    }
    return c;
}

// ---------------------------------------------------------------- ブラー

struct BlurPlan {
    int mode = 0;  // 0: 恒等 / 1: 直接 / 2: 縮小 -> ガウシアン -> bicubic 拡大
    int sw = 0, sh = 0;
    std::vector<float> kernel;
};

BlurPlan parse_plan(const py::handle& h) {
    py::tuple t = py::reinterpret_borrow<py::tuple>(h);
    if (t.size() != 4) {
        throw std::invalid_argument("blur plan must be (mode, sw, sh, kernel)");
    }
    BlurPlan p;
    p.mode = t[0].cast<int>();
    p.sw = t[1].cast<int>();
    p.sh = t[2].cast<int>();
    FloatArray k = t[3].cast<FloatArray>();
    py::buffer_info kb = k.request();
    p.kernel.assign(static_cast<const float*>(kb.ptr), static_cast<const float*>(kb.ptr) + kb.size);
    if (p.mode != 0 && (p.kernel.empty() || p.kernel.size() % 2 == 0)) {
        throw std::invalid_argument("blur kernel must have an odd size");
    }
    if (p.mode != 0 && (p.sw < 1 || p.sh < 1)) {
        throw std::invalid_argument("invalid blur plan size");
    }
    return p;
}

// ブラー結果の「場」
struct Field {
    Buf data;                    // direct: フル解像度の画像 / それ以外: 横だけ拡大済みの W x sh 画像
    id<MTLBuffer> ti = nil;      // 縦方向の bicubic 表（y ごとに 4 つ）
    id<MTLBuffer> tw = nil;
    uint32_t direct = 1;
    // 平均の厳密計算用（direct でない場合）: 縮小画像と、各行・各列が拡大後に受ける重みの総和
    Buf small;
    uint32_t sw = 0, sh = 0, nc = 0;
    std::vector<double> col_w, row_w;
};

void gauss_pair(Job& job, Buf src, Buf tmp, Buf dst, uint32_t w, uint32_t h, uint32_t nc, const std::vector<float>& kernel) {
    id<MTLBuffer> kb = job.table(kernel.data(), kernel.size() * sizeof(float));
    GaussParams gp{w, h, static_cast<uint32_t>((kernel.size() - 1) / 2)};
    int i = nc == 1 ? 0 : 1;
    job.dispatch2d(job.st.gauss_h[i], {src, tmp, Buf{kb, 0}}, gp, static_cast<size_t>(w) * nc, h);
    job.dispatch2d(job.st.gauss_v[i], {tmp, dst, Buf{kb, 0}}, gp, static_cast<size_t>(w) * nc, h);
}

// in（W x H x nc）を縦横に INTER_AREA で sw x sh へ縮小して out へ書く（縦を先に縮める）
void area_resize(Job& job, Buf in, Buf out, uint32_t W, uint32_t H, uint32_t sw, uint32_t sh, uint32_t nc) {
    AreaTab ah = area_tab(W, sw);
    AreaTab av = area_tab(H, sh);
    int i = nc == 1 ? 0 : 1;
    Buf mid = pool_acquire(static_cast<size_t>(W) * sh * nc * sizeof(float));
    ResParams rv{W, W, sh};
    job.dispatch2d(job.st.resample_v[i],
                   {in, mid, Buf{job.table(av.taps.data(), av.taps.size() * 4), 0},
                    Buf{job.table(av.wts.data(), av.wts.size() * 4), 0}},
                   rv, static_cast<size_t>(W) * nc, sh);
    ResParams rh{W, sw, sh};
    job.dispatch2d(job.st.resample_h[i],
                   {mid, out, Buf{job.table(ah.taps.data(), ah.taps.size() * 4), 0},
                    Buf{job.table(ah.wts.data(), ah.wts.size() * 4), 0}},
                   rh, static_cast<size_t>(sw) * nc, sh);
}

// small（sw x sh x nc、ブラー済み）を W x H へ bicubic 拡大する場にする。横は GPU で展開し、縦は参照時に補間する
Field cubic_field(Job& job, Buf small, uint32_t sw, uint32_t sh, uint32_t W, uint32_t H, uint32_t nc) {
    Field f;
    CubicTab tx = cubic_tab(sw, W);
    CubicTab ty = cubic_tab(sh, H);
    Buf data = pool_acquire(static_cast<size_t>(W) * sh * nc * sizeof(float));
    CubicHParams cp{sw, W, sh};
    job.dispatch2d(job.st.cubic_h[nc == 1 ? 0 : 1],
                   {small, data, Buf{job.table(tx.idx.data(), tx.idx.size() * 4), 0},
                    Buf{job.table(tx.wts.data(), tx.wts.size() * 4), 0}},
                   cp, static_cast<size_t>(W) * nc, sh);
    f.data = data;
    f.ti = job.table(ty.idx.data(), ty.idx.size() * 4);
    f.tw = job.table(ty.wts.data(), ty.wts.size() * 4);
    f.direct = 0;
    f.small = small;
    f.sw = sw;
    f.sh = sh;
    f.nc = nc;
    f.col_w = cubic_column_weight(tx, sw);
    f.row_w = cubic_column_weight(ty, sh);
    return f;
}

// in（W x H x nc）を plan でぼかした場を作る。inplace_ok のとき mode 1 の結果を in に書く（in が以後不要なとき）
Field blur_field(Job& job, Buf in, uint32_t W, uint32_t H, uint32_t nc, const BlurPlan& pl, bool inplace_ok) {
    Field f;
    f.nc = nc;
    if (pl.mode == 0) {
        f.data = in;
        return f;
    }
    size_t plane = static_cast<size_t>(W) * H * nc * sizeof(float);
    if (pl.mode == 1) {
        Buf tmp = pool_acquire(plane);
        Buf dst = inplace_ok ? in : pool_acquire(plane);
        gauss_pair(job, in, tmp, dst, W, H, nc, pl.kernel);
        f.data = dst;
        return f;
    }
    uint32_t sw = pl.sw, sh = pl.sh;
    Buf a = pool_acquire(static_cast<size_t>(sw) * sh * nc * sizeof(float));
    Buf b = pool_acquire(static_cast<size_t>(sw) * sh * nc * sizeof(float));
    area_resize(job, in, a, W, H, sw, sh, nc);
    gauss_pair(job, a, b, a, sw, sh, nc, pl.kernel);
    return cubic_field(job, a, sw, sh, W, H, nc);
}

// 場を表す 3 つのバッファ（direct のときも有効なダミーを渡す）
std::vector<Buf> field_bufs(const Field& f, MetalState& st) {
    return {f.data, Buf{f.ti ? f.ti : st.dummy, 0}, Buf{f.tw ? f.tw : st.dummy, 0}};
}

// ---------------------------------------------------------------- 平均

size_t red_groups(size_t count) {
    return (count + 8191) / 8192;
}

// partials（groups x 3）を double で合算して平均にする
void sum_partials(id<MTLBuffer> partials, size_t groups, size_t count, double out[3]) {
    const float* p = static_cast<const float*>([partials contents]);
    double s[3] = {0, 0, 0};
    for (size_t g = 0; g < groups; ++g) {
        s[0] += p[g * 3];
        s[1] += p[g * 3 + 1];
        s[2] += p[g * 3 + 2];
    }
    for (int c = 0; c < 3; ++c) {
        out[c] = s[c] / static_cast<double>(count);
    }
}

id<MTLBuffer> partial_buffer(MetalState& st, size_t groups) {
    id<MTLBuffer> b = [st.device newBufferWithLength:std::max<size_t>(groups * 3 * sizeof(float), 16)
                                             options:MTLResourceStorageModeShared];
    if (!b) {
        throw std::runtime_error("failed to allocate Metal partial buffer");
    }
    return b;
}

// 3 チャンネルの場の平均。縮小画像 x 軸ごとの重みから double で求める（拡大画像を走査しない）。
// direct の場は GPU の部分和を使うので、flush 前に queue_field_mean で発行しておく
struct FieldMean {
    id<MTLBuffer> partials = nil;
    size_t groups = 0;
    size_t count = 0;
};

FieldMean queue_field_mean(Job& job, const Field& f, uint32_t W, uint32_t H) {
    FieldMean m;
    if (f.direct) {
        m.count = static_cast<size_t>(W) * H;
        m.groups = red_groups(m.count);
        m.partials = partial_buffer(job.st, m.groups);
        KParams k;
        k.count = static_cast<uint32_t>(m.count);
        job.dispatch(job.st.reduce_plain, {f.data, Buf{m.partials, 0}}, k, 0, m.groups);
    }
    return m;
}

void field_mean(const Field& f, const FieldMean& m, uint32_t W, uint32_t H, double out[3]) {
    if (f.direct) {
        sum_partials(m.partials, m.groups, m.count, out);
        return;
    }
    const float* s = reinterpret_cast<const float*>([f.small.b contents]) + f.small.off / sizeof(float);
    double acc[3] = {0, 0, 0};
    for (uint32_t j = 0; j < f.sh; ++j) {
        double r[3] = {0, 0, 0};
        for (uint32_t i = 0; i < f.sw; ++i) {
            const float* q = s + (static_cast<size_t>(j) * f.sw + i) * 3;
            double cw = f.col_w[i];
            r[0] += q[0] * cw;
            r[1] += q[1] * cw;
            r[2] += q[2] * cw;
        }
        for (int c = 0; c < 3; ++c) {
            acc[c] += r[c] * f.row_w[j];
        }
    }
    double n = static_cast<double>(W) * H;
    for (int c = 0; c < 3; ++c) {
        out[c] = acc[c] / n;
    }
}

// ---------------------------------------------------------------- 入出力

void require_rgb(const py::buffer_info& b, const char* name) {
    if (b.ndim != 3 || b.shape[2] != 3 || b.shape[0] < 1 || b.shape[1] < 1) {
        throw std::invalid_argument(std::string(name) + " must have shape (H, W, 3)");
    }
}

// ---------------------------------------------------------------- グレア

py::array_t<float> glare(
    FloatArray rgb, bool remove, float k, float alpha, bool downscale, int lw, int lh,
    py::list kernels, FloatArray weights, double global_weight
) {
    py::buffer_info in = rgb.request();
    require_rgb(in, "rgb");
    if (kernels.size() != 3) {
        throw std::invalid_argument("kernels must have 3 entries");
    }
    std::vector<std::vector<float>> ks;
    for (auto item : kernels) {
        FloatArray a = item.cast<FloatArray>();
        py::buffer_info ab = a.request();
        if (ab.size < 1 || ab.size % 2 == 0) {
            throw std::invalid_argument("blur kernel must have an odd size");
        }
        ks.emplace_back(static_cast<const float*>(ab.ptr), static_cast<const float*>(ab.ptr) + ab.size);
    }
    py::buffer_info wb = weights.request();
    if (wb.size != 3) {
        throw std::invalid_argument("weights must have 3 elements");
    }
    float lwts[3];
    std::memcpy(lwts, wb.ptr, sizeof(lwts));

    uint32_t H = static_cast<uint32_t>(in.shape[0]), W = static_cast<uint32_t>(in.shape[1]);
    size_t count = static_cast<size_t>(H) * W;
    size_t bytes = count * 3 * sizeof(float);
    if (!downscale) {
        lw = static_cast<int>(W);
        lh = static_cast<int>(H);
    }
    py::array_t<float> result({in.shape[0], in.shape[1], in.shape[2]});
    py::buffer_info out = result.request();
    const void* in_ptr = in.ptr;
    void* out_ptr = out.ptr;

    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(op_mutex());
        MetalState& st = metal_state();
        @autoreleasepool {
            try {
                Job job;
                BufferBinding bin = make_buffer_for_input(st.device, in_ptr, bytes);
                BufferBinding bout = make_buffer_for_output(st.device, out_ptr, bytes);
                if (!bin.buffer || !bout.buffer) {
                    throw std::runtime_error("failed to allocate Metal buffer");
                }
                Buf rgb_b{bin.buffer, bin.offset};
                Buf out_b{bout.buffer, bout.offset};

                // 1. 低解像度へ縮小（INTER_AREA）し、平均を集計
                Buf low = rgb_b;
                size_t lcount = static_cast<size_t>(lw) * lh;
                if (downscale) {
                    low = pool_acquire(lcount * 3 * sizeof(float));
                    area_resize(job, rgb_b, low, W, H, lw, lh, 3);
                }
                size_t g_rgb = red_groups(count), g_low = red_groups(lcount);
                id<MTLBuffer> p_rgb = partial_buffer(st, g_rgb);
                id<MTLBuffer> p_low = partial_buffer(st, g_low);
                KParams kc;
                kc.count = static_cast<uint32_t>(count);
                job.dispatch(st.reduce_plain, {rgb_b, Buf{p_rgb, 0}}, kc, 0, g_rgb);
                KParams kl;
                kl.count = static_cast<uint32_t>(lcount);
                job.dispatch(st.reduce_plain, {low, Buf{p_low, 0}}, kl, 0, g_low);

                // 2. 3 つのガウシアン（低解像度）
                Buf g[3];
                Buf tmpg = pool_acquire(lcount * 3 * sizeof(float));
                for (int i = 0; i < 3; ++i) {
                    g[i] = pool_acquire(lcount * 3 * sizeof(float));
                    gauss_pair(job, low, tmpg, g[i], lw, lh, 3, ks[i]);
                }
                job.flush();
                double mean_rgb[3], mean_low[3];
                sum_partials(p_rgb, g_rgb, count, mean_rgb);
                sum_partials(p_low, g_low, lcount, mean_low);

                // 3. 重み付き和 + 平均項 -> b_low、bicubic 拡大した場とその平均
                Buf blow = pool_acquire(lcount * 3 * sizeof(float));
                KParams kb;
                kb.count = static_cast<uint32_t>(lcount);
                kb.lw0 = lwts[0]; kb.lw1 = lwts[1]; kb.lw2 = lwts[2];
                kb.corr0 = static_cast<float>(global_weight * mean_low[0]);
                kb.corr1 = static_cast<float>(global_weight * mean_low[1]);
                kb.corr2 = static_cast<float>(global_weight * mean_low[2]);
                job.dispatch(st.glare_combine, {g[0], g[1], g[2], blow}, kb, lcount * 3);

                Field field;
                if (downscale) {
                    field = cubic_field(job, blow, lw, lh, W, H, 3);
                } else {
                    field.data = blow;
                    field.nc = 3;
                }
                FieldMean fm = queue_field_mean(job, field, W, H);
                job.flush();
                double mean_b[3];
                field_mean(field, fm, W, H, mean_b);

                // 4. 適用（B = max(b + corr, 0) は融合）
                KParams kf;
                kf.W = W; kf.H = H; kf.count = static_cast<uint32_t>(count);
                kf.direct0 = field.direct;
                kf.k = k;
                kf.alpha = alpha;
                kf.corr0 = static_cast<float>(mean_rgb[0] - mean_b[0]);
                kf.corr1 = static_cast<float>(mean_rgb[1] - mean_b[1]);
                kf.corr2 = static_cast<float>(mean_rgb[2] - mean_b[2]);
                std::vector<Buf> ab = {rgb_b, out_b};
                for (const Buf& b : field_bufs(field, st)) {
                    ab.push_back(b);
                }
                job.dispatch(remove ? st.glare_remove_f : st.glare_add_f, ab, kf, count);
                job.flush();
                finish_output_binding(bout, out_ptr, bytes);
            } catch (...) {
                pool_release_all();
                throw;
            }
            pool_release_all();
        }
    }
    return result;
}

// ---------------------------------------------------------------- 描写（+ グロー）

py::array_t<float> rendering(
    FloatArray rgb, FloatArray luma_w, float eps, py::tuple fine_plan, py::tuple mid_plan,
    float gain_signed, float D, double fade0, double fade1,
    float glow_a, py::object glow_plans, py::object glow_weights
) {
    py::buffer_info in = rgb.request();
    require_rgb(in, "rgb");
    py::buffer_info lw = luma_w.request();
    if (lw.size != 3) {
        throw std::invalid_argument("luma_w must have 3 elements");
    }
    float w3[3];
    std::memcpy(w3, lw.ptr, sizeof(w3));
    BlurPlan fine = parse_plan(fine_plan);
    BlurPlan mid = parse_plan(mid_plan);
    std::vector<BlurPlan> glow;
    float gwts[2] = {0, 0};
    if (!glow_plans.is_none()) {
        py::sequence seq = glow_plans.cast<py::sequence>();
        if (seq.size() != 2) {
            throw std::invalid_argument("glow plans must have 2 entries");
        }
        for (auto item : seq) {
            glow.push_back(parse_plan(item));
        }
        py::sequence ws = glow_weights.cast<py::sequence>();
        gwts[0] = ws[0].cast<float>();
        gwts[1] = ws[1].cast<float>();
    }

    uint32_t H = static_cast<uint32_t>(in.shape[0]), W = static_cast<uint32_t>(in.shape[1]);
    size_t count = static_cast<size_t>(H) * W;
    size_t bytes = count * 3 * sizeof(float);
    py::array_t<float> result({in.shape[0], in.shape[1], in.shape[2]});
    py::buffer_info out = result.request();
    const void* in_ptr = in.ptr;
    void* out_ptr = out.ptr;

    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(op_mutex());
        MetalState& st = metal_state();
        @autoreleasepool {
            try {
                Job job;
                BufferBinding bin = make_buffer_for_input(st.device, in_ptr, bytes);
                BufferBinding bout = make_buffer_for_output(st.device, out_ptr, bytes);
                if (!bin.buffer || !bout.buffer) {
                    throw std::runtime_error("failed to allocate Metal buffer");
                }
                Buf rgb_b{bin.buffer, bin.offset};
                Buf out_b{bout.buffer, bout.offset};

                // log2 輝度 L -> 細かい / 中帯域のブラー場（L を最後に読むブラーだけが L を上書きしてよい）
                Buf L = pool_acquire(count * sizeof(float));
                KParams kl;
                kl.count = static_cast<uint32_t>(count);
                kl.lw0 = w3[0]; kl.lw1 = w3[1]; kl.lw2 = w3[2];
                kl.eps = eps;
                job.dispatch(st.luma_log2, {rgb_b, L}, kl, count);
                Field f_mid = blur_field(job, L, W, H, 1, mid, false);
                // 中帯域が恒等（L をそのまま読む）のときは L を上書きしない
                Field f_fine = blur_field(job, L, W, H, 1, fine, mid.mode != 0);

                KParams kr;
                kr.W = W; kr.H = H; kr.count = static_cast<uint32_t>(count);
                kr.gain = gain_signed;
                kr.d = D;
                kr.fade0 = static_cast<float>(fade0);
                kr.fade_scale = static_cast<float>(fade1 - fade0);
                kr.lw0 = w3[0]; kr.lw1 = w3[1]; kr.lw2 = w3[2];
                kr.eps = eps;
                kr.direct0 = f_fine.direct;
                kr.direct1 = f_mid.direct;
                std::vector<Buf> rb = {rgb_b, out_b};
                for (const Buf& b : field_bufs(f_fine, st)) rb.push_back(b);
                for (const Buf& b : field_bufs(f_mid, st)) rb.push_back(b);
                job.dispatch(st.rendering_apply_f, rb, kr, count);

                if (!glow.empty()) {
                    // グロー: 2 回のブラー、エネルギー保存の平均補正（float64 の平均が一致するよう加算）
                    Field g0 = blur_field(job, out_b, W, H, 3, glow[0], false);
                    Field g1 = blur_field(job, out_b, W, H, 3, glow[1], false);
                    size_t groups = red_groups(count);
                    id<MTLBuffer> p_out = partial_buffer(st, groups);
                    KParams kg;
                    kg.W = W; kg.H = H; kg.count = static_cast<uint32_t>(count);
                    kg.wt0 = gwts[0]; kg.wt1 = gwts[1];
                    kg.direct0 = g0.direct;
                    kg.direct1 = g1.direct;
                    job.dispatch(st.reduce_plain, {out_b, Buf{p_out, 0}}, kg, 0, groups);
                    FieldMean fm0 = queue_field_mean(job, g0, W, H);
                    FieldMean fm1 = queue_field_mean(job, g1, W, H);
                    job.flush();
                    double m_out[3], m0[3], m1[3];
                    sum_partials(p_out, groups, count, m_out);
                    field_mean(g0, fm0, W, H, m0);
                    field_mean(g1, fm1, W, H, m1);
                    kg.a = glow_a;
                    // glow の平均 = wt0 * mean(f0) + wt1 * mean(f1)（拡大後の重み付き和の平均）
                    kg.corr0 = static_cast<float>(m_out[0] - (gwts[0] * m0[0] + gwts[1] * m1[0]));
                    kg.corr1 = static_cast<float>(m_out[1] - (gwts[0] * m0[1] + gwts[1] * m1[1]));
                    kg.corr2 = static_cast<float>(m_out[2] - (gwts[0] * m0[2] + gwts[1] * m1[2]));
                    std::vector<Buf> mb = {out_b};
                    for (const Buf& b : field_bufs(g0, st)) mb.push_back(b);
                    for (const Buf& b : field_bufs(g1, st)) mb.push_back(b);
                    job.dispatch(st.glow_mix_f, mb, kg, count);
                }
                job.flush();
                finish_output_binding(bout, out_ptr, bytes);
            } catch (...) {
                pool_release_all();
                throw;
            }
            pool_release_all();
        }
    }
    return result;
}

// ---------------------------------------------------------------- 濃度

py::array_t<float> density(
    FloatArray rgb, py::array_t<float, py::array::c_style | py::array::forcecast> luma_w,
    float d_scaled, float smax, float beta, float mid_grey,
    double low0, double low1, double high0, double high1, float eps
) {
    py::buffer_info in = rgb.request();
    py::buffer_info lw = luma_w.request();
    require_rgb(in, "rgb");
    if (lw.ndim != 1 || lw.shape[0] != 3) {
        throw std::invalid_argument("luma_w must have 3 elements");
    }
    const float* w = static_cast<const float*>(lw.ptr);
    py::array_t<float> result({in.shape[0], in.shape[1], in.shape[2]});
    py::buffer_info out = result.request();
    size_t count = static_cast<size_t>(in.shape[0]) * in.shape[1];
    size_t bytes = count * 3 * sizeof(float);
    DensityParams p{};
    p.count = static_cast<uint32_t>(count);
    p.w0 = w[0]; p.w1 = w[1]; p.w2 = w[2];
    p.d_scaled = d_scaled;
    p.smax_unused = smax;
    p.beta = beta;
    p.mid_grey = mid_grey;
    p.eps = eps;
    p.low0 = static_cast<float>(low0);
    p.low_scale = static_cast<float>(low1 - low0);
    p.high0 = static_cast<float>(high0);
    p.high_scale = static_cast<float>(high1 - high0);
    const void* in_ptr = in.ptr;
    void* out_ptr = out.ptr;
    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(op_mutex());
        MetalState& st = metal_state();
        @autoreleasepool {
            Job job;
            BufferBinding bin = make_buffer_for_input(st.device, in_ptr, bytes);
            BufferBinding bout = make_buffer_for_output(st.device, out_ptr, bytes);
            if (!bin.buffer || !bout.buffer) {
                throw std::runtime_error("failed to allocate Metal buffer");
            }
            job.dispatch(st.density, {Buf{bin.buffer, bin.offset}, Buf{bout.buffer, bout.offset}}, p, count);
            job.flush();
            finish_output_binding(bout, out_ptr, bytes);
        }
    }
    return result;
}

void release_scratch() {
    std::lock_guard<std::mutex> lock(op_mutex());
    pool_trim();
}

}  // namespace

PYBIND11_MODULE(_lens_character_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("glare", &glare, py::arg("rgb"), py::arg("remove"), py::arg("k"), py::arg("alpha"),
          py::arg("downscale"), py::arg("lw"), py::arg("lh"), py::arg("kernels"), py::arg("weights"),
          py::arg("global_weight"));
    m.def("rendering", &rendering, py::arg("rgb"), py::arg("luma_w"), py::arg("eps"), py::arg("fine_plan"),
          py::arg("mid_plan"), py::arg("gain_signed"), py::arg("D"), py::arg("fade0"), py::arg("fade1"),
          py::arg("glow_a") = 0.0f, py::arg("glow_plans") = py::none(), py::arg("glow_weights") = py::none());
    m.def("density", &density, py::arg("rgb"), py::arg("luma_w"), py::arg("d_scaled"), py::arg("smax"),
          py::arg("beta"), py::arg("mid_grey"), py::arg("low0"), py::arg("low1"),
          py::arg("high0"), py::arg("high1"), py::arg("eps"));
    m.def("release_scratch", &release_scratch);
}
