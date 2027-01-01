// 筋の保護（cores/bokeh_refine/protect.py）の方位ごとの畳み込みを、各画素でその画素の方位の核だけ直接計算する。
// Python 版は 24 方位それぞれで切り出し全体を cv2.filter2D で畳み込み、ang==i の画素だけ使う。
// ここでは dst(y,x) = Σ K[ang(y,x)](i,j) · src(y+i-a, x+j-a)（filter2D と同じ相関、核の中心が基準、BORDER_REPLICATE）。
// 和は double（行ごとに 4 本の部分和）。filter2D とは足す順が違う（基準 2：相対 1e-6＋判定一致。4 枚の照合ではビット一致）。
// src2 を渡すと同じ核で 2 枚を一度に畳み込む（投票の分子と分母）。
#include <algorithm>
#include <cstddef>

static inline void row2(const float *kr, const float *r1, const float *r2, int ks, double &s1, double &s2) {
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0; int j = 0;
    for (; j + 4 <= ks; j += 4) {
        a0 += (double)kr[j] * r1[j]; a1 += (double)kr[j + 1] * r1[j + 1]; a2 += (double)kr[j + 2] * r1[j + 2]; a3 += (double)kr[j + 3] * r1[j + 3];
        if (r2) { b0 += (double)kr[j] * r2[j]; b1 += (double)kr[j + 1] * r2[j + 1]; b2 += (double)kr[j + 2] * r2[j + 2]; b3 += (double)kr[j + 3] * r2[j + 3]; }
    }
    for (; j < ks; ++j) { a0 += (double)kr[j] * r1[j]; if (r2) b0 += (double)kr[j] * r2[j]; }
    s1 += (a0 + a1) + (a2 + a3); s2 += (b0 + b1) + (b2 + b3);
}

extern "C" void br_dirconv(const float *src, const float *src2, int H, int W, const short *ang, const float *K, int ks, float *dst, float *dst2) {
    const int a = ks / 2; const size_t kk = (size_t)ks * ks;
    float t1[512], t2[512];                                       // 左右の端の行（BORDER_REPLICATE で広げた値）。ks ≤ 512
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float *k = K + (size_t)ang[(size_t)y * W + x] * kk; double s1 = 0, s2 = 0;
            const bool inx = x - a >= 0 && x + a < W;
            for (int i = 0; i < ks; ++i) {
                const size_t ro = (size_t)std::clamp(y + i - a, 0, H - 1) * W; const float *kr = k + (size_t)i * ks;
                if (inx) row2(kr, src + ro + x - a, src2 ? src2 + ro + x - a : nullptr, ks, s1, s2);
                else {
                    for (int j = 0; j < ks; ++j) { const int xx = std::clamp(x + j - a, 0, W - 1); t1[j] = src[ro + xx]; if (src2) t2[j] = src2[ro + xx]; }
                    row2(kr, t1, src2 ? t2 : nullptr, ks, s1, s2);
                }
            }
            dst[(size_t)y * W + x] = (float)s1; if (src2) dst2[(size_t)y * W + x] = (float)s2;
        }
}
