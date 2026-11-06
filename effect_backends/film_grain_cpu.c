/* Film Grain V3 (粒子モデル) CPU 実装。設計は docs/film-grain-design.md。
 * 全て float32 の 1 パス。行ごとに OpenMP 並列。 */
#include "film_grain_capi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define FG_LUMA_R 0.2880402f
#define FG_LUMA_G 0.7118741f
#define FG_LUMA_B 0.0000857f
#define FG_MID_GREY 0.18f
#define FG_EV_AMP 0.208
#define FG_D_MIN 0.6
#define FG_NMAX 32
#define FG_QUAD_N 256
#define FG_SALT_MONO 0xA53A9D1Bu
#define FG_SALT_FINE (0xA53A9D1Bu ^ 0x5BD1E995u)
#define FG_EDGE 0.5
#define FG_U_MAX 0.99999994f

typedef struct {
    float rbar, q, alpha, w, c, k_mu, rho;
    uint32_t salt;
} FgField;

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float smoothstep01(float x) {
    const float t = clampf(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static int validate_images(
    const FilmGrainConstImageF32* input,
    const FilmGrainImageF32* output,
    const FilmGrainParams* params
) {
    if (input == 0 || output == 0 || params == 0 || input->data == 0 || output->data == 0) {
        return FILM_GRAIN_ERR_NULL;
    }
    if (
        input->width <= 0
        || input->height <= 0
        || input->channels < 3
        || output->channels != input->channels
        || output->width != input->width
        || output->height != input->height
    ) {
        return FILM_GRAIN_ERR_SHAPE;
    }
    return FILM_GRAIN_OK;
}

static uint32_t mix_u32(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return v;
}

static float u01(uint32_t h) {
    const float u = (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
    return u < FG_U_MAX ? u : FG_U_MAX;
}

static uint32_t grain_seed(int seed, int height, int width) {
    uint32_t s = (uint32_t)seed;
    if (s == 0u) {
        s = 0x6D2B79F5u;
    }
    s ^= ((uint32_t)height * 73856093u);
    s ^= ((uint32_t)width * 19349663u);
    return s;
}

static float safe_channel(float v) {
    if (!isfinite(v)) {
        return v > 0.0f ? 1.0e6f : 0.0f;
    }
    return v > 0.0f ? v : 0.0f;
}

/* 柔らかい円盤 p(d)=clamp((r-d)/w+0.5,0,1) の ∫p, ∫p^2 */
static void disk_moments(double r, double w, double* a1, double* a2) {
    const double pi = 3.14159265358979323846;
    if (r >= w / 2) {
        *a1 = pi * (r * r + w * w / 12);
        *a2 = pi * (r - w / 2) * (r - w / 2) + 2 * pi * w * ((r + w / 2) / 3 - w / 4);
    } else {
        const double b = r + w / 2;
        *a1 = pi * b * b * b / (3 * w);
        *a2 = pi * b * b * b * b / (6 * w * w);
    }
}

/* 場ごとの定数をホストで 1 回計算する (Metal 版と同一の関数) */
static FgField make_field(double rbar, double q, double alpha, double w, uint32_t salt) {
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < FG_QUAD_N; ++i) {
        const double r = rbar * exp(q * (2.0 * ((i + 0.5) / FG_QUAD_N) - 1.0));
        double a1, a2;
        disk_moments(r, w, &a1, &a2);
        s1 += a1;
        s2 += a2;
    }
    const double a1m = s1 / FG_QUAD_N;
    const double a2m = s2 / FG_QUAD_N;
    const double c = rbar * exp(q) + w / 2;
    FgField f;
    f.rbar = (float)rbar;
    f.q = (float)q;
    f.alpha = (float)alpha;
    f.w = (float)w;
    f.c = (float)c;
    f.k_mu = (float)(c * c / (alpha * a1m));
    f.rho = (float)(alpha * a2m / a1m);
    f.salt = salt;
    return f;
}

/* 正規化した粒子場 B (平均 0, 分散 1) */
static float boolean_field(const FgField* f, float us, float px, float py, uint32_t seed_eff) {
    const float mu = -log1pf(-us) * f->k_mu;
    const float exp_mu = expf(-mu);
    const int cx0 = (int)floorf(px / f->c);
    const int cy0 = (int)floorf(py / f->c);
    const uint32_t base = seed_eff ^ f->salt;
    float prod = 1.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int cx = cx0 + dx;
            const int cy = cy0 + dy;
            const uint32_t hc = mix_u32(base ^ ((uint32_t)cx * 0x8da6b343u) ^ ((uint32_t)cy * 0xd8163841u));
            const float uc = u01(hc);
            float p = exp_mu;
            float F = p;
            int n = 0;
            while (uc > F && n < FG_NMAX) {
                n += 1;
                p *= mu / (float)n;
                F += p;
            }
            for (int k = 0; k < n; ++k) {
                const uint32_t hk = mix_u32(hc ^ ((uint32_t)(k + 1) * 0x9E3779B9u));
                const uint32_t h2 = mix_u32(hk ^ 0x85EBCA6Bu);
                const uint32_t h3 = mix_u32(h2 ^ 0xC2B2AE35u);
                const float gx = ((float)cx + u01(hk)) * f->c;
                const float gy = ((float)cy + u01(h2)) * f->c;
                const float r = f->rbar * expf(f->q * (2.0f * u01(h3) - 1.0f));
                const float ddx = px - gx;
                const float ddy = py - gy;
                const float d = sqrtf(ddx * ddx + ddy * ddy);
                const float cover = clampf((r - d) / f->w + 0.5f, 0.0f, 1.0f);
                prod *= 1.0f - f->alpha * cover;
            }
        }
    }
    const float G = 1.0f - prod;
    const float sigma = (1.0f - us) * sqrtf(fmaxf(expf(-f->rho * log1pf(-us)) - 1.0f, 1.0e-12f));
    return (G - us) / sigma;
}

int film_grain_apply_v1(
    const FilmGrainConstImageF32* input,
    FilmGrainImageF32* output,
    const FilmGrainParams* params
) {
    int status = validate_images(input, output, params);
    if (status != FILM_GRAIN_OK) {
        return status;
    }

    const float amount = clampf(params->amount, 0.0f, 100.0f);
    const int width = input->width;
    const int height = input->height;
    const int channels = input->channels;

    if (amount <= 0.0f) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < height; ++y) {
            const float* src_row = (const float*)((const unsigned char*)input->data + (size_t)y * input->stride_bytes);
            float* dst_row = (float*)((unsigned char*)output->data + (size_t)y * output->stride_bytes);
            memcpy(dst_row, src_row, sizeof(float) * (size_t)width * (size_t)channels);
        }
        return FILM_GRAIN_OK;
    }

    const double rough = (double)clampf(params->roughness, 0.0f, 100.0f) / 100.0;
    const float shadow = clampf(params->shadow, 0.0f, 100.0f) / 100.0f;
    const float highlight = clampf(params->highlight, 0.0f, 100.0f) / 100.0f;
    const float color = clampf(params->color, 0.0f, 100.0f) / 100.0f;
    const uint32_t seed_eff = grain_seed(params->seed, height, width);

    double d = (double)params->grain_size;
    if (!(d > 1.0e-3)) {
        d = 1.0e-3;
    }
    const double atten_d = d / FG_D_MIN < 1.0 ? d / FG_D_MIN : 1.0;
    if (d < FG_D_MIN) {
        d = FG_D_MIN;
    }
    const double rbar = d / 2;
    const double q = 0.2 + 0.7 * rough;
    const double alpha = 0.45 + 0.40 * rough;
    const double beta = 0.60 + 0.20 * rough;
    const float rs = (float)(0.12 + 0.20 * rough);
    const float rh = (float)(0.06 + 0.12 * rough);
    const float mono_a = (float)sqrt(1.0 - beta * beta);
    const float mono_b = (float)beta;
    const float amp_base = (float)(((double)amount / 100.0) * FG_EV_AMP * atten_d);
    const float hf = 0.2f + 0.9f * highlight;

    const double rbar_fine = 0.35 * rbar > FG_D_MIN / 2 ? 0.35 * rbar : FG_D_MIN / 2;
    const FgField f_coarse = make_field(rbar, q, alpha, FG_EDGE, FG_SALT_MONO);
    const FgField f_fine = make_field(rbar_fine, q, alpha, FG_EDGE, FG_SALT_FINE);
    static const double layer_scale[3] = {1.3, 1.2, 1.6};
    static const uint32_t layer_salt[3] = {0x27D4EB2Fu, 0x165667B1u, 0x9E3779B1u};
    FgField f_layer[3];
    for (int c = 0; c < 3; ++c) {
        const double rl = layer_scale[c] * rbar;
        f_layer[c] = make_field(rl, q, alpha, 0.5 + 0.3 * rl, layer_salt[c]);
    }

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        const float* src_row = (const float*)((const unsigned char*)input->data + (size_t)y * input->stride_bytes);
        float* dst_row = (float*)((unsigned char*)output->data + (size_t)y * output->stride_bytes);
        const float py = (float)y + 0.5f;
        for (int x = 0; x < width; ++x) {
            const float px = (float)x + 0.5f;
            const int base = x * channels;
            const float r0 = src_row[base + 0];
            const float g0 = src_row[base + 1];
            const float b0 = src_row[base + 2];

            const float Y = clampf(
                FG_LUMA_R * safe_channel(r0) + FG_LUMA_G * safe_channel(g0) + FG_LUMA_B * safe_channel(b0),
                1.0e-6f, 1.0e6f);
            const float ev = log2f(Y / FG_MID_GREY);
            const float t = 2.0f / (1.0f + exp2f(-0.6f * (ev - 0.5f))) - 1.0f;
            const float us = clampf(0.4f + t * (t < 0.0f ? rs : rh), 1.0e-4f, 1.0f - 1.0e-4f);
            const float sh = smoothstep01(-ev / 6.0f);
            const float S = 1.0f + 1.5f * shadow * sh;
            const float H = 1.0f - (1.0f - hf) * smoothstep01((ev - 0.5f) / 3.5f);
            const float amp = amp_base * S * H;

            const float mono = mono_a * boolean_field(&f_coarse, us, px, py, seed_eff)
                             + mono_b * boolean_field(&f_fine, us, px, py, seed_eff);

            float e[3];
            if (color > 0.0f) {
                const float k = clampf(color * (1.0f + 1.5f * sh), 0.0f, 1.0f);
                const float mw = sqrtf(1.0f - k * k) * mono;
                for (int c = 0; c < 3; ++c) {
                    const float layer = boolean_field(&f_layer[c], us, px, py, seed_eff);
                    e[c] = amp * (mw + k * layer);
                }
            } else {
                e[0] = e[1] = e[2] = amp * mono;
            }

            dst_row[base + 0] = r0 * exp2f(e[0]);
            dst_row[base + 1] = g0 * exp2f(e[1]);
            dst_row[base + 2] = b0 * exp2f(e[2]);
            for (int c = 3; c < channels; ++c) {
                dst_row[base + c] = src_row[base + c];
            }
        }
    }

    return FILM_GRAIN_OK;
}
