// Metal film grain backend (V3: 粒子モデル)。設計は docs/film-grain-design.md。
// film_grain_cpu.c と同じ式・同じハッシュを GPU で再現する単一カーネル。
// 場ごとの定数(rbar, q, alpha, w, c, k_mu, rho)はホストで計算して渡す。全体集計は無い。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kEvAmp = 0.208;
constexpr double kDMin = 0.6;
constexpr int kQuadN = 256;
constexpr double kEdge = 0.5;
constexpr unsigned int kSaltMono = 0xA53A9D1Bu;
constexpr unsigned int kSaltFine = 0xA53A9D1Bu ^ 0x5BD1E995u;

// 全て 4 バイトのスカラーで、MSL 側の構造体と同じ並び。
struct FgField {
    float rbar, q, alpha, w, c, k_mu, rho;
    unsigned int salt;
};

struct FilmGrainMetalParams {
    int width;
    int height;
    int channels;
    unsigned int seed;
    float mono_a;
    float mono_b;
    float amp_base;
    float shadow;
    float hf;
    float color;
    float rs;
    float rh;
    FgField coarse;
    FgField fine;
    FgField layer[3];
};

constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant float FG_LUMA_R = 0.2880402f;
constant float FG_LUMA_G = 0.7118741f;
constant float FG_LUMA_B = 0.0000857f;
constant float FG_MID_GREY = 0.18f;
constant int FG_NMAX = 32;
constant float FG_U_MAX = 0.99999994f;

struct FgField {
    float rbar, q, alpha, w, c, k_mu, rho;
    uint salt;
};

struct FilmGrainMetalParams {
    int width;
    int height;
    int channels;
    uint seed;
    float mono_a;
    float mono_b;
    float amp_base;
    float shadow;
    float hf;
    float color;
    float rs;
    float rh;
    FgField coarse;
    FgField fine;
    FgField layer[3];
};

static inline float fg_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float smoothstep01(float x) {
    float t = fg_clamp(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Metal 標準には log1p が無い。x in (-1, 0] で精度を保つ定番の式。
static inline float fg_log1p(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) {
        return x;
    }
    return log(u) * x / (u - 1.0f);
}

static inline uint mix_u32(uint v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return v;
}

static inline float u01(uint h) {
    float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
    return u < FG_U_MAX ? u : FG_U_MAX;
}

// 非有限値を安全に扱う: NaN/-inf -> 0, +inf -> 大きな有限値、負値 -> 0。
static inline float fg_safe_channel(float v) {
    if (!isfinite(v)) {
        return v > 0.0f ? 1.0e6f : 0.0f;
    }
    return max(v, 0.0f);
}

static float boolean_field(constant FgField& f, float us, float px, float py, uint seed_eff) {
    float mu = -fg_log1p(-us) * f.k_mu;
    float exp_mu = exp(-mu);
    int cx0 = int(floor(px / f.c));
    int cy0 = int(floor(py / f.c));
    uint base = seed_eff ^ f.salt;
    float prod = 1.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = cx0 + dx;
            int cy = cy0 + dy;
            uint hc = mix_u32(base ^ (uint(cx) * 0x8da6b343u) ^ (uint(cy) * 0xd8163841u));
            float uc = u01(hc);
            float p = exp_mu;
            float F = p;
            int n = 0;
            while (uc > F && n < FG_NMAX) {
                n += 1;
                p *= mu / float(n);
                F += p;
            }
            for (int k = 0; k < n; ++k) {
                uint hk = mix_u32(hc ^ (uint(k + 1) * 0x9E3779B9u));
                uint h2 = mix_u32(hk ^ 0x85EBCA6Bu);
                uint h3 = mix_u32(h2 ^ 0xC2B2AE35u);
                float gx = (float(cx) + u01(hk)) * f.c;
                float gy = (float(cy) + u01(h2)) * f.c;
                float r = f.rbar * exp(f.q * (2.0f * u01(h3) - 1.0f));
                float ddx = px - gx;
                float ddy = py - gy;
                float d = sqrt(ddx * ddx + ddy * ddy);
                float cover = fg_clamp((r - d) / f.w + 0.5f, 0.0f, 1.0f);
                prod *= 1.0f - f.alpha * cover;
            }
        }
    }
    float G = 1.0f - prod;
    float sigma = (1.0f - us) * sqrt(max(exp(-f.rho * fg_log1p(-us)) - 1.0f, 1.0e-12f));
    return (G - us) / sigma;
}

kernel void fg_apply(
    const device float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant FilmGrainMetalParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int count = p.width * p.height;
    if (int(gid) >= count) {
        return;
    }
    int x = int(gid) % p.width;
    int y = int(gid) / p.width;
    float px = float(x) + 0.5f;
    float py = float(y) + 0.5f;
    int base = int(gid) * p.channels;
    float r0 = input[base];
    float g0 = input[base + 1];
    float b0 = input[base + 2];

    float Y = fg_clamp(
        FG_LUMA_R * fg_safe_channel(r0) + FG_LUMA_G * fg_safe_channel(g0) + FG_LUMA_B * fg_safe_channel(b0),
        1.0e-6f, 1.0e6f);
    float ev = log2(Y / FG_MID_GREY);
    float t = 2.0f / (1.0f + exp2(-0.6f * (ev - 0.5f))) - 1.0f;
    float us = fg_clamp(0.4f + t * (t < 0.0f ? p.rs : p.rh), 1.0e-4f, 1.0f - 1.0e-4f);
    float sh = smoothstep01(-ev / 6.0f);
    float S = 1.0f + 1.5f * p.shadow * sh;
    float H = 1.0f - (1.0f - p.hf) * smoothstep01((ev - 0.5f) / 3.5f);
    float amp = p.amp_base * S * H;

    float mono = p.mono_a * boolean_field(p.coarse, us, px, py, p.seed)
               + p.mono_b * boolean_field(p.fine, us, px, py, p.seed);

    float e0, e1, e2;
    if (p.color > 0.0f) {
        float k = fg_clamp(p.color * (1.0f + 1.5f * sh), 0.0f, 1.0f);
        float mw = sqrt(1.0f - k * k) * mono;
        e0 = amp * (mw + k * boolean_field(p.layer[0], us, px, py, p.seed));
        e1 = amp * (mw + k * boolean_field(p.layer[1], us, px, py, p.seed));
        e2 = amp * (mw + k * boolean_field(p.layer[2], us, px, py, p.seed));
    } else {
        e0 = e1 = e2 = amp * mono;
    }

    output[base] = r0 * exp2(e0);
    output[base + 1] = g0 * exp2(e1);
    output[base + 2] = b0 * exp2(e2);
    for (int c = 3; c < p.channels; ++c) {
        output[base + c] = input[base + c];
    }
}
)METAL";

// 柔らかい円盤 p(d)=clamp((r-d)/w+0.5,0,1) の ∫p, ∫p^2
void disk_moments(double r, double w, double* a1, double* a2) {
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

// 場ごとの定数をホストで 1 回計算する (film_grain_cpu.c の make_field と同一)
FgField make_field(double rbar, double q, double alpha, double w, unsigned int salt) {
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < kQuadN; ++i) {
        const double r = rbar * std::exp(q * (2.0 * ((i + 0.5) / kQuadN) - 1.0));
        double a1, a2;
        disk_moments(r, w, &a1, &a2);
        s1 += a1;
        s2 += a2;
    }
    const double a1m = s1 / kQuadN;
    const double a2m = s2 / kQuadN;
    const double c = rbar * std::exp(q) + w / 2;
    FgField f;
    f.rbar = static_cast<float>(rbar);
    f.q = static_cast<float>(q);
    f.alpha = static_cast<float>(alpha);
    f.w = static_cast<float>(w);
    f.c = static_cast<float>(c);
    f.k_mu = static_cast<float>(c * c / (alpha * a1m));
    f.rho = static_cast<float>(alpha * a2m / a1m);
    f.salt = salt;
    return f;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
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

struct MetalPipelines {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> apply;
};

MetalPipelines& metal_pipelines() {
    static MetalPipelines state{};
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
            // 高速数学を切る (CPU との一致のため)。
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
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
            try {
                state.apply = make_pipeline(state.device, state.library, @"fg_apply");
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

void dispatch_1d(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, NSUInteger count) {
    [encoder setComputePipelineState:pipeline];
    NSUInteger tpg = std::max<NSUInteger>(1, pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
}

float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace

bool metal_available() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}

py::array_t<float> apply_film_grain(
    py::array_t<float, py::array::c_style | py::array::forcecast> image,
    float amount,
    float grain_size,
    float roughness,
    float shadow,
    float highlight,
    float color,
    int seed
) {
    py::buffer_info in = image.request();
    if (in.ndim != 3 || in.shape[2] < 3) {
        throw std::invalid_argument("image must be a 3D array with at least 3 channels");
    }
    const int height = static_cast<int>(in.shape[0]);
    const int width = static_cast<int>(in.shape[1]);
    const int channels = static_cast<int>(in.shape[2]);
    const int count = width * height;
    const size_t image_bytes = static_cast<size_t>(count) * static_cast<size_t>(channels) * sizeof(float);

    std::vector<py::ssize_t> shape(in.shape.begin(), in.shape.end());
    py::array_t<float> result(shape);
    py::buffer_info out = result.request();

    const float amount_clamped = clampf(amount, 0.0f, 100.0f);
    if (amount_clamped <= 0.0f) {
        std::memcpy(out.ptr, in.ptr, image_bytes);
        return result;
    }

    const double rough = static_cast<double>(clampf(roughness, 0.0f, 100.0f)) / 100.0;
    unsigned int seed_value = static_cast<unsigned int>(seed);
    if (seed_value == 0u) {
        seed_value = 0x6D2B79F5u;
    }
    seed_value ^= static_cast<unsigned int>(height) * 73856093u;
    seed_value ^= static_cast<unsigned int>(width) * 19349663u;

    double d = static_cast<double>(grain_size);
    if (!(d > 1.0e-3)) {
        d = 1.0e-3;
    }
    const double atten = std::min(1.0, d / kDMin);
    d = std::max(d, kDMin);
    const double rbar = d / 2;
    const double q = 0.2 + 0.7 * rough;
    const double alpha = 0.45 + 0.40 * rough;
    const double beta = 0.60 + 0.20 * rough;

    FilmGrainMetalParams params{};
    params.width = width;
    params.height = height;
    params.channels = channels;
    params.seed = seed_value;
    params.mono_a = static_cast<float>(std::sqrt(1.0 - beta * beta));
    params.mono_b = static_cast<float>(beta);
    params.amp_base = static_cast<float>((static_cast<double>(amount_clamped) / 100.0) * kEvAmp * atten);
    params.shadow = clampf(shadow, 0.0f, 100.0f) / 100.0f;
    params.hf = 0.2f + 0.9f * (clampf(highlight, 0.0f, 100.0f) / 100.0f);
    params.color = clampf(color, 0.0f, 100.0f) / 100.0f;
    params.rs = static_cast<float>(0.12 + 0.20 * rough);
    params.rh = static_cast<float>(0.06 + 0.12 * rough);
    params.coarse = make_field(rbar, q, alpha, kEdge, kSaltMono);
    params.fine = make_field(std::max(0.35 * rbar, kDMin / 2), q, alpha, kEdge, kSaltFine);
    static const double layer_scale[3] = {1.3, 1.2, 1.6};
    static const unsigned int layer_salt[3] = {0x27D4EB2Fu, 0x165667B1u, 0x9E3779B1u};
    for (int c = 0; c < 3; ++c) {
        const double rl = layer_scale[c] * rbar;
        params.layer[c] = make_field(rl, q, alpha, 0.5 + 0.3 * rl, layer_salt[c]);
    }

    {
        py::gil_scoped_release release;
        @autoreleasepool {
            MetalPipelines& pipelines = metal_pipelines();
            BufferBinding input_binding = make_buffer_for_input(pipelines.device, in.ptr, image_bytes);
            BufferBinding output_binding = make_buffer_for_output(pipelines.device, out.ptr, image_bytes);
            if (!input_binding.buffer || !output_binding.buffer) {
                throw std::runtime_error("failed to allocate Metal film grain buffers");
            }

            id<MTLCommandBuffer> command_buffer = [pipelines.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [command_buffer computeCommandEncoder];
            [enc setBuffer:input_binding.buffer offset:input_binding.offset atIndex:0];
            [enc setBuffer:output_binding.buffer offset:output_binding.offset atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            dispatch_1d(enc, pipelines.apply, static_cast<NSUInteger>(count));
            [enc endEncoding];
            [command_buffer commit];
            [command_buffer waitUntilCompleted];
            if (command_buffer.error) {
                throw std::runtime_error([[command_buffer.error localizedDescription] UTF8String]);
            }
            finish_output_binding(output_binding, out.ptr, image_bytes);
        }
    }

    return result;
}

PYBIND11_MODULE(_film_grain_metal, m) {
    m.doc() = "Metal film grain backend for Platypus";
    m.def("metal_available", &metal_available);
    m.def(
        "apply_film_grain",
        &apply_film_grain,
        py::arg("image"),
        py::arg("amount") = 0.0f,
        py::arg("grain_size") = 2.0f,
        py::arg("roughness") = 50.0f,
        py::arg("shadow") = 60.0f,
        py::arg("highlight") = 30.0f,
        py::arg("color") = 10.0f,
        py::arg("seed") = 0
    );
}
