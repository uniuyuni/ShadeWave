// レンズ補正 (歪曲・倍率色収差・周辺減光) を 1 パスで行う。式は lens_correction_reference.py と同じ。
// 補間は cv2.remap の INTER_CUBIC と同じ重み (A = -0.75)、画像の外は 0。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

// Metal 側の Params と同じ並び (すべて 4 バイト)
struct Params {
    int width;
    int height;
    float ns;
    float inv_scale;
    float cx;
    float cy;
    float vig_r2_scale;
    int dist_model;
    int tca_model;
    int geometry;
    int subpixel;
    int vignetting;
    float dist[3];
    float tca[6];
    float vig[3];
};

constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Params {
    int width;
    int height;
    float ns;
    float inv_scale;
    float cx;
    float cy;
    float vig_r2_scale;
    int dist_model;
    int tca_model;
    int geometry;
    int subpixel;
    int vignetting;
    float dist[3];
    float tca[6];
    float vig[3];
};

static inline float cubic_weight(float t) {
    const float a = -0.75f;
    t = fabs(t);
    if (t <= 1.0f) {
        return ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    }
    if (t < 2.0f) {
        return ((a * t - 5.0f * a) * t + 8.0f * a) * t - 4.0f * a;
    }
    return 0.0f;
}

static inline float distortion_factor(constant Params& p, float r2) {
    if (p.dist_model == 1) {            // poly3
        return 1.0f - p.dist[0] + p.dist[0] * r2;
    }
    if (p.dist_model == 2) {            // poly5
        return 1.0f + p.dist[0] * r2 + p.dist[1] * r2 * r2;
    }
    if (p.dist_model == 3) {            // ptlens
        float r = sqrt(r2);
        return p.dist[0] * r2 * r + p.dist[1] * r2 + p.dist[2] * r + (1.0f - p.dist[0] - p.dist[1] - p.dist[2]);
    }
    return 1.0f;
}

static inline float tca_factor(constant Params& p, float r2, int ch) {
    int i = ch == 0 ? 0 : 1;
    if (p.tca_model == 1) {             // linear
        return p.tca[i];
    }
    return p.tca[4 + i] * r2 + p.tca[2 + i] * sqrt(r2) + p.tca[i];     // poly3
}

// 元の画像の 1 画素 1 チャンネル。周辺減光の補正は画素ごとに掛けてから補間する
static inline float tap(device const float* src, constant Params& p, int x, int y, int ch) {
    if (x < 0 || y < 0 || x >= p.width || y >= p.height) {
        return 0.0f;
    }
    float v = src[(size_t(y) * size_t(p.width) + size_t(x)) * 3 + ch];
    if (p.vignetting) {
        float dx = float(x) * p.ns - p.cx;
        float dy = float(y) * p.ns - p.cy;
        float r2 = (dx * dx + dy * dy) * p.vig_r2_scale;
        // lensfun の float の画像と同じく、結果が負なら 0
        v = max(v / (1.0f + r2 * (p.vig[0] + r2 * (p.vig[1] + r2 * p.vig[2]))), 0.0f);
    }
    return v;
}

kernel void lens_correction(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float ux = float(gid.x) * p.ns - p.cx;
    float uy = float(gid.y) * p.ns - p.cy;
    if (p.geometry) {
        ux *= p.inv_scale;
        uy *= p.inv_scale;
        float f = distortion_factor(p, ux * ux + uy * uy);
        ux *= f;
        uy *= f;
    }
    float r2 = ux * ux + uy * uy;
    size_t o = (size_t(gid.y) * size_t(p.width) + size_t(gid.x)) * 3;

    for (int ch = 0; ch < 3; ++ch) {
        bool tca = p.subpixel && p.tca_model != 0 && ch != 1;
        if (!p.geometry && !tca) {
            // 座標が動かないチャンネルは補間しない
            dst[o + ch] = tap(src, p, int(gid.x), int(gid.y), ch);
            continue;
        }
        float k = tca ? tca_factor(p, r2, ch) : 1.0f;
        float px = (ux * k + p.cx) / p.ns;
        float py = (uy * k + p.cy) / p.ns;
        int ix = int(floor(px));
        int iy = int(floor(py));
        float fx = px - float(ix);
        float fy = py - float(iy);
        float wx[4];
        for (int i = 0; i < 4; ++i) {
            wx[i] = cubic_weight(fx - float(i - 1));
        }
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {
            float row = 0.0f;
            for (int i = 0; i < 4; ++i) {
                row += wx[i] * tap(src, p, ix + i - 1, iy + j - 1, ch);
            }
            acc += cubic_weight(fy - float(j - 1)) * row;
        }
        dst[o + ch] = acc;
    }
}
)METAL";

struct Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
};

Metal& metal_state() {
    static Metal state;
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
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.fastMathEnabled = NO;
            id<MTLLibrary> library = [state.device newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                                                                options:options
                                                                  error:&error];
            if (!library) {
                init_error = error ? [[error localizedDescription] UTF8String] : "unknown Metal library error";
                return;
            }
            state.pipeline = [state.device newComputePipelineStateWithFunction:[library newFunctionWithName:@"lens_correction"]
                                                                         error:&error];
            state.queue = [state.device newCommandQueue];
            if (!state.pipeline || !state.queue) {
                init_error = "failed to create the lens correction pipeline";
            }
        }
    });
    if (!init_error.empty()) {
        throw std::runtime_error(init_error);
    }
    return state;
}

}  // namespace

bool metal_available() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}

py::array_t<float> apply(
    py::array_t<float, py::array::c_style | py::array::forcecast> image,
    float ns, float inv_scale, float cx, float cy, float vig_r2_scale,
    int dist_model, const std::array<float, 3>& dist,
    int tca_model, const std::array<float, 6>& tca,
    const std::array<float, 3>& vig,
    bool geometry, bool subpixel, bool vignetting
) {
    py::buffer_info in = image.request();
    if (in.ndim != 3 || in.shape[2] != 3) {
        throw std::invalid_argument("image must have shape (H, W, 3)");
    }
    Params p{};
    p.width = static_cast<int>(in.shape[1]);
    p.height = static_cast<int>(in.shape[0]);
    p.ns = ns;
    p.inv_scale = inv_scale;
    p.cx = cx;
    p.cy = cy;
    p.vig_r2_scale = vig_r2_scale;
    p.dist_model = dist_model;
    p.tca_model = tca_model;
    p.geometry = geometry;
    p.subpixel = subpixel;
    p.vignetting = vignetting;
    std::copy(dist.begin(), dist.end(), p.dist);
    std::copy(tca.begin(), tca.end(), p.tca);
    std::copy(vig.begin(), vig.end(), p.vig);

    py::array_t<float> result({p.height, p.width, 3});
    py::buffer_info out = result.request();
    const size_t bytes = static_cast<size_t>(p.width) * static_cast<size_t>(p.height) * 3 * sizeof(float);

    std::string error;
    {
        py::gil_scoped_release release;
        @autoreleasepool {
            Metal& metal = metal_state();
            BufferBinding input = make_buffer_for_input(metal.device, in.ptr, bytes);
            BufferBinding output = make_buffer_for_output(metal.device, out.ptr, bytes);
            if (!input.buffer || !output.buffer) {
                throw std::runtime_error("failed to allocate Metal lens correction buffers");
            }
            id<MTLCommandBuffer> command_buffer = [metal.queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
            [encoder setComputePipelineState:metal.pipeline];
            [encoder setBuffer:input.buffer offset:input.offset atIndex:0];
            [encoder setBuffer:output.buffer offset:output.offset atIndex:1];
            [encoder setBytes:&p length:sizeof(p) atIndex:2];
            NSUInteger tw = std::max<NSUInteger>(1, metal.pipeline.threadExecutionWidth);
            NSUInteger th = std::max<NSUInteger>(1, metal.pipeline.maxTotalThreadsPerThreadgroup / tw);
            [encoder dispatchThreads:MTLSizeMake(p.width, p.height, 1)
               threadsPerThreadgroup:MTLSizeMake(tw, std::min<NSUInteger>(th, 16), 1)];
            [encoder endEncoding];
            [command_buffer commit];
            [command_buffer waitUntilCompleted];
            if (command_buffer.status != MTLCommandBufferStatusCompleted) {
                NSError* failure = command_buffer.error;
                error = failure ? [[failure localizedDescription] UTF8String] : "Metal command buffer failed";
            } else {
                finish_output_binding(output, out.ptr, bytes);
            }
        }
    }
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
    return result;
}

PYBIND11_MODULE(_lens_correction_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("apply", &apply);
}
