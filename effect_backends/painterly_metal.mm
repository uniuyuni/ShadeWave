// Painterly (絵画化) の Metal バックエンド。
//
// rolling guidance filter (反復の joint bilateral) を GPU で行う。cv2.ximgproc.rollingGuidanceFilter と同じ式:
//   ガイドの初期値 = 入力、反復ごとに out = JBF(ガイド, 入力)、ガイド = out。
//   JBF: 窓は半径 radius の円 (BORDER_REFLECT_101)、重み = 空間 exp(-0.5 r^2 / σs^2) * 色 exp(-0.5 c^2 / σc^2)、
//   c はガイドの中心との差の L1 (チャンネル和)。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

struct RgfParams {
    int width;
    int height;
    int radius;
    int window;          // 2 * radius + 1
    float color_coeff;   // -0.5 / σc^2
    float color_cutoff;  // これより大きい L1 差の画素は重みが無視できる (exp が 1e-8 未満)
};

constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct RgfParams {
    int width;
    int height;
    int radius;
    int window;
    float color_coeff;
    float color_cutoff;
};

// cv2.BORDER_REFLECT_101: gfedcb|abcdefgh|gfedcba
static inline int reflect101(int p, int len) {
    if (len <= 1) {
        return 0;
    }
    while (p < 0 || p >= len) {
        if (p < 0) {
            p = -p;
        } else {
            p = 2 * len - 2 - p;
        }
    }
    return p;
}

kernel void painterly_jbf(
    const device float* guide [[buffer(0)]],
    const device float* src [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device float* space_w [[buffer(3)]],
    constant RgfParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) {
        return;
    }
    int base = (y * p.width + x) * 3;
    float3 gc = float3(guide[base], guide[base + 1], guide[base + 2]);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int dy = -p.radius; dy <= p.radius; ++dy) {
        int yy = reflect101(y + dy, p.height);
        int row = yy * p.width;
        int wrow = (dy + p.radius) * p.window + p.radius;
        for (int dx = -p.radius; dx <= p.radius; ++dx) {
            float sw = space_w[wrow + dx];
            if (sw <= 0.0f) {
                continue;
            }
            int xx = reflect101(x + dx, p.width);
            int idx = (row + xx) * 3;
            float3 g = float3(guide[idx], guide[idx + 1], guide[idx + 2]);
            float3 d = abs(g - gc);
            float c = d.x + d.y + d.z;
            if (c > p.color_cutoff) {
                continue;
            }
            float w = sw * fast::exp(p.color_coeff * c * c);
            acc += w * float3(src[idx], src[idx + 1], src[idx + 2]);
            wsum += w;
        }
    }
    float inv = 1.0f / wsum;
    out[base] = acc.x * inv;
    out[base + 1] = acc.y * inv;
    out[base + 2] = acc.z * inv;
}
)METAL";

struct MetalPipelines {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> jbf;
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
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            options.fastMathEnabled = NO;  // HDR の階調を守るため精度優先 (exp だけ fast:: を明示)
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
            id<MTLFunction> function = [state.library newFunctionWithName:@"painterly_jbf"];
            if (!function) {
                init_error = "Metal function not found";
                return;
            }
            state.jbf = [state.device newComputePipelineStateWithFunction:function error:&error];
            if (!state.jbf) {
                init_error = error ? [[error localizedDescription] UTF8String] : "unknown Metal pipeline error";
            }
        }
    });
    if (!init_error.empty()) {
        throw std::runtime_error(init_error);
    }
    return state;
}

void dispatch_2d(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, NSUInteger width, NSUInteger height) {
    [encoder setComputePipelineState:pipeline];
    NSUInteger tw = std::max<NSUInteger>(1, pipeline.threadExecutionWidth);
    NSUInteger th = std::max<NSUInteger>(1, pipeline.maxTotalThreadsPerThreadgroup / tw);
    if (th > 8) {
        th = 8;
    }
    [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

}  // namespace

bool metal_available() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

// rolling guidance filter。radius は cv2 の d=-1 のとき cvRound(1.5 * sigma_space) (呼び出し側が決める)。
py::array_t<float> rolling_guidance(FloatArray image, float sigma_color, float sigma_space, int radius, int iterations) {
    py::buffer_info in = image.request();
    if (in.ndim != 3 || in.shape[2] != 3) {
        throw std::invalid_argument("image must have shape (H, W, 3)");
    }
    if (radius < 1 || radius > 64 || iterations < 1 || sigma_color <= 0.0f || sigma_space <= 0.0f) {
        throw std::invalid_argument("invalid rolling guidance parameters");
    }
    const int height = static_cast<int>(in.shape[0]);
    const int width = static_cast<int>(in.shape[1]);
    const size_t image_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 3 * sizeof(float);

    py::array_t<float> result({height, width, 3});
    py::buffer_info out = result.request();
    if (image_bytes == 0) {
        return result;
    }

    const int window = 2 * radius + 1;
    std::vector<float> space_w(static_cast<size_t>(window) * window, 0.0f);
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const double r2 = static_cast<double>(dx) * dx + static_cast<double>(dy) * dy;
            if (std::sqrt(r2) > radius) {
                continue;  // 円の外
            }
            space_w[static_cast<size_t>(dy + radius) * window + (dx + radius)] =
                static_cast<float>(std::exp(-0.5 * r2 / (static_cast<double>(sigma_space) * sigma_space)));
        }
    }
    RgfParams params{width, height, radius, window, -0.5f / (sigma_color * sigma_color),
                     std::sqrt(2.0f * 18.4f) * sigma_color};

    {
        py::gil_scoped_release release;
        @autoreleasepool {
            MetalPipelines& pl = metal_pipelines();
            BufferBinding input_binding = make_buffer_for_input(pl.device, in.ptr, image_bytes);
            BufferBinding output_binding = make_buffer_for_output(pl.device, out.ptr, image_bytes);
            id<MTLBuffer> spare = [pl.device newBufferWithLength:image_bytes options:MTLResourceStorageModePrivate];
            id<MTLBuffer> weights = [pl.device newBufferWithBytes:space_w.data()
                                                           length:space_w.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
            if (!input_binding.buffer || !output_binding.buffer || !spare || !weights) {
                throw std::runtime_error("failed to allocate Metal painterly buffers");
            }

            // 反復 i の出力先: 最後は output、それ以外は spare とそれ以外 (ガイド) を交互に使う。
            // ガイドの初期値は入力そのもの。入力は src として全反復で読むので書き換えない。
            id<MTLBuffer> bufs[2] = {spare, output_binding.buffer};
            NSUInteger offs[2] = {0, output_binding.offset};
            id<MTLCommandBuffer> cb = [pl.queue commandBuffer];
            id<MTLBuffer> guide = input_binding.buffer;
            NSUInteger guide_off = input_binding.offset;
            for (int it = 0; it < iterations; ++it) {
                // 最後の反復が output に入るよう、後ろから数えて偶奇を決める
                const int slot = ((iterations - 1 - it) % 2 == 0) ? 1 : 0;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setBuffer:guide offset:guide_off atIndex:0];
                [enc setBuffer:input_binding.buffer offset:input_binding.offset atIndex:1];
                [enc setBuffer:bufs[slot] offset:offs[slot] atIndex:2];
                [enc setBuffer:weights offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                dispatch_2d(enc, pl.jbf, static_cast<NSUInteger>(width), static_cast<NSUInteger>(height));
                [enc endEncoding];
                guide = bufs[slot];
                guide_off = offs[slot];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("Metal painterly command buffer failed");
            }
            finish_output_binding(output_binding, out.ptr, image_bytes);
        }
    }
    return result;
}

PYBIND11_MODULE(_painterly_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("rolling_guidance", &rolling_guidance,
          py::arg("image"), py::arg("sigma_color"), py::arg("sigma_space"), py::arg("radius"), py::arg("iterations"));
}
