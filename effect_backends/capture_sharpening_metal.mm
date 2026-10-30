#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

// Gaussian は最大 kMaxTaps タップ(片側 kMaxTaps/2)まで。cv2 の ksize(sigma*8+1) で足りる範囲。
constexpr int kMaxTaps = 64;

struct SharpenParams {
    int width;
    int height;
    int radius_fine;
    int radius_coarse;
    float luma0;
    float luma1;
    float luma2;
    float eps;
    float k;      // amount / halo
    float halo;
};

constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct SharpenParams {
    int width;
    int height;
    int radius_fine;
    int radius_coarse;
    float luma0;
    float luma1;
    float luma2;
    float eps;
    float k;
    float halo;
};

// cv2.BORDER_REFLECT: fedcba|abcdef|fedcba (-1 -> 0, w -> w-1)
static inline int reflect(int p, int len) {
    if (len <= 1) {
        return 0;
    }
    while (p < 0 || p >= len) {
        if (p < 0) {
            p = -p - 1;
        } else {
            p = 2 * len - p - 1;
        }
    }
    return p;
}

kernel void cs_luma_log(
    const device float* rgb [[buffer(0)]],
    device float* plane [[buffer(1)]],
    constant SharpenParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    int count = p.width * p.height;
    if (int(gid) >= count) {
        return;
    }
    int base = int(gid) * 3;
    float y = rgb[base] * p.luma0 + rgb[base + 1] * p.luma1 + rgb[base + 2] * p.luma2;
    y = max(y, 0.0f);
    plane[gid] = precise::log(y + p.eps);
}

// 水平パス: 1 回の読み出しから fine / coarse の 2 本を (x, y) の float2 として書く
kernel void cs_blur_h(
    const device float* plane [[buffer(0)]],
    device float2* out [[buffer(1)]],
    const device float* wf [[buffer(2)]],
    const device float* wc [[buffer(3)]],
    constant SharpenParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) {
        return;
    }
    const device float* row = plane + y * p.width;
    int rc = p.radius_coarse;
    int rf = p.radius_fine;
    float sc = 0.0f;
    float sf = 0.0f;
    for (int k = -rc; k <= rc; ++k) {
        float v = row[reflect(x + k, p.width)];
        sc += v * wc[k + rc];
        if (k >= -rf && k <= rf) {
            sf += v * wf[k + rf];
        }
    }
    out[y * p.width + x] = float2(sf, sc);
}

// 垂直パス + 適用: fine/coarse を縦方向に畳み込み → tanh/exp → rgb に乗算
kernel void cs_blur_v_apply(
    const device float* rgb [[buffer(0)]],
    const device float2* hplane [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device float* wf [[buffer(3)]],
    const device float* wc [[buffer(4)]],
    constant SharpenParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) {
        return;
    }
    int rc = p.radius_coarse;
    int rf = p.radius_fine;
    float sc = 0.0f;
    float sf = 0.0f;
    for (int k = -rc; k <= rc; ++k) {
        float2 v = hplane[reflect(y + k, p.height) * p.width + x];
        sc += v.y * wc[k + rc];
        if (k >= -rf && k <= rf) {
            sf += v.x * wf[k + rf];
        }
    }
    float a = clamp(p.k * (sf - sc), -15.0f, 15.0f);
    float g = precise::exp(p.halo * precise::tanh(a));
    int base = (y * p.width + x) * 3;
    out[base] = rgb[base] * g;
    out[base + 1] = rgb[base + 1] * g;
    out[base + 2] = rgb[base + 2] * g;
}
)METAL";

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
    id<MTLComputePipelineState> luma_log;
    id<MTLComputePipelineState> blur_h;
    id<MTLComputePipelineState> blur_v_apply;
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
            options.fastMathEnabled = NO;  // HDR の階調を守るため精度優先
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
                state.luma_log = make_pipeline(state.device, state.library, @"cs_luma_log");
                state.blur_h = make_pipeline(state.device, state.library, @"cs_blur_h");
                state.blur_v_apply = make_pipeline(state.device, state.library, @"cs_blur_v_apply");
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
    NSUInteger tpg = std::max<NSUInteger>(1, pipeline.threadExecutionWidth);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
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

py::array_t<float> capture_sharpen(
    FloatArray rgb,
    FloatArray luma,
    float eps,
    FloatArray kernel_fine,
    FloatArray kernel_coarse,
    float k,
    float halo
) {
    py::buffer_info in = rgb.request();
    if (in.ndim != 3 || in.shape[2] != 3) {
        throw std::invalid_argument("rgb must have shape (H, W, 3)");
    }
    if (luma.size() != 3) {
        throw std::invalid_argument("luma must have 3 elements");
    }
    const int nf = static_cast<int>(kernel_fine.size());
    const int nc = static_cast<int>(kernel_coarse.size());
    if (nf < 1 || nc < 1 || nf > kMaxTaps || nc > kMaxTaps || (nf & 1) == 0 || (nc & 1) == 0) {
        throw std::invalid_argument("gaussian kernels must have odd length <= 64");
    }
    if (nf > nc) {
        throw std::invalid_argument("kernel_fine must not be longer than kernel_coarse");
    }

    const int height = static_cast<int>(in.shape[0]);
    const int width = static_cast<int>(in.shape[1]);
    const size_t count = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t image_bytes = count * 3 * sizeof(float);
    const size_t plane_bytes = count * sizeof(float);

    py::array_t<float> result({height, width, 3});
    py::buffer_info out = result.request();
    if (count == 0) {
        return result;
    }

    const float* lp = luma.data();
    SharpenParams params{width, height, nf / 2, nc / 2, lp[0], lp[1], lp[2], eps, k, halo};

    @autoreleasepool {
        MetalPipelines& pl = metal_pipelines();
        BufferBinding input_binding = make_buffer_for_input(pl.device, in.ptr, image_bytes);
        BufferBinding output_binding = make_buffer_for_output(pl.device, out.ptr, image_bytes);
        id<MTLBuffer> plane = [pl.device newBufferWithLength:plane_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> hplane = [pl.device newBufferWithLength:plane_bytes * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> wf = [pl.device newBufferWithBytes:kernel_fine.data() length:nf * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> wc = [pl.device newBufferWithBytes:kernel_coarse.data() length:nc * sizeof(float) options:MTLResourceStorageModeShared];
        if (!input_binding.buffer || !output_binding.buffer || !plane || !hplane || !wf || !wc) {
            throw std::runtime_error("failed to allocate Metal capture sharpening buffers");
        }

        id<MTLCommandBuffer> cb = [pl.queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setBuffer:input_binding.buffer offset:input_binding.offset atIndex:0];
            [enc setBuffer:plane offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            dispatch_1d(enc, pl.luma_log, static_cast<NSUInteger>(count));
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setBuffer:plane offset:0 atIndex:0];
            [enc setBuffer:hplane offset:0 atIndex:1];
            [enc setBuffer:wf offset:0 atIndex:2];
            [enc setBuffer:wc offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            dispatch_2d(enc, pl.blur_h, static_cast<NSUInteger>(width), static_cast<NSUInteger>(height));
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setBuffer:input_binding.buffer offset:input_binding.offset atIndex:0];
            [enc setBuffer:hplane offset:0 atIndex:1];
            [enc setBuffer:output_binding.buffer offset:output_binding.offset atIndex:2];
            [enc setBuffer:wf offset:0 atIndex:3];
            [enc setBuffer:wc offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            dispatch_2d(enc, pl.blur_v_apply, static_cast<NSUInteger>(width), static_cast<NSUInteger>(height));
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("Metal capture sharpening command buffer failed");
        }
        finish_output_binding(output_binding, out.ptr, image_bytes);
    }
    return result;
}

PYBIND11_MODULE(_capture_sharpening_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("capture_sharpen", &capture_sharpen,
          py::arg("rgb"), py::arg("luma"), py::arg("eps"), py::arg("kernel_fine"),
          py::arg("kernel_coarse"), py::arg("k"), py::arg("halo"));
}
