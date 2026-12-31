// ボケ質の処理のうち、画素ごとの重い計算だけを受け持つ Metal の部品。計算の流れは bokeh_character_adapter.py にある。
//
// run([(カーネル名, [配列...], [定数...], 幅, 高さ), ...]) は、並べた順に 1 つのコマンドバッファで実行し、終わるまで待つ。
// 画像は行ごとに詰めた float32 (H, W, C)。numpy の配列をコピーせずに読み書きする。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_buffer_utils.h"

#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

constexpr const char* kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

static inline int reflect101(int p, int n) {
    if (n <= 1) return 0;
    while (p < 0 || p >= n) p = p < 0 ? -p : 2 * n - p - 2;
    return p;
}

static inline float smooth(float lo, float hi, float x) {
    float t = clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// 端は外側へ同じ値が続くとみなす双一次補間
static inline float sample(const device float* a, int w, int h, int c, int k, float x, float y) {
    float fx = floor(x), fy = floor(y);
    float u = x - fx, v = y - fy;
    int x0 = clamp(int(fx), 0, w - 1), x1 = clamp(int(fx) + 1, 0, w - 1);
    int y0 = clamp(int(fy), 0, h - 1), y1 = clamp(int(fy) + 1, 0, h - 1);
    float p = mix(a[(y0 * w + x0) * c + k], a[(y0 * w + x1) * c + k], u);
    float q = mix(a[(y1 * w + x0) * c + k], a[(y1 * w + x1) * c + k], u);
    return mix(p, q, v);
}

// 横 / 縦の 1 次元の重みつき和。縮小・ガウス・拡大のどれも、出力 1 点ごとの (位置, 重み) の表で表す。定数: 入力の幅, チャンネル数, 重みの数
kernel void along_x(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], const device int* at [[buffer(2)]],
                    const device float* wt [[buffer(3)]], constant float* p [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int w = int(p[0]), c = int(p[1]), n = int(p[2]);
    for (int k = 0; k < c; ++k) {
        float s = 0;
        for (int i = 0; i < n; ++i) s += wt[g.x * n + i] * in[(int(g.y) * w + at[g.x * n + i]) * c + k];
        out[(g.y * size.x + g.x) * c + k] = s;
    }
}

kernel void along_y(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], const device int* at [[buffer(2)]],
                    const device float* wt [[buffer(3)]], constant float* p [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int w = int(p[0]), c = int(p[1]), n = int(p[2]);
    for (int k = 0; k < c; ++k) {
        float s = 0;
        for (int i = 0; i < n; ++i) s += wt[g.y * n + i] * in[(at[g.y * n + i] * w + int(g.x)) * c + k];
        out[(g.y * size.x + g.x) * c + k] = s;
    }
}

// 2 次元の重みつき和。核は (dx, dy) と重みの並び。定数: 核の点の数, 核の半分の幅
template <int C>
kernel void convolve(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], const device int* at [[buffer(2)]],
                     const device float* wt [[buffer(3)]], constant float* p [[buffer(4)]],
                     uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int n = int(p[0]), m = int(p[1]), w = int(size.x), h = int(size.y), x = int(g.x), y = int(g.y);
    bool inside = x >= m && y >= m && x < w - m && y < h - m;      // 端から離れた画素は、折り返しを調べない
    float s[C] = {};
    for (int i = 0; i < n; ++i) {
        int u = x + at[2 * i], v = y + at[2 * i + 1];
        const device float* q = in + (inside ? v * w + u : reflect101(v, h) * w + reflect101(u, w)) * C;
        for (int k = 0; k < C; ++k) s[k] += wt[i] * q[k];
    }
    for (int k = 0; k < C; ++k) out[(y * w + x) * C + k] = s[k];
}
template [[host_name("convolve1")]] kernel void convolve<1>(const device float*, device float*, const device int*, const device float*, constant float*, uint2, uint2);
template [[host_name("convolve4")]] kernel void convolve<4>(const device float*, device float*, const device int*, const device float*, constant float*, uint2, uint2);
template [[host_name("convolve7")]] kernel void convolve<7>(const device float*, device float*, const device int*, const device float*, constant float*, uint2, uint2);

// 2 チャンネルの最小と最大。定数: ch0 を最大にするか (0/1), 核の点の数。ch1 は常に最大
kernel void morph(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], const device int* at [[buffer(2)]],
                  constant float* p [[buffer(3)]], uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int n = int(p[1]), w = int(size.x), h = int(size.y);
    float flip = p[0] > 0 ? 1.0f : -1.0f;
    float2 m = float2(-INFINITY);
    for (int i = 0; i < n; ++i) {
        int x = int(g.x) + at[2 * i], y = int(g.y) + at[2 * i + 1];
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        int j = (y * w + x) * 2;
        m = max(m, float2(flip * in[j], in[j + 1]));
    }
    int o = (int(g.y) * w + int(g.x)) * 2;
    out[o] = flip * m.x;
    out[o + 1] = m.y;
}

// ---- 幅 [px] を段の番号にし (_level)、素通しのぶんを出力の初めの値にする。定数: 1 / log(段の比)
kernel void level(const device float* width [[buffer(0)]], const device float* L [[buffer(1)]], device float* t [[buffer(2)]],
                  device float* out [[buffer(3)]], constant float* p [[buffer(4)]],
                  uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    float s = width[i];
    t[i] = s < 1.0f ? s * s : 1.0f + log(max(s, 1.0f)) * p[0];
    out[i] = max(1.0f - t[i], 0.0f) * L[i];
}

// ---- 画素ごとの幅でのガウスぼかし (_smooth_by)
kernel void smooth_pack(const device float* L [[buffer(0)]], const device float* w [[buffer(1)]], device float* out [[buffer(2)]],
                        constant float* p [[buffer(3)]], uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    out[2 * i] = L[i] * w[i];
    out[2 * i + 1] = w[i];
}

// 定数: 段の番号
kernel void smooth_add(const device float* a [[buffer(0)]], const device float* L [[buffer(1)]], const device float* t [[buffer(2)]],
                       device float* out [[buffer(3)]], constant float* p [[buffer(4)]],
                       uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    float q = max(1.0f - fabs(t[i] - p[0]), 0.0f);
    if (q > 0) out[i] += q * (a[2 * i + 1] > 1e-4f ? a[2 * i] / max(a[2 * i + 1], 1e-4f) : L[i]);
}

// ---- 画素ごとの広さでの最小と最大 (_local_bounds)。定数: 除く画素に入れる値
kernel void bounds_pack(const device float* L [[buffer(0)]], const device float* w [[buffer(1)]], device float* out [[buffer(2)]],
                        constant float* p [[buffer(3)]], uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    out[2 * i] = w[i] > 0 ? L[i] : p[0];
    out[2 * i + 1] = w[i] > 0 ? L[i] : -p[0];
}

kernel void bounds_add(const device float* a [[buffer(0)]], const device float* L [[buffer(1)]], const device float* t [[buffer(2)]],
                       device float* lo [[buffer(3)]], device float* hi [[buffer(4)]], constant float* p [[buffer(5)]],
                       uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    float q = max(1.0f - fabs(t[i] - p[0]), 0.0f);
    lo[i] += q * min(a[2 * i], L[i]);
    hi[i] += q * max(a[2 * i + 1], L[i]);
}

// ---- 柔らかくする層 (_layers)。a は 色×重み, 重み, 失われた明るさ×重み。定数: 層の番号, チャンネル数 (4 か 7)
kernel void layer_pack(const device float* I [[buffer(0)]], const device float* lost [[buffer(1)]], const device float* w [[buffer(2)]],
                       const device float* t [[buffer(3)]], device float* a [[buffer(4)]], constant float* p [[buffer(5)]],
                       uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    int c = int(p[1]);
    float m = max(1.0f - fabs(t[i] - p[0]), 0.0f) * w[i];
    device float* o = a + i * c;
    for (int k = 0; k < 3; ++k) o[k] = I[3 * i + k] * m;
    o[3] = m;
    for (int k = 4; k < c; ++k) o[k] = lost[3 * i + k - 4] * m;
}

// 定数: 層の番号, チャンネル数, 層の半径
kernel void layer_add(const device float* a [[buffer(0)]], const device float* accept [[buffer(1)]], const device float* R [[buffer(2)]],
                      const device float* reach [[buffer(3)]], device float* sum [[buffer(4)]], constant float* p [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint i = g.y * size.x + g.x;
    int c = int(p[1]);
    float v = p[0] == 0 ? 1.0f : max(accept[i], 1.0f - smooth(1.5f, 3.0f, p[2] / max(R[i], 0.5f))) * reach[i];
    for (int k = 0; k < c; ++k) sum[i * c + k] += a[i * c + k] * v;
}

// ---- 細い線を探す (fine_lines._search)。q は (明るい線, 暗い線) の差、thin は細さ
// 定数: sinθ, cosθ, 細さを見る位置, 両側の位置 ×2, 細さの範囲 ×2
kernel void line_sides(const device float* a [[buffer(0)]], device float* q [[buffer(1)]], device float* thin [[buffer(2)]],
                       constant float* p [[buffer(3)]], uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int w = int(size.x), h = int(size.y), i = int(g.y) * w + int(g.x);
    float d[3][2];
    for (int k = 0; k < 3; ++k) {
        float dx = -p[2 + k] * p[0], dy = p[2 + k] * p[1];
        d[k][0] = a[i] - sample(a, w, h, 1, 0, float(g.x) + dx, float(g.y) + dy);
        d[k][1] = a[i] - sample(a, w, h, 1, 0, float(g.x) - dx, float(g.y) - dy);
    }
    for (int s = 0; s < 2; ++s) {
        float f = s == 0 ? 1.0f : -1.0f;
        float by = min(f * d[0][0], f * d[0][1]);
        float v = max(max(min(f * d[1][0], f * d[1][1]), min(f * d[2][0], f * d[2][1])), 0.0f);
        q[2 * i + s] = v;
        thin[2 * i + s] = smooth(p[5], p[6], by / max(v, 1e-6f));
    }
}

// found は (強さ, 細い線の強さ, 向き, 暗いか)。定数: sinθ, cosθ, 向きの番号, 調べる差の下限
kernel void line_keep(const device float* q [[buffer(0)]], const device float* thin [[buffer(1)]], const device float* wide [[buffer(2)]],
                      const device float* step [[buffer(3)]], device float* found [[buffer(4)]], constant float* p [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    int w = int(size.x), h = int(size.y), i = int(g.y) * w + int(g.x);
    device float* o = found + 4 * i;
    for (int s = 0; s < 2; ++s) {
        float v = q[2 * i + s];
        if (v <= p[3]) continue;
        float n[4];
        for (int k = 0; k < 4; ++k) {
            float m = float(k < 2 ? k - 2 : k - 1) * step[i];
            n[k] = sample(wide, w, h, 2, s, float(g.x) + m * p[1], float(g.y) + m * p[0]);
        }
        v = min(v, max(min(n[1], n[2]), max(min(n[2], n[3]), min(n[1], n[0]))));
        if (v > o[0]) {
            o[0] = v;
            o[2] = p[2];
            o[3] = float(s);
        }
        o[1] = max(o[1], v * thin[2 * i + s]);
    }
}
)METAL";

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    std::mutex lock;
    std::string error;
};

std::string message(NSError* e, const char* other) {
    return e ? [[e localizedDescription] UTF8String] : other;
}

Context& context() {
    static Context c;
    static std::once_flag once;
    std::call_once(once, []() {
        @autoreleasepool {
            c.device = MTLCreateSystemDefaultDevice();
            if (!c.device) {
                c.error = "Metal device is unavailable";
                return;
            }
            NSError* e = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;      // CPU 版と同じ順に計算する
            c.library = [c.device newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:options error:&e];
            c.queue = [c.device newCommandQueue];
            if (!c.library || !c.queue) c.error = message(e, "Metal library or queue is unavailable");
        }
    });
    if (!c.error.empty()) throw std::runtime_error(c.error);
    return c;
}

id<MTLComputePipelineState> pipeline(Context& c, const std::string& name) {
    std::lock_guard<std::mutex> hold(c.lock);
    auto it = c.pipelines.find(name);
    if (it != c.pipelines.end()) return it->second;
    NSError* e = nil;
    id<MTLFunction> f = [c.library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) throw std::runtime_error("unknown Metal kernel: " + name);
    id<MTLComputePipelineState> p = [c.device newComputePipelineStateWithFunction:f error:&e];
    if (!p) throw std::runtime_error(message(e, "Metal pipeline error"));
    return c.pipelines[name] = p;
}

using Step = std::tuple<std::string, std::vector<py::array>, std::vector<float>, int, int>;

// 戻り値は GPU が計算していた秒数
double run(const std::vector<Step>& steps) {
    double seconds = 0;
    Context& c = context();
    @autoreleasepool {
        id<MTLCommandBuffer> commands = [c.queue commandBuffer];
        std::map<const void*, BufferBinding> bound;      // 同じ配列は同じバッファにし、実行の順序を Metal に守らせる
        for (const auto& [name, arrays, constants, width, height] : steps) {
            id<MTLComputePipelineState> p = pipeline(c, name);
            id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
            [enc setComputePipelineState:p];
            NSUInteger k = 0;
            for (const py::array& a : arrays) {
                if (!(a.flags() & py::array::c_style)) {
                    [enc endEncoding];
                    throw std::invalid_argument("arrays must be C-contiguous");
                }
                auto it = bound.find(a.data());
                if (it == bound.end()) {
                    BufferBinding b{};
                    if (!make_no_copy_binding(c.device, const_cast<void*>(a.data()), a.nbytes(), &b)) {
                        [enc endEncoding];
                        throw std::runtime_error("failed to share an array with Metal");
                    }
                    it = bound.emplace(a.data(), b).first;
                }
                [enc setBuffer:it->second.buffer offset:it->second.offset atIndex:k++];
            }
            [enc setBytes:constants.data() length:constants.size() * sizeof(float) atIndex:k];
            NSUInteger tw = p.threadExecutionWidth;
            NSUInteger th = std::min<NSUInteger>(16, p.maxTotalThreadsPerThreadgroup / tw);
            [enc dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
            [enc endEncoding];
        }
        [commands commit];
        {
            py::gil_scoped_release release;
            [commands waitUntilCompleted];
        }
        if (commands.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(message(commands.error, "Metal command failed"));
        }
        seconds = commands.GPUEndTime - commands.GPUStartTime;
    }
    return seconds;
}

bool metal_available() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}

}  // namespace

PYBIND11_MODULE(_bokeh_character_metal, m) {
    m.def("metal_available", &metal_available);
    m.def("run", &run);
}
