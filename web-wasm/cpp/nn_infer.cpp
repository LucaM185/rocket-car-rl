// INT8 per-channel quantized inference engine for Rocket Car RL (RCN1 binary format).
// Matches rocket_car/ppo.py VisionEncoder, PeriVisionEncoder, MinGRUBlock, and ActorCritic math 100%.
// Uses WebAssembly SIMD128 when available; zero heap allocations inside nn_act_batch.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WASM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WASM_EXPORT
#endif

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

extern "C" {
int sim_get_num_cars();
const float* sim_get_obs();
const float* sim_get_lidar();
const float* sim_get_peri_lidar();
}

namespace {

constexpr uint32_t RCN1_MAGIC = 0x314E4352u;  // "RCN1" little-endian
constexpr uint32_t FLAG_USE_VISION = 1u << 0;
constexpr uint32_t FLAG_USE_PERI = 1u << 1;
constexpr uint32_t FLAG_COORD_CONV = 1u << 2;
constexpr uint32_t FLAG_USE_MEMORY = 1u << 3;

constexpr int LIDAR_GRID = 16;
constexpr int LIDAR_DIM = 256;
constexpr int PERI_EL = 12;
constexpr int PERI_AZ = 48;
constexpr int PERI_DIM = 576;

inline bool read_bytes(const unsigned char* data, size_t len, size_t& off, void* dst, size_t n) {
    if (off + n > len) return false;
    std::memcpy(dst, data + off, n);
    off += n;
    return true;
}

inline bool read_u32(const unsigned char* data, size_t len, size_t& off, uint32_t& out) {
    return read_bytes(data, len, off, &out, 4);
}

inline bool read_f32(const unsigned char* data, size_t len, size_t& off, float& out) {
    return read_bytes(data, len, off, &out, 4);
}

inline bool read_f32_vec(const unsigned char* data, size_t len, size_t& off, std::vector<float>& out, size_t count) {
    out.resize(count);
    return count == 0 || read_bytes(data, len, off, out.data(), count * 4);
}

struct QTensor {
    uint32_t n_out = 0;
    uint32_t n_in = 0;
    std::vector<float> scales;   // [n_out]
    std::vector<int8_t> weights; // [n_out * n_in]
    std::vector<float> bias;     // [n_out]

    bool load(const unsigned char* data, size_t len, size_t& off) {
        if (!read_u32(data, len, off, n_out)) return false;
        if (!read_u32(data, len, off, n_in)) return false;
        if (n_out == 0 || n_in == 0) return false;
        size_t wcount = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
        if (wcount / n_in != n_out) return false;
        if (!read_f32_vec(data, len, off, scales, n_out)) return false;
        weights.resize(wcount);
        if (!read_bytes(data, len, off, weights.data(), wcount)) return false;
        if (!read_f32_vec(data, len, off, bias, n_out)) return false;
        return true;
    }
};

inline float dot_i8_f32(const int8_t* w, const float* x, uint32_t n) {
    uint32_t k = 0;
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    v128_t acc2 = wasm_f32x4_splat(0.0f);
    v128_t acc3 = wasm_f32x4_splat(0.0f);
    for (; k + 16 <= n; k += 16) {
        v128_t wi8 = wasm_v128_load(w + k);
        v128_t wi16_lo = wasm_i16x8_extend_low_i8x16(wi8);
        v128_t wi16_hi = wasm_i16x8_extend_high_i8x16(wi8);

        v128_t wf0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wi16_lo));
        v128_t wf1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wi16_lo));
        v128_t wf2 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wi16_hi));
        v128_t wf3 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wi16_hi));

        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wf0, wasm_v128_load(x + k)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wf1, wasm_v128_load(x + k + 4)));
        acc2 = wasm_f32x4_add(acc2, wasm_f32x4_mul(wf2, wasm_v128_load(x + k + 8)));
        acc3 = wasm_f32x4_add(acc3, wasm_f32x4_mul(wf3, wasm_v128_load(x + k + 12)));
    }
    v128_t acc = wasm_f32x4_add(wasm_f32x4_add(acc0, acc1), wasm_f32x4_add(acc2, acc3));
    float sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
                wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
#else
    float sum = 0.0f;
#endif
    for (; k < n; ++k) {
        sum += static_cast<float>(w[k]) * x[k];
    }
    return sum;
}

inline void linear_q_raw(const QTensor& q, const float* x, float* out) {
    const uint32_t n_out = q.n_out;
    const uint32_t n_in = q.n_in;
    const int8_t* w = q.weights.data();
    const float* s = q.scales.data();
    const float* b = q.bias.data();
    for (uint32_t o = 0; o < n_out; ++o) {
        out[o] = dot_i8_f32(w + o * n_in, x, n_in) * s[o] + b[o];
    }
}

inline void linear_q_tanh(const QTensor& q, const float* x, float* out) {
    const uint32_t n_out = q.n_out;
    const uint32_t n_in = q.n_in;
    const int8_t* w = q.weights.data();
    const float* s = q.scales.data();
    const float* b = q.bias.data();
    for (uint32_t o = 0; o < n_out; ++o) {
        out[o] = std::tanh(dot_i8_f32(w + o * n_in, x, n_in) * s[o] + b[o]);
    }
}

inline void conv3x3_s2_relu(
    const QTensor& q,
    const float* padded, int in_ch, int pad_h, int pad_w,
    float* out, int out_h, int out_w
) {
    const int out_ch = static_cast<int>(q.n_out);
    const int8_t* w_all = q.weights.data();
    const float* s_all = q.scales.data();
    const float* b_all = q.bias.data();
    const int kstride = in_ch * 9;

    for (int oc = 0; oc < out_ch; ++oc) {
        const int8_t* w_oc = w_all + oc * kstride;
        const float sc = s_all[oc];
        const float bi = b_all[oc];
        float* dst_c = out + oc * out_h * out_w;

        for (int oh = 0; oh < out_h; ++oh) {
            const int ih = oh * 2;
            for (int ow = 0; ow < out_w; ++ow) {
                const int iw = ow * 2;
                float acc = 0.0f;
                for (int ic = 0; ic < in_ch; ++ic) {
                    const float* p = padded + ic * pad_h * pad_w;
                    const int8_t* wc = w_oc + ic * 9;
                    const float* r0 = p + (ih + 0) * pad_w + iw;
                    const float* r1 = p + (ih + 1) * pad_w + iw;
                    const float* r2 = p + (ih + 2) * pad_w + iw;
                    acc += static_cast<float>(wc[0]) * r0[0] +
                           static_cast<float>(wc[1]) * r0[1] +
                           static_cast<float>(wc[2]) * r0[2] +
                           static_cast<float>(wc[3]) * r1[0] +
                           static_cast<float>(wc[4]) * r1[1] +
                           static_cast<float>(wc[5]) * r1[2] +
                           static_cast<float>(wc[6]) * r2[0] +
                           static_cast<float>(wc[7]) * r2[1] +
                           static_cast<float>(wc[8]) * r2[2];
                }
                float v = acc * sc + bi;
                dst_c[oh * out_w + ow] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

inline void pad_zero_2d(const float* src, int ch, int h, int w, float* dst) {
    const int ph = h + 2;
    const int pw = w + 2;
    for (int c = 0; c < ch; ++c) {
        const float* s = src + c * h * w;
        float* d = dst + c * ph * pw;
        std::memset(d, 0, static_cast<size_t>(ph * pw) * sizeof(float));
        for (int r = 0; r < h; ++r) {
            std::memcpy(d + (r + 1) * pw + 1, s + r * w, static_cast<size_t>(w) * sizeof(float));
        }
    }
}

// Horizontal circular wrap + vertical constant 1.0f pad (matches PeriVisionEncoder)
inline void pad_peri_2d(const float* src, int ch, int h, int w, float* dst) {
    const int ph = h + 2;
    const int pw = w + 2;
    for (int c = 0; c < ch; ++c) {
        const float* s = src + c * h * w;
        float* d = dst + c * ph * pw;
        // Top and bottom rows = 1.0f (including corners, matching PyTorch pad order: circular X then const 1.0 Y)
        for (int x = 0; x < pw; ++x) {
            d[x] = 1.0f;
            d[(ph - 1) * pw + x] = 1.0f;
        }
        for (int r = 0; r < h; ++r) {
            const float* sr = s + r * w;
            float* dr = d + (r + 1) * pw;
            dr[0] = sr[w - 1];
            std::memcpy(dr + 1, sr, static_cast<size_t>(w) * sizeof(float));
            dr[w + 1] = sr[0];
        }
    }
}

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = std::exp(x);
    return z / (1.0f + z);
}

struct ModelState {
    bool loaded = false;
    uint32_t flags = 0;
    uint32_t obs_dim = 0;
    uint32_t act_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t vision_dim = 0;
    uint32_t peri_dim = 0;
    uint32_t mem_dim = 0;
    float vision_scale = 1.0f;

    bool use_vision = false;
    bool use_peri = false;
    bool coord_conv = false;
    bool use_memory = false;

    uint32_t vis_in_ch = 1;
    uint32_t vis_c1 = 8;
    uint32_t vis_c2 = 16;
    uint32_t base_in = 0;
    uint32_t in_dim = 0;

    std::vector<float> obs_mean;
    std::vector<float> obs_inv_std;
    float obs_clip = 10.0f;

    QTensor vis_conv1, vis_conv2, vis_fc;
    QTensor peri_conv1, peri_conv2, peri_fc;
    QTensor mingru_proj;
    std::vector<float> norm_w, norm_b;
    QTensor fc0, fc1, fc2;

    // Preallocated scratch buffers (zero malloc in nn_act_batch)
    std::vector<float> vis_in_pad;   // [vis_in_ch * 18 * 18] (coord_conv planes pre-populated!)
    std::vector<float> vis_c1_out;   // [vis_c1 * 8 * 8]
    std::vector<float> vis_c1_pad;   // [vis_c1 * 10 * 10]
    std::vector<float> vis_c2_out;   // [vis_c2 * 4 * 4]

    std::vector<float> peri_in_pad;  // [1 * 14 * 50]
    std::vector<float> peri_c1_out;  // [8 * 6 * 24]
    std::vector<float> peri_c1_pad;  // [8 * 8 * 26]
    std::vector<float> peri_c2_out;  // [16 * 3 * 12]
    std::vector<float> peri_pool;    // [16 * 2 * 4 = 128]

    std::vector<float> feat_in;      // [in_dim] = [obs_normed, vf, pf, h_out]
    std::vector<float> gru_zh;       // [2 * mem_dim]
    std::vector<float> h0_buf;       // [hidden_dim]
    std::vector<float> h1_buf;       // [hidden_dim]

    // Per-car recurrent hidden state
    int capacity_cars = 0;
    std::vector<float> hidden_states;  // [capacity_cars * mem_dim]
};

ModelState g_nn;

void allocate_nn_scratch() {
    g_nn.vis_in_pad.assign(static_cast<size_t>(g_nn.vis_in_ch) * 18 * 18, 0.0f);
    if (g_nn.use_vision && g_nn.coord_conv) {
        // PyTorch: ys = linspace(-1, 1, 16), xs = linspace(-1, 1, 16),
        //          yy, xx = meshgrid(ys, xs, indexing='ij'), stack([xx, yy], dim=0)
        // Channel 0 = lidar depth, Channel 1 = xx (col coord), Channel 2 = yy (row coord).
        float* ch1 = g_nn.vis_in_pad.data() + 1 * 18 * 18;
        float* ch2 = g_nn.vis_in_pad.data() + 2 * 18 * 18;
        for (int r = 0; r < LIDAR_GRID; ++r) {
            float y = -1.0f + 2.0f * (static_cast<float>(r) / static_cast<float>(LIDAR_GRID - 1));
            for (int c = 0; c < LIDAR_GRID; ++c) {
                float x = -1.0f + 2.0f * (static_cast<float>(c) / static_cast<float>(LIDAR_GRID - 1));
                ch1[(r + 1) * 18 + (c + 1)] = x;
                ch2[(r + 1) * 18 + (c + 1)] = y;
            }
        }
    }
    g_nn.vis_c1_out.assign(static_cast<size_t>(g_nn.vis_c1) * 8 * 8, 0.0f);
    g_nn.vis_c1_pad.assign(static_cast<size_t>(g_nn.vis_c1) * 10 * 10, 0.0f);
    g_nn.vis_c2_out.assign(static_cast<size_t>(g_nn.vis_c2) * 4 * 4, 0.0f);

    g_nn.peri_in_pad.assign(1 * 14 * 50, 0.0f);
    g_nn.peri_c1_out.assign(8 * 6 * 24, 0.0f);
    g_nn.peri_c1_pad.assign(8 * 8 * 26, 0.0f);
    g_nn.peri_c2_out.assign(16 * 3 * 12, 0.0f);
    g_nn.peri_pool.assign(16 * 2 * 4, 0.0f);

    g_nn.feat_in.assign(g_nn.in_dim, 0.0f);
    g_nn.gru_zh.assign(static_cast<size_t>(g_nn.mem_dim) * 2, 0.0f);
    g_nn.h0_buf.assign(g_nn.hidden_dim, 0.0f);
    g_nn.h1_buf.assign(g_nn.hidden_dim, 0.0f);

    int n = sim_get_num_cars();
    if (n < 1) n = 1;
    g_nn.capacity_cars = n;
    g_nn.hidden_states.assign(static_cast<size_t>(n) * g_nn.mem_dim, 0.0f);
}

}  // namespace

extern "C" {

void nn_ensure_capacity(int num_cars) {
    if (!g_nn.loaded || !g_nn.use_memory || g_nn.mem_dim == 0) return;
    if (num_cars > g_nn.capacity_cars) {
        g_nn.capacity_cars = num_cars;
        g_nn.hidden_states.assign(static_cast<size_t>(num_cars) * g_nn.mem_dim, 0.0f);
    }
}

WASM_EXPORT int nn_load_model(const unsigned char* data, int byte_len) {
    if (!data || byte_len < 36) return 0;
    size_t len = static_cast<size_t>(byte_len);
    size_t off = 0;

    uint32_t magic = 0;
    if (!read_u32(data, len, off, magic) || magic != RCN1_MAGIC) return 0;

    ModelState m;
    if (!read_u32(data, len, off, m.flags)) return 0;
    if (!read_u32(data, len, off, m.obs_dim)) return 0;
    if (!read_u32(data, len, off, m.act_dim)) return 0;
    if (!read_u32(data, len, off, m.hidden_dim)) return 0;
    if (!read_u32(data, len, off, m.vision_dim)) return 0;
    if (!read_u32(data, len, off, m.peri_dim)) return 0;
    if (!read_u32(data, len, off, m.mem_dim)) return 0;
    if (!read_f32(data, len, off, m.vision_scale)) return 0;

    m.use_vision = (m.flags & FLAG_USE_VISION) != 0;
    m.use_peri = (m.flags & FLAG_USE_PERI) != 0;
    m.coord_conv = (m.flags & FLAG_COORD_CONV) != 0;
    m.use_memory = (m.flags & FLAG_USE_MEMORY) != 0;

    m.vis_in_ch = m.coord_conv ? 3u : 1u;
    m.vis_c1 = m.coord_conv ? 16u : 8u;
    m.vis_c2 = m.coord_conv ? 32u : 16u;
    if (!m.use_vision) m.vision_dim = 0;
    if (!m.use_peri) m.peri_dim = 0;
    if (!m.use_memory) m.mem_dim = 0;

    m.base_in = m.obs_dim + m.vision_dim + m.peri_dim;
    m.in_dim = m.base_in + m.mem_dim;

    if (m.obs_dim == 0 || m.act_dim == 0 || m.hidden_dim == 0) return 0;

    if (!read_f32_vec(data, len, off, m.obs_mean, m.obs_dim)) return 0;
    if (!read_f32_vec(data, len, off, m.obs_inv_std, m.obs_dim)) return 0;
    if (!read_f32(data, len, off, m.obs_clip)) return 0;

    if (m.use_vision) {
        if (!m.vis_conv1.load(data, len, off)) return 0;
        if (m.vis_conv1.n_out != m.vis_c1 || m.vis_conv1.n_in != m.vis_in_ch * 9u) return 0;
        if (!m.vis_conv2.load(data, len, off)) return 0;
        if (m.vis_conv2.n_out != m.vis_c2 || m.vis_conv2.n_in != m.vis_c1 * 9u) return 0;
        if (!m.vis_fc.load(data, len, off)) return 0;
        if (m.vis_fc.n_out != m.vision_dim || m.vis_fc.n_in != m.vis_c2 * 16u) return 0;
    }

    if (m.use_peri) {
        if (!m.peri_conv1.load(data, len, off)) return 0;
        if (m.peri_conv1.n_out != 8u || m.peri_conv1.n_in != 9u) return 0;
        if (!m.peri_conv2.load(data, len, off)) return 0;
        if (m.peri_conv2.n_out != 16u || m.peri_conv2.n_in != 8u * 9u) return 0;
        if (!m.peri_fc.load(data, len, off)) return 0;
        if (m.peri_fc.n_out != m.peri_dim || m.peri_fc.n_in != 128u) return 0;
    }

    if (m.use_memory) {
        if (!m.mingru_proj.load(data, len, off)) return 0;
        if (m.mingru_proj.n_out != 2u * m.mem_dim || m.mingru_proj.n_in != m.base_in) return 0;
        if (!read_f32_vec(data, len, off, m.norm_w, m.mem_dim)) return 0;
        if (!read_f32_vec(data, len, off, m.norm_b, m.mem_dim)) return 0;
    }

    if (!m.fc0.load(data, len, off)) return 0;
    if (m.fc0.n_out != m.hidden_dim || m.fc0.n_in != m.in_dim) return 0;
    if (!m.fc1.load(data, len, off)) return 0;
    if (m.fc1.n_out != m.hidden_dim || m.fc1.n_in != m.hidden_dim) return 0;
    if (!m.fc2.load(data, len, off)) return 0;
    if (m.fc2.n_out != m.act_dim || m.fc2.n_in != m.hidden_dim) return 0;

    m.loaded = true;
    g_nn = std::move(m);
    allocate_nn_scratch();
    return 1;
}

WASM_EXPORT int nn_is_loaded() {
    return g_nn.loaded ? 1 : 0;
}

WASM_EXPORT void nn_reset_hidden() {
    std::fill(g_nn.hidden_states.begin(), g_nn.hidden_states.end(), 0.0f);
}

WASM_EXPORT void nn_reset_hidden_car(int car_idx) {
    if (!g_nn.loaded || !g_nn.use_memory || g_nn.mem_dim == 0) return;
    if (car_idx < 0 || car_idx >= g_nn.capacity_cars) return;
    float* h = g_nn.hidden_states.data() + static_cast<size_t>(car_idx) * g_nn.mem_dim;
    std::memset(h, 0, static_cast<size_t>(g_nn.mem_dim) * sizeof(float));
}

WASM_EXPORT void nn_act_batch(float* out_actions) {
    if (!g_nn.loaded || !out_actions) return;
    const int n = sim_get_num_cars();
    if (n <= 0) return;

    const float* obs_all = sim_get_obs();
    const float* lidar_all = sim_get_lidar();
    const float* peri_all = sim_get_peri_lidar();

    const uint32_t obs_dim = g_nn.obs_dim;
    const uint32_t act_dim = g_nn.act_dim;
    const uint32_t vis_dim = g_nn.vision_dim;
    const uint32_t peri_dim = g_nn.peri_dim;
    const uint32_t mem_dim = g_nn.mem_dim;
    const uint32_t base_in = g_nn.base_in;
    const float vis_scale = g_nn.vision_scale;
    const float clip_val = g_nn.obs_clip;
    const float* obs_mean = g_nn.obs_mean.data();
    const float* obs_inv_std = g_nn.obs_inv_std.data();

    float* feat = g_nn.feat_in.data();
    float* h0 = g_nn.h0_buf.data();
    float* h1 = g_nn.h1_buf.data();

    for (int i = 0; i < n; ++i) {
        // 1. Normalize obs
        const float* obs_i = obs_all + static_cast<size_t>(i) * obs_dim;
        for (uint32_t j = 0; j < obs_dim; ++j) {
            float v = (obs_i[j] - obs_mean[j]) * obs_inv_std[j];
            if (v < -clip_val) v = -clip_val;
            else if (v > clip_val) v = clip_val;
            feat[j] = v;
        }

        // 2. Vision encoder (16x16 forward fovea)
        uint32_t cursor = obs_dim;
        if (g_nn.use_vision) {
            const float* lidar_i = lidar_all + static_cast<size_t>(i) * LIDAR_DIM;
            float* ch0 = g_nn.vis_in_pad.data();
            // Border is already 0.0f from allocation; write inner 16x16
            for (int r = 0; r < LIDAR_GRID; ++r) {
                std::memcpy(ch0 + (r + 1) * 18 + 1, lidar_i + r * LIDAR_GRID,
                            LIDAR_GRID * sizeof(float));
            }
            conv3x3_s2_relu(g_nn.vis_conv1, ch0, static_cast<int>(g_nn.vis_in_ch), 18, 18,
                            g_nn.vis_c1_out.data(), 8, 8);
            pad_zero_2d(g_nn.vis_c1_out.data(), static_cast<int>(g_nn.vis_c1), 8, 8,
                        g_nn.vis_c1_pad.data());
            conv3x3_s2_relu(g_nn.vis_conv2, g_nn.vis_c1_pad.data(), static_cast<int>(g_nn.vis_c1), 10, 10,
                            g_nn.vis_c2_out.data(), 4, 4);
            float* vf = feat + cursor;
            linear_q_tanh(g_nn.vis_fc, g_nn.vis_c2_out.data(), vf);
            if (vis_scale != 1.0f) {
                for (uint32_t j = 0; j < vis_dim; ++j) vf[j] *= vis_scale;
            }
            cursor += vis_dim;
        }

        // 3. Peripheral encoder (48x12 360-deg circular wrap X, const 1.0f pad Y)
        if (g_nn.use_peri) {
            const float* peri_i = peri_all + static_cast<size_t>(i) * PERI_DIM;
            pad_peri_2d(peri_i, 1, PERI_EL, PERI_AZ, g_nn.peri_in_pad.data());
            conv3x3_s2_relu(g_nn.peri_conv1, g_nn.peri_in_pad.data(), 1, 14, 50,
                            g_nn.peri_c1_out.data(), 6, 24);
            pad_peri_2d(g_nn.peri_c1_out.data(), 8, 6, 24, g_nn.peri_c1_pad.data());
            conv3x3_s2_relu(g_nn.peri_conv2, g_nn.peri_c1_pad.data(), 8, 8, 26,
                            g_nn.peri_c2_out.data(), 3, 12);

            // AdaptiveAvgPool2d((2, 4)) matching PyTorch exact floor/ceil windows:
            //   H=3 -> outH=2: row 0 = [0,2), row 1 = [1,3)
            //   W=12 -> outW=4: [0,3), [3,6), [6,9), [9,12)
            const float* src = g_nn.peri_c2_out.data();
            float* pool = g_nn.peri_pool.data();
            constexpr float inv6 = 1.0f / 6.0f;
            for (int c = 0; c < 16; ++c) {
                const float* sc = src + c * 36;
                float* dc = pool + c * 8;
                for (int oh = 0; oh < 2; ++oh) {
                    const int r0 = oh;      // 0 or 1
                    const int r1 = oh + 1;  // 1 or 2
                    for (int ow = 0; ow < 4; ++ow) {
                        const int c0 = ow * 3;
                        float sum = sc[r0 * 12 + c0] + sc[r0 * 12 + c0 + 1] + sc[r0 * 12 + c0 + 2] +
                                    sc[r1 * 12 + c0] + sc[r1 * 12 + c0 + 1] + sc[r1 * 12 + c0 + 2];
                        dc[oh * 4 + ow] = sum * inv6;
                    }
                }
            }

            float* pf = feat + cursor;
            linear_q_tanh(g_nn.peri_fc, pool, pf);
            if (vis_scale != 1.0f) {
                for (uint32_t j = 0; j < peri_dim; ++j) pf[j] *= vis_scale;
            }
            cursor += peri_dim;
        }

        // 4. MinGRU memory block
        if (g_nn.use_memory && i < g_nn.capacity_cars) {
            float* h_state = g_nn.hidden_states.data() + static_cast<size_t>(i) * mem_dim;
            float* zh = g_nn.gru_zh.data();
            linear_q_raw(g_nn.mingru_proj, feat, zh);

            float mean = 0.0f;
            for (uint32_t j = 0; j < mem_dim; ++j) {
                float z = sigmoid_f32(zh[j]);
                float ht = std::tanh(zh[mem_dim + j]);
                float hn = (1.0f - z) * h_state[j] + z * ht;
                h_state[j] = hn;
                mean += hn;
            }
            mean /= static_cast<float>(mem_dim);

            float var = 0.0f;
            for (uint32_t j = 0; j < mem_dim; ++j) {
                float d = h_state[j] - mean;
                var += d * d;
            }
            var /= static_cast<float>(mem_dim);
            const float inv_std = 1.0f / std::sqrt(var + 1e-5f);

            float* h_out = feat + base_in;
            const float* nw = g_nn.norm_w.data();
            const float* nb = g_nn.norm_b.data();
            for (uint32_t j = 0; j < mem_dim; ++j) {
                h_out[j] = (h_state[j] - mean) * inv_std * nw[j] + nb[j];
            }
        }

        // 5. Actor MLP: fc0 (tanh) -> fc1 (tanh) -> fc2 -> clamp [-1, 1]
        linear_q_tanh(g_nn.fc0, feat, h0);
        linear_q_tanh(g_nn.fc1, h0, h1);
        float* act_out = out_actions + static_cast<size_t>(i) * act_dim;
        linear_q_raw(g_nn.fc2, h1, act_out);
        for (uint32_t j = 0; j < act_dim; ++j) {
            float v = act_out[j];
            if (v < -1.0f) v = -1.0f;
            else if (v > 1.0f) v = 1.0f;
            act_out[j] = v;
        }
    }
}

}  // extern "C"
