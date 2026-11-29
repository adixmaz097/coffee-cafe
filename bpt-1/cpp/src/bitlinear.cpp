// BPT-1 BitLinear W1.58A8 kernels
// BitNet b1.58 (arXiv:2402.17764) absmean weights + absmax activations.
// Inference packs ternary weights; dot product is integer accumulation.
#include "bpt1/bitlinear.h"
#include <algorithm>
#include <cmath>

namespace bpt1 {

std::vector<uint8_t> pack_ternary(const std::vector<int8_t>& w) {
    std::vector<uint8_t> packed((w.size() + 3) / 4, 0);
    for (size_t i = 0; i < w.size(); ++i) {
        uint8_t code = (w[i] < 0) ? 0 : (w[i] == 0 ? 1 : 2);
        packed[i / 4] |= (uint8_t)(code << ((i % 4) * 2));
    }
    return packed;
}

std::vector<int8_t> unpack_ternary(const std::vector<uint8_t>& packed, size_t n) {
    std::vector<int8_t> w(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t code = (packed[i / 4] >> ((i % 4) * 2)) & 0x3;
        w[i] = (code == 0) ? -1 : (code == 1 ? 0 : 1);
    }
    return w;
}

AbsMeanResult absmean_quantize(const std::vector<float>& w) {
    AbsMeanResult r;
    r.w_b.resize(w.size());
    double sum = 0;
    for (float v : w) sum += std::abs(v);
    r.gamma = (float)(sum / std::max<size_t>(1, w.size()));
    if (r.gamma < 1e-8f) r.gamma = 1e-8f;
    for (size_t i = 0; i < w.size(); ++i) {
        float u = w[i] / r.gamma;
        float q = std::round(u);
        q = std::max(-1.0f, std::min(1.0f, q));  // RoundClip
        r.w_b[i] = (int8_t)q;
    }
    return r;
}

AbsMaxResult absmax_quantize(const std::vector<float>& x) {
    AbsMaxResult r;
    r.x_q.resize(x.size());
    float mx = 0;
    for (float v : x) mx = std::max(mx, std::abs(v));
    r.scale = mx / 127.0f;
    if (r.scale < 1e-8f) r.scale = 1e-8f;
    for (size_t i = 0; i < x.size(); ++i) {
        float q = std::round(x[i] / r.scale);
        q = std::max(-127.0f, std::min(127.0f, q));
        r.x_q[i] = (int8_t)q;
    }
    return r;
}

float bitlinear_dot(const std::vector<int8_t>& x_q, float scale_x,
                    const std::vector<int8_t>& w_b, float gamma_w) {
    // Integer accumulation (bitnet.cpp style). Ternary * INT8 stays exact in int32.
    int32_t acc = 0;
    size_t n = std::min(x_q.size(), w_b.size());
    for (size_t i = 0; i < n; ++i) acc += (int32_t)x_q[i] * (int32_t)w_b[i];
    return (float)acc * scale_x * gamma_w;
}

}  // namespace bpt1
