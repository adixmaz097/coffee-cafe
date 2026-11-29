#pragma once
// BitLinear W1.58A8 — BitNet b1.58 (arXiv:2402.17764, Sec. 2) +
// BitNet b1.58 2B4T (arXiv:2504.12285, Sec. 2, Sec. 5).
// Weights: ternary {-1,0,+1} via absmean. Activations: INT8 via absmax per-token.
// Inference: packed ternary + INT8 dot product (bitnet.cpp style).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bpt1 {

// Pack ternary weights {-1,0,+1} into 2 bits per weight (4 per byte).
// Encoding: 0 -> -1, 1 -> 0, 2 -> +1.
std::vector<uint8_t> pack_ternary(const std::vector<int8_t>& w);
std::vector<int8_t> unpack_ternary(const std::vector<uint8_t>& packed, size_t n);

// Absmean quantization (training forward): W_b = RoundClip(W / gamma, -1, 1)
// gamma = mean(|W|). Returns quantized weights + scale.
struct AbsMeanResult {
    std::vector<int8_t> w_b;  // ternary
    float gamma = 1.0f;
};
AbsMeanResult absmean_quantize(const std::vector<float>& w);

// Absmax per-token activation quantization to INT8.
// Returns quantized ints + scale (max_abs / 127).
struct AbsMaxResult {
    std::vector<int8_t> x_q;
    float scale = 1.0f;
};
AbsMaxResult absmax_quantize(const std::vector<float>& x);

// W1.58A8 dot product: sum(x_q * w_b) * (scale_x * gamma_w)
// Implemented with integer accumulation (bitnet.cpp style).
float bitlinear_dot(const std::vector<int8_t>& x_q, float scale_x,
                    const std::vector<int8_t>& w_b, float gamma_w);

// Straight-Through Estimator clip mask: 1 if |u| < 1 else 0 (training).
inline float ste_mask(float u) { return (u > -1.0f && u < 1.0f) ? 1.0f : 0.0f; }

}  // namespace bpt1
