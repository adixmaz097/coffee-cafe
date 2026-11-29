// BPT-1 Transformer — subln + RoPE Attention + ReLU2 FFN, all BitLinear (W1.58A8)
// LLaMA-alike, no bias (BitNet b1.58 + 2B4T reports).
#include "bpt1/transformer.h"
#include "bpt1/bitlinear.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace bpt1 {

std::vector<float> subln(const std::vector<float>& x, const std::vector<float>& w, float eps) {
    std::vector<float> y(x.size());
    double ss = 0;
    for (float v : x) ss += (double)v * v;
    float rms = (float)std::sqrt(ss / std::max<size_t>(1, x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) {
        float g = (i < w.size()) ? w[i] : 1.0f;
        y[i] = (x[i] / rms) * g;
    }
    return y;
}

void rope_apply(std::vector<float>& q, std::vector<float>& k, int pos, float theta, int head_dim) {
    for (int i = 0; i + 1 < head_dim; i += 2) {
        float freq = 1.0f / std::pow(theta, (float)i / head_dim);
        float ang = pos * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float q0 = q[i], q1 = q[i + 1];
        q[i] = q0 * c - q1 * s;
        q[i + 1] = q0 * s + q1 * c;
        float k0 = k[i], k1 = k[i + 1];
        k[i] = k0 * c - k1 * s;
        k[i + 1] = k0 * s + k1 * c;
    }
}

// BitLinear forward for one vector: quantize W (absmean) + X (absmax), dot.
static std::vector<float> bitlinear_forward(const std::vector<float>& x,
                                            const std::vector<float>& w_flat,
                                            int in_dim, int out_dim) {
    std::vector<float> out(out_dim, 0.0f);
    auto xq = absmax_quantize(x);
    for (int o = 0; o < out_dim; ++o) {
        std::vector<float> w_row(w_flat.begin() + (size_t)o * in_dim,
                                 w_flat.begin() + (size_t)(o + 1) * in_dim);
        auto wq = absmean_quantize(w_row);
        out[o] = bitlinear_dot(xq.x_q, xq.scale, wq.w_b, wq.gamma);
    }
    return out;
}

TransformerBlock::TransformerBlock(const Config& c) : cfg(c) {
    int d = cfg.d_model, f = cfg.ffn_dim;
    int qd = cfg.attention_heads * cfg.head_dim;
    int kvd = cfg.kv_heads * cfg.head_dim;
    wq.assign((size_t)d * qd, 0.01f);
    wk.assign((size_t)d * kvd, 0.01f);
    wv.assign((size_t)d * kvd, 0.01f);
    wo.assign((size_t)qd * d, 0.01f);
    w1.assign((size_t)d * f, 0.01f);
    w2.assign((size_t)f * d, 0.01f);
    norm1_w.assign(d, 1.0f);
    norm2_w.assign(d, 1.0f);
}

std::vector<float> TransformerBlock::forward(const std::vector<float>& x, int pos) const {
    int d = cfg.d_model;
    // --- Attention sub-block (pre-norm, residual) ---
    auto h1 = subln(x, norm1_w);
    auto q = bitlinear_forward(h1, wq, d, cfg.attention_heads * cfg.head_dim);
    auto k = bitlinear_forward(h1, wk, d, cfg.kv_heads * cfg.head_dim);
    auto v = bitlinear_forward(h1, wv, d, cfg.kv_heads * cfg.head_dim);
    // RoPE on first head (demo: single-position, no KV cache)
    if (!q.empty() && !k.empty())
        rope_apply(q, k, pos, cfg.rope_theta, cfg.head_dim);
    // Simplified attention: mean-pool V as output proxy (full KV-cache in prod)
    std::vector<float> attn_out(d, 0.0f);
    for (int i = 0; i < d && i < (int)v.size(); ++i) attn_out[i] = v[i];
    auto attn_proj = bitlinear_forward(attn_out, wo, cfg.attention_heads * cfg.head_dim, d);
    std::vector<float> x1(d);
    for (int i = 0; i < d; ++i) x1[i] = x[i] + attn_proj[i];

    // --- FFN sub-block: BitLinear -> ReLU2 -> BitLinear (2B4T report) ---
    auto h2 = subln(x1, norm2_w);
    auto f1 = bitlinear_forward(h2, w1, d, cfg.ffn_dim);
    for (auto& v : f1) v = relu2(v);
    auto f2 = bitlinear_forward(f1, w2, cfg.ffn_dim, d);
    std::vector<float> y(d);
    for (int i = 0; i < d; ++i) y[i] = x1[i] + f2[i];
    return y;
}

BPT1Model::BPT1Model(const Config& c) : cfg(c) {
    token_emb.assign((size_t)cfg.vocab_size * cfg.d_model, 0.0f);
    // Deterministic stub init so demo is reproducible without weights file.
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (auto& v : token_emb) v = nd(rng);
    layers.reserve(cfg.layers);
    for (int i = 0; i < cfg.layers; ++i) layers.emplace_back(cfg);
    final_norm_w.assign(cfg.d_model, 1.0f);
}

std::vector<float> BPT1Model::forward_token(int token_id, int pos) const {
    int d = cfg.d_model;
    std::vector<float> x(token_emb.begin() + (size_t)token_id * d,
                         token_emb.begin() + (size_t)(token_id + 1) * d);
    for (const auto& blk : layers) x = blk.forward(x, pos);
    x = subln(x, final_norm_w);
    // Logits = x @ token_emb^T (tied embeddings)
    std::vector<float> logits(cfg.vocab_size, 0.0f);
    for (int v = 0; v < cfg.vocab_size; ++v) {
        float s = 0;
        const float* e = &token_emb[(size_t)v * d];
        for (int i = 0; i < d; ++i) s += x[i] * e[i];
        logits[v] = s;
    }
    return logits;
}

std::vector<int> BPT1Model::generate(const std::vector<int>& prompt, int n_steps) const {
    std::vector<int> out = prompt;
    int pos = (int)prompt.size();
    for (int s = 0; s < n_steps; ++s) {
        auto logits = forward_token(out.back(), pos++);
        int best = 0;
        for (int v = 1; v < (int)logits.size(); ++v)
            if (logits[v] > logits[best]) best = v;
        out.push_back(best);
    }
    return out;
}

}  // namespace bpt1
