#pragma once
// BPT-1 Transformer block — LLaMA-alike + BitLinear + subln + ReLU2 + RoPE
// (BitNet b1.58 arXiv:2402.17764 Sec. 2; BitNet 2B4T arXiv:2504.12285 Sec. 2)
#include <vector>
#include "bpt1/config.h"

namespace bpt1 {

// subln normalization (Wang et al. 2022, cited in 2B4T report):
// RMSNorm over sub-layers for quantized-training stability.
std::vector<float> subln(const std::vector<float>& x, const std::vector<float>& w, float eps = 1e-6f);

// Squared ReLU: relu(x)^2 (2B4T report: ReLU2 replaces SwiGLU)
inline float relu2(float x) { float r = x > 0 ? x : 0; return r * r; }

// RoPE rotation for one head vector at position pos.
void rope_apply(std::vector<float>& q, std::vector<float>& k, int pos, float theta, int head_dim);

struct TransformerBlock {
    Config cfg;
    // BitLinear weights are stored packed (1.58-bit) at inference;
    // FP32 master weights are kept for training (see python/model.py).
    // Here we keep FP32 stubs so the demo forward pass is runnable.
    std::vector<float> wq, wk, wv, wo;   // attention (BitLinear)
    std::vector<float> w1, w2;           // FFN ReLU2 (BitLinear)
    std::vector<float> norm1_w, norm2_w; // subln gains

    explicit TransformerBlock(const Config& c);
    std::vector<float> forward(const std::vector<float>& x, int pos) const;
};

struct BPT1Model {
    Config cfg;
    std::vector<float> token_emb;  // [vocab, d_model]
    std::vector<TransformerBlock> layers;
    std::vector<float> final_norm_w;

    explicit BPT1Model(const Config& c);
    // Single-token forward (decode step). Returns logits over vocab.
    std::vector<float> forward_token(int token_id, int pos) const;
    // Greedy decode for n_steps starting from prompt ids.
    std::vector<int> generate(const std::vector<int>& prompt, int n_steps) const;
};

}  // namespace bpt1
