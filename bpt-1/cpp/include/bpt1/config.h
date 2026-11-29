#pragma once
// BPT-1 config — mirrors config/bpt1_config.json
// Sources: BitNet b1.58 (arXiv:2402.17764) + BitNet b1.58 2B4T (arXiv:2504.12285)
#include <string>

namespace bpt1 {

struct Config {
    std::string model_name = "BPT-1";
    int params_billion = 2;  // 2.5B class (stored as 2 for int; see json for 2.5)
    int layers = 24;
    int d_model = 2048;
    int ffn_dim = 8192;
    int attention_heads = 32;
    int kv_heads = 8;
    int head_dim = 64;
    int vocab_size = 128256;
    int context_len = 8192;
    float rope_theta = 500000.0f;  // LLaMA-3 style
    bool use_bias = false;
    bool tied_embeddings = true;
    std::string ffn_activation = "relu2";  // squared ReLU (2B4T report)
    std::string normalization = "subln";
    std::string tokenizer = "llama3_bpe";
    // BitLinear W1.58A8
    float weight_bits = 1.58f;
    int activation_bits = 8;
    // CoT (Wei et al. 2022)
    bool cot_enabled = true;
    int cot_exemplars = 8;
    std::string cot_instruction = "Let's think step by step.";
};

}  // namespace bpt1
