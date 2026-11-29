#pragma once
// BPT-1 C++ Training — Pretrain / SFT / DPO skeleton (no Python)
// Recipe: BitNet b1.58 2B4T report Sec. 3 (two-stage LR/WD, 4T tokens target)
// CoT SFT triples: Wei et al. arXiv:2201.11903 (<input, chain, output>)
#include <string>
#include <vector>

namespace bpt1 {

enum class TrainPhase { Pretrain, SFT, DPO };

struct TrainConfig {
    TrainPhase phase = TrainPhase::SFT;
    long long total_tokens = 100000;  // user target: 1 lakh (fine-tune)
    int steps = 100;
    float peak_lr = 3e-4f;
    float weight_decay = 0.1f;
    int max_len = 2048;
    std::string data_path = "../examples/dsa_cot_example.txt";
    std::string out_path = "./ckpt/bpt1.bin";
};

// Two-stage cosine + cooldown LR (2B4T Sec. 3.1.1)
float lr_at_step(int step, int total, float peak_lr);

// AdamW optimizer state for one parameter tensor (stub, FP32 master weights)
struct AdamWState {
    std::vector<float> m, v;
    int t = 0;
    float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f;
    void init(size_t n);
    void step(std::vector<float>& p, const std::vector<float>& grad, float lr, float wd);
};

// Load CoT SFT samples from a text file (format: Q:/<think>/<answer> blocks)
struct CoTSample { std::string input, chain, output; };
std::vector<CoTSample> load_cot_file(const std::string& path);

// Run training loop (skeleton: forward/backward stub, real kernels in prod).
// Returns final loss. Writes checkpoint header to out_path.
float run_training(const TrainConfig& cfg);

}  // namespace bpt1
