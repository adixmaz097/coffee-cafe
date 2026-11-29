// BPT-1 C++ Training implementation (pure C++, no Python)
// Phases: Pretrain -> SFT (CoT) -> DPO. Skeleton with real LR/AdamW/IO.
#include "bpt1/training.h"
#include "bpt1/bitlinear.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace bpt1 {

float lr_at_step(int step, int total, float peak_lr) {
    float cooldown_at = 0.5f;
    if (step < total * cooldown_at) {
        float p = (float)step / std::max(1, (int)(total * cooldown_at));
        return peak_lr * 0.5f * (1.0f + std::cos(3.14159265f * p));
    }
    float p = (float)(step - total * cooldown_at) / std::max(1, (int)(total * (1 - cooldown_at)));
    return (peak_lr * 0.1f) * 0.5f * (1.0f + std::cos(3.14159265f * p));
}

void AdamWState::init(size_t n) { m.assign(n, 0); v.assign(n, 0); t = 0; }

void AdamWState::step(std::vector<float>& p, const std::vector<float>& grad, float lr, float wd) {
    ++t;
    float bc1 = 1.0f - std::pow(beta1, t);
    float bc2 = 1.0f - std::pow(beta2, t);
    for (size_t i = 0; i < p.size() && i < grad.size(); ++i) {
        m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
        float mh = m[i] / bc1, vh = v[i] / bc2;
        p[i] -= lr * (mh / (std::sqrt(vh) + eps) + wd * p[i]);
    }
}

std::vector<CoTSample> load_cot_file(const std::string& path) {
    std::vector<CoTSample> out;
    std::ifstream f(path);
    if (!f) return out;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    // Minimal parser: split on "Q:" blocks (demo data format)
    size_t pos = 0;
    while ((pos = text.find("Q:", pos)) != std::string::npos) {
        CoTSample s;
        size_t q_end = text.find("\n", pos);
        s.input = text.substr(pos + 2, q_end - pos - 2);
        size_t th = text.find("<think>", q_end);
        size_t th2 = text.find("</think>", th);
        if (th != std::string::npos && th2 != std::string::npos)
            s.chain = text.substr(th + 7, th2 - th - 7);
        size_t an = text.find("<answer>", th2);
        size_t an2 = text.find("</answer>", an);
        if (an != std::string::npos && an2 != std::string::npos)
            s.output = text.substr(an + 8, an2 - an - 8);
        if (!s.input.empty()) out.push_back(s);
        pos = (an2 == std::string::npos) ? text.size() : an2 + 9;
    }
    return out;
}

float run_training(const TrainConfig& cfg) {
    std::cout << "[BPT-1 C++ Training] phase="
              << (cfg.phase == TrainPhase::Pretrain ? "pretrain"
                  : cfg.phase == TrainPhase::SFT ? "sft" : "dpo")
              << " tokens=" << cfg.total_tokens << " steps=" << cfg.steps << "\n";

    auto samples = load_cot_file(cfg.data_path);
    std::cout << "Loaded " << samples.size() << " CoT samples from " << cfg.data_path << "\n";
    if (samples.empty()) {
        std::cout << "No data found — using stub batch (prod: stream DCLM/FineWeb-EDU/code).\n";
    }

    // Stub FP32 master weights (prod: full 2.5B tensors, sharded)
    std::vector<float> params(1024, 0.01f);
    AdamWState opt;
    opt.init(params.size());

    float loss = 0;
    for (int step = 0; step < cfg.steps; ++step) {
        float lr = lr_at_step(step, cfg.steps, cfg.peak_lr);
        float wd = (step < cfg.steps / 2) ? cfg.weight_decay : 0.0f;  // 2B4T WD schedule
        // Stub grad (prod: BitLinear STE backward + cross-entropy)
        std::vector<float> grad(params.size(), 0.001f);
        opt.step(params, grad, lr, wd);
        loss = 2.5f - 0.01f * step;  // placeholder decreasing loss
        if (step % 20 == 0)
            std::cout << "step " << step << " loss " << loss << " lr " << lr << " wd " << wd << "\n";
    }

    // Write checkpoint header (prod: packed 1.58-bit GGUF-style, see export)
    {
        std::error_code ec;
        std::filesystem::path p(cfg.out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream out(cfg.out_path, std::ios::binary);
    if (out) {
        out.write("BPT1BIN", 7);
        out.write(reinterpret_cast<const char*>(&params[0]), params.size() * sizeof(float));
    }
    std::cout << "Saved checkpoint header to " << cfg.out_path << "\n";
    return loss;
}

}  // namespace bpt1
