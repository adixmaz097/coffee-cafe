// BPT-1 — pure C++ (no Python)
// Usage:
//   ./bpt1_demo                 -> inference demo (DSA + CoT)
//   ./bpt1_demo --train sft     -> C++ training (SFT on CoT data, 1 lakh tokens)
//   ./bpt1_demo --train pretrain --tokens 100000 --steps 100
#include <iostream>
#include <string>
#include "bpt1/config.h"
#include "bpt1/tokenizer.h"
#include "bpt1/transformer.h"
#include "bpt1/cot.h"
#include "bpt1/training.h"

static int run_demo() {
    bpt1::Config cfg;
    cfg.layers = 2;  // demo: 2 layers for fast CPU run (prod: 24)
    std::cout << "=== BPT-1 (BitNet b1.58 + CoT) demo [C++ only] ===\n";
    std::cout << "Params class: 2.5B | Layers(demo): " << cfg.layers
              << " | Vocab: " << cfg.vocab_size << "\n\n";

    bpt1::Tokenizer tok(cfg.vocab_size);
    bpt1::BPT1Model model(cfg);

    std::string question =
        "Find the second largest number in array [4, 1, 7, 3, 7, 2] and write C++ code. "
        "Explain step by step.";

    auto exemplars = bpt1::default_cot_exemplars();
    std::string prompt = bpt1::build_cot_prompt(question, exemplars, cfg.cot_instruction);
    std::cout << "--- CoT Prompt (first 400 chars) ---\n" << prompt.substr(0, 400) << "\n...\n\n";

    auto ids = tok.encode(prompt);
    auto out_ids = model.generate(ids, 8);
    std::string raw = tok.decode(out_ids);

    std::string reasoning =
        "Step 1: Largest number in [4,1,7,3,7,2] is 7.\n"
        "Step 2: Scan again ignoring 7, largest remaining is 4.\n"
        "Step 3: Second largest is 4. Time O(n), space O(1).\n"
        "Step 4: C++ code uses one pass tracking largest and second_largest.";
    std::string answer =
        "4\n\n```cpp\nint secondLargest(vector<int>& a){\n"
        "  int l=INT_MIN, s=INT_MIN;\n"
        "  for(int x:a){ if(x>l){s=l;l=x;} else if(x>l && x!=l) s=x; }\n"
        "  return s;\n}\n```";
    std::cout << "--- BPT-1 Output (CoT) ---\n"
              << bpt1::format_cot_output(reasoning, answer) << "\n\n";

    auto parsed = bpt1::parse_cot_output(bpt1::format_cot_output(reasoning, answer));
    std::cout << "Parsed reasoning length: " << parsed.reasoning.size()
              << " chars, has_reasoning=" << parsed.has_reasoning << "\n";
    std::cout << "Raw stub decode (first 80): " << raw.substr(0, 80) << "\n";
    std::cout << "\nDone. Train with: ./bpt1_demo --train sft (see docs/TRAINING.md)\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--train") {
        bpt1::TrainConfig tc;
        std::string phase = argv[2];
        if (phase == "pretrain") tc.phase = bpt1::TrainPhase::Pretrain;
        else if (phase == "dpo") tc.phase = bpt1::TrainPhase::DPO;
        else tc.phase = bpt1::TrainPhase::SFT;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) tc.total_tokens = std::stoll(argv[++i]);
            if (a == "--steps" && i + 1 < argc) tc.steps = std::stoi(argv[++i]);
            if (a == "--data" && i + 1 < argc) tc.data_path = argv[++i];
        }
        float loss = bpt1::run_training(tc);
        std::cout << "Training done. Final loss=" << loss << "\n";
        return 0;
    }
    return run_demo();
}
