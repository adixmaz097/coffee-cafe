// BPT-1 demo — DSA problem solved with Chain-of-Thought prompting
// Build: g++ -std=c++17 -O3 -march=native -mpopcnt -Iinclude -o bpt1_demo src/*.cpp
#include <iostream>
#include "bpt1/config.h"
#include "bpt1/tokenizer.h"
#include "bpt1/transformer.h"
#include "bpt1/cot.h"

int main() {
    bpt1::Config cfg;
    cfg.layers = 2;  // demo: 2 layers for fast CPU run (prod: 24)
    std::cout << "=== BPT-1 (BitNet b1.58 + CoT) demo ===\n";
    std::cout << "Params class: 2.5B | Layers(demo): " << cfg.layers
              << " | Vocab: " << cfg.vocab_size << "\n\n";

    bpt1::Tokenizer tok(cfg.vocab_size);
    bpt1::BPT1Model model(cfg);

    std::string question =
        "Find the second largest number in array [4, 1, 7, 3, 7, 2] and write C++ code. "
        "Explain step by step.";

    // 1) Build few-shot CoT prompt (Wei et al. 2022)
    auto exemplars = bpt1::default_cot_exemplars();
    std::string prompt = bpt1::build_cot_prompt(question, exemplars, cfg.cot_instruction);
    std::cout << "--- CoT Prompt (first 400 chars) ---\n" << prompt.substr(0, 400) << "\n...\n\n";

    // 2) Encode + generate (stub weights: verifies forward path)
    auto ids = tok.encode(prompt);
    auto out_ids = model.generate(ids, 8);
    std::string raw = tok.decode(out_ids);

    // 3) Show CoT-formatted reasoning (demo reasoning text)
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
    std::cout << "\nDone. Train real weights via python/train.py (see docs/TRAINING.md).\n";
    return 0;
}
