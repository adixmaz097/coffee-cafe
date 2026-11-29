#pragma once
// Chain-of-Thought prompting for BPT-1
// Wei et al., arXiv:2201.11903v6 — few-shot exemplars with intermediate
// reasoning steps: <input, chain_of_thought, output> triples.
#include <string>
#include <vector>

namespace bpt1 {

struct CoTExemplar {
    std::string input;
    std::string chain_of_thought;  // step-by-step reasoning
    std::string output;            // final answer / code
};

struct CoTResult {
    std::string reasoning;  // text between <think>...</think>
    std::string answer;     // text between <answer>...</answer>
    bool has_reasoning = false;
};

// Build a few-shot CoT prompt (default 8 exemplars, GSM8K-style).
std::string build_cot_prompt(const std::string& question,
                             const std::vector<CoTExemplar>& exemplars,
                             const std::string& instruction = "Let's think step by step.");

// Default exemplars: arithmetic + DSA-style (from Wei et al. Fig. 1 pattern).
std::vector<CoTExemplar> default_cot_exemplars();

// Parse model output into reasoning + answer.
CoTResult parse_cot_output(const std::string& model_output);

// Wrap a raw completion into CoT format for display (demo stub).
std::string format_cot_output(const std::string& reasoning, const std::string& answer);

}  // namespace bpt1
