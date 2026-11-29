#pragma once
// LLaMA-3 byte-level BPE tokenizer interface (BitNet b1.58 2B4T report, Sec. 2)
// Full BPE merge table is loaded from weights; this header defines the API
// plus special tokens needed for ChatML + Chain-of-Thought.
#include <string>
#include <vector>

namespace bpt1 {

struct SpecialTokens {
    int bos = 128000;
    int eos = 128001;
    int pad = 128004;
    int think_open = 128006;   // <think>
    int think_close = 128007;  // </think>
    int answer_open = 128008;  // <answer>
    int answer_close = 128009; // </answer>
};

class Tokenizer {
public:
    explicit Tokenizer(int vocab_size = 128256);
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    int vocab_size() const { return vocab_size_; }
    SpecialTokens special;

private:
    int vocab_size_;
    // NOTE: production build loads merges from tokenizer.model.
    // This stub implements byte-level fallback so the demo runs standalone.
};

}  // namespace bpt1
