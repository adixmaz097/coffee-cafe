// BPT-1 Tokenizer stub — LLaMA-3 BPE interface (128,256 vocab)
// Production: load tokenizer.model merges. Stub: byte-level fallback.
#include "bpt1/tokenizer.h"

namespace bpt1 {

Tokenizer::Tokenizer(int vocab_size) : vocab_size_(vocab_size) {}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back((int)c);  // byte fallback
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id >= 0 && id < 256) out.push_back((char)id);
        else if (id == special.eos) out += "<eos>";
        else if (id == special.think_open) out += "<think>";
        else if (id == special.think_close) out += "</think>";
        else if (id == special.answer_open) out += "<answer>";
        else if (id == special.answer_close) out += "</answer>";
    }
    return out;
}

}  // namespace bpt1
