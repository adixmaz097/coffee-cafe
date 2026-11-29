// BPT-1 Chain-of-Thought prompting (Wei et al. 2022)
// Few-shot exemplars: <input, chain_of_thought, output> triples.
#include "bpt1/cot.h"

namespace bpt1 {

std::string build_cot_prompt(const std::string& question,
                             const std::vector<CoTExemplar>& exemplars,
                             const std::string& instruction) {
    std::string p;
    for (const auto& e : exemplars) {
        p += "Q: " + e.input + "\n";
        p += "A: " + e.chain_of_thought + " The answer is " + e.output + ".\n\n";
    }
    p += "Q: " + question + "\n";
    p += "A: " + instruction + "\n";
    return p;
}

std::vector<CoTExemplar> default_cot_exemplars() {
    return {
        {"Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?",
         "Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11.",
         "11"},
        {"The cafeteria had 23 apples originally. They used 20 to make lunch. They bought 6 more apples. How many apples do they have now?",
         "They had 23 apples. They used 20, so 23 - 20 = 3. They bought 6 more, so 3 + 6 = 9.",
         "9"},
        {"Find the second largest number in array [4, 1, 7, 3, 7, 2].",
         "Step 1: Largest number is 7. Step 2: Scan again ignoring 7, largest remaining is 4. Step 3: Second largest is 4.",
         "4"},
        {"What is the time complexity of binary search?",
         "Step 1: Binary search halves the array each step. Step 2: After k steps size is n / 2^k. Step 3: Stop when size is 1, so k = log2(n). Step 4: Time is O(log n), space O(1).",
         "O(log n)"},
        {"Write a C++ function to reverse a string in place.",
         "Step 1: Use two pointers left=0, right=n-1. Step 2: Swap s[left], s[right], move inward. Step 3: Stop when left >= right. Step 4: Time O(n), space O(1).",
         "void reverse(string& s){int l=0,r=s.size()-1;while(l<r)swap(s[l++],s[r--]);}"},
        {"Jane has 12 flowers. She gives 2 to her mom and 3 to her dad. How many left?",
         "Start 12. Give 2 to mom: 12 - 2 = 10. Give 3 to dad: 10 - 3 = 7.",
         "7"},
        {"Is array [1,2,3] sorted in ascending order?",
         "Step 1: Check 1 < 2 true. Step 2: Check 2 < 3 true. Step 3: All adjacent pairs increasing, so sorted.",
         "yes"},
        {"What does a stack do on push and pop?",
         "Step 1: Push adds element on top. Step 2: Pop removes top element. Step 3: Both are O(1) LIFO operations.",
         "LIFO, O(1) push/pop"},
    };
}

CoTResult parse_cot_output(const std::string& model_output) {
    CoTResult r;
    auto t0 = model_output.find("<think>");
    auto t1 = model_output.find("</think>");
    auto a0 = model_output.find("<answer>");
    auto a1 = model_output.find("</answer>");
    if (t0 != std::string::npos && t1 != std::string::npos) {
        r.reasoning = model_output.substr(t0 + 7, t1 - t0 - 7);
        r.has_reasoning = true;
    }
    if (a0 != std::string::npos && a1 != std::string::npos) {
        r.answer = model_output.substr(a0 + 8, a1 - a0 - 8);
    } else if (r.has_reasoning) {
        r.answer = model_output.substr(t1 + 8);
    } else {
        r.answer = model_output;
    }
    return r;
}

std::string format_cot_output(const std::string& reasoning, const std::string& answer) {
    return "<think>\n" + reasoning + "\n</think>\n<answer>\n" + answer + "\n</answer>";
}

}  // namespace bpt1
