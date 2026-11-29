"""
Chain-of-Thought SFT data formatting for BPT-1.
Wei et al. arXiv:2201.11903: triples <input, chain_of_thought, output>.
Each example teaches step-by-step decomposition before the final answer/code.
"""
from dataclasses import dataclass


@dataclass
class CoTExample:
    input: str
    chain_of_thought: str
    output: str


def format_cot_sample(ex: CoTExample) -> str:
    """Format one SFT sample as ChatML-style CoT text."""
    return (
        f"<|user|>\n{ex.input}\n<|assistant|>\n"
        f"<think>\n{ex.chain_of_thought}\n</think>\n"
        f"<answer>\n{ex.output}\n</answer>"
    )


def build_few_shot_prompt(question: str, exemplars: list[CoTExample],
                          instruction: str = "Let's think step by step.") -> str:
    """Few-shot CoT prompt (Wei et al. Fig. 1 pattern)."""
    parts = []
    for e in exemplars:
        parts.append(f"Q: {e.input}\nA: {e.chain_of_thought} The answer is {e.output}.\n")
    parts.append(f"Q: {question}\nA: {instruction}\n")
    return "\n".join(parts)


# DSA + arithmetic exemplars (GSM8K-style + code), used in SFT and prompting.
DEFAULT_EXEMPLARS = [
    CoTExample(
        "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?",
        "Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11.",
        "11",
    ),
    CoTExample(
        "Find the second largest number in array [4, 1, 7, 3, 7, 2].",
        "Step 1: Largest number is 7. Step 2: Scan again ignoring 7, largest remaining is 4. Step 3: Second largest is 4.",
        "4",
    ),
    CoTExample(
        "What is the time complexity of binary search?",
        "Step 1: Binary search halves the array each step. Step 2: After k steps size is n / 2^k. Step 3: Stop when size is 1, so k = log2(n). Step 4: Time is O(log n), space O(1).",
        "O(log n)",
    ),
    CoTExample(
        "Write a C++ function to reverse a string in place.",
        "Step 1: Use two pointers left=0, right=n-1. Step 2: Swap s[left], s[right], move inward. Step 3: Stop when left >= right. Step 4: Time O(n), space O(1).",
        "void reverse(string& s){int l=0,r=s.size()-1;while(l<r)swap(s[l++],s[r--]);}",
    ),
]
