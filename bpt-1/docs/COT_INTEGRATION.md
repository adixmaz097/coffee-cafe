# Chain-of-Thought Integration in BPT-1

Source: Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in
Large Language Models*, arXiv:2201.11903v6 (NeurIPS 2022).

## 1. Core idea

Generate a **chain of thought** — a series of intermediate reasoning steps —
before the final answer. The model decomposes multi-step problems, allocates
more compute to harder problems, and produces interpretable traces that can
be debugged.

## 2. Where BPT-1 uses CoT

### A. Training (SFT triples)

Each SFT sample is a triple `(input, chain_of_thought, output)`:

```
<|user|>
{input}
<|assistant|>
<think>
{chain_of_thought}
</think>
<answer>
{output}
</answer>
```

See `python/cot_data.py::format_cot_sample`. DSA/code examples teach:
problem analysis → approach → complexity → code → test.

### B. Inference (few-shot prompting)

Prompt = 8 CoT exemplars (GSM8K-style, Wei et al. Fig. 1) + user question +
`"Let's think step by step."` See `cpp/src/cot.cpp::build_cot_prompt`.

The C++ runtime parses `<think>...</think>` (reasoning) and
`<answer>...</answer>` (final answer/code) via `parse_cot_output`.

## 3. Worked example (DSA)

**Q:** Find second largest in [4,1,7,3,7,2] + C++ code.

**CoT:**
1. Largest is 7.
2. Scan ignoring 7 → largest remaining is 4.
3. Second largest = 4. Time O(n), space O(1).
4. Code: one pass tracking `largest` and `second_largest`.

**Answer:** `4` + C++ function.

Full example: `examples/dsa_cot_example.txt`.

## 4. Notes for 2.5B scale

Wei et al. showed CoT gains on large models (PaLM 540B, GSM8K SOTA).
At 2.5B the gain is smaller but still positive for arithmetic/DSA/code
when (a) SFT includes reasoning traces and (b) few-shot exemplars are used.
Zero-shot `"Let's think step by step"` alone is weaker than few-shot CoT.
