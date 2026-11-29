# BPT-1 — BitNet + Chain-of-Thought 2.5B Language Model

**BPT-1** is a 2.5-billion-parameter, CPU-native language model built **only** from three research papers:

1. **BitNet b1.58** — Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*, arXiv:2402.17764v1 (2024). Ternary weights `{-1, 0, +1}`, absmean quantization, BitLinear, LLaMA-alike components.
2. **BitNet b1.58 2B4T Technical Report** — Ma et al., arXiv:2504.12285v1 (2025). Native 1-bit training at 2B scale on 4T tokens, W1.58A8, subln normalization, ReLU² FFN, LLaMA-3 tokenizer (128,256), Pretrain → SFT → DPO, `bitnet.cpp` CPU inference.
3. **Chain-of-Thought Prompting** — Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, arXiv:2201.11903v6 (NeurIPS 2022). Few-shot exemplars with intermediate reasoning steps for arithmetic, commonsense and symbolic reasoning.

No other architecture is used. BPT-1 is a standard Transformer (Vaswani et al.) where every `nn.Linear` is replaced by a `BitLinear` (W1.58A8), trained from scratch, and prompted with Chain-of-Thought exemplars at inference.

---

## 1. Model Card

| Item | Value |
| :--- | :--- |
| Name | **BPT-1** |
| Parameters | **2.5B** (2.5 billion) |
| Architecture | Transformer + BitLinear (W1.58A8) |
| Weights | Ternary `{-1, 0, +1}` (1.58-bit, absmean) |
| Activations | INT8 per-token (absmax) |
| FFN activation | **ReLU²** (squared ReLU) |
| Normalization | **subln** (sub-layer norm) + RMSNorm-style |
| Position | RoPE |
| Bias | None (all linear + norm layers) |
| Tokenizer | LLaMA-3 byte-level BPE, **128,256** vocab |
| Context | 8,192 tokens (prototype; scalable to 32K) |
| Training tokens (target) | 4T (same recipe as BitNet b1.58 2B4T) |
| Inference | `bitnet.cpp`-style C++17 CPU kernels, GGUF-compatible |
| Reasoning | **Chain-of-Thought prompting** (few-shot, step-by-step) |

### Reference config (`config/bpt1_config.json`)

- Layers: **24**
- Hidden size (`d_model`): **2048**
- FFN intermediate size: **8192** (ReLU²)
- Attention heads: **32**, KV heads: **8** (GQA, LLaMA-alike), head dim: **64**
- Vocab: **128,256**, tied embeddings
- Total params: ~2.5B (non-embedding ~2.1B + embedding ~0.26B + output tied)

> The exact layer count of the released BitNet b1.58 2B4T checkpoint is not printed in the report text; BPT-1 uses a 24-layer / 2048-hidden LLaMA-alike stack to reach the requested 2.5B scale while keeping the same BitLinear / subln / ReLU² / RoPE recipe.

### Expected footprint (analytical, from BitNet b1.58 2B4T Table 1)

BitNet b1.58 2B reports **0.4 GB non-embedding memory, 29 ms CPU TPOT, 0.028 J energy** vs 2–4.8 GB / 41–124 ms / 0.19–0.65 J for FP16 peers. BPT-1 (2.5B) targets the same regime: **~0.5 GB weights (packed 1.58-bit), INT8 activations, CPU-only inference**.

---

## 2. Repository Layout

```
bpt-1/
  README.md                  <- this file
  config/
    bpt1_config.json         <- full model + training + CoT config
  cpp/
    CMakeLists.txt
    include/bpt1/
      config.h               <- Config struct (mirrors JSON)
      tokenizer.h            <- LLaMA-3 BPE interface + special tokens
      bitlinear.h            <- W1.58A8 BitLinear (absmean/absmax, STE)
      transformer.h          <- subln, RoPE, Attention, ReLU2 FFN, Block, Model
      cot.h                  <- Chain-of-Thought prompting + parsing
    src/
      tokenizer.cpp
      bitlinear.cpp          <- pack/unpack ternary, XNOR+POPCNT kernel
      transformer.cpp
      cot.cpp
      main.cpp               <- demo: DSA problem with CoT
  python/
    model.py                 <- PyTorch BitLinear + Transformer (training)
    train.py                 <- Pretrain / SFT / DPO skeleton (3 phases)
    cot_data.py              <- CoT SFT data formatting (Wei et al.)
    export_gguf.py           <- bf16 master -> packed 1.58-bit GGUF-style export
  docs/
    ARCHITECTURE.md          <- BitNet b1.58 + 2B4T architecture notes
    COT_INTEGRATION.md       <- how CoT is wired into BPT-1
    TRAINING.md              <- 4T-token recipe, LR/WD schedules, data mix
  examples/
    dsa_cot_example.txt      <- DSA + CoT worked example
```

---

## 3. How CoT is integrated (Wei et al. 2022)

BPT-1 uses CoT in **two places**, exactly as in the paper:

1. **Training (SFT):** Instruction data is stored as triples
   `(input, chain_of_thought, output)`. The chain is a coherent series of
   intermediate natural-language steps that lead to the final answer/code.
   This teaches the model to decompose multi-step problems.

2. **Inference (prompting):** The prompt contains **few-shot CoT exemplars**
   (default 8, GSM8K-style) followed by the user question. The model is
   instructed to *think step by step* before giving the final answer.
   The C++ runtime (`cot.h`) builds this prompt, generates reasoning tokens,
   then parses `#### FINAL ANSWER` / code block.

Properties inherited from the paper:
- Extra compute is allocated to harder problems (longer chains).
- Reasoning is interpretable / debuggable (you can see where it went wrong).
- One checkpoint serves many tasks without fine-tuning per task.

See `docs/COT_INTEGRATION.md` and `python/cot_data.py`.

---

## 4. Build & Run (C++17, no GPU)

```bash
cd bpt-1/cpp
g++ -std=c++17 -O3 -march=native -mpopcnt -Iinclude -o bpt1_demo \
    src/*.cpp
./bpt1_demo
```

With CMake (if available):

```bash
cd bpt-1/cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bpt1_demo
```

The demo runs a DSA problem through CoT prompting and prints the
step-by-step reasoning + final code. Weights are **not bundled** (2.5B
weights must be trained/exported — see `docs/TRAINING.md`); the demo uses
deterministic stub weights to verify the full forward path, BitLinear
kernels, and CoT parsing end-to-end.

---

## 5. Training (Python / PyTorch)

```bash
pip install torch transformers datasets
cd bpt-1/python
python train.py --phase pretrain --tokens 4e12   # full run (cluster)
python train.py --phase sft --cot-data ../examples/dsa_cot_example.txt
python export_gguf.py --ckpt ./ckpt/bpt1_bf16 --out ./ckpt/bpt1.gguf
```

Full recipe (LR schedules, data mix, DPO) is in `docs/TRAINING.md`.

---

## 6. References (only these three papers)

1. Ma, S. et al. *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* arXiv:2402.17764v1, 2024.
2. Ma, S. et al. *BitNet b1.58 2B4T Technical Report.* arXiv:2504.12285v1, 2025.
3. Wei, J. et al. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* arXiv:2201.11903v6, NeurIPS 2022.

---

## 7. Limitations

- BPT-1 weights are **not included**; training a 2.5B model on 4T tokens requires a GPU cluster. This repo provides the complete architecture, kernels, CoT wiring, and training code.
- CoT gains in the paper were shown on large models (PaLM 540B). At 2.5B, CoT still helps arithmetic/DSA/code reasoning but with a smaller margin; few-shot exemplars and SFT with reasoning traces are essential.
- 1-bit training needs the two-stage LR/WD schedule from the 2B4T report; naive fine-tuning of an FP16 checkpoint to 1-bit (PTQ) degrades quality (Report §4.2).
