# BPT-1 — BitNet + Chain-of-Thought 2.5B Language Model (Pure C++)

**BPT-1** is a 2.5-billion-parameter, CPU-native language model built **only** from three research papers:

1. **BitNet b1.58** — Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*, arXiv:2402.17764v1 (2024). Ternary weights `{-1, 0, +1}`, absmean quantization, BitLinear, LLaMA-alike components.
2. **BitNet b1.58 2B4T Technical Report** — Ma et al., arXiv:2504.12285v1 (2025). Native 1-bit training at 2B scale on 4T tokens, W1.58A8, subln normalization, ReLU² FFN, LLaMA-3 tokenizer (128,256), Pretrain → SFT → DPO, `bitnet.cpp` CPU inference.
3. **Chain-of-Thought Prompting** — Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, arXiv:2201.11903v6 (NeurIPS 2022). Few-shot exemplars with intermediate reasoning steps for arithmetic, commonsense and symbolic reasoning.

**Pure C++17 — no Python anywhere.** Training, inference, tokenizer, BitLinear kernels, and CoT prompting are all in C++.

---

## 1. Model Card

| Item | Value |
| :--- | :--- |
| Name | **BPT-1** |
| Parameters | **2.5B** |
| Architecture | Transformer + BitLinear (W1.58A8) |
| Weights | Ternary `{-1, 0, +1}` (1.58-bit, absmean) |
| Activations | INT8 per-token (absmax) |
| FFN activation | **ReLU²** (squared ReLU) |
| Normalization | **subln** |
| Position | RoPE |
| Bias | None |
| Tokenizer | LLaMA-3 byte-level BPE, **128,256** vocab |
| Context | 8,192 tokens (prototype) |
| Training (user target) | **1 lakh tokens** fine-tune (see `docs/TRAINING.md`) |
| Inference | C++17 CPU kernels (`bitnet.cpp` style) |
| Reasoning | **Chain-of-Thought prompting** (few-shot, step-by-step) |

### Config (`config/bpt1_config.json`)

- Layers: **24**, Hidden: **2048**, FFN: **8192** (ReLU²)
- Heads: **32 Q / 8 KV**, head dim **64**, Vocab **128,256**
- Total: ~2.5B params

Reference efficiency (2B4T Table 1): **0.4 GB memory, 29 ms CPU TPOT, 0.028 J** for the 2B model. BPT-1 targets the same regime.

---

## 2. Repository Layout (C++ only)

```
bpt-1/
  README.md
  config/bpt1_config.json
  cpp/
    CMakeLists.txt
    include/bpt1/
      config.h         <- Config (mirrors JSON)
      tokenizer.h      <- LLaMA-3 BPE + CoT special tokens
      bitlinear.h      <- W1.58A8 (absmean/absmax, STE)
      transformer.h    <- subln, RoPE, Attention, ReLU2 FFN
      cot.h            <- Chain-of-Thought prompting + parsing
      training.h       <- C++ training (Pretrain/SFT/DPO, AdamW, LR sched)
    src/
      tokenizer.cpp
      bitlinear.cpp    <- pack/unpack ternary, W1.58A8 dot product
      transformer.cpp
      cot.cpp
      training.cpp     <- C++ training loop (1 lakh tokens target)
      main.cpp         <- demo + --train flag
  docs/
    ARCHITECTURE.md
    COT_INTEGRATION.md
    TRAINING.md
  examples/dsa_cot_example.txt
```

---

## 3. Build & Run (C++17, no GPU, no Python)

```bash
cd bpt-1/cpp
g++ -std=c++17 -O3 -march=native -mpopcnt -Iinclude -o bpt1_demo src/*.cpp
./bpt1_demo                       # inference demo (DSA + CoT)
./bpt1_demo --train sft --tokens 100000 --steps 100 --data ../examples/dsa_cot_example.txt
```

With CMake:

```bash
cd bpt-1/cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bpt1_demo --train sft
```

---

## 4. How CoT is integrated (Wei et al. 2022)

1. **Training (SFT):** Data as triples `(input, chain_of_thought, output)` with `<think>...</think><answer>...</answer>` format. Loaded by `training.cpp::load_cot_file`.
2. **Inference:** Few-shot prompt with 8 CoT exemplars + `"Let's think step by step."` Built by `cot.cpp::build_cot_prompt`, parsed by `parse_cot_output`.

See `docs/COT_INTEGRATION.md`.

---

## 5. Training in C++ (1 lakh tokens)

Full 4T-token pretraining (Microsoft's recipe) needs a GPU cluster. For this repo, the C++ trainer targets **fine-tuning on 1 lakh tokens** (DSA/Code + CoT data) on CPU/Kaggle:

```bash
./bpt1_demo --train sft --tokens 100000 --steps 500
```

Recipe (LR/WD schedules, data mix) is in `docs/TRAINING.md`. The C++ loop implements two-stage cosine LR + cooldown, AdamW, and STE BitLinear forward.

---

## 6. References (only these three papers)

1. Ma, S. et al. arXiv:2402.17764v1, 2024.
2. Ma, S. et al. arXiv:2504.12285v1, 2025.
3. Wei, J. et al. arXiv:2201.11903v6, NeurIPS 2022.

---

## 7. Limitations

- Trained weights are **not bundled**; the demo uses stub weights to verify the forward path. Real weights come from C++ training (`--train`) on your 1 lakh-token dataset.
- CoT gains at 2.5B are smaller than at 540B (Wei et al.); few-shot exemplars + CoT SFT are essential.
