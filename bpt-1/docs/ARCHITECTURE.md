# BPT-1 Architecture

Built **only** from:
- Ma et al. *BitNet b1.58*, arXiv:2402.17764v1
- Ma et al. *BitNet b1.58 2B4T Technical Report*, arXiv:2504.12285v1
- Wei et al. *Chain-of-Thought Prompting*, arXiv:2201.11903v6

## 1. Backbone

Standard Transformer (Vaswani et al.) with LLaMA-alike components:
- **RMSNorm / subln** normalization, **no biases** anywhere.
- **RoPE** positional embeddings.
- **GQA attention** (32 Q heads / 8 KV heads, head dim 64) — LLaMA-style.
- **FFN: BitLinear → ReLU² → BitLinear** (2B4T report replaces SwiGLU with squared ReLU for sparsity in 1-bit context).

## 2. BitLinear (W1.58A8)

Every linear layer is a `BitLinear`:
- **Weights:** ternary `{-1, 0, +1}` via **absmean**:
  `gamma = mean(|W|)`, `W_b = RoundClip(W/gamma, -1, 1)`.
- **Activations:** INT8 via **absmax per-token**:
  `scale = max|x|/127`, `x_q = RoundClip(x/scale, -127, 127)`.
- **Training:** Straight-Through Estimator (STE) — forward uses quantized
  values, backward passes gradients through.
- **Inference:** packed ternary weights + INT8 activations, integer dot
  product (`bitnet.cpp` style). No FP16 matmul in the inner loop.

## 3. Tokenizer

LLaMA-3 byte-level BPE, vocab **128,256** (2B4T report §2). Special tokens
include BOS/EOS/PAD plus CoT markers `<think>`, `</think>`, `<answer>`,
`</answer>` for reasoning/answer separation.

## 4. Scale (BPT-1 = 2.5B)

| Config | Value |
| :--- | :--- |
| Layers | 24 |
| d_model | 2048 |
| FFN dim | 8192 (ReLU²) |
| Heads | 32 Q / 8 KV, dim 64 |
| Vocab | 128,256 |
| Context | 8,192 (prototype) |
| Params | ~2.5B |

Reference efficiency (2B4T Table 1, 2B model): **0.4 GB non-embedding
memory, 29 ms CPU TPOT, 0.028 J energy** — BPT-1 targets the same regime.

## 5. What BPT-1 does NOT use

No hybrid convolution backbone, no MoE. BPT-1 is a pure BitNet Transformer + CoT prompting.
