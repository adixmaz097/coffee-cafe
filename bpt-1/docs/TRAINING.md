# BPT-1 Training Recipe

Source: BitNet b1.58 2B4T Technical Report (arXiv:2504.12285v1), §3.
CoT data: Wei et al. (arXiv:2201.11903v6).

## Phase 1 — Pretrain (4T tokens)

- **Data:** DCLM web crawl + FineWeb-EDU + synthetic math + code.
  Stage 1: bulk web. Stage 2 (cooldown): higher-quality curated data.
- **LR schedule:** Two-stage cosine + cooldown.
  Stage 1: high peak LR (1-bit models are more stable, allow aggressive steps).
  Mid-training: abrupt decay to lower peak, cosine thereafter.
- **Weight decay:** Cosine to 0.1 in Stage 1, then 0 in Stage 2 (cooldown).
- **Precision:** BF16 master weights; BitLinear quantizes on every forward
  (absmean weights, absmax activations, STE).

## Phase 2 — SFT

- **Data:** WildChat, LMSYS-Chat-1M, WizardLM Evol-Instruct, SlimOrca
  + synthetic reasoning/instruction data.
- **CoT mix:** Add `(input, chain_of_thought, output)` triples for math,
  DSA, and code (see `training.cpp::load_cot_file`). This is how BPT-1 learns to
  reason step-by-step instead of answering directly.

## Phase 3 — DPO

Direct Preference Optimization on instruction/preference pairs.
(PPO/GRPO noted as future work in the report; BPT-1 follows Pretrain→SFT→DPO.)

## Export

- **bf16 master** (`bitnet-b1.58-2B-4T-bf16` style) for training.
- **1.58-bit packed** (`bitnet-b1.58-2B-4T` style) for inference.
- **GGUF** for `bitnet.cpp` CPU inference.
Export packs FP32 master weights to 1.58-bit (see `bitlinear.cpp::pack_ternary`).

## Evaluation targets (2B4T Table 1, 2B model)

GSM8K 58.38, HumanEval+ 38.40, MMLU 53.17, ARC-Challenge 49.91,
IFEval 53.48, avg 54.19 — at 0.4 GB / 29 ms / 0.028 J.
BPT-1 (2.5B) should be evaluated on the same suite + DSA/code CoT tasks.
