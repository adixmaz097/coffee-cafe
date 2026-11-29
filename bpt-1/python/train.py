"""
BPT-1 training skeleton — 3 phases from BitNet b1.58 2B4T report (Sec. 3):
  1) Pretrain (4T tokens, two-stage LR + WD, DCLM/FineWeb-EDU/synthetic math/code)
  2) SFT (WildChat, LMSYS-Chat-1M, WizardLM, SlimOrca + CoT reasoning traces)
  3) DPO (direct preference optimization)
CoT triples from Wei et al. arXiv:2201.11903 are mixed into SFT.
Full 4T-token run needs a GPU cluster; this file is the runnable skeleton.
"""
import argparse
import math
import torch
from torch.utils.data import DataLoader, Dataset

from model import BPT1
from cot_data import DEFAULT_EXEMPLARS, format_cot_sample


class TextDataset(Dataset):
    def __init__(self, texts: list[str], max_len: int = 2048):
        self.texts, self.max_len = texts, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        # Stub tokenization (byte-level); prod uses LLaMA-3 BPE 128256.
        ids = [b % 128256 for b in self.texts[i].encode()[: self.max_len]]
        x = torch.tensor(ids[:-1] or [0], dtype=torch.long)
        y = torch.tensor(ids[1:] or [0], dtype=torch.long)
        return x, y


def lr_at(step: int, total: int, peak: float = 3e-4, cooldown_at: float = 0.5):
    """Two-stage cosine + cooldown (2B4T Sec. 3.1.1)."""
    if step < total * cooldown_at:
        p = step / max(1, total * cooldown_at)
        return peak * 0.5 * (1 + math.cos(math.pi * p))
    p = (step - total * cooldown_at) / max(1, total * (1 - cooldown_at))
    return (peak * 0.1) * 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pretrain", "sft", "dpo"], default="sft")
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--ckpt", default="./ckpt/bpt1_bf16.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BPT1().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    if args.phase == "sft":
        # CoT SFT: format exemplars as <think>...</think><answer>...</answer>
        texts = [format_cot_sample(e) for e in DEFAULT_EXEMPLARS]
        print(f"SFT: {len(texts)} CoT samples (expand with WildChat/LMSYS/WizardLM/SlimOrca)")
    else:
        texts = ["BPT-1 pretraining stub. Replace with DCLM/FineWeb-EDU stream."]

    dl = DataLoader(TextDataset(texts), batch_size=2, shuffle=True)
    model.train()
    for step in range(args.steps):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.steps)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step % 20 == 0:
            print(f"step {step} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e}")

    torch.save(model.state_dict(), args.ckpt)
    print(f"Saved {args.ckpt} (phase={args.phase})")


if __name__ == "__main__":
    main()
