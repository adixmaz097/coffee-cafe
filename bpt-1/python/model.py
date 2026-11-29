"""
BPT-1 PyTorch model — BitNet b1.58 (W1.58A8) Transformer
Sources (only):
  - Ma et al. arXiv:2402.17764 (BitNet b1.58: absmean, BitLinear, LLaMA-alike)
  - Ma et al. arXiv:2504.12285 (BitNet b1.58 2B4T: subln, ReLU2, RoPE, no bias,
    LLaMA-3 tokenizer 128256, Pretrain->SFT->DPO)
  - Wei et al. arXiv:2201.11903 (Chain-of-Thought prompting)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def absmean_quantize(w: torch.Tensor):
    """W_b = RoundClip(W / gamma, -1, 1), gamma = mean(|W|). STE in backward."""
    gamma = w.abs().mean().clamp(min=1e-8)
    w_b = torch.round(w / gamma).clamp(-1, 1)
    # Straight-Through Estimator: forward uses w_b, backward passes grad
    w_ste = w + (w_b - w).detach()
    return w_ste, gamma


def absmax_quantize(x: torch.Tensor):
    """Per-token absmax to INT8: scale = max|x| / 127."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    x_q = torch.round(x / scale).clamp(-127, 127)
    x_ste = x + (x_q * scale - x).detach()
    return x_ste, scale


class BitLinear(nn.Module):
    """W1.58A8 BitLinear replacing nn.Linear (no bias)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        assert not bias, "BitNet removes all biases (LLaMA-alike)"
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_b, gamma = absmean_quantize(self.weight)
        x_q, _ = absmax_quantize(x)
        return F.linear(x_q, w_b) * gamma


class SubLN(nn.Module):
    """subln normalization (Wang et al. 2022) — RMSNorm-style."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D) with D even; cos/sin: (T, D/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    out = torch.stack([out1, out2], dim=-1).flatten(-2)
    return out


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int):
        super().__init__()
        self.n_heads, self.n_kv = n_heads, n_kv
        self.head_dim = d_model // n_heads
        self.q_proj = BitLinear(d_model, n_heads * self.head_dim)
        self.k_proj = BitLinear(d_model, n_kv * self.head_dim)
        self.v_proj = BitLinear(d_model, n_kv * self.head_dim)
        self.o_proj = BitLinear(n_heads * self.head_dim, d_model)

    def forward(self, x: torch.Tensor, cos, sin) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # repeat KV for GQA
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)


class FFN(nn.Module):
    """ReLU2 FFN: BitLinear -> ReLU^2 -> BitLinear (2B4T report)."""

    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.w1 = BitLinear(d_model, ffn_dim)
        self.w2 = BitLinear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.relu(self.w1(x)).pow(2))


class Block(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, n_heads: int, n_kv: int):
        super().__init__()
        self.norm1 = SubLN(d_model)
        self.norm2 = SubLN(d_model)
        self.attn = Attention(d_model, n_heads, n_kv)
        self.ffn = FFN(d_model, ffn_dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class BPT1(nn.Module):
    def __init__(self, layers=24, d_model=2048, ffn_dim=8192,
                 n_heads=32, n_kv=8, vocab=128256, max_len=8192, theta=500000.0):
        super().__init__()
        self.d_model, self.head_dim = d_model, d_model // n_heads
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [Block(d_model, ffn_dim, n_heads, n_kv) for _ in range(layers)]
        )
        self.norm = SubLN(d_model)
        self.head = BitLinear(d_model, vocab)
        # RoPE cache
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        x = self.emb(idx)
        cos, sin = self.cos_cached[:T], self.sin_cached[:T]
        for blk in self.layers:
            x = blk(x, cos, sin)
        return self.head(self.norm(x))
