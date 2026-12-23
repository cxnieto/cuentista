"""A Llama-style decoder, small enough to train on a laptop CPU. Same layout as the GGUF 'llama' architecture."""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab: int = 8192
    width: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 1024
    context: int = 256
    rope_base: float = 10000.0
    eps: float = 1e-5

    def to_dict(self) -> dict:
        return asdict(self)


def rotary(x: torch.Tensor, base: float) -> torch.Tensor:
    """Rotate each consecutive pair (x[2i], x[2i+1]) by position * base^(-2i/d). x: (B, H, T, D)."""
    t, d = x.shape[-2], x.shape[-1]
    freqs = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
    cos, sin = angles.cos(), angles.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        size = c.width // c.heads
        self.attn_norm = nn.RMSNorm(c.width, eps=c.eps)
        self.q = nn.Linear(c.width, c.heads * size, bias=False)
        self.k = nn.Linear(c.width, c.kv_heads * size, bias=False)
        self.v = nn.Linear(c.width, c.kv_heads * size, bias=False)
        self.o = nn.Linear(c.heads * size, c.width, bias=False)
        self.ffn_norm = nn.RMSNorm(c.width, eps=c.eps)
        self.gate = nn.Linear(c.width, c.hidden, bias=False)
        self.up = nn.Linear(c.width, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c
        b, t, _ = x.shape
        size = c.width // c.heads
        h = self.attn_norm(x)
        q = rotary(self.q(h).view(b, t, c.heads, size).transpose(1, 2), c.rope_base)
        k = rotary(self.k(h).view(b, t, c.kv_heads, size).transpose(1, 2), c.rope_base)
        v = self.v(h).view(b, t, c.kv_heads, size).transpose(1, 2)
        rep = c.heads // c.kv_heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(b, t, c.width))
        h = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Cuentista(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=c.eps)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.norm(x) @ self.embed.weight.T

    @torch.no_grad()
    def generate(
        self,
        ids: list[int],
        steps: int,
        temperature: float = 0.8,
        top_k: int = 40,
        seed: int = 0,
    ) -> list[int]:
        g = torch.Generator().manual_seed(seed)
        out = list(ids)
        for _ in range(steps):
            logits = self(torch.tensor([out[-self.c.context :]]))[0, -1]
            if temperature <= 0:
                out.append(int(logits.argmax()))
                continue
            vals, idx = (logits / temperature).topk(top_k)
            out.append(int(idx[torch.multinomial(vals.softmax(-1), 1, generator=g)]))
        return out
