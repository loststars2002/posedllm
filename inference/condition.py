"""Small auxiliary text and source-pose encoder shared across the first three tasks."""

import torch
from torch import nn
import torch.nn.functional as F


class ContextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 576))
        self.out = nn.Linear(192, 192)
        self.ff = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 576), nn.GELU(), nn.Linear(576, 192)
        )

    def forward(self, x, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 3, 64).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.out(
            F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            .transpose(1, 2)
            .reshape(b, n, d)
        )
        return x + self.ff(x)


class Condition(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("mapping", torch.zeros(126464, dtype=torch.long))
        self.emb = nn.Embedding(size, 192)
        self.pos = nn.Parameter(torch.randn(1, 512, 192) * 0.16)
        self.source = nn.Linear(72, 192)
        self.task = nn.Embedding(3, 192)
        self.blocks = nn.ModuleList([ContextBlock(), ContextBlock()])
        self.norm = nn.LayerNorm(192)
        self.decode = nn.Linear(192, 144)

    def forward(self, text, valid, src, task):
        t = self.emb(self.mapping[text])
        x = self.source(src.reshape(-1, 72)) + self.task(task)
        z = torch.cat([x[:, None], t], 1) + self.pos[:, : t.shape[1] + 1]
        valid = F.pad(valid, (1, 0), value=True)
        for block in self.blocks:
            z = block(z, valid)
        return self.norm(z)

    def context(self, text, valid, src, task):
        with torch.autocast("cuda", torch.bfloat16):
            z = self.forward(text, valid, src, task)[:, 0]
            y = self.decode(z)
        return torch.cat([z.float(), y.float()], 1)
