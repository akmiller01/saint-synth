"""Saint-style masked self-attention transformer for tabular generation.

Inspired by saint's architecture (PreNorm residual self-attention over a
row's tokens, GEGLU feed-forward block, learned embeddings for categorical
tokens), adapted for generation: the whole row is a single character-token
stream, and the model is trained as a denoiser that predicts masked tokens
and is sampled at generation time (saint's self-supervised reconstruction /
denoising path).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, attn_dropout=0.1):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, x, key_mask=None):
        # x: (b, n, dim)
        b, n, dim = x.shape
        h = self.heads
        qkv = self.to_qkv(x).reshape(b, n, 3, h, dim // h)
        q, k, v = qkv.unbind(dim=2)  # each (b, n, h, d)
        q = q.permute(0, 2, 1, 3)  # (b, h, n, d)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        sim = q @ k.transpose(-2, -1) * self.scale  # (b, h, n, n)
        if key_mask is not None:
            # key_mask: (b, n) bool — True = attend. Mask padded keys.
            sim = sim.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        attn = sim.softmax(dim=-1)
        attn = self.dropout(attn)
        out = attn @ v  # (b, h, n, d)
        out = out.permute(0, 2, 1, 3).reshape(b, n, h * (dim // h))
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, depth, attn_dropout, ff_dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Residual(Attention(dim, heads, dim_head, attn_dropout))),
                PreNorm(dim, Residual(FeedForward(dim, 4, ff_dropout))),
            ]))

    def forward(self, x, key_mask=None):
        for attn, ff in self.layers:
            x = attn(x, key_mask=key_mask)
            x = ff(x)
        return x


class SaintTransformer(nn.Module):
    """Masked denoiser over a whole row of characters."""

    def __init__(self, vocab_size, dim=128, depth=3, heads=4, dim_head=32,
                 attn_dropout=0.1, ff_dropout=0.1, max_seq_len=192):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.embeds = nn.Embedding(vocab_size, dim)
        self.pos_embeds = nn.Embedding(max_seq_len, dim)
        self.transformer = TransformerBlock(dim, heads, dim_head, depth, attn_dropout, ff_dropout)
        self.head = nn.Linear(dim, vocab_size)
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_seq_len = max_seq_len

    def forward(self, x, key_mask=None):
        """x: (b, n) token ids. key_mask: (b, n) bool — True = attend.

        Returns logits (b, n, vocab)."""
        b, n = x.shape
        pos = torch.arange(n, device=x.device).unsqueeze(0).expand(b, n)
        x = self.embeds(x) + self.pos_embeds(pos)
        x = self.transformer(x, key_mask=key_mask)
        return self.head(x)

    def init_masked(self, x, bos_id, mask_id):
        """Return an all-MASK start sequence (BOS fixed) for generation."""
        b, n = x.shape
        seq = torch.full((b, n), mask_id, device=x.device, dtype=torch.long)
        seq[:, 0] = bos_id
        return seq


def count_params(model):
    return sum(p.numel() for p in model.parameters())
