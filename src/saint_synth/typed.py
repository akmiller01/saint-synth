"""Saint-style typed cell model for synthetic tabular generation.

This is a from-scratch implementation of SAINT (Somepalli, Goldblum,
Schwarzschild, Bruss, Goldstein, 2021 — arXiv:2106.01342) adapted for
*generation* rather than context embedding prediction. The canonical PyTorch
implementation is somepago/saint (Apache-2.0, archived March 2026).

Each row is represented as a typed cell stream — one cell per column — and
processed by a saint-style transformer adapted for generation:

- Numeric columns: per-column scalar MLP over the normalized value.
- Low-cardinality string columns (categorical): a shared category-token
  embedding table with per-column heads.
- High-cardinality string columns (text): character embeddings, decoded
  char-by-char by a causal character model.
- Row-level attention: bidirectional transformer over the row's cells.
- Column-level attention: per-cell cross-row (batch) attention, so each cell
  carries context of the dataset being generated.
- Training objective: committed-prefix masking (saint's denoising path,
  adapted to the decode-time pattern) — commit a random prefix of cells,
  mask the suffix, supervise the masked cells.
- Decoding: cells are committed left-to-right and the model is re-evaluated at
  each commitment — the causal discipline that made earlier masked-decode
  designs unusable.
"""
import csv
import io
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BOS = "\x01"
EOS = "\x02"
MASK = "\x03"
PAD = "\x04"


# ---------------------------------------------------------------------------
# Column specs
# ---------------------------------------------------------------------------

def column_kind(df, col, cat_threshold):
    """Classify a column as numeric | categorical | text."""
    if pd.api.types.is_numeric_dtype(df[col]):
        return "numeric"
    n_unique = int(df[col].nunique())
    if n_unique <= cat_threshold:
        return "categorical"
    return "text"


def build_specs(train_df, cat_threshold=50, n_bins=64):
    """Build per-column specs from training data (no eval rows)."""
    columns = list(train_df.columns)
    specs = []
    for col in columns:
        kind = column_kind(train_df, col, cat_threshold)
        if kind == "numeric":
            vals = train_df[col].dropna().astype(float).values
            mean = float(np.mean(vals))
            std = float(np.std(vals)) or 1e-9
            edges = np.array(np.quantile(vals, np.linspace(0, 1, n_bins + 1)), dtype=np.float64)
            edges = np.unique(edges)
            if len(edges) < 2:
                edges = np.array([vals.min(), vals.max() + 1e-9], dtype=np.float64)
            is_int = bool(np.all(np.equal(vals, np.round(vals))))
            specs.append({
                "col": col, "kind": "numeric", "mean": mean, "std": std,
                "bin_edges": edges.tolist(), "n_bins": len(edges) - 1,
                "train_values": vals.tolist(), "fmt": "int" if is_int else "float",
            })
        elif kind == "categorical":
            values = train_df[col].fillna("").astype(str).values
            categories = sorted(set(values))
            specs.append({
                "col": col, "kind": "categorical",
                "categories": categories,
                "cat_map": {c: i for i, c in enumerate(categories)},
            })
        else:
            values = train_df[col].fillna("").astype(str).values
            specs.append({
                "col": col, "kind": "text",
                "n_unique": int(train_df[col].nunique()),
                "train_values": values.tolist(),
            })
    return columns, specs


def normalized_value(spec, v):
    return (float(v) - spec["mean"]) / spec["std"]


def bin_edges_array(spec):
    return np.array(spec["bin_edges"], dtype=np.float64)


def bin_index(spec, z):
    edges = bin_edges_array(spec)
    idx = np.searchsorted(edges, float(z), side="right") - 1
    return int(np.clip(idx, 0, spec["n_bins"] - 1))


def flat_cat_table(nontext_specs):
    """Map (cell_idx, local_cat_str) -> global flat row id in the shared table."""
    flat = {}
    offset = 0
    for j, s in enumerate(nontext_specs):
        if s["kind"] != "categorical":
            continue
        for c, i in s["cat_map"].items():
            flat[(j, c)] = offset + i
        offset += len(s["categories"])
    return flat, offset


# ---------------------------------------------------------------------------
# Building blocks (saint style)
# ---------------------------------------------------------------------------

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
    def __init__(self, dim, heads=4, dim_head=32, attn_dropout=0.1, causal=True):
        super().__init__()
        self.causal = causal
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, x, key_mask=None):
        b, n, dim = x.shape
        h = self.heads
        qkv = self.to_qkv(x).reshape(b, n, 3, h, dim // h)
        q, k, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        sim = q @ k.transpose(-2, -1) * self.scale
        if self.causal:
            causal = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            sim = sim.masked_fill(causal[None, None, :, :], float("-inf"))
        if key_mask is not None:
            sim = sim.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        attn = sim.softmax(dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(b, n, h * (dim // h))
        return self.to_out(out)


class Block(nn.Module):
    def __init__(self, dim, heads, dim_head, attn_dropout, ff_dropout, causal=True):
        super().__init__()
        self.attn = PreNorm(dim, Attention(dim, heads, dim_head, attn_dropout, causal=causal))
        self.ff = PreNorm(dim, FeedForward(dim, 4, ff_dropout))

    def forward(self, x, key_mask=None):
        x = x + self.attn(x, key_mask=key_mask)
        x = x + self.ff(x)
        return x


class ScalarMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        return self.net(x)


class ColumnAttention(nn.Module):
    """Per-cell cross-row attention: each cell position attends across the batch."""

    def __init__(self, dim, heads=4, dim_head=32, attn_dropout=0.1):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head, attn_dropout, causal=False)

    def forward(self, x):
        perm = x.permute(1, 0, 2)
        out = self.attn(perm)
        return out.permute(1, 0, 2)


class TypedEncoder(nn.Module):
    def __init__(self, nontext_specs, dim=128, depth=3, heads=4, dim_head=32,
                 attn_dropout=0.1, ff_dropout=0.1):
        super().__init__()
        self.nontext_specs = nontext_specs
        self.n_cells = len(nontext_specs)
        self.dim = dim
        self.numeric_idx = [j for j, s in enumerate(nontext_specs) if s["kind"] == "numeric"]
        self.categorical_idx = [j for j, s in enumerate(nontext_specs) if s["kind"] == "categorical"]
        self.scalar_mls = nn.ModuleDict({str(j): ScalarMLP(dim) for j in self.numeric_idx})
        _, total = flat_cat_table(nontext_specs)
        self.total_categories = total
        self.cat_table = nn.Embedding(total, dim) if total > 0 else None
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.col_embeds = nn.Embedding(self.n_cells, dim)
        self.blocks = nn.ModuleList([
            Block(dim, heads, dim_head, attn_dropout, ff_dropout, causal=False)
            for _ in range(depth)
        ])
        self.col_attn = ColumnAttention(dim, heads, dim_head, attn_dropout)
        self.numeric_heads = nn.ModuleDict({
            str(j): nn.Linear(dim, nontext_specs[j]["n_bins"]) for j in self.numeric_idx
        })
        self.categorical_heads = nn.ModuleDict({
            str(j): nn.Linear(dim, len(nontext_specs[j]["categories"])) for j in self.categorical_idx
        })
        self.cat_offsets = {}
        offset = 0
        for j in self.categorical_idx:
            self.cat_offsets[j] = offset
            offset += len(nontext_specs[j]["categories"])

    def forward(self, values, mask):
        e = []
        for j in range(self.n_cells):
            s = self.nontext_specs[j]
            if s["kind"] == "numeric":
                e.append(self.scalar_mls[str(j)](values[j][:, None]))
            else:
                e.append(self.cat_table(values[j]))
        x = torch.stack(e, dim=1)
        pos = torch.arange(self.n_cells, device=x.device)
        x = x + self.col_embeds.weight[pos]
        # masked cells keep their position (column identity) but lose their content
        mask_tok = self.mask_token[None, None, :] + self.col_embeds.weight[pos][None, :, :]
        mask_tok = mask_tok.expand(x.shape[0], self.n_cells, self.dim)
        x = torch.where(mask.unsqueeze(-1), mask_tok, x)
        for block in self.blocks:
            x = block(x)
        return self.col_attn(x)

    def cell_logits(self, y):
        heads = {str(j): (self.numeric_heads[str(j)] if j in self.numeric_idx
                          else self.categorical_heads[str(j)])
                 for j in range(self.n_cells)}
        return {j: heads[str(j)](y[:, j]) for j in range(self.n_cells)}


class CharDecoder(nn.Module):
    """Causal character-level decoder for a free-text column."""

    def __init__(self, vocab_size, dim=128, depth=3, heads=4, dim_head=32,
                 attn_dropout=0.1, ff_dropout=0.1, max_seq_len=192):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.embeds = nn.Embedding(vocab_size, dim)
        self.pos_embeds = nn.Embedding(max_seq_len, dim)
        self.blocks = nn.ModuleList([
            Block(dim, heads, dim_head, attn_dropout, ff_dropout, causal=True)
            for _ in range(depth)
        ])
        self.head = nn.Linear(dim, vocab_size)
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_seq_len = max_seq_len

    def forward(self, x, key_mask=None):
        b, n = x.shape
        pos = torch.arange(n, device=x.device).unsqueeze(0).expand(b, n)
        x = self.embeds(x) + self.pos_embeds(pos)
        for block in self.blocks:
            x = block(x, key_mask=key_mask)
        return self.head(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_typed_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Trainer (typed)
# ---------------------------------------------------------------------------

class TypedTrainer:
    def __init__(self, csv_path, args):
        self.args = args
        self.model_type = "typed"

        from .data import load_csv, split_train_val
        df = load_csv(csv_path, args.rows, args.seed)
        self.df = df
        self.train_df, self.val_df = split_train_val(df, args.val_frac, args.seed)
        self.columns, self.specs = build_specs(self.train_df, args.cat_threshold, args.n_bins)
        self.text_cells = [i for i, s in enumerate(self.specs) if s["kind"] == "text"]
        self.nontext_cells = [i for i, s in enumerate(self.specs) if s["kind"] != "text"]
        self.nontext_specs = [self.specs[i] for i in self.nontext_cells]
        self.n_nontext = len(self.nontext_specs)

        self.text_specs = {}
        for pos in self.text_cells:
            col = self.specs[pos]["col"]
            spec = self.specs[pos]
            chars = set()
            for v in spec["train_values"]:
                chars.update(v)
            for ch in [BOS, EOS, MASK, PAD]:
                chars.add(ch)
            chars = sorted(chars)
            self.text_specs[col] = {"chars": chars,
                                    "stoi": {c: j for j, c in enumerate(chars)},
                                    "vocab_size": len(chars)}

        self.flat_cat, self.total_categories = flat_cat_table(self.nontext_specs)

        print(f"typed data: {len(self.train_df)} train / {len(self.val_df)} val rows, "
              f"{self.n_nontext} non-text cells "
              f"({sum(1 for s in self.nontext_specs if s['kind']=='numeric')} numeric, "
              f"{sum(1 for s in self.nontext_specs if s['kind']=='categorical')} categorical), "
              f"{len(self.text_cells)} text columns")

    # -- batch construction --------------------------------------------------

    def _batch_tensors(self, rows, device):
        values = []
        target_numeric = []
        target_categorical = []
        for j in range(self.n_nontext):
            pos = self.nontext_cells[j]
            col = self.specs[pos]["col"]
            s = self.nontext_specs[j]
            if s["kind"] == "numeric":
                raw = np.array([float(row[col]) for row in rows], dtype=np.float32)
                vals = np.array([normalized_value(s, r) for r in raw], dtype=np.float32)
                bins = np.array([bin_index(s, r) for r in raw], dtype=np.int64)
                values.append(torch.tensor(vals, device=device))
                target_numeric.append(torch.tensor(bins, device=device))
                target_categorical.append(None)
            else:
                raw = np.array([str(row[col]).strip() for row in rows])
                flat_ids = np.array([self.flat_cat.get((j, v), 0) for v in raw], dtype=np.int64)
                local_ids = np.array([s["cat_map"].get(v, 0) for v in raw], dtype=np.int64)
                values.append(torch.tensor(flat_ids, dtype=torch.long, device=device))
                target_categorical.append(torch.tensor(local_ids, device=device))
                target_numeric.append(None)
        return values, target_numeric, target_categorical

    def _mask_for_batch(self, b, device):
        # commit a random prefix of cells, mask the suffix; supervise exactly
        # the first masked cell — exactly the decode-time commitment pattern
        commit = torch.randint(0, self.n_nontext, (b,), dtype=torch.long, device=device)
        mask = torch.zeros(b, self.n_nontext, dtype=torch.bool, device=device)
        for i in range(b):
            m = int(commit[i])
            mask[i, m:] = True
        return mask

    def _loss_on_batch(self, model, rows, device):
        b = len(rows)
        values, target_numeric, target_categorical = self._batch_tensors(rows, device)
        mask = self._mask_for_batch(b, device)
        y = model(values, mask)
        logits = model.cell_logits(y)
        total = 0.0
        n = 0
        for j in range(self.n_nontext):
            m = mask[:, j]
            n_j = int(m.sum())
            if n_j == 0:
                continue
            s = self.nontext_specs[j]
            lg = logits[j][m]
            target = target_numeric[j][m] if s["kind"] == "numeric" else target_categorical[j][m]
            total += F.cross_entropy(lg, target, reduction="sum")
            n += n_j
        return total / max(n, 1), n

    # -- text decoder ---------------------------------------------------------

    def _text_loss_on_batch(self, model, lines, device, state):
        chars, stoi = state["chars"], state["stoi"]
        bos, eos, pad = stoi[BOS], stoi[EOS], stoi[PAD]
        seqs = [([bos] + [stoi[c] for c in line] + [eos]) for line in lines]
        max_len = max(len(s) for s in seqs)
        b = len(seqs)
        seq = np.full((b, max_len), pad, dtype=np.int64)
        valid = np.zeros((b, max_len), dtype=bool)
        for i, s in enumerate(seqs):
            seq[i, :len(s)] = s
            valid[i, :len(s)] = True
        seq_t = torch.tensor(seq, dtype=torch.long, device=device)
        valid_t = torch.tensor(valid, dtype=torch.bool, device=device)
        key_mask = valid_t[:, :-1]
        logits = model(seq_t[:, :-1], key_mask=key_mask)
        target = seq_t[:, 1:]
        target = target.masked_fill(~(valid_t[:, 1:]), -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              target.reshape(-1), ignore_index=-100)

    def _eval_val(self, encoder, text_models, device):
        encoder.eval()
        for m in text_models.values():
            m.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for start in range(0, len(self.val_df), 64):
                rows = [r for _, r in self.val_df.iloc[start:start + 64].iterrows()]
                loss, _ = self._loss_on_batch(encoder, rows, device)
                total += loss.item() * len(rows)
                n += len(rows)
                for col, model in text_models.items():
                    lines = [str(r[col]) for r in rows]
                    tl = self._text_loss_on_batch(model, lines, device, self.text_specs[col])
                    total += tl.item() * len(rows)
                    n += len(rows)
        encoder.train()
        for m in text_models.values():
            m.train()
        return total / max(n, 1)

    # -- train --------------------------------------------------------------

    def train(self):
        torch.manual_seed(self.args.seed)
        device = torch.device(self.args.device if torch.cuda.is_available() else "cpu")
        print(f"device: {device}")
        rng = np.random.default_rng(self.args.seed)
        t0 = time.time()

        encoder = TypedEncoder(
            self.nontext_specs,
            dim=self.args.dim,
            depth=self.args.depth,
            heads=self.args.heads,
            dim_head=self.args.dim_head,
            attn_dropout=self.args.attn_dropout,
            ff_dropout=self.args.ff_dropout,
        ).to(device)
        print(f"encoder params: {count_typed_params(encoder):,}")

        text_models = {}
        for col, spec in self.text_specs.items():
            model = CharDecoder(
                spec["vocab_size"],
                dim=self.args.dim,
                depth=self.args.depth,
                heads=self.args.heads,
                dim_head=self.args.dim_head,
                attn_dropout=self.args.attn_dropout,
                ff_dropout=self.args.ff_dropout,
                max_seq_len=self.args.text_max_seq_len,
            ).to(device)
            text_models[col] = model
            print(f"text decoder {col} params: {count_params(model):,}")

        optimizer = torch.optim.Adam(encoder.parameters(), lr=self.args.lr)
        text_optimizers = {col: torch.optim.Adam(m.parameters(), lr=self.args.lr)
                          for col, m in text_models.items()}

        best_val = float("inf")
        best_state = None
        best_text_states = None
        steps_since_improve = 0
        history = []
        step = 0
        while step < self.args.max_steps:
            step += 1
            idx = rng.choice(len(self.train_df), size=self.args.batch_size, replace=True)
            rows = [r for _, r in self.train_df.iloc[idx].iterrows()]

            loss, _ = self._loss_on_batch(encoder, rows, device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), self.args.grad_clip)
            optimizer.step()

            text_loss = 0.0
            for col, model in text_models.items():
                lines = [str(r[col]) for r in rows]
                tl = self._text_loss_on_batch(model, lines, device, self.text_specs[col])
                text_optimizers[col].zero_grad()
                tl.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                text_optimizers[col].step()
                text_loss += tl.item()

            if step % self.args.log_every == 0:
                print(f"step {step}/{self.args.max_steps}: loss {loss.item():.4f} text_loss {text_loss:.4f}")

            if step % self.args.val_every == 0 or step == 1:
                val_loss = self._eval_val(encoder, text_models, device)
                print(f"step {step}: val_loss {val_loss:.4f}")
                history.append({"step": step, "val_loss": val_loss})
                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    steps_since_improve = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
                    best_text_states = {col: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                                        for col, m in text_models.items()}
                else:
                    steps_since_improve += 1
                if steps_since_improve >= self.args.patience and not self.args.force_finish:
                    print(f"early stop at step {step} (best val {best_val:.4f})")
                    break

        elapsed = time.time() - t0
        print(f"training done in {elapsed:.1f}s, best val {best_val:.4f}")

        if best_state is not None:
            encoder.load_state_dict(best_state)
        if best_text_states is not None:
            for col, model in text_models.items():
                model.load_state_dict(best_text_states[col])

        os.makedirs(os.path.dirname(self.args.out) or ".", exist_ok=True)
        torch.save({
            "model_type": "typed",
            "config": {
                "dim": self.args.dim,
                "depth": self.args.depth,
                "heads": self.args.heads,
                "dim_head": self.args.dim_head,
                "attn_dropout": self.args.attn_dropout,
                "ff_dropout": self.args.ff_dropout,
                "cat_threshold": self.args.cat_threshold,
                "text_max_seq_len": self.args.text_max_seq_len,
            },
            "columns": self.columns,
            "specs": self.specs,
            "nontext_cells": self.nontext_cells,
            "text_cells": self.text_cells,
            "nontext_specs": self.nontext_specs,
            "encoder_state": encoder.state_dict(),
            "text_states": {col: m.state_dict() for col, m in text_models.items()},
            "text_specs": self.text_specs,
            "best_val_loss": best_val,
            "history": history,
            "n_params": count_typed_params(encoder),
            "n_rows": len(self.train_df),
            "elapsed_sec": elapsed,
            "args": {k: v for k, v in vars(self.args).items() if k != "func"},
        }, self.args.out)
        print("saved", self.args.out)
        return encoder


# ---------------------------------------------------------------------------
# Generation (typed)
# ---------------------------------------------------------------------------

class TypedDecoder:
    def __init__(self, ckpt, device="cpu"):
        self.ckpt = ckpt
        self.device = device
        self.config = ckpt["config"]
        self.columns = ckpt["columns"]
        self.nontext_cells = ckpt["nontext_cells"]
        self.text_cells = ckpt["text_cells"]
        self.nontext_specs = ckpt["nontext_specs"]
        self.specs = ckpt["specs"]

        self.encoder = TypedEncoder(
            self.nontext_specs,
            dim=self.config["dim"],
            depth=self.config["depth"],
            heads=self.config["heads"],
            dim_head=self.config["dim_head"],
            attn_dropout=self.config["attn_dropout"],
            ff_dropout=self.config["ff_dropout"],
        )
        self.encoder.load_state_dict(ckpt["encoder_state"])
        self.encoder.eval()
        self.encoder.to(device)

        self.text_models = {}
        for col, state in ckpt["text_states"].items():
            spec = ckpt["text_specs"][col]
            model = CharDecoder(
                spec["vocab_size"],
                dim=self.config["dim"],
                depth=self.config["depth"],
                heads=self.config["heads"],
                dim_head=self.config["dim_head"],
                attn_dropout=self.config["attn_dropout"],
                ff_dropout=self.config["ff_dropout"],
                max_seq_len=self.config["text_max_seq_len"],
            )
            model.load_state_dict(state)
            model.eval()
            model.to(device)
            self.text_models[col] = model

        self.flat_cat, _ = flat_cat_table(self.nontext_specs)

    def _input_values(self, committed, b, device):
        values = []
        mask = torch.zeros(b, len(self.nontext_specs), dtype=torch.bool, device=device)
        for j, s in enumerate(self.nontext_specs):
            if j in committed and committed[j] is not None:
                values.append(committed[j].to(device))
            else:
                mask[:, j] = True
                if s["kind"] == "numeric":
                    values.append(torch.zeros(b, device=device))
                else:
                    values.append(torch.zeros(b, dtype=torch.long, device=device))
        return values, mask

    @torch.no_grad()
    def sample_cells(self, n_rows, temperature, seed, batch_size):
        """Generate all non-text cells. Returns dict {j: list[str]} raw cells."""
        rng = np.random.default_rng(seed)
        n_cells = len(self.nontext_specs)
        outputs = {j: [] for j in range(n_cells)}
        b = 0
        while b < n_rows:
            nb = min(batch_size, n_rows - b)
            committed = {}
            for j in range(n_cells):
                s = self.nontext_specs[j]
                values, mask = self._input_values(committed, nb, self.device)
                y = self.encoder(values, mask)
                logits = self.encoder.cell_logits(y)
                lg = logits[j] / max(temperature, 1e-6)
                probs = torch.softmax(lg, dim=-1)
                sampled = torch.multinomial(probs, 1).squeeze(1)

                if s["kind"] == "numeric":
                    bin_edges = bin_edges_array(s)
                    pool = np.array(s["train_values"], dtype=np.float64)
                    vals = np.zeros(nb, dtype=np.float64)
                    for i in range(nb):
                        bin_i = int(sampled[i])
                        lo = bin_edges[bin_i]
                        hi = bin_edges[min(bin_i + 1, len(bin_edges) - 1)]
                        members = pool[(pool >= lo) & (pool < hi)]
                        if len(members) == 0:
                            members = pool[(pool >= lo - 1e-9) & (pool < hi + 1e-9)]
                        if len(members) == 0:
                            members = pool
                        vals[i] = members[rng.integers(0, len(members))]
                    committed[j] = torch.tensor(
                        (vals - s["mean"]) / s["std"], dtype=torch.float32, device=self.device)
                    if s["fmt"] == "int":
                        str_vals = [str(int(round(v))) for v in vals]
                    else:
                        str_vals = [str(v) for v in vals]
                else:
                    categories = s["categories"]
                    vals_raw = [categories[int(sampled[i])] for i in range(nb)]
                    flat_ids = np.array([self.flat_cat[(j, v)] for v in vals_raw], dtype=np.int64)
                    committed[j] = torch.tensor(flat_ids, dtype=torch.long, device=self.device)
                    str_vals = vals_raw
                outputs[j].extend(str_vals)
            b += nb
        return outputs

    @torch.no_grad()
    def sample_text(self, col_pos, n_rows, temperature, seed, batch_size):
        col = self.specs[col_pos]["col"]
        model = self.text_models[col]
        spec = self.ckpt["text_specs"][col]
        chars = spec["chars"]
        stoi = spec["stoi"]
        bos, eos = stoi[BOS], stoi[EOS]
        mask, pad = stoi[MASK], stoi[PAD]
        out = []
        b = 0
        max_len = self.config["text_max_seq_len"]
        while b < n_rows:
            nb = min(batch_size, n_rows - b)
            gen = torch.Generator(device=self.device).manual_seed(seed + b)
            seq = torch.full((nb, 1), bos, device=self.device, dtype=torch.long)
            done = torch.zeros(nb, dtype=torch.bool, device=self.device)
            for step in range(1, max_len):
                key_mask = torch.ones(nb, seq.shape[1], dtype=torch.bool, device=self.device)
                logits = model(seq, key_mask=key_mask)
                probs = torch.softmax(logits[:, -1, :] / max(temperature, 1e-6), dim=-1)
                for bad in (bos, mask, pad):
                    probs[:, bad] = 0.0
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                next_id = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                seq = torch.cat([seq, next_id.unsqueeze(1)], dim=1)
                done = done | (next_id == eos)
                if bool(done.all()):
                    break
            for i in range(nb):
                row = seq[i].cpu().numpy()
                chars_list = [chars[t] for t in row[1:]]
                if EOS in chars_list:
                    chars_list = chars_list[:chars_list.index(EOS)]
                text = "".join(c for c in chars_list if c != MASK and c != PAD)
                out.append(text)
            b += nb
        return out


def load_typed_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt, TypedDecoder(ckpt, device)


def generate_typed_rows(checkpoint_path, n_rows=100, temperature=1.0, seed=42,
                       batch_size=32, device="cpu"):
    """Generate n_rows rows (column-ordered string cells) + meta."""
    t0 = time.time()
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    decoder = TypedDecoder(ckpt, device)

    committed_outputs = decoder.sample_cells(n_rows, temperature, seed, batch_size)

    text_outputs = {}
    for pos in decoder.text_cells:
        text_outputs[pos] = decoder.sample_text(pos, n_rows, temperature, seed, batch_size)

    columns = ckpt["columns"]
    rows = []
    for i in range(n_rows):
        row = [""] * len(columns)
        for j, pos in enumerate(decoder.nontext_cells):
            row[pos] = committed_outputs[j][i]
        for pos in decoder.text_cells:
            row[pos] = text_outputs[pos][i]
        rows.append(row)

    meta = {
        "elapsed_sec": time.time() - t0,
        "raw_rows_generated": len(rows),
        "temperature": temperature,
        "model_type": "typed",
        "seq_len": None,
    }
    return rows, meta


def typed_to_lines(rows):
    """Serialize column-ordered cell lists to CSV lines (no header)."""
    lines = []
    for row in rows:
        out_io = io.StringIO()
        writer = csv.writer(out_io, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow([str(c) for c in row])
        lines.append(out_io.getvalue().rstrip("\n"))
    return lines
