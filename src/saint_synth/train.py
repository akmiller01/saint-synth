"""Training loop for the saint-style transformer on a CSV."""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import tokenizer as tok
from .data import load_csv, split_train_val
from .model import SaintTransformer, count_params


def seq_for_line(line, stoi):
    """BOS + line chars + EOS, as a list of token ids."""
    return [stoi[tok.BOS]] + [stoi[c] for c in line] + [stoi[tok.EOS]]


def make_batch(lines, stoi, max_len=None):
    """Build padded (b, n) token-id tensor and the valid mask (b, n) bool."""
    seqs = [seq_for_line(line, stoi) for line in lines]
    if max_len is None:
        max_len = max(len(s) for s in seqs)
    pad_id = stoi[tok.PAD]
    b = len(seqs)
    out = np.full((b, max_len), pad_id, dtype=np.int64)
    valid = np.zeros((b, max_len), dtype=bool)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
        valid[i, :len(s)] = True
    return out, valid


def apply_masking(seq, valid, stoi, rng, p_mask=0.15):
    """BERT-style masking. Returns (masked_seq, loss_mask).

    Of the selected positions: 80% -> MASK, 10% -> random token,
    10% -> unchanged. BOS (position 0) is never masked.
    """
    b, n = seq.shape
    mask_id = stoi[tok.MASK]
    pad_id = stoi[tok.PAD]
    non_special = np.array([i for c, i in stoi.items()
                           if c not in (tok.BOS, tok.EOS, tok.MASK, tok.PAD)], dtype=np.int64)

    valid_sel = valid.copy()
    valid_sel[:, 0] = False
    sel = valid_sel & (rng.random((b, n)) < p_mask)

    masked = seq.copy()
    scheme = rng.random((b, n))
    is_mask = sel & (scheme < 0.8)
    is_random = sel & (scheme >= 0.8) & (scheme < 0.9)
    masked[is_mask] = mask_id
    if is_random.any():
        masked[is_random] = non_special[rng.integers(0, len(non_special), size=int(is_random.sum()))]
    return masked, sel


class Trainer:
    def __init__(self, csv_path, args):
        self.args = args
        df = load_csv(csv_path, args.rows, args.seed)
        self.df = df
        self.train_df, self.val_df = split_train_val(df, args.val_frac, args.seed)
        self.columns = list(df.columns)

        self.train_lines = tok.dataframe_to_lines(self.train_df, self.columns)
        self.val_lines = tok.dataframe_to_lines(self.val_df, self.columns)

        chars = set()
        for line in self.train_lines + self.val_lines:
            chars.update(line)
        for ch in [tok.BOS, tok.EOS, tok.MASK, tok.PAD]:
            chars.add(ch)
        self.chars = sorted(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.vocab_size = len(chars)

        self.max_row_len = max(len(seq_for_line(line, self.stoi)) for line in self.train_lines + self.val_lines)
        self.seq_cap = min(self.max_row_len + 1, args.max_seq_len)

        print(f"data: {len(self.train_df)} train / {len(self.val_df)} val rows, "
              f"cols: {len(self.columns)}, max row chars: {self.max_row_len - 2}, "
              f"vocab: {self.vocab_size}")

    def _tensor(self, lines, device):
        seq, valid = make_batch(lines, self.stoi)
        return (torch.tensor(seq, dtype=torch.long, device=device),
                torch.tensor(valid, dtype=torch.bool, device=device))

    def _loss_on_lines(self, model, lines, rng, device):
        seq_t, valid_t = self._tensor(lines, device)
        loss_seq, loss_mask = apply_masking(
            seq_t.cpu().numpy(), valid_t.cpu().numpy(), self.stoi, rng,
            self.args.mask_prob)
        loss_seq = torch.tensor(loss_seq, dtype=torch.long, device=device)
        loss_mask = torch.tensor(loss_mask, dtype=torch.bool, device=device)
        logits = model(loss_seq, key_mask=valid_t)
        target = seq_t.clone()
        target[~loss_mask] = -100
        target[~valid_t] = -100
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              target.reshape(-1), ignore_index=-100), logits

    def _train_loss(self, model, lines, rng, device):
        return self._loss_on_lines(model, lines, rng, device)[0]

    def _eval_val(self, model, rng, device):
        model.eval()
        idx = rng.choice(len(self.val_lines), size=min(len(self.val_lines), 32), replace=True)
        total = 0.0
        batch_lines = [self.val_lines[i] for i in idx]
        with torch.no_grad():
            loss, _ = self._loss_on_lines(model, batch_lines, rng, device)
            total += loss.item()
        model.train()
        return total

    def train(self):
        device = torch.device(self.args.device if torch.cuda.is_available() else "cpu")
        print(f"device: {device}")
        rng = np.random.default_rng(self.args.seed)
        t0 = time.time()

        model = SaintTransformer(
            self.vocab_size,
            dim=self.args.dim,
            depth=self.args.depth,
            heads=self.args.heads,
            dim_head=self.args.dim_head,
            attn_dropout=self.args.attn_dropout,
            ff_dropout=self.args.ff_dropout,
            max_seq_len=self.args.max_seq_len,
        ).to(device)
        n_params = count_params(model)
        print(f"params: {n_params:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr)

        best_val = float("inf")
        best_state = None
        steps_since_improve = 0
        history = []
        step = 0
        while step < self.args.max_steps:
            step += 1
            idx = rng.choice(len(self.train_lines), size=self.args.batch_size, replace=True)
            batch_lines = [self.train_lines[i] for i in idx]
            loss = self._train_loss(model, batch_lines, rng, device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
            optimizer.step()

            if step % self.args.log_every == 0:
                print(f"step {step}/{self.args.max_steps}: loss {loss.item():.4f}")

            if step % self.args.val_every == 0 or step == 1:
                val_loss = self._eval_val(model, rng, device)
                print(f"step {step}: val_loss {val_loss:.4f}")
                history.append({"step": step, "val_loss": val_loss})
                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    steps_since_improve = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    steps_since_improve += 1
                if steps_since_improve >= self.args.patience and not self.args.force_finish:
                    print(f"early stop at step {step} (best val {best_val:.4f})")
                    break

        elapsed = time.time() - t0
        print(f"training done in {elapsed:.1f}s, best val {best_val:.4f}")

        if best_state is not None:
            model.load_state_dict(best_state)

        os.makedirs(os.path.dirname(self.args.out), exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "chars": self.chars,
            "stoi": self.stoi,
            "config": {
                "vocab_size": self.vocab_size,
                "dim": self.args.dim,
                "depth": self.args.depth,
                "heads": self.args.heads,
                "dim_head": self.args.dim_head,
                "attn_dropout": self.args.attn_dropout,
                "ff_dropout": self.args.ff_dropout,
                "max_seq_len": self.args.max_seq_len,
            },
            "max_row_len": self.max_row_len,
            "seq_cap": self.seq_cap,
            "columns": self.columns,
            "best_val_loss": best_val,
            "history": history,
            "n_params": n_params,
            "n_rows": len(self.train_df),
            "elapsed_sec": elapsed,
            "args": vars(self.args),
        }, self.args.out)
        print("saved", self.args.out)
        return model


def train(args):
    trainer = Trainer(args.data, args)
    trainer.train()
