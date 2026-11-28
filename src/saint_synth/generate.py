"""Autoregressive generation for the saint-style causal transformer.

Rows are generated in lockstep batches (one position at a time for all
rows), which is the same generation schedule as the char-RNN but batched.
"""
import time

import numpy as np
import torch

from . import tokenizer as tok
from .model import SaintCausalTransformer


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    chars = ckpt["chars"]
    model = SaintCausalTransformer(
        config["vocab_size"],
        dim=config["dim"],
        depth=config["depth"],
        heads=config["heads"],
        dim_head=config["dim_head"],
        attn_dropout=config["attn_dropout"],
        ff_dropout=config["ff_dropout"],
        max_seq_len=config["max_seq_len"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)
    return ckpt, model


@torch.no_grad()
def generate_seqs(model, chars, stoi, n_rows=100, seq_len=160, temperature=1.0,
                  seed=42, batch_size=32, device="cpu"):
    """Sample n_rows sequences autoregressively, in lockstep batches.

    Returns list of generated texts (without BOS/EOS).
    """
    bos_id = stoi[tok.BOS]
    eos_id = stoi[tok.EOS]
    mask_id = stoi[tok.MASK]
    pad_id = stoi[tok.PAD]

    results = []
    for start in range(0, n_rows, batch_size):
        n = min(batch_size, n_rows - start)
        gen = torch.Generator(device=device).manual_seed(seed + start)

        # BOS prefix
        seq = torch.full((n, 1), bos_id, device=device, dtype=torch.long)
        done = torch.zeros(n, dtype=torch.bool, device=device)

        for step in range(1, seq_len):
            key_mask = torch.ones(n, seq.shape[1], dtype=torch.bool, device=device)
            logits = model(seq, key_mask=key_mask)
            probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
            # exclude BOS/PAD/MASK from sampling
            for bad in (bos_id, mask_id, pad_id):
                probs[:, bad] = 0.0
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            next_id = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            seq = torch.cat([seq, next_id.unsqueeze(1)], dim=1)
            done = done | (next_id == eos_id)
            if bool(done.all()):
                break

        for i in range(n):
            row = seq[i].cpu().numpy()
            chars_list = [chars[t] for t in row[1:]]
            if tok.EOS in chars_list:
                chars_list = chars_list[:chars_list.index(tok.EOS)]
            text = "".join(c for c in chars_list if c != tok.MASK and c != tok.PAD)
            results.append(text)

    return results


def generate_rows(checkpoint_path, n_rows=100, temperature=1.0, seed=42,
                  max_chars=None, device="cpu", batch_size=32, max_iter=None,
                  verbose=False):
    ckpt, model = load_checkpoint(checkpoint_path, device)
    chars = ckpt["chars"]
    stoi = ckpt["stoi"]
    L = ckpt.get("seq_cap", ckpt.get("max_row_len", 160))
    if max_chars is not None and max_chars < L:
        L = max_chars
    t0 = time.time()
    seqs = generate_seqs(model, chars, stoi, n_rows=n_rows, seq_len=L,
                         temperature=temperature, seed=seed,
                         batch_size=batch_size, device=device)
    elapsed = time.time() - t0
    return seqs, {
        "elapsed_sec": elapsed,
        "raw_rows_generated": len(seqs),
        "temperature": temperature,
        "seq_len": L,
    }
