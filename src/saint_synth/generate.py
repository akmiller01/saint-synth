"""Iterative masked decoding for the saint-style transformer."""
import time

import numpy as np
import torch

from . import tokenizer as tok
from .model import SaintTransformer


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    chars = ckpt["chars"]
    model = SaintTransformer(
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
                  seed=42, max_iter=12, batch_size=32, device="cpu", verbose=False):
    """Sample n_rows sequences with iterative partial unmasking.

    Returns a list of generated rows (token text, without BOS, truncated at
    the first EOS).
    """
    bos_id = stoi[tok.BOS]
    eos_id = stoi[tok.EOS]
    mask_id = stoi[tok.MASK]
    pad_id = stoi[tok.PAD]
    rng = np.random.default_rng(seed)

    L = seq_len
    n_positions = L - 1  # positions 1..L-1
    results = []

    for start in range(0, n_rows, batch_size):
        n = min(batch_size, n_rows - start)
        seq = torch.full((n, L), mask_id, device=device, dtype=torch.long)
        seq[:, 0] = bos_id

        # per-row random permutation over positions 1..L-1 (0-indexed within row)
        perms = np.stack([rng.permutation(n_positions) for _ in range(n)])

        # committed[i, pos]: bool, True once position pos (same indexing) is
        # committed and may not be re-sampled.
        committed = np.zeros((n, L), dtype=bool)
        committed[:, 0] = True  # BOS fixed

        done = np.zeros(n, dtype=bool)

        for it in range(max_iter):
            if done.all():
                break
            # number of positions to have committed by end of this iteration
            target_k = int(np.ceil((it + 1) / max_iter * n_positions))

            # forward pass
            logits = model(seq, key_mask=None)
            probs = torch.softmax(logits[:, 1:, :] / temperature, dim=-1)
            for bad in (bos_id, mask_id, pad_id):
                probs[:, :, bad] = 0.0
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            for i in range(n):
                if done[i]:
                    continue
                # positions to commit this iteration = first target_k perms not yet committed
                targets = []
                for pos0 in perms[i][:target_k]:
                    if not committed[i, pos0 + 1]:
                        targets.append(int(pos0))
                if not targets:
                    continue
                cols = probs[i][targets]  # (len(targets), vocab)
                sampled = torch.multinomial(cols, 1).squeeze(1)  # (len(targets),)
                for j, pos0 in enumerate(targets):
                    pos = pos0 + 1
                    seq[i, pos] = sampled[j]
                    committed[i, pos] = True
                # check for EOS in committed region (in order)
                committed_indices = np.nonzero(committed[i])[0]
                committed_indices = committed_indices[committed_indices > 0]
                for idx in committed_indices:
                    if int(seq[i, idx].item()) == eos_id:
                        done[i] = True
                        break

        if verbose and (start == 0):
            pass

        for i in range(n):
            row = seq[i].cpu().numpy()
            texts = [chars[int(t)] for t in row[1:]]
            # truncate at first EOS
            try:
                eos_pos = texts.index(tok.EOS)
                texts = texts[:eos_pos]
            except ValueError:
                pass
            # strip MASK/PAD positions (incomplete rows)
            texts = [c for c in texts if c != tok.MASK and c != tok.PAD]
            results.append("".join(texts))

    return results


def generate_rows(checkpoint_path, n_rows=100, temperature=1.0, seed=42,
                  max_chars=None, device="cpu", batch_size=32, max_iter=12,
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
                         max_iter=max_iter, batch_size=batch_size, device=device,
                         verbose=verbose)
    elapsed = time.time() - t0
    return seqs, {
        "elapsed_sec": elapsed,
        "raw_rows_generated": len(seqs),
        "temperature": temperature,
        "seq_len": L,
        "max_iter": max_iter,
    }
