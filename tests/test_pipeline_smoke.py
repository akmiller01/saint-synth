"""End-to-end smoke test: train a tiny model, then generate rows from it."""
import argparse

import pandas as pd

from saint_synth.train import Trainer
from saint_synth.generate import generate_rows


def _tiny_csv(tmp_path):
    import random
    rng = random.Random(1)
    rows = []
    for i in range(60):
        name = f"Test County, State{i % 5}"
        pop = 1000 + (i * 37) % 90000
        income = 40000 + (i * 13) % 100000
        rows.append([name, str(pop), str(income)])
    df = pd.DataFrame(rows, columns=["name", "pop", "income"])
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_train_and_generate_smoke(tmp_path):
    csv_path = _tiny_csv(tmp_path)
    ckpt = tmp_path / "ckpt.pt"
    args = argparse.Namespace(
        data=csv_path,
        out=str(ckpt),
        rows=None,
        val_frac=0.2,
        dim=32,
        depth=2,
        heads=2,
        dim_head=16,
        attn_dropout=0.1,
        ff_dropout=0.1,
        max_seq_len=128,
        batch_size=16,
        max_steps=20,
        lr=1e-3,
        grad_clip=1.0,
        seed=42,
        patience=5,
        log_every=10,
        val_every=10,
        device="cpu",
        force_finish=False,
    )
    Trainer(args.data, args).train()

    assert ckpt.exists()
    seqs, meta = generate_rows(str(ckpt), 10, temperature=1.0, seed=42, device="cpu", batch_size=5)
    assert len(seqs) == 10
    texts = [s for s in seqs if s.strip()]
    assert len(texts) > 0
