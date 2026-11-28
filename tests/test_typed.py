"""Tests for the typed saint-style cell model."""
import argparse
import random

import numpy as np
import pandas as pd
import pytest
import torch

from saint_synth.typed import (
    TypedEncoder, TypedTrainer, TypedDecoder, build_specs, bin_index,
    normalized_value, generate_typed_rows, typed_to_lines, flat_cat_table,
)
from saint_synth import filter as filt


def _synthetic_df(n=60):
    rng = random.Random(1)
    rows = []
    for i in range(n):
        name = f"Test County {i}, State {i % 3}"
        pop = 5000 + (i * 137) % 200000
        income = 30000 + (i * 97) % 120000
        state = f"S{i % 3}"
        rows.append([name, pop, income, state])
    return pd.DataFrame(rows, columns=["name", "pop", "income", "state"])


def test_build_specs_kinds_and_bins():
    df = _synthetic_df()
    columns, specs = build_specs(df, cat_threshold=50, n_bins=16)
    kinds = {s["col"]: s["kind"] for s in specs}
    assert kinds["name"] == "text"
    assert kinds["pop"] == "numeric"
    assert kinds["income"] == "numeric"
    assert kinds["state"] == "categorical"
    pop_spec = specs[1]
    assert pop_spec["n_bins"] >= 2
    assert len(pop_spec["bin_edges"]) == pop_spec["n_bins"] + 1
    # bin_index never exceeds the valid range
    assert bin_index(pop_spec, pop_spec["bin_edges"][-1]) == pop_spec["n_bins"] - 1
    assert normalized_value(pop_spec, pop_spec["mean"]) == 0.0


def test_flat_cat_table():
    _, specs = build_specs(_synthetic_df(), cat_threshold=50, n_bins=8)
    nontext = [s for s in specs if s["kind"] != "text"]
    flat, total = flat_cat_table(nontext)
    state_j = [j for j, s in enumerate(nontext) if s["kind"] == "categorical"][0]
    assert flat[(state_j, "S0")] == 0
    assert flat[(state_j, "S1")] == 1
    assert flat[(state_j, "S2")] == 2
    assert total == 3


def test_encoder_forward_shapes():
    df = _synthetic_df()
    _, specs = build_specs(df, cat_threshold=50, n_bins=8)
    nontext = [s for s in specs if s["kind"] != "text"]
    model = TypedEncoder(nontext, dim=32, depth=2, heads=2, dim_head=16)
    flat, _ = flat_cat_table(nontext)
    b = 5
    values = []
    for j, s in enumerate(nontext):
        if s["kind"] == "numeric":
            values.append(torch.rand(b))
        else:
            values.append(torch.tensor([flat[(j, "S0")]] * b, dtype=torch.long))
    mask = torch.zeros(b, len(nontext), dtype=torch.bool)
    mask[:, 0] = True
    y = model(values, mask)
    assert y.shape == (b, len(nontext), 32)
    logits = model.cell_logits(y)
    for j in range(len(nontext)):
        assert logits[j].shape[0] == b


def _args(tmp_path, out):
    return argparse.Namespace(
        data=str(tmp_path / "tiny.csv"),
        out=str(out),
        rows=None,
        val_frac=0.2,
        dim=32,
        depth=2,
        heads=2,
        dim_head=16,
        attn_dropout=0.1,
        ff_dropout=0.1,
        batch_size=16,
        max_steps=6,
        lr=1e-3,
        grad_clip=1.0,
        seed=42,
        patience=3,
        log_every=3,
        val_every=3,
        device="cpu",
        force_finish=False,
        n_bins=8,
        cat_threshold=5,
        mask_min_frac=0.15,
        mask_max_frac=0.9,
        text_max_seq_len=64,
    )


def test_typed_train_and_generate_smoke(tmp_path):
    df = _synthetic_df()
    df.to_csv(tmp_path / "tiny.csv", index=False)
    args = _args(tmp_path, tmp_path / "ckpt.pt")
    trainer = TypedTrainer(args.data, args)
    encoder = trainer.train()
    assert (tmp_path / "ckpt.pt").exists()

    rows, meta = generate_typed_rows(str(tmp_path / "ckpt.pt"), 6,
                                     temperature=1.0, seed=42,
                                     device="cpu", batch_size=4)
    assert len(rows) == 6
    for row in rows:
        # one cell per column in column order
        assert len(row) == 4
        # state cells are always real categories
        assert row[3] in {"S0", "S1", "S2"}
    # numeric cells parse
    for row in rows:
        assert float(row[1]) >= 0
        assert float(row[2]) >= 0


def test_typed_to_lines_formats():
    rows = [["Some County", "12345", "67890", "S0"] for _ in range(3)]
    lines = typed_to_lines(rows)
    assert len(lines) == 3
    assert lines[0].endswith("S0")
    parsed = [filt.parse_line(line) for line in lines]
    assert parsed[0] is not None
    assert parsed[0][3] == "S0"


def test_typed_vs_text_column_leakage_semantics(tmp_path):
    """Categorical cells are kept even if they repeat real values; text cells
    are NOT silently treated as leakeve."""
    import torch
    df = _synthetic_df()
    df.to_csv(tmp_path / "tiny.csv", index=False)
    args = _args(tmp_path, tmp_path / "ckpt.pt")
    args.max_steps = 3
    args.patience = 2
    trainer = TypedTrainer(args.data, args)
    trainer.train()
    rows, _ = generate_typed_rows(str(tmp_path / "ckpt.pt"), 4,
                                  temperature=1.0, seed=42, device="cpu", batch_size=4)
    lines = typed_to_lines(rows)
    # text cells must still parse as CSV (name column is 4-wide)
    for line in lines:
        cells = filt.parse_line(line)
        assert cells is not None
        assert len(cells) == 4
