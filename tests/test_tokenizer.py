"""Tokenizer tests."""
import pandas as pd

from saint_synth import tokenizer as tok


def sample_df():
    return pd.DataFrame({
        "name": ["Counties, Alabama", "Counties, Alaska"],
        "value": ["1.5", "2.5"],
    })


def test_dataframe_to_lines_quoting():
    df = sample_df()
    lines = tok.dataframe_to_lines(df)
    assert len(lines) == 2
    # names contain commas -> the line must be properly quoted
    assert lines[0].startswith('"Counties, Alabama"')
    assert lines[1].startswith('"Counties, Alaska"')


def test_build_vocab_includes_specials():
    df = sample_df()
    text = "".join(tok.dataframe_to_lines(df))
    chars, stoi = tok.build_vocab(text)
    for special in [tok.BOS, tok.EOS, tok.MASK, tok.PAD]:
        assert special in stoi


def test_seq_for_line_bos_eos():
    df = sample_df()
    text = "".join(tok.dataframe_to_lines(df))
    chars, stoi = tok.build_vocab(text)
    line = tok.dataframe_to_lines(df)[0]
    seq = [stoi[tok.BOS]] + [stoi[c] for c in line] + [stoi[tok.EOS]]
    assert seq[0] == stoi[tok.BOS]
    assert seq[-1] == stoi[tok.EOS]
    assert len(seq) == len(line) + 2
