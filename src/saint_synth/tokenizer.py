"""Tokenizer and CSV I/O for saint-synth.

The tokenizer turns a tabular CSV into a single character stream per row,
prefixed with BOS, and back again. This is intentionally close to the
char-RNN design: the model never sees structured cells, only the raw text,
so a single tokenized row can be processed by the self-attention stack.
"""
import csv
import io

BOS = "\x01"
EOS = "\x02"
MASK = "\x03"
PAD = "\x04"

# Control characters never appear in real CSV text.
CONTROL_CHARS = [BOS, EOS, MASK, PAD]
SPECIAL_TOKENS = {
    BOS: "BOS",
    EOS: "EOS",
    MASK: "MASK",
    PAD: "PAD",
}


def dataframe_to_lines(df, columns=None):
    """Encode a dataframe into CSV lines (proper quoting, one row per line)."""
    cols = columns if columns is not None else list(df.columns)
    out_io = io.StringIO()
    writer = csv.writer(out_io, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    for _, row in df[cols].iterrows():
        writer.writerow([str(v) for v in row])
    return [line.rstrip("\n") for line in out_io.getvalue().splitlines() if line.strip()]


def rows_to_text(lines):
    return "".join(BOS + line for line in lines)


def dataframe_to_text_with_bos(df, columns=None):
    """Each row prefixed with BOS; the generation context is the same every row."""
    return rows_to_text(dataframe_to_lines(df, columns))


def text_to_lines(text):
    """Split a character stream back into raw lines (BOS/EOS stripped)."""
    text = text.replace(BOS, "").replace(EOS, "")
    return [line for line in text.splitlines(keepends=True) if line.strip()]


def build_vocab(text):
    """Build the character vocabulary from a character stream.

    Special tokens (BOS/EOS/MASK/PAD) are appended and reserved.
    """
    chars = sorted(set(text))
    for ch in CONTROL_CHARS:
        if ch not in chars:
            chars.append(ch)
    stoi = {ch: i for i, ch in enumerate(chars)}
    return chars, stoi


def encode_text(text, stoi):
    """Encode text; unknown chars raise (should not happen)."""
    return [stoi[c] for c in text]


def decode_text(seq, chars):
    return "".join(chars[i] for i in seq)


def row_to_text(row_values, columns=None):
    """Encode a single row (list of values) into a CSV line."""
    out_io = io.StringIO()
    writer = csv.writer(out_io, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow([str(v) for v in row_values])
    return out_io.getvalue().strip("\n")
