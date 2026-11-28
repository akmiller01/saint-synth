"""Row validation: parse, leakage detection, overshoot/trim."""
import csv
import io

import pandas as pd


def parse_line(line):
    """Parse a single CSV line into cells, or return None if it does not parse."""
    if not line or not line.strip():
        return None
    try:
        rows = list(csv.reader(io.StringIO(line)))
    except Exception:
        return None
    if len(rows) != 1:
        return None
    row = rows[0]
    if not row:
        return None
    # drop a single trailing empty cell produced by an empty line
    if len(row) == 1 and row[0] == "":
        return None
    return row


def validate_rows(lines, df):
    """Validate generated lines against the input schema.

    Returns (valid_rows, report) where valid_rows is a list of cell-lists.
    """
    columns = list(df.columns)
    n_cols = len(columns)
    kinds = _detect_kinds(df)
    valid = []
    n_mismatch = 0
    n_type_fail = 0
    for line in lines:
        cells = parse_line(line)
        if cells is None:
            n_mismatch += 1
            continue
        if len(cells) != n_cols:
            n_mismatch += 1
            continue
        try:
            for col, kind, cell in zip(columns, kinds, cells):
                if kind == "numeric":
                    try:
                        v = float(cell.strip())
                    except Exception:
                        raise ValueError("not a number")
                    if v != v:  # NaN
                        raise ValueError("NaN")
                else:
                    if not cell.strip():
                        raise ValueError("empty string cell")
        except ValueError:
            n_type_fail += 1
            continue
        valid.append(cells)
    report = {
        "total": len(lines),
        "valid": len(valid),
        "mismatch": n_mismatch,
        "type_fail": n_type_fail,
    }
    return valid, report


def _detect_kinds(df):
    kinds = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            kinds.append("numeric")
        else:
            kinds.append("string")
    return kinds


def leakage_filter(valid_rows, df, exact_row_match=True, string_value_match=True,
                   free_text_cols=None):
    """Filter out rows that look like they leaked input data.

    A row is dropped if:
    - it exactly matches (string-wise, after whitespace trim) a real input row, or
    - any string column cell exactly equals a real value in that column.

    Returns (kept_rows, report).
    """
    columns = list(df.columns)
    kinds = _detect_kinds(df)
    if free_text_cols is None:
        free_text_cols = [col for col, k in zip(columns, kinds) if k == "string"]

    # normalize real rows
    real_rows = set()
    string_values = {col: set() for col in free_text_cols}
    for _, row in df.iterrows():
        cells = [str(v).strip() for v in row]
        real_rows.add(tuple(cells))
        for col in free_text_cols:
            string_values[col].add(cells[columns.index(col)])

    kept = []
    n_exact = 0
    n_string_leak = 0
    for row in valid_rows:
        cells = [str(c).strip() for c in row]
        if exact_row_match and tuple(cells) in real_rows:
            n_exact += 1
            continue
        leaked = False
        if string_value_match:
            for col in free_text_cols:
                cell = cells[columns.index(col)]
                if cell in string_values[col]:
                    leaked = True
                    break
        if leaked:
            n_string_leak += 1
            continue
        kept.append(cells)

    report = {
        "exact_match_dropped": n_exact,
        "string_value_leak_dropped": n_string_leak,
        "kept": len(kept),
    }
    return kept, report


def plausibility_filter(valid_rows, df, factor=2.0):
    """Drop rows where any numeric cell exceeds factor times the real max.

    Returns (kept_rows, report).
    """
    kinds = _detect_kinds(df)
    real_max = {col: float(df[col].max()) for col, k in zip(df.columns, kinds) if k == "numeric"}
    kept = []
    n_dropped = 0
    for cells in valid_rows:
        ok = True
        for col, k, cell in zip(df.columns, kinds, cells):
            if k != "numeric":
                continue
            v = float(cell.strip())
            if v > factor * real_max[col]:
                ok = False
                break
        if ok:
            kept.append(cells)
        else:
            n_dropped += 1
    return kept, {"plausibility_factor": factor, "dropped": n_dropped}


def trim(rows, target_n, seed=42):
    """Shuffle deterministically and keep the first target_n rows."""
    import random
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in idx[:target_n]]


def write_csv(rows, columns, path, header=None):
    """Write a list of cell-lists to a CSV with the given header."""
    header = header or columns
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
