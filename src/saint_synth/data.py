"""CSV loading and validation for saint-synth."""
import pandas as pd


NUMERIC_DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16",
                  "uint32", "uint64", "float16", "float32", "float64")


def load_csv(path, n_rows=None, seed=42):
    """Load a CSV into a pandas DataFrame.

    Raises ValueError with a friendly message if the file cannot be parsed.
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Could not read {path}: {e}")
    if df.empty:
        raise ValueError(f"CSV {path} has no rows")
    if n_rows is not None and n_rows < len(df):
        # Deterministic subsample (same convention as the prior work).
        import numpy as np
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(df), size=n_rows, replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    if df.shape[1] == 0:
        raise ValueError(f"CSV {path} has no columns")
    return df


def split_train_val(df, val_frac=0.1, seed=42):
    """Deterministic 90/10-style split (same convention as the prior work)."""
    import numpy as np
    idx = np.arange(len(df))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = max(1, int(len(df) * val_frac))
    val_idx = set(idx[:n_val])
    train = df.iloc[[i for i in idx if i not in val_idx]].reset_index(drop=True)
    val = df.iloc[[i for i in idx if i in val_idx]].reset_index(drop=True)
    return train, val


def detect_column_kinds(df):
    """Classify columns as numeric/string by dtype.

    Returns dict column -> 'numeric' | 'string'.
    """
    kinds = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            kinds[col] = "numeric"
        else:
            kinds[col] = "string"
    return kinds


def schema_signature(df):
    """Human-readable schema description (column names + kinds)."""
    kinds = detect_column_kinds(df)
    return {col: kinds[col] for col in df.columns}
