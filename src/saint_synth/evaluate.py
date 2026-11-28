"""Evaluate a synthetic CSV against a real CSV (same columns).

Metrics mirror the prior char-RNN evaluation (validity, mean KS over numeric
columns, correlation-matrix Frobenius distance, exact-match rate, name/value
reuse for string columns), generalized to any schema.
"""
import numpy as np
import pandas as pd
from scipy import stats


def detect_numeric_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def detect_string_columns(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def metrics_for(real_df, syn_df, columns=None):
    columns = columns or list(real_df.columns)
    numeric = detect_numeric_columns(real_df)
    string = detect_string_columns(real_df)
    numeric = [c for c in numeric if c in columns]
    string = [c for c in string if c in columns]

    out = {
        "real_rows": len(real_df),
        "synthetic_rows": len(syn_df),
        "columns": {},
    }

    # per-numeric-column stats
    ks_vals = []
    for c in numeric:
        r = real_df[c].dropna().astype(float).values
        s = syn_df[c].dropna().astype(float).values
        if len(r) == 0 or len(s) == 0:
            continue
        ks = stats.ks_2samp(r, s)
        ks_vals.append(ks.statistic)
        out["columns"][c] = {
            "kind": "numeric",
            "real_mean": float(np.mean(r)),
            "synth_mean": float(np.mean(s)),
            "mean_abs_diff": float(abs(np.mean(r) - np.mean(s))),
            "real_std": float(np.std(r)),
            "synth_std": float(np.std(s)),
            "ks_statistic": float(ks.statistic),
            "synth_min": float(np.min(s)),
            "synth_max": float(np.max(s)),
            "real_min": float(np.min(r)),
            "real_max": float(np.max(r)),
        }
    out["mean_ks"] = float(np.mean(ks_vals)) if ks_vals else None

    # correlation matrix distance (Pearson)
    if len(numeric) >= 2:
        rc = real_df[numeric].corr(method="pearson")
        sc = syn_df[numeric].corr(method="pearson")
        rc_vals = rc.values
        sc_vals = sc.values
        out["correlation_frobenius_distance"] = float(np.sqrt(np.nanmean((rc_vals - sc_vals) ** 2)))
        out["pearson_max_abs_corr_error"] = float(np.nanmax(np.abs(rc_vals - sc_vals)))
    else:
        out["correlation_frobenius_distance"] = None
        out["pearson_max_abs_corr_error"] = None

    # exact row match (string-normalized)
    real_set = set(tuple(str(v).strip() for v in row.values) for _, row in real_df[columns].iterrows())
    syn_set = set(tuple(str(v).strip() for v in row.values) for _, row in syn_df[columns].iterrows())
    exact = len(real_set & syn_set)
    out["exact_row_matches"] = exact
    out["exact_match_rate"] = exact / max(1, len(syn_set))

    # string column value reuse
    string_report = {}
    for c in string:
        real_vals = set(real_df[c].astype(str).map(lambda x: x.strip()))
        syn_vals = set(syn_df[c].astype(str).map(lambda x: x.strip()))
        overlap = len(real_vals & syn_vals)
        string_report[c] = {
            "real_values_in_synth": overlap,
            "synth_unique_values": len(syn_vals),
            "reuse_rate": overlap / max(1, len(syn_vals)),
        }
    out["string_columns"] = string_report

    # fraction of synthetic values within real range
    inrange = 0
    total = 0
    for c in numeric:
        r_min, r_max = real_df[c].min(), real_df[c].max()
        s = syn_df[c].dropna().astype(float)
        inrange += int(((s >= r_min) & (s <= r_max)).sum())
        total += len(s)
    out["fraction_within_real_range"] = inrange / max(1, total)

    return out


def print_table(real_df, syn_df, label="", columns=None):
    m = metrics_for(real_df, syn_df, columns)
    print(f"=== {label} ===")
    print(f"rows: real={m['real_rows']} synth={m['synthetic_rows']}")
    if m["mean_ks"] is not None:
        print(f"mean_ks={m['mean_ks']:.4f}  "
              f"corr_frob={m.get('correlation_frobenius_distance')}  "
              f"max_corr_err={m.get('pearson_max_abs_corr_error')}")
    print(f"exact_match_rate={m['exact_match_rate']:.4f}  "
          f"within_range={m['fraction_within_real_range']:.4f}")
    for c, cs in m["columns"].items():
        print(f"  {c:28s} KS={cs['ks_statistic']:.3f}  "
              f"mean {cs['real_mean']:.1f}->{cs['synth_mean']:.1f}  "
              f"std {cs['real_std']:.1f}->{cs['synth_std']:.1f}")
    for c, sr in m["string_columns"].items():
        print(f"  string col {c:22s} reuse={sr['reuse_rate']:.3f} "
              f"({sr['real_values_in_synth']} of {sr['synth_unique_values']} unique)")
    return m
