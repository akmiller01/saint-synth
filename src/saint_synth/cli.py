"""saint-synth CLI: train, generate, run, evaluate."""
import argparse
import csv
import json
import os

import pandas as pd

from .data import load_csv
from .filter import validate_rows, plausibility_filter, leakage_filter, trim, write_csv
from .typed import TypedTrainer, generate_typed_rows, typed_to_lines
from .evaluate import metrics_for, print_table


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _add_train_args(p):
    """Training-related options shared by `train` and `run`."""
    p.add_argument("--n-bins", type=int, default=64, help="Numeric quantile bins")
    p.add_argument("--cat-threshold", type=int, default=50,
                   help="Categorical threshold on cardinality (typed model)")
    p.add_argument("--mask-min-frac", type=float, default=0.15,
                   help="Min per-row cell mask density (typed model)")
    p.add_argument("--mask-max-frac", type=float, default=0.9,
                   help="Max per-row cell mask density (typed model)")
    p.add_argument("--text-max-seq-len", type=int, default=192,
                   help="Max char sequence length for text columns (typed model)")
    p.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction")
    p.add_argument("--dim", type=int, default=128, help="Embedding dimension")
    p.add_argument("--depth", type=int, default=3, help="Transformer depth")
    p.add_argument("--heads", type=int, default=4, help="Attention heads")
    p.add_argument("--dim-head", type=int, default=32, help="Per-head dimension")
    p.add_argument("--attn-dropout", type=float, default=0.1, help="Attention dropout")
    p.add_argument("--ff-dropout", type=float, default=0.1, help="Feed-forward dropout")
    p.add_argument("--batch-size", type=int, default=64, help="Rows per training batch")
    p.add_argument("--max-steps", type=int, default=1500, help="Max training steps")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--patience", type=int, default=30, help="Early-stop patience (val checks)")
    p.add_argument("--log-every", type=int, default=50, help="Log every N steps")
    p.add_argument("--val-every", type=int, default=100, help="Validate every N steps")
    p.add_argument("--force-finish", action="store_true", help="Disable early stopping")




def _generate_and_filter(checkpoint_path, data_csv, target_rows, out_csv,
                         overshoot_factor=3.0, temperature=1.0, seed=42,
                         batch_size=32, device=None, verbose=False,
                         disable_row_leak=False, disable_string_leak=False,
                         plausibility_factor=0.0):
    """Generate ~overshoot*target rows, validate, leak-filter, trim, write CSV."""
    device = device or _device()
    df = load_csv(data_csv)
    free_text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50]

    n_raw = max(target_rows, int(target_rows * overshoot_factor))
    rows_raw, gen_meta = generate_typed_rows(checkpoint_path, n_raw,
                                             temperature=temperature, seed=seed,
                                             device=device, batch_size=batch_size)
    seqs = typed_to_lines(rows_raw)
    gen_meta["raw_rows_generated"] = len(seqs)
    print(f"generated {len(seqs)} raw rows in {gen_meta['elapsed_sec']:.1f}s")

    valid, v_report = validate_rows(seqs, df)
    print(f"valid rows: {v_report['valid']}/{v_report['total']}  "
          f"(mismatch={v_report['mismatch']}, type_fail={v_report['type_fail']})")

    plausibility_report = None
    if plausibility_factor > 0:
        valid, plausibility_report = plausibility_filter(valid, df, plausibility_factor)
        print(f"plausibility filter (factor {plausibility_factor:g}): dropped {plausibility_report['dropped']}, kept {len(valid)}")

    kept, leak = leakage_filter(valid, df,
                                exact_row_match=not disable_row_leak,
                                string_value_match=not disable_string_leak,
                                free_text_cols=free_text_cols)
    print(f"leakage dropped: {leak['exact_match_dropped']} exact rows, "
          f"{leak['string_value_leak_dropped']} string-value leaks; kept {leak['kept']}")

    second_pass = False
    if len(kept) < target_rows:
        # safety net: second pass with a different seed
        second_pass = True
        rows_raw2, _ = generate_typed_rows(checkpoint_path, target_rows * 2,
                                           temperature=temperature, seed=seed + 1,
                                           device=device, batch_size=batch_size)
        seqs2 = typed_to_lines(rows_raw2)
        valid2, v2 = validate_rows(seqs2, df)
        if plausibility_factor > 0:
            valid2, _ = plausibility_filter(valid2, df, plausibility_factor)
        kept2, leak2 = leakage_filter(valid2, df,
                                      exact_row_match=not disable_row_leak,
                                      string_value_match=not disable_string_leak,
                                      free_text_cols=free_text_cols)
        kept = kept + kept2
        v_report = {"total": v_report["total"] + v2["total"],
                    "valid": v_report["valid"] + v2["valid"],
                    "mismatch": v_report["mismatch"] + v2["mismatch"],
                    "type_fail": v_report["type_fail"] + v2["type_fail"]}
        leak = {"exact_match_dropped": leak["exact_match_dropped"] + leak2["exact_match_dropped"],
                "string_value_leak_dropped": leak["string_value_leak_dropped"] + leak2["string_value_leak_dropped"],
                "kept": len(kept)}

    final = trim(kept, target_rows, seed=seed)

    header = list(df.columns)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    write_csv(final, header, out_csv)
    print(f"written {len(final)} synthetic rows: {out_csv}")

    return {
        "requested_rows": target_rows,
        "raw_generated": len(seqs),
        "valid_rows": v_report["valid"],
        "after_leakage_filter": len(kept),
        "final_rows": len(final),
        "second_pass": second_pass,
        "validity": v_report,
        "plausibility": plausibility_report,
        "leak": leak,
        "generation_meta": gen_meta,
    }


def _cmd_train(args):
    args.device = args.device or _device()
    TypedTrainer(args.data, args).train()
    return {"checkpoint": args.out}


def _cmd_generate(args):
    report = _generate_and_filter(
        args.checkpoint, args.data, args.rows, args.out,
        overshoot_factor=args.overshoot_factor,
        temperature=args.temperature, seed=args.seed,
        batch_size=args.gen_batch_size,
        device=args.device, verbose=args.verbose,
        disable_row_leak=args.disable_row_leak,
        disable_string_leak=args.disable_string_leak,
        plausibility_factor=args.plausibility_factor)
    if args.report_out:
        with open(args.report_out, "w") as f:
            json.dump(report, f, indent=2)
        print("saved", args.report_out)
    return report


def _cmd_run(args):
    target_rows = args.rows
    args.rows = args.train_rows
    args.device = args.device or _device()
    out_csv = args.out_csv or os.path.join(os.path.dirname(args.out) or ".", "synthetic.csv")
    TypedTrainer(args.data, args).train()
    return _generate_and_filter(
        args.out, args.data, target_rows, out_csv,
        overshoot_factor=args.overshoot_factor,
        temperature=args.temperature, seed=args.seed,
        batch_size=args.gen_batch_size,
        device=args.device, verbose=args.verbose,
        disable_row_leak=args.disable_row_leak,
        disable_string_leak=args.disable_string_leak,
        plausibility_factor=args.plausibility_factor)


def _cmd_evaluate(args):
    real_df = load_csv(args.real)
    syn_df = load_csv(args.synth)
    print_table(real_df, syn_df, args.label)
    m = metrics_for(real_df, syn_df)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(m, f, indent=2)
        print("saved", args.out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and operate saint-style self-attention transformers "
                    "for synthetic tabular data generation.",
        epilog="Example: saint-synth run --data data.csv --rows 500 --out runs/ckpt.pt")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="Train a model on a CSV")
    p.add_argument("--data", required=True, help="Path to input CSV")
    p.add_argument("--out", required=True, help="Output checkpoint path (.pt)")
    p.add_argument("--rows", type=int, default=None,
                   help="Subsample the input to at most this many rows")
    _add_train_args(p)
    p.add_argument("--device", default=None)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("generate", help="Generate synthetic rows from a trained checkpoint")
    p.add_argument("--checkpoint", required=True, help="Checkpoint path (.pt)")
    p.add_argument("--rows", type=int, required=True, help="Number of output rows requested")
    p.add_argument("--out", required=True, help="Output CSV path")
    p.add_argument("--data", required=True, help="Input CSV (schema + leakage filter)")
    p.add_argument("--overshoot-factor", type=float, default=3.0,
                   help="Generate this many raw rows per requested row (default 3.0)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gen-batch-size", type=int, default=32)
    p.add_argument("--plausibility-factor", type=float, default=0.0,
                   help="Drop rows whose numeric cells exceed this many x the real max (0 = off)")
    p.add_argument("--device", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--disable-row-leak", action="store_true", help="Disable exact-row leakage filter")
    p.add_argument("--disable-string-leak", action="store_true", help="Disable string-value leakage filter")
    p.add_argument("--report-out", default=None, help="Save generation report JSON here")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("run", help="Train + generate + filter + trim in one command")
    p.add_argument("--data", required=True, help="Path to input CSV")
    p.add_argument("--out", required=True, help="Output checkpoint path (.pt)")
    p.add_argument("--train-rows", type=int, default=None,
                   help="Subsample input to this many rows for training (default: all rows)")
    p.add_argument("--rows", type=int, required=True, help="Number of desired output rows")
    p.add_argument("--out-csv", default=None, help="Output CSV path (default: synthetic.csv next to checkpoint)")
    p.add_argument("--overshoot-factor", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--plausibility-factor", type=float, default=0.0,
                   help="Drop rows whose numeric cells exceed this many x the real max (0 = off)")
    p.add_argument("--gen-batch-size", type=int, default=32, help="Generation batch size")
    p.add_argument("--device", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--disable-row-leak", action="store_true")
    p.add_argument("--disable-string-leak", action="store_true")
    _add_train_args(p)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("evaluate", help="Compare a synthetic CSV against the real one")
    p.add_argument("--real", required=True)
    p.add_argument("--synth", required=True)
    p.add_argument("--label", default="synth")
    p.add_argument("--out", default=None, help="Save metrics JSON here")
    p.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
