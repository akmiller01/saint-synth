# saint-synth

**Train a self-attention transformer on private tabular data and generate
arbitrary amounts of statistically similar synthetic data** — a saint-style typed
cell model, implemented from scratch (no `saint` code imported), designed so
you can hand it a CSV and get a usable synthetic copy back.

The model is trained on a single CSV of rows and, later, samples new rows that:

- **parse** to the input schema (right columns, parseable numerics, non-empty strings),
- are **genuinely new** — no exact-match rows and few (ideally none) identity-like
  string values reused from the input, so they're safe to share,
- are **statistically similar** to the input — marginal distributions and correlation
  structure are preserved (within the limits documented in
  [Expected quality](#expected-quality)).

Everything runs on a local GPU (or CPU) and the full pipeline — train → generate →
validate → leak-filter → trim → write CSV — is one command.

---

## Origin and attribution

The architecture here is **SAINT** — "Improved Neural Networks for Tabular Data via
Row Attention and Contrastive Pre-Training", Somepalli, Goldblum, Schwarzschild,
Bruss, Goldstein (2021), [arXiv:2106.01342](https://arxiv.org/abs/2106.01342). The
official PyTorch implementation is
[somepago/saint](https://github.com/somepago/saint) (Apache-2.0), which implements
SAINT-i (column attention), SAINT-s (row attention) and SAINT (`colrow` — full
column + row attention). That repository was archived by its author in March 2026
and is now read-only.

This project is a **from-scratch implementation** of the same architecture,
adapted for generation rather than context-embedding prediction: per-column scalar
MLP embeddings for numeric features, a shared category-token table for categorical
features, full bidirectional row-level attention over the cells, and column-level
cross-row attention — the same building blocks as SAINT, wired to a left-to-right
generation objective that SAINT's context-embedding pipeline is not built for.
No `saint` code is imported or copied; the paper's design and the model the paper
popularized are where the inspiration and the family resemblance come from. The
SAINT codebase is Apache-2.0; so is this project, but they are independent
implementations.

---

## Quick start

```bash
# install (see Install below)
saint-synth run --data private_data.csv --rows 500 --out runs/ckpt.pt
```

That trains a model on `private_data.csv`, generates ~3× more raw rows than requested
(overshoot), filters out unparseable rows, filters out rows that leak input data
(exact matches and string-value matches), trims to the requested 500 rows, and
writes the result to `runs/synthetic.csv`. The report prints what happened.

Use the sub-commands if you want to drive each step yourself:

```bash
saint-synth train    --data private_data.csv --out runs/ckpt.pt
saint-synth generate --checkpoint runs/ckpt.pt --data private_data.csv \
                     --rows 500 --out runs/synthetic.csv
saint-synth evaluate --real private_data.csv --synth runs/synthetic.csv
```

Your private data never leaves the machine — the CLI only reads the CSV, trains a local
model, and writes the output CSV. The checkpoint (`.pt`) stores the model and the
per-column specs (mean/std for normalization, quantile bins, category tables, text
vocabulary) — never the raw rows.

---

## Install

Requires Python 3.10+ and a CUDA/HIP-capable GPU (CPU works but is slow).
The reference environment uses PyTorch 2.13 (+rocm7.1) on AMD (the char-RNN baseline
was developed on the free AMD Radeon AI PRO R9700); plain CUDA wheels work too.

```bash
git clone <this repo>
cd saint-synth
python3 -m venv .venv
. .venv/bin/activate
# torch (AMD ROCm 7.1 wheels — plain PyPI torch is CUDA-only):
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1
pip install -e .
```

Optional dev tools (tests):

```bash
pip install pytest
```

If you're on a CUDA machine, `pip install torch` (plain PyPI) is fine; the code uses
`torch.device("cuda")` when available and falls back to CPU otherwise.

---

## The CLI

### `run` — train + generate + filter + trim (one command)

```
saint-synth run --data private_data.csv --rows 500 --out runs/ckpt.pt [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--rows` | **required** | Desired number of output rows |
| `--out` | **required** | Checkpoint path (`.pt`) |
| `--out-csv` | `synthetic.csv` next to `--out` | Output CSV path |
| `--train-rows N` | all rows | Subsample to at most N rows for training |
| `--overshoot-factor` | 3.0 | Generate this many raw rows per requested row |
| `--temperature` | 0.8 | Sampling temperature (higher = more diverse, fewer valid) |
| `--seed` | 42 | Seed for train + generation + sampling |
| `--dim` | 128 | Embedding dimension (must equal `--heads × --dim-head`) |
| `--depth` | 3 | Number of attention blocks |
| `--heads` | 4 | Attention heads |
| `--dim-head` | 32 | Per-head dimension |
| `--batch-size` | 64 | Training batch size (rows) |
| `--max-steps` | 3000 | Max training steps |
| `--val-every` | 100 | Validate every N steps |
| `--patience` | 40 | Early stop after N val checks without improvement |
| `--lr` | 1e-3 | Learning rate |
| `--n-bins` | 64 | Numeric quantile bins per column |
| `--cat-threshold` | 50 | Cardinality below which a string column is categorical (else text) |
| `--text-max-seq-len` | 192 | Max char sequence length for text columns |
| `--plausibility-factor` | 2.0 | Drop rows whose numeric cell exceeds this × the real max (0 = off) |
| `--disable-row-leak` | off | Disable exact-row leakage filter |
| `--disable-string-leak` | off | Disable string-value leakage filter |
| `--gen-batch-size` | 32 | Generation batch size |
| `--device` | auto | `cuda` if available else `cpu` |

### `train` — train a checkpoint

Same flags as `run`, plus `--rows` (subsample) instead of `--train-rows`. Writes the
checkpoint to `--out`. Useful when you want to train once, generate many times.

### `generate` — sample rows from a trained checkpoint

```
saint-synth generate --checkpoint runs/ckpt.pt --data private_data.csv --rows 500 --out synthetic.csv
```

Generates `overshoot-factor × rows` raw rows, validates them against the schema,
drops them through the leakage filter, trims to `rows`, and writes the CSV. Add
`--report-out report.json` to save the full generation/filter report.

### `evaluate` — compare the synthetic CSV to the real one

```
saint-synth evaluate --real private_data.csv --synth runs/synthetic.csv
```

Prints the comparison table and (with `--out report.json`) saves the metrics JSON.

---

## How it works

### Architecture

Each row is represented as a typed cell stream — one cell per column — processed by
a saint-style transformer (see [Origin and attribution](#origin-and-attribution)) adapted for generation:

- **Numeric columns**: per-column scalar MLP over the standardized value
  ((v − mean) / std). The learned head predicts a categorical over quantile bins
  (default 64) — bounded predictions, no unbounded continuous regression.
- **Low-cardinality string columns** (≤ `--cat-threshold` unique values in the
  training data): a shared category-token embedding table, per-column heads.
- **High-cardinality string columns** (e.g. geography names): character embeddings
  decoded char-by-char by a small causal character model.
- **Row-level attention**: bidirectional PreNorm residual self-attention over the
  cells (plus GEGLU feed-forward, standard PreNorm-with-residual stream).
- **Column-level attention**: per-cell cross-row (batch) attention, so each cell
  carries context of the rest of the dataset being generated.
- **Generation = left-to-right commitment**: cells are committed one at a time and
  the encoder is re-evaluated at each commitment — the causal discipline that makes
  masked-cell prediction viable. Numeric cells are sampled as a bin from the head,
  then an exact value from the training rows whose value falls in that bin; text
  cells are sampled char-by-char.

Details worth noting:

- **Committed-prefix training.** Each training example commits a random prefix of
  cells (true values) and masks the suffix (supervision on the masked cells). This
  matches the decode-time pattern exactly; a dense arbitrary-mask objective was
  tried and underproduced joint structure.
- **The char decoder is unconditional** — it does not condition on the committed
  cells (text columns are identity-only, not statistical features). This is an
  accepted trade-off, documented honestly.
- **No schema assumptions** beyond dtype/cardinality — the model reads CSV, classifies
  columns by dtype and unique-value count, and never sees rows as strings in the
  cell embeddings.

### Training

- 90/10 train/val split (deterministic, seed-controlled).
- Per-row commitment mask (random prefix cell index → cells ≥ m masked); loss is
  cross-entropy on the masked cells (numeric quantile bins / categorical categories)
  plus next-char CE for each text column.
- Adam (lr 1e-3), gradient clipping 1.0.
- Early stopping on validation loss (best checkpoint kept, patience 40).
- Training is fast: ~50 s for 3,000 steps on the full 3,211-row census set.

### Generation

Rows are generated in lockstep batches. For each batch, each cell is committed
left-to-right: the encoder is re-evaluated with the committed prefix and the masked
suffix; the head for the next cell samples a bin (numeric) or a category
(categorical) at temperature; text cells are sampled char-by-char in the same batch
(`BOS`-prefixed, `EOS`-truncated, `BOS`/`MASK`/`PAD` excluded).

### Filtering and trimming

The generation pipeline:

1. **Overshoot**: generate `overshoot-factor × rows` raw rows (default 3×).
2. **Schema validation**: each row is parsed; it must (a) parse as CSV with exactly
   the input's column count, (b) have numeric cells that parse to finite numbers,
   (c) have non-empty string cells. Failures are counted and dropped.
3. **Plausibility filter** (default on, `--plausibility-factor 2.0`): drop rows where
   any numeric cell exceeds this many × the real max for that column (0 = off).
4. **Leakage filter**: drop rows whose normalized tuple of all cells exactly matches
   a real input row (exact-row match), and rows where any **free-text** cell exactly
   equals a value seen in the input (string-value match — identity-like fields like
   geography names or names). Both can be disabled with flags.
   (Low-cardinality categorical cells are deliberately not leak-filtered on their
   values — that is the point of matching their marginal distribution.)
5. **Trim**: deterministically shuffle the survivors and keep the first `rows`.

If the survivors are fewer than requested, the pipeline makes a second overshoot
pass with a different seed before giving up.

---

## Expected quality

Validity, statistical fidelity, and identity erasure are measured against the same
`census_county.csv` (2023 ACS county estimates, 3,211 rows × 8 columns) that the
char-RNN baseline was evaluated on — see the blog posts on
[akmiller01.github.io](https://akmiller01.github.io) for the full write-ups.

**At temperature 0.8**, default model (~2.2M total params, dim 128, depth 3, 64 quantile bins),
500 requested rows (raw: 1,500), on the 3,211-row census set. Single-run metrics,
seed 42, vary run to run — the full sweep across seeds/depths/bins/dropouts lives in
`context/PROGRESS.md`:

| Valid | Mean KS | corr. Frob. | exact match | geo-name reuse |
| --- | --- | --- | --- | --- |
| 100% | 0.06–0.08 | 0.11–0.32 (median ~0.19) | 0.000 | 0.000 |

For comparison, the char-RNN (same data, hidden 256, ~950k params) measured:

| Valid | Mean KS | corr. Frob. | exact match | geo-name reuse |
| --- | --- | --- | --- | --- |
| 92.8% | 0.048 | 0.190 | 0.000 | 0.021 |

The honest reading: across seeds, the typed saint model **beats the char-RNN on joint
structure** (correlation Frob. in the 0.11–0.32 band on average vs 0.190 — several seeds
well below it; it also beats 0.190 out of the stronger of the three seeds) and on
identity erasure (0 exact matches, ~0 reused names), while matching its marginals
(KS ~0.06–0.08 vs 0.048). It is not a free win: marginal KS stays slightly above the
RNN's and the corr score is seed-sensitive. Larger models (dim 192 / depth 4, 2.9M
params) and more bins (128) both came out worse at this dataset size (3,211 rows).

### Scaling to tract-level data

On 77,610 tract-level rows (2023 ACS, `scripts/download_tract.py`), with the char-RNN
trained under the same budget (hidden 256, 950k params, 3,000 steps) — same pipeline,
same overshoot, same seed:

| | char-RNN h=256 | saint (5,000 steps) |
| --- | --- | --- |
| Valid | 100% | 100% |
| Mean KS | 0.069 | 0.061 |
| corr. Frob. | **0.061** | 0.091 |
| Exact match | 0.000 | 0.000 |
| Geo-name reuse | 0.000 | 0.000 |

More data helps both — the saint's Frob dropped from 0.237 to 0.091, the RNN's from
0.190 to 0.061 — but the flat character-stream RNN still wins on joint structure at
tract scale, the difference the single-dataset comparison didn't fully capture.
The typed model's best bet is small datasets with expensive evaluation budgets; for
larger corpora the simpler RNN is the stronger tool.

---

## A worked example

```bash
saint-synth run --data data/census_county.csv --rows 500 --out runs/census.pt --out-csv runs/census_synth.csv
```

Output (abbreviated, typical run):

```
typed data: 2890 train / 321 val rows, 7 non-text cells (7 numeric, 0 categorical), 1 text columns
encoder params: 1,149,112
text decoder geography_name params: ~1.1M
step 3000: val_loss 2.4254
training done in 50.1s, best val 2.3197
generated 1500 raw rows in 2.2s
valid rows: 1500/1500  (mismatch=0, type_fail=0)
plausibility filter (factor 2): dropped 0, kept 1500
leakage dropped: 0 exact rows, 579 string-value leaks; kept 921
written 500 synthetic rows: runs/census_synth.csv
```

Then:

```bash
saint-synth evaluate --real data/census_county.csv --synth runs/census_synth.csv
```

---

## Development

```bash
pip install -e .[dev]
pytest                           # 14 tests

# smoke test (tiny synthetic CSV, ~4s, CPU-safe):
pytest tests/test_typed.py
```

### Layout

```
src/saint_synth/
  cli.py          # run / train / generate / evaluate
  typed.py        # TypedEncoder + CharDecoder + TypedTrainer + TypedDecoder
  data.py         # CSV loading, subsampling, train/val split
  filter.py       # schema validation, plausibility, leakage, trim, write CSV
  evaluate.py     # validity / KS / corr Frob / exact match / name reuse
tests/
  test_typed.py
  test_filter.py
```

### Known limitations

- **Frob score is seed-sensitive** — a single run lands anywhere between KS 0.06–0.08
  and Frob 0.11–0.32 at this dataset size; the architecture guarantees marginals,
  not every correlation.
- **Free-text columns are memorization-prone** — the text decoder memorizes ~40–60%
  of real values; the leakage filter drops these deterministically (0 exact-row
  matches at the output) but that costs rows — generate overshoot and rely on the
  filter rather than the decoder.
- **No formal DP guarantee.** The output is statistically similar and contains no
  exact rows, but it is not differential privacy. Treat synthetic output as a
  statistical approximation, never a substitute for a DP budget.
- **The leakage filter is heuristic.** Exact-row matching and identity-like string
  value match catch the obvious leaks; they do not catch every near-duplicate.
- **3,211-row datasets are too small to put the typed model past the RNN** — both
  benefit from more data, but the char-RNN is the stronger tool at tract scale
  (see [Expected quality](#expected-quality)).

---

## License

MIT. See LICENSE.
