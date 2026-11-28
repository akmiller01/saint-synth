# saint-synth

**Train a self-attention transformer on private tabular data and generate
arbitrary amounts of statistically similar synthetic data** — a saint-style
causal transformer, implemented from scratch (no `saint` code imported), designed so
you can hand it a CSV and get a usable synthetic copy back.

The model is trained on a single CSV of rows and, later, samples new rows that:

- **parse** to the input schema (right columns, parseable numerics, non-empty strings),
- are **genuinely new** — no exact-match rows and few (ideally none) identity-like
  string values reused from the input, so they're safe to share,
- are **statistically similar** to the input — marginal distributions, column
  means/stds, and the correlation structure are preserved (within the same limits
  found by the char-RNN baseline — see [Expected quality](#expected-quality)).

Everything runs on a local GPU (or CPU) and the full pipeline — train → generate →
validate → leak-filter → trim → write CSV — is one command.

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
model, and writes the output CSV. The checkpoint (`.pt`) stores the model only, never
the raw data.

---

## Install

Requires Python 3.10+ and a CUDA/HIP-capable GPU (CPU works but is slow).
The reference environment uses PyTorch 2.13 (+rocm7.1) on AMD (the char-RNN baseline
was developed on the free AMD Radeon AI PRO R9700).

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
| `--dim` | 128 | Transformer embedding dimension |
| `--depth` | 4 | Number of attention blocks |
| `--heads` | 4 | Attention heads |
| `--dim-head` | 32 | Per-head dimension |
| `--batch-size` | 64 | Training batch size (rows) |
| `--max-steps` | 1500 | Max training steps |
| `--val-every` | 100 | Validate every N steps |
| `--patience` | 8 | Early stop after N val checks without improvement |
| `--lr` | 1e-3 | Learning rate |
| `--max-seq-len` | 192 | Max token sequence length (row chars + BOS/EOS) |
| `--plausibility-factor` | 0.0 | Drop rows whose numeric cell exceeds this × the real max (0 = off) |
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

### Tokenizer

Every row is written as a minimally quoted CSV line (names with commas get quoted),
prefixed with a `BOS` control character and followed by an `EOS` control character.
The whole training corpus is a single character stream. The vocab is the set of
distinct characters plus `BOS`/`EOS`/`MASK`/`PAD` control tokens (~70-80 tokens for
typical data — small enough for the transformer's head to be tiny).

### Architecture

`SaintCausalTransformer` — saint-style PreNorm residual self-attention blocks
(`PreNorm → Residual(Attention)` + `PreNorm → Residual(GEGLU-FeedForward)`)
applied over the whole row with a **causal** attention mask, a learned positional
embedding, and an orthogonal-initialized next-token head. ~1.1M parameters at the
default `--dim 128 --depth 4 --heads 4 --dim-head 32` (about the same scale as the
char-RNN's ~950k hidden-256 model).

The saint architecture (somepago/saint) is designed to learn contextual embeddings
for downstream prediction — full bidirectional row/column self-attention followed
by an MLP head. We adapt it for generation: the row is processed with a causal mask
and trained for next-token prediction, so new rows can be sampled autoregressively.

Details worth noting:

- **Causal vs. masked denoiser.** A bidirectional masked-denoiser (saint's
  self-supervised reconstruction path) was tried first: it reconstructs masked rows
  well (~60% per-position argmax accuracy on the census data) but generates rows of
  poor quality — early commits by confidence-ordered unmasking lock in garbage tokens
  that never refine. A causal transformer generates rows of the same character-format
  quality as the char-RNN baseline. This is documented honestly in the part 2 blog post.
- **No schema assumptions.** The model reads CSV text, not typed features — it can't
  know anything about column kinds or names. This is both its strength (any CSV) and
  its limit (it will occasionally emit a 95-character number or a name outside the
  observed range).

### Training

- 90/10 train/val split (deterministic, seed-controlled).
- Batch = random rows; loss = next-token cross-entropy over all non-padding
  positions (`logits[i] → seq[i+1]`). No character window sampling — the whole row
  is one sequence.
- Adam (lr 1e-3), gradient clipping 1.0.
- Early stopping on validation loss (best checkpoint kept, patience 8).
- Training is fast: ~23 s for 1.4k steps on the full 3,211-row census set.
- During training, the vocab is built from train + val lines only, so validation
  characters are representable but never memorized.

### Generation

Rows are sampled **in lockstep batches**: all rows start at `BOS`, then each position
is sampled for the whole batch in one parallel forward pass. Stop at `EOS`.
Temperature-controlled sampling; `BOS`/`MASK`/`PAD` are excluded from the output
distribution. Rows that never emit `EOS` are truncated at the sequence cap and
fail validation (or are dropped by the leakage filter).

### Filtering and trimming

The generation pipeline:

1. **Overshoot**: generate `overshoot-factor × rows` raw rows (default 3×).
2. **Schema validation**: each row is parsed; it must (a) parse as CSV with exactly
   the input's column count, (b) have numeric cells that parse to finite numbers,
   (c) have non-empty string cells. Failures are counted and dropped.
3. **Optional plausibility filter** (`--plausibility-factor`): drop rows where any
   numeric cell exceeds this many × the real max for that column (default: off).
4. **Leakage filter**: drop rows whose normalized tuple of all cells exactly matches
   a real input row (exact-row match), and rows where any string cell exactly equals
   a value seen in the input (string-value match — identity-like fields like geography
   names or names). Both can be disabled with flags.
5. **Trim**: deterministically shuffle the survivors and keep the first `rows`.

If the survivors are fewer than requested, the pipeline makes a second overshoot
pass with a different seed before giving up.

---

## Expected quality

Validity, statistical fidelity, and identity erasure are measured against the same
`census_county.csv` (2023 ACS county estimates, 3,211 rows × 8 columns) that the
char-RNN baseline was evaluated on — see the two blog posts on
[akmiller01.github.io](https://akmiller01.github.io) for the full write-ups.

**At temperature 0.8**, default model (1.1M params, dim 128, depth 4), 500 requested
rows (raw: 1,500), everything from one seeded run (seed 42):

| Temperature | Valid | Mean KS | corr. Frob. | exact match | geo-name reuse |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 98.9% | 0.235 | 0.342 | 0.000 | 0.000 |
| 0.8 | 97.1% | 0.117 | 0.336 | 0.000 | 0.000 |
| 1.0 | 94.5% | 0.064 | 0.322 | 0.000 | 0.000 |

For comparison, the char-RNN (same data, hidden 256, ~950k params) measured:

| Temperature | Valid | Mean KS | corr. Frob. | exact match | geo-name reuse |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 100.0% | 0.247 | 0.110 | 0.000 | 0.076 |
| 0.8 | 98.6% | 0.115 | 0.203 | 0.000 | 0.037 |
| 1.0 | 92.8% | 0.048 | 0.190 | 0.000 | 0.021 |

*(prior numbers from the char-RNN repo's `results/compare_rnn_*.json`)*

The honest reading: the saint-style transformer validates at the same rate and erases
identity (0 exact matches, 0 reused names) as well or better than the char-RNN, at
similar scale — but preserves the joint structure slightly worse (correlation Frob.
0.34 vs 0.19, marginal KS 0.06-0.12 vs 0.05-0.11). The temperature trade-off is the
same shape: lower temperature → more valid, less diverse; higher → more diverse,
fewer valid.

---

## A worked example

```bash
saint-synth run --data data/census_county.csv --rows 500 --out runs/census.pt --out-csv runs/census_synth.csv
```

Output (abbreviated):

```
data: 2890 train / 321 val rows, cols: 8, max row chars: 101, vocab: 76
params: 1,099,852
device: cuda
step 1300: val_loss 1.5269
early stop at step 1400 (best val 1.3210)
training done in 23.0s, best val 1.3210
generated 1500 raw rows in 5.9s
valid rows: 1466/1500  (mismatch=33, type_fail=1)
plausibility filter (factor 2): dropped 41, kept 1425
leakage dropped: 0 exact rows, 280 string-value leaks; kept 1145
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
pytest                           # 16 tests

# smoke run (tiny synthetic CSV, ~4s, CPU-safe):
pytest tests/test_pipeline_smoke.py
```

### Layout

```
src/saint_synth/
  cli.py          # run / train / generate / evaluate
  train.py        # training loop + Trainer
  generate.py     # autoregressive lockstep generation
  model.py        # SaintCausalTransformer (saint-style blocks)
  tokenizer.py    # CSV → character stream; vocab
  data.py         # CSV loading, subsampling, train/val split
  filter.py       # schema validation, plausibility, leakage, trim, write CSV
  evaluate.py     # validity / KS / corr Frob / exact match / name reuse
tests/
  test_tokenizer.py
  test_model.py
  test_filter.py
  test_pipeline_smoke.py
```

### Known limitations

- **Correlation fidelity is the weak spot** — the same limitation seen in the
  char-RNN: weak correlations get flattened, means shift slightly, and a handful of
  extreme rows inflate standard deviations. The optional `--plausibility-factor`
  bounds the worst outliers.
- **Larger models don't help much past ~1M parameters** — 3.2M params produced
  valid/KS roughly the same as 1.1M at this dataset size.
- **Small datasets need smaller models and more overshoot.** Below ~1,000 rows a
  ~1M-parameter model emits broken rows more often (the same finding from the
  char-RNN sweep). Either subsample or accept lower validity.
- **Not differential privacy.** The output is statistically similar and contains no
  exact rows, but it is not a formal DP guarantee. Treat synthetic output as a
  statistical approximation, never a substitute for a DP budget.
- **The leakage filter is heuristic.** Exact-row matching and identity-like string
  value match catch the obvious leaks; they do not catch every near-duplicate.

---

## License

MIT. See LICENSE.
