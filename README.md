# MLOps Batch Job — Rolling Mean Signal Pipeline

## Overview

A minimal MLOps-style batch pipeline that loads OHLCV data from a CSV file, computes a rolling mean on the `close` column using a configurable window, and generates a binary signal indicating whether price is above or below the rolling mean. The pipeline writes structured metrics JSON and detailed timestamped logs on every run — including on failure — and runs identically locally or inside Docker.

---

## Project Structure

```
mlops-task/
├── run.py              # Main pipeline script
├── config.yaml         # Job configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container build definition
├── .dockerignore       # Files excluded from Docker build context
├── metrics.json        # Sample output from a successful run
├── run.log             # Sample log from a successful run
└── README.md           # This file
```

---

## Requirements

- Python 3.9+
- Docker (for containerised run only)
- pip packages: `pandas`, `numpy`, `pyyaml` (see `requirements.txt`)

---

## Local Setup and Run

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the pipeline:

```bash
python3 run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

All four arguments are required. No paths are hardcoded in the script.

After a successful run you will find:
- `metrics.json` — structured output metrics
- `run.log` — full timestamped log of the job

---

## Docker Build and Run

Build the image:

```bash
docker build -t mlops-task .
```

Note: the first Docker build can take a while because it downloads Python wheels; subsequent builds are much faster due to Docker layer caching.

Run the container:

```bash
docker run --rm mlops-task
```

`data.csv` and `config.yaml` are copied into the image at build time. The container writes `metrics.json` and `run.log` inside `/app`, and prints the final metrics JSON to stdout. Exit code is `0` on success and `1` on any failure.

---

## Configuration Reference

| Field     | Type   | Description                                    | Example  |
|-----------|--------|------------------------------------------------|----------|
| `seed`    | int    | Random seed set via `numpy.random.seed(seed)` for reproducibility | `42` |
| `window`  | int    | Rolling mean window size in rows (must be >= 1) | `5`     |
| `version` | string | Pipeline version tag included in metrics output | `"v1"` |

---

## Output: `metrics.json`

**Success:**

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4990,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

**Error:**

```json
{
  "version": "unknown",
  "status": "error",
  "error_message": "Input file not found: missing.csv"
}
```

`metrics.json` is written in **both** success and error cases. If the config was loaded before the error occurred, `version` will contain the actual version string instead of `"unknown"`.

---

## Logging

`run.log` captures every stage of the job in order:

1. Job started
2. Config loaded and validated (seed, window, version)
3. Rows loaded from input file
4. Rolling mean computation (window size, NaN row count)
5. Signal generation complete (signal_rate, valid row count)
6. Metrics written to output path
7. Job complete with final status and latency

All entries are timestamped (`YYYY-MM-DD HH:MM:SS,mmm`). Errors are logged at `ERROR` level with specific descriptions. Unexpected exceptions include a full traceback.

---

## Error Handling

All known failure modes produce a valid `metrics.json` with `status: "error"` and a descriptive `error_message`, and exit with code `1`. Handled cases include:

- Config file missing or invalid YAML
- Missing or wrong-type config fields (`seed`, `window`, `version`)
- Input CSV not found or empty
- CSV parse failure
- Missing `close` column
- `close` column containing no valid numeric values

---

## Reproducibility

`seed: 42` in `config.yaml` causes `numpy.random.seed(42)` to be called at the start of every job. Combined with a fixed input dataset and deterministic pandas rolling mean, this guarantees identical `signal_rate` output on every run — locally and inside Docker.

To verify, run the pipeline twice and compare outputs:

```bash
python3 run.py --input data.csv --config config.yaml --output out1.json --log-file run.log
python3 run.py --input data.csv --config config.yaml --output out2.json --log-file run.log
diff out1.json out2.json   # should produce no output
```
