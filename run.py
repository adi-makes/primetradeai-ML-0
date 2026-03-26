"""
MLOps Batch Job — Rolling Mean Signal Pipeline
Loads OHLCV CSV, computes rolling mean on close, generates binary signal,
writes structured metrics JSON and detailed logs.
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy
import pandas
import yaml

# Module-level logger — configured inside main() once log-file path is known
logger = logging.getLogger("mlops")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> None:
    """Configure logging to write to both a file and stdout."""
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    # Stdout handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)


def write_metrics(path: str, data: dict) -> None:
    """Write metrics dict as indented JSON. Never raises — logs failure instead."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as exc:
        logger.error("Failed to write metrics to %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def load_and_validate_config(config_path: str, output_path: str) -> dict:
    """
    Load YAML config and validate required fields.
    On any failure: write error metrics, log error, sys.exit(1).
    """
    # File existence
    if not os.path.exists(config_path):
        msg = f"Config file not found: {config_path}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    # YAML parse
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in config file: {exc}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    if not isinstance(config, dict):
        msg = "Config file is empty or not a valid YAML mapping"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    # Required field checks
    required_fields = ["seed", "window", "version"]
    for field in required_fields:
        if field not in config:
            msg = f"Config missing required field: '{field}'"
            write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
            logger.error(msg)
            sys.exit(1)

    # Type checks
    if not isinstance(config["seed"], int):
        msg = f"Config field 'seed' must be an integer, got: {type(config['seed']).__name__}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    if not isinstance(config["window"], int):
        msg = f"Config field 'window' must be an integer, got: {type(config['window']).__name__}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    if config["window"] < 1:
        msg = f"Config field 'window' must be >= 1, got: {config['window']}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    if not isinstance(config["version"], str):
        msg = f"Config field 'version' must be a string, got: {type(config['version']).__name__}"
        write_metrics(output_path, {"version": "unknown", "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    return config


def load_and_validate_data(input_path: str, output_path: str, version: str) -> pandas.DataFrame:
    """
    Load CSV and validate contents.
    On any failure: write error metrics, log error, sys.exit(1).
    """
    def _error(msg: str):
        write_metrics(output_path, {"version": version, "status": "error", "error_message": msg})
        logger.error(msg)
        sys.exit(1)

    # File existence
    if not os.path.exists(input_path):
        _error(f"Input file not found: {input_path}")

    # Empty file check (0 bytes)
    if os.path.getsize(input_path) == 0:
        _error(f"Input file is empty: {input_path}")

    # CSV parse
    try:
        df = pandas.read_csv(input_path)
    except pandas.errors.ParserError as exc:
        _error(f"Failed to parse CSV file: {exc}")
    except Exception as exc:
        _error(f"Failed to read input file: {exc}")

    # Empty dataframe (header only, no rows)
    if len(df) == 0:
        _error("Input CSV contains no data rows")

    # Required column
    if "close" not in df.columns:
        cols = ", ".join(df.columns.tolist())
        _error(f"Required column 'close' not found. Available columns: {cols}")

    # Numeric coercion check
    df["close"] = pandas.to_numeric(df["close"], errors="coerce")
    if df["close"].isna().all():
        _error("Column 'close' contains no valid numeric values after coercion")

    return df


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pandas.DataFrame, window: int) -> pandas.Series:
    rolling_mean = df["close"].rolling(window=window).mean()
    logger.info(
        "Computing rolling mean — window=%d, first %d rows will be NaN and excluded from signal",
        window,
        window - 1,
    )
    return rolling_mean


def compute_signal(df: pandas.DataFrame, rolling_mean: pandas.Series, window: int) -> tuple:
    """Returns (df_with_signal, signal_rate)."""
    logger.info("Generating signals")

    df = df.copy()
    df["signal"] = 0  # default all rows to 0

    valid_mask = rolling_mean.notna()
    df.loc[valid_mask, "signal"] = (df.loc[valid_mask, "close"] > rolling_mean[valid_mask]).astype(int)

    valid_count = int(valid_mask.sum())
    signal_rate = round(float(df.loc[valid_mask, "signal"].mean()), 4)

    logger.info(
        "Signal generation complete — signal_rate=%.4f over %d valid rows (excluded %d NaN rows)",
        signal_rate,
        valid_count,
        window - 1,
    )
    return df, signal_rate


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Argument parsing ---
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to write log file")
    args = parser.parse_args()

    # --- Logging setup (must be first so all errors are captured) ---
    setup_logging(args.log_file)
    logger.info("Job started")

    # --- Timer ---
    start_time = time.time()

    # --- Config ---
    config = load_and_validate_config(args.config, args.output)
    numpy.random.seed(config["seed"])
    logger.info(
        "Config loaded and validated — seed=%d, window=%d, version=%s",
        config["seed"], config["window"], config["version"],
    )

    # --- Data ---
    df = load_and_validate_data(args.input, args.output, config["version"])
    logger.info("Loaded %d rows from %s", len(df), args.input)

    # --- Rolling mean ---
    rolling_mean = compute_rolling_mean(df, config["window"])

    # --- Signal ---
    df, signal_rate = compute_signal(df, rolling_mean, config["window"])

    # --- Metrics ---
    rows_processed = len(df)
    latency_ms = int((time.time() - start_time) * 1000)

    metrics = {
        "version":        config["version"],
        "rows_processed": rows_processed,
        "metric":         "signal_rate",
        "value":          signal_rate,
        "latency_ms":     latency_ms,
        "seed":           config["seed"],
        "status":         "success",
    }

    logger.info("Writing metrics to %s", args.output)
    write_metrics(args.output, metrics)
    logger.info("Metrics written to %s", args.output)

    # Print to stdout
    print(json.dumps(metrics, indent=2))

    logger.info("Job complete — status=success, latency_ms=%dms", latency_ms)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        # Allow sys.exit() calls from validation helpers to propagate normally
        raise
    except Exception as exc:
        try:
            logger.exception("Unexpected error: %s", exc)
        except Exception:
            print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
