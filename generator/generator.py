"""
ScanPort-OPS Benchmark — Dataset Generator
==========================================
Generates synthetic port cargo scan events with configurable noise
and anomaly injection for benchmarking digital twin systems.

University of Luxembourg · ScanPort-OPS Benchmark v1.0
"""

from __future__ import annotations

import logging
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("scanport.generator")


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path) -> dict:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required keys are missing from the config.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r") as fh:
        config = yaml.safe_load(fh)

    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    """Raise ValueError if required config sections are absent."""
    required_keys = ["simulation", "cargo", "noise", "anomalies", "events"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Config is missing required sections: {missing}")


def set_random_seeds(config: dict) -> None:
    """Seed NumPy and Python random from the reproducibility config block."""
    seed = config.get("reproducibility", {}).get("random_seed", 42)
    np.random.seed(seed)
    random.seed(seed)
    logger.debug("Random seeds set to %d", seed)


def _generate_cargo_id() -> str:
    """Return an 8-character hex cargo identifier."""
    return uuid.uuid4().hex[:8]


# ---------------------------------------------------------------------------
# Clean event generation
# ---------------------------------------------------------------------------

def generate_clean_events(config: dict) -> pd.DataFrame:
    """Generate a clean, noise-free event log for all cargo items.

    Each cargo unit progresses through ARRIVE → STORE → MOVE* → DISPATCH,
    with a configurable fraction of units injected with one of four anomaly
    types: STUCK, PINGPONG, AFTERHOURS, or PHANTOM.

    Args:
        config: Parsed benchmark configuration dictionary.

    Returns:
        DataFrame with columns:
            event_id, cargo_id, cargo_type, activity,
            from_zone, to_zone, timestamp, size_weight,
            anomaly_flag, anomaly_type
    """
    set_random_seeds(config)

    sim_cfg = config["simulation"]
    num_zones: int = sim_cfg["num_zones"]
    num_cargo: int = sim_cfg["num_cargo"]
    sim_days: int = sim_cfg["duration_days"]
    start_time: datetime = datetime.fromisoformat(sim_cfg["start_datetime"])
    total_minutes: int = sim_days * 24 * 60

    zones = [f"Z{i}" for i in range(1, num_zones + 1)]
    cargo_types = list(config["cargo"]["types"].keys())
    anomaly_types = list(config["anomalies"]["types"].keys())
    injection_rate: float = config["anomalies"]["injection_rate"]

    ev_cfg = config["events"]
    avg_moves: int = ev_cfg["average_moves_per_cargo"]
    max_moves: int = ev_cfg["max_moves_per_cargo"]

    size_min: float = config["cargo"]["size_weight"]["min"]
    size_max: float = config["cargo"]["size_weight"]["max"]

    stuck_multiplier: float = (
        config["anomalies"]["types"]["STUCK"]["dwell_multiplier_threshold"]
    )

    # Assign anomaly labels to a random subset of cargo
    cargo_ids = [_generate_cargo_id() for _ in range(num_cargo)]
    num_anomalies = int(num_cargo * injection_rate)
    anomalous_cargo_set = set(random.sample(cargo_ids, num_anomalies))
    anomaly_map: dict[str, str] = {
        cid: random.choice(anomaly_types) for cid in anomalous_cargo_set
    }

    logger.info(
        "Generating %d cargo units (%d anomalous) over %d days …",
        num_cargo,
        num_anomalies,
        sim_days,
    )

    records: list[list] = []
    event_id = 1

    for cargo_id in cargo_ids:
        cargo_type = random.choice(cargo_types)
        size_weight = float(np.random.uniform(size_min, size_max))

        arrival_offset = int(np.random.randint(0, total_minutes))
        arrival_time = start_time + timedelta(minutes=arrival_offset)

        current_zone = random.choice(zones)
        anomaly_type: Optional[str] = anomaly_map.get(cargo_id)
        is_anomalous = anomaly_type is not None

        # ARRIVE
        records.append([
            event_id, cargo_id, cargo_type,
            "ARRIVE", None, current_zone,
            arrival_time, size_weight, 0, None,
        ])
        event_id += 1

        # STORE (1 hour after arrival)
        store_time = arrival_time + timedelta(hours=1)
        records.append([
            event_id, cargo_id, cargo_type,
            "STORE", None, current_zone,
            store_time, size_weight, 0, None,
        ])
        event_id += 1

        last_time = store_time
        num_moves = int(np.random.randint(avg_moves, max_moves + 1))

        for _ in range(num_moves):
            move_delay = float(np.random.exponential(3))
            move_time = last_time + timedelta(hours=move_delay)
            next_zone = random.choice(zones)

            move_anomaly_flag = 0
            move_anomaly_type: Optional[str] = None

            if is_anomalous and anomaly_type == "PINGPONG":
                if random.random() < 0.4:
                    next_zone = current_zone          # bounce back
                    move_anomaly_flag = 1
                    move_anomaly_type = "PINGPONG"

            elif is_anomalous and anomaly_type == "AFTERHOURS":
                move_time = move_time.replace(
                    hour=random.randint(1, 4),
                    minute=random.randint(0, 59),
                )
                move_anomaly_flag = 1
                move_anomaly_type = "AFTERHOURS"

            records.append([
                event_id, cargo_id, cargo_type,
                "MOVE", current_zone, next_zone,
                move_time, size_weight,
                move_anomaly_flag, move_anomaly_type,
            ])
            event_id += 1
            current_zone = next_zone
            last_time = move_time

        # DISPATCH
        if is_anomalous and anomaly_type == "PHANTOM":
            # PHANTOM cargo never dispatches — it disappears silently
            continue

        dispatch_delay = float(np.random.exponential(4))
        dispatch_anomaly_flag = 0
        dispatch_anomaly_type: Optional[str] = None

        if is_anomalous and anomaly_type == "STUCK":
            dispatch_delay *= stuck_multiplier
            dispatch_anomaly_flag = 1
            dispatch_anomaly_type = "STUCK"

        dispatch_time = last_time + timedelta(hours=dispatch_delay)
        records.append([
            event_id, cargo_id, cargo_type,
            "DISPATCH", current_zone, None,
            dispatch_time, size_weight,
            dispatch_anomaly_flag, dispatch_anomaly_type,
        ])
        event_id += 1

    columns = [
        "event_id", "cargo_id", "cargo_type", "activity",
        "from_zone", "to_zone", "timestamp",
        "size_weight", "anomaly_flag", "anomaly_type",
    ]

    df = (
        pd.DataFrame(records, columns=columns)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    logger.info("Generated %d clean events.", len(df))
    return df


# ---------------------------------------------------------------------------
# Noisy event generation
# ---------------------------------------------------------------------------

def generate_noisy_events(clean_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Inject realistic sensor noise into a clean event log.

    Three noise modes are applied sequentially:
      1. **Missing scans** — a random fraction of rows is dropped entirely.
      2. **Mis-scans** — the ``to_zone`` field of a random fraction of rows is
         replaced with a random (possibly incorrect) zone.
      3. **Timestamp delay** — each event's timestamp is shifted forward by an
         exponentially-distributed random delay.

    Args:
        clean_df: Clean event DataFrame produced by :func:`generate_clean_events`.
        config: Parsed benchmark configuration dictionary.

    Returns:
        Noisy copy of the event DataFrame with an added ``noise_flag`` column.
    """
    noise_cfg = config["noise"]
    p_missing: float = noise_cfg["missing_scan_probability"]
    p_misscan: float = noise_cfg["misscan_probability"]
    delay_mean: float = noise_cfg["delay_distribution"]["mean_minutes"]

    logger.info(
        "Injecting noise — missing=%.0f%% misscan=%.0f%% delay_mean=%.1f min",
        p_missing * 100, p_misscan * 100, delay_mean,
    )

    df = clean_df.copy()

    # 1 — Drop missing scans
    mask_missing = np.random.rand(len(df)) < p_missing
    df = df[~mask_missing].copy()
    logger.debug("Dropped %d events as missing scans.", mask_missing.sum())

    # 2 — Inject mis-scans (wrong zone)
    zones = df["to_zone"].dropna().unique()
    mask_misscan = np.random.rand(len(df)) < p_misscan
    df.loc[mask_misscan, "to_zone"] = np.random.choice(zones, size=mask_misscan.sum())
    logger.debug("Injected %d mis-scan errors.", mask_misscan.sum())

    # 3 — Add exponential timestamp delays
    delays = np.random.exponential(delay_mean, size=len(df))
    df["timestamp"] = pd.to_datetime(df["timestamp"]) + pd.to_timedelta(delays, unit="m")

    df["noise_flag"] = 1
    df = df.sort_values("timestamp").reset_index(drop=True)

    logger.info("Noisy dataset has %d events (from %d clean).", len(df), len(clean_df))
    return df


# ---------------------------------------------------------------------------
# Ground truth generation
# ---------------------------------------------------------------------------

def generate_occupancy_ground_truth(
    clean_df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Compute per-zone occupancy snapshots from the clean event log.

    Occupancy at time *t* for zone *z* is the count of cargo units whose
    most recent scan placed them in *z* and that have not yet been dispatched.

    Args:
        clean_df: Clean event DataFrame.
        config: Parsed benchmark configuration dictionary.

    Returns:
        DataFrame with columns: timestamp, zone_id, true_occupancy.
    """
    snapshot_minutes: int = config["simulation"]["snapshot_interval_minutes"]
    zones = clean_df["to_zone"].dropna().unique()

    ts_col = pd.to_datetime(clean_df["timestamp"])
    start_time = ts_col.min()
    end_time = ts_col.max()

    snapshots = pd.date_range(
        start=start_time, end=end_time, freq=f"{snapshot_minutes}min"
    )

    logger.info(
        "Computing occupancy ground truth: %d zones × %d snapshots …",
        len(zones), len(snapshots),
    )

    records: list[list] = []
    clean_df = clean_df.copy()
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"])

    for ts in snapshots:
        active = clean_df[
            (clean_df["timestamp"] <= ts) & (clean_df["activity"] != "DISPATCH")
        ]
        for zone in zones:
            count = int((active["to_zone"] == zone).sum())
            records.append([ts, zone, count])

    return pd.DataFrame(records, columns=["timestamp", "zone_id", "true_occupancy"])


def generate_cargo_state_ground_truth(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Extract the final state of every cargo unit.

    Args:
        clean_df: Clean event DataFrame.

    Returns:
        DataFrame with columns: cargo_id, final_state, final_zone.
    """
    final_states = (
        clean_df.sort_values("timestamp")
        .groupby("cargo_id", as_index=False)
        .last()
    )

    return final_states[["cargo_id", "activity", "to_zone"]].rename(
        columns={"activity": "final_state", "to_zone": "final_zone"}
    )


def generate_anomaly_labels(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Extract anomaly labels from flagged events.

    Args:
        clean_df: Clean event DataFrame containing anomaly_flag column.

    Returns:
        DataFrame with columns: cargo_id, anomaly_type.
    """
    anomalous = clean_df[clean_df["anomaly_flag"] == 1][
        ["cargo_id", "anomaly_type"]
    ].drop_duplicates()
    return anomalous.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_pipeline(config_path: str | Path = "config.yaml") -> dict[str, pd.DataFrame]:
    """Execute the full dataset generation pipeline.

    Generates clean events, noisy events, occupancy ground truth,
    cargo state ground truth, and anomaly labels, then saves them to
    the paths specified in ``config["dataset_output"]``.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary mapping dataset names to DataFrames.
    """
    config = load_config(config_path)
    out_cfg = config.get("dataset_output", {})

    clean_df = generate_clean_events(config)
    noisy_df = generate_noisy_events(clean_df, config)
    occ_gt = generate_occupancy_ground_truth(clean_df, config)
    state_gt = generate_cargo_state_ground_truth(clean_df)
    anomaly_labels = generate_anomaly_labels(clean_df)

    datasets = {
        "clean_events": (clean_df, out_cfg.get("clean_events_file")),
        "noisy_events": (noisy_df, out_cfg.get("noisy_events_file")),
        "occupancy_ground_truth": (occ_gt, out_cfg.get("occupancy_ground_truth_file")),
        "cargo_state_ground_truth": (state_gt, out_cfg.get("cargo_state_ground_truth_file")),
        "anomaly_labels": (anomaly_labels, out_cfg.get("anomaly_labels_file")),
    }

    for name, (df, fpath) in datasets.items():
        if fpath:
            out_path = Path(fpath)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
            logger.info("Saved %-30s → %s  (%d rows)", name, out_path, len(df))

    return {name: df for name, (df, _) in datasets.items()}


if __name__ == "__main__":
    run_pipeline()
