# ScanPort-OPS Benchmark v1.0

> **A controlled operational benchmark for evaluating event-sourced digital twins under realistic scan noise and anomaly conditions.**  
> *University of Luxembourg · Smart Port Logistics Research Group*

---

## Overview

ScanPort-OPS is a synthetic benchmark dataset and evaluation framework for **smart port digital twin** systems. It simulates 60,000 cargo units moving through a 20-zone port warehouse over 30 days, producing ~400,000+ timestamped scan events with configurable noise and four injected anomaly types.

The benchmark supports three evaluation tasks:

| Task | Description |
|---|---|
| **Occupancy Estimation** | Estimate per-zone cargo count from noisy scan streams |
| **Cargo Visibility** | Track the last known location of each cargo unit |
| **Anomaly Detection** | Identify STUCK, PINGPONG, AFTERHOURS, and PHANTOM anomalies |

---

## Repository Structure

```
scanport-ops-benchmark/
├── app.py                    # Streamlit dashboard (main entry point)
├── config.yaml               # Benchmark configuration
├── requirements.txt          # Python dependencies
│
├── generator/
│   └── generator.py          # Synthetic dataset generation pipeline
│
├── data/
│   ├── raw/                  # Clean & noisy event logs
│   ├── processed/            # Occupancy estimates & merged datasets
│   └── ground_truth/         # Occupancy & cargo state ground truth
│
├── evaluation/
│   ├── global_metrics_v3.csv # Global MAE, RMSE, R², SMAPE, Bias
│   └── zone_metrics_v3.csv   # Per-zone breakdown with cluster labels
│
└── .streamlit/
    └── config.toml           # Dark theme configuration
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the dashboard

```bash
streamlit run app.py
```

### 3. Regenerate the dataset (optional)

```bash
python -c "from generator.generator import run_pipeline; run_pipeline('config.yaml')"
```

---

## Dataset Description

### Raw Events (`data/raw/`)

| Column | Type | Description |
|---|---|---|
| `event_id` | int | Unique event identifier |
| `cargo_id` | str | 8-character cargo unit UUID |
| `cargo_type` | str | BULK / CONTAINER / HAZMAT / EXPRESS |
| `activity` | str | ARRIVE / STORE / MOVE / DISPATCH |
| `from_zone` | str | Source zone (null for ARRIVE) |
| `to_zone` | str | Destination zone (null for DISPATCH) |
| `timestamp` | datetime | Event time (UTC) |
| `size_weight` | float | Cargo weight in normalised units |
| `anomaly_flag` | int | 1 if event is anomalous, else 0 |
| `anomaly_type` | str | STUCK / PINGPONG / AFTERHOURS / PHANTOM / null |

### Noise Model

| Noise Type | Rate | Effect |
|---|---|---|
| Missing scan | 10% | Event row dropped entirely |
| Mis-scan | 3% | `to_zone` replaced with random zone |
| Timestamp delay | Exponential (μ=15 min) | Event time shifted forward |

### Anomaly Types

| Anomaly | Injection Rate | Description |
|---|---|---|
| `STUCK` | 5% of cargo | Dispatch delayed by 2× dwell multiplier |
| `PINGPONG` | 5% of cargo | 40% chance per MOVE to return to same zone |
| `AFTERHOURS` | 5% of cargo | Movements forced to 01:00–04:00 window |
| `PHANTOM` | 5% of cargo | DISPATCH event never generated |

---

## Evaluation Results

Global occupancy estimation metrics (v3):

| Metric | Value |
|---|---|
| MAE | 1109.6 |
| RMSE | 1402.7 |
| NRMSE | 0.0917 |
| R² | **0.9043** |
| SMAPE | 15.0% |
| Temporal Correlation | **0.967** |

---

## Dashboard Pages

| Page | Description |
|---|---|
| 📊 Overview | KPI summary, pipeline architecture, benchmark config |
| 🗺️ Port Map | Heatmap of average zone occupancy |
| 🎬 Live Simulation | Animated cargo movement replay |
| 🕹️ Manual Control | Manual zone-to-zone cargo transfer UI |
| 📈 Activity Analytics | Event distribution, cargo type mix, volume timeline |
| 🌐 Flow Network | Interactive directed cargo flow graph |
| 🔬 Model Evaluation | Scatter plots, per-zone R², SMAPE charts |
| ⚠️ Anomaly Inspector | Anomaly distribution and flagged event browser |

---

## Configuration

All simulation parameters are controlled via `config.yaml`:

```yaml
simulation:
  num_zones: 20
  num_cargo: 60000
  duration_days: 30
  snapshot_interval_minutes: 30

noise:
  missing_scan_probability: 0.10
  misscan_probability: 0.03

anomalies:
  injection_rate: 0.05
```

---

## Requirements

- Python ≥ 3.10
- streamlit ≥ 1.32
- pandas, numpy, plotly, networkx, pyyaml, scikit-learn

---

## Citation

If you use ScanPort-OPS in your research, please cite:

```
ScanPort-OPS Benchmark v1.0
Smart Port Logistics Research Group
University of Luxembourg, 2026
```

---

## License

This benchmark dataset and codebase are released for academic and research use.
