# KKBox Churn — Synthetic Data Generation & TSTR Benchmark

Big Data Analytics Assignment 4.

An end-to-end pipeline that generates synthetic tabular data from the **KKBox
music-subscription churn dataset** using [SDV](https://sdv.dev) synthesizers, then
benchmarks it with a **TSTR** ("Train on Synthetic, Test on Real") protocol:
classifiers are trained on each synthetic dataset and evaluated on a held-out real
test set, and the results are compared against training on the original data.

## What it does

The pipeline runs ten steps in order:

1. **Load** KKBox transactions, user logs, members, and churn labels via DuckDB.
2. **Sample** disjoint train/test user splits at natural churn prevalence (~6%).
3. **Validate** raw data (dates, numericals, categoricals, optional SDV metadata).
4. **Clean** data — zero negative `total_secs`, clip the extreme upper tail with a
   train-fitted threshold, and fix corrupted pre-2015 `membership_expire_date` values.
5. **Aggregate** per-transaction rows into one feature vector per user.
6. **Prepare** an SDV `Metadata` object for the user-level table.
7. **Generate** synthetic data from any SDV single-table synthesizer
   (GaussianCopula, TVAE, CTGAN, CopulaGAN), either jointly or per-class
   (balanced synthesis for rare churn).
8. **Evaluate** synthetic quality with SDV `evaluate_quality` and
   `sdmetrics.QualityReport` (column shapes + column pair trends).
9. **Benchmark** classifiers (Logistic Regression, Random Forest, Gradient
   Boosting, XGBoost, LightGBM) on original vs. synthetic training data (TSTR vs TRTR).
10. **Visualize** and **save** datasets, reports, metadata, and plots.

## Project structure

```
src/
├── pipeline.py                          # TSTRPipeline orchestrator + main scenario loop
├── compare.py                           # Scenario-comparison visualizer + CLI
├── kkbox_synthetic_data_tstr_pipeline.py# Fully-commented reference implementation (docstring form)
├── notebooks/                           # Interactive notebooks (test.ipynb, get_test.ipynb, ...)
└── utils/
    ├── config/config.py                 # PipelineConfig, SynthesizerSpec, feature lists, paths
    ├── data/data.py                     # DuckDB loaders + train/test user sampling
    ├── data/DataManager.py              # Validation, cleaning, user-level aggregation
    ├── data/features.py                 # Feature engineering
    ├── SynthesisEngine.py               # Fit/sample SDV synthesizers (joint & per-class)
    ├── evaluation/QualityEvaluator.py   # SDV + SDMetrics quality evaluation
    ├── evaluation/TSTREvaluator.py      # TSTR classifier benchmark
    ├── helper_functions.py              # Default synthesizer/classifier factories
    └── visualization.py                 # Publication-ready plotting
```

## Dependencies

Install with:

```bash
pip install -r requirements.txt
```

| Package | Purpose |
| --- | --- |
| `sdv`, `sdmetrics` | Synthetic data generation + quality evaluation |
| `pandas`, `numpy` | Data manipulation |
| `duckdb` | Fast SQL loading of the raw CSVs |
| `scikit-learn` | Classifier pipelines |
| `xgboost`, `lightgbm` | Gradient-boosted classifiers |
| `matplotlib`, `seaborn` | Plotting |
| `pyarrow` / `fastparquet` | Parquet read/write (optional, CSV fallback) |
| `kagglehub`, `typesafe_sdk`, `python-dotenv` | Listed but not used by the current code |

> **Note:** `seaborn` and `pyarrow`/`fastparquet` are used by the code but are not
> explicitly listed in `requirements.txt` (seaborn comes with sdv/sdmetrics, parquet
> engines fall back to CSV automatically). Install them explicitly if you hit import
> errors: `pip install seaborn pyarrow`.

## Data setup

The KKBox dataset must be available locally. The paths are hard-coded in
`src/utils/config/config.py`:

```python
ROOT = Path("path-to-data-set")
RAW_DIR = ROOT / "data" / "raw"
```

Expected files (the [WSDM-KKBox churn competition](https://www.kaggle.com/c/kkbox-churn-prediction-challenge) data):

```
<ROOT>/data/raw/
├── transactions.csv
├── train.csv            # (msno, is_churn) labels
├── user_logs.csv
└── members_v3.csv
```

To point at a different location, edit `ROOT` in `config.py` (or symlink your data
there). If you use KaggleHub, download the KKBox dataset and copy these four files
into `data/raw/`.

## How to run

Run from the repository root so `src` is importable.

### Full pipeline (default scenario sweep)

```bash
python -m src.pipeline
```

The `__main__` block in `pipeline.py` sweeps `train_sizes = [20, 30, 40, 50]` and
synthetic-to-real `ratios = [1, 2, 5, 8, 10]`, using a shared `PipelineCache` so the
test set, feature aggregation, and synthesizer fits are reused across ratios. Outputs
land in `output/scenarios/small/<train_size>_gen_<synth_train_size>/`.

### Programmatic use

```python
from pathlib import Path
from src.pipeline import TSTRPipeline
from src.utils.config.config import PipelineConfig, PipelineCache
from src.utils.helper_functions import build_default_synthesizers, build_default_classifiers

config = PipelineConfig(
    seed=42,
    cutoff_date="2017-01-31",
    train_size=1000,
    test_size=10000,
    churn_ratio=0.06,
    output_dir=Path("output/experiment"),
    save_format="parquet",
)

pipeline = TSTRPipeline(config)
artifacts = pipeline.run(
    synthesizers=build_default_synthesizers(),
    classifiers=build_default_classifiers(seed=config.seed),
    show_plots=False,
    save_outputs=True,
    cache=PipelineCache(),
)
print(artifacts["quality_bundle"].summary)
```

### Step-by-step (notebook-style) workflow

```python
pipeline = TSTRPipeline(config)
pipeline.load_data()
pipeline.validate_data()
pipeline.clean_data()
pipeline.build_user_datasets()
pipeline.prepare_synth_data()
pipeline.generate_synthetic_datasets()
pipeline.evaluate_synthetic_quality()
pipeline.evaluate_classifiers()
pipeline.visualize_results(show=False, save=True)
pipeline.save_outputs()
```

### Compare scenarios (after a sweep)

`compare.py` reads `<train_size>_gen_<synth_train_size>` output folders and produces
ratio-comparison bar charts:

```bash
python -m src.compare \
  --input-dir output/scenarios/small \
  --output-dir output/scenarios/small/comparison \
  --metrics f1 pr_auc balanced_accuracy \
  --train-sizes 20 30 40 50 \
  --ratios 1 2 5 8 10
```

Key CLI options: `--models`, `--synthesizers`, `--baseline-mode {line,bar,none}`,
`--churn-baseline-mode {bar,line,both,none}`, `--reference-churn-rate 0.06`,
`--show-labels`, `--skip-churn-rate`.

## Configuration

All settings live in the `PipelineConfig` dataclass
(`src/utils/config/config.py`):

| Field | Default | Description |
| --- | --- | --- |
| `seed` | `42` | RNG seed for splits, synthesizers, and classifiers |
| `cutoff_date` | `"2017-01-31"` | Latest transaction date used (temporal cutoff) |
| `ref_expire_date` | `"2015-01-01"` | Replacement value for corrupted expire dates |
| `total_secs_clip_quantile` | `0.995` | Quantile used to clip the `total_secs` tail |
| `train_size` | `10_000` | Number of training users sampled |
| `test_size` | `10_000` | Number of test users sampled |
| `churn_ratio` | `0.06` | Target churn prevalence for both splits |
| `table_name` | `"kkbox_users"` | SDV table name |
| `target_col` | `"is_churn"` | Binary label column |
| `output_dir` | `Path("output")` | Where artifacts are written |
| `save_format` | `"parquet"` | `"parquet"` (CSV fallback) or `"csv"` |
| `synth_sample_size` | `10_000` | Default number of synthetic rows per synthesizer |
| `verbose` | `True` | Log classification reports and progress |

Synthesizers are declared with `SynthesizerSpec`:

```python
SynthesizerSpec(
    name="tvae_balanced",
    synthesizer_cls=TVAESynthesizer,
    kwargs={"epochs": 300, "batch_size": 1000},
    per_class=True,                      # fit one synthesizer per churn label
    # target_class_ratios={0: 0.5, 1: 0.5},  # optional rebalancing
    num_rows=20000,
)
```

## Output artifacts

Each run writes to `output_dir`:

- `kkbox_users_metadata.json` — SDV metadata
- `kkbox_users_real_train.{parquet,csv}` — real training table
- `kkbox_users_synthetic_<name>.{parquet,csv}` — one file per synthesizer
- `synthetic_quality_summary.csv` — overall + property quality scores, churn rate
- `synthetic_quality_column_shapes.csv`, `synthetic_quality_column_pair_trends.csv`
- `tstr_benchmark_results.csv` — per-dataset / per-model metrics
- `tstr_benchmark_comparison.csv` — pivoted comparison
- `classifier_metrics/`, `quality_reports/`, `feature_distributions/` — plots
