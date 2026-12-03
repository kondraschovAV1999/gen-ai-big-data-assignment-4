import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sdmetrics.reports import QualityReport

DEFAULT_DATE_COLS: tuple[str, ...] = (
    "transaction_date",
    "membership_expire_date",
    "registration_init_time",
)
DEFAULT_RAW_NUM_COLS: tuple[str, ...] = (
    "plan_list_price",
    "actual_amount_paid",
    "payment_plan_days",
    "num_25",
    "num_50",
    "num_75",
    "num_985",
    "num_100",
    "num_unq",
    "total_secs",
)
DEFAULT_RAW_CAT_COLS: tuple[str, ...] = ("city", "registered_via", "is_cancel")

METRIC_LABELS: dict[str, str] = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
    "balanced_accuracy": "Balanced Accuracy",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}

USER_FEATURES = ("registration_duration",)

AGG_FEATURES = (
    "total_transactions",
    "cancel_count",
    "cancel_rate",
    "total_songs",
    "days_since_last_tx",
    "days_until_expire",
    "avg_membership_duration",
    "total_amount_paid",
    "avg_amount_paid",
    # "total_discount",
    "unique_plans",
    "avg_total_sec",
    "std_total_sec",
    "active_tx_days_ratio",
    "avg_unique_songs",
    "song_completion_ratio",
    "song_skip_ratio",
)

FEATURES = USER_FEATURES + AGG_FEATURES

ROOT = Path("E:\Learning\Towson University\AIT 790 Research Methodology\Project2")
RAW_DIR = ROOT / "data" / "raw"

TRANSACTIONS_PATH = (RAW_DIR / "transactions.csv").as_posix()
TRAIN_PATH = (RAW_DIR / "train.csv").as_posix()
USER_LOGS_PATH = (RAW_DIR / "user_logs.csv").as_posix()
MEMBERS_PATH = (RAW_DIR / "members_v3.csv").as_posix()

DEFAULT_CHURN_RATIO = 0.06



# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logger = logging.getLogger("synth_pipeline")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

@dataclass
class PipelineConfig:
    """Central configuration for the KKBox synthetic data and TSTR pipeline."""

    seed: int = 42
    cutoff_date: str = "2017-01-31"
    ref_expire_date: str = "2015-01-01"
    total_secs_clip_quantile: float = 0.995
    train_size: int = 10_000
    test_size: int = 10_000
    churn_ratio: float = 0.06
    sample_size: int | None = None  # None uses all loaded training users
    table_name: str = "kkbox_users"
    target_col: str = "is_churn"
    output_dir: Path | str = Path("output")
    save_format: str = "parquet"  # "parquet" (auto-falls back to csv) or "csv"
    verbose: bool = True
    synth_sample_size: int = 10_000

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

@dataclass
class PipelineCache:
    """
    In-memory cache passed to `TSTRPipeline.run(..., cache=cache)` across scenarios.

    Caches three expensive layers automatically:
      1. Raw test transactions + labels (shared across all train_sizes).
      2. Cleaned & aggregated X/y + SDV metadata (shared across all ratios per train_size).
      3. Fitted SDV synthesizers (shared across all ratios; only `.sample(num_rows)` reruns).
    """

    raw_test_splits: dict[tuple[Any, ...], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = field(
        default_factory=dict
    )
    prepared_splits: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    fitted_synthesizers: dict[tuple[Any, ...], Any] = field(default_factory=dict)

    def clear(self) -> None:
        """Free all cached DataFrames and fitted synthesizers."""
        self.raw_test_splits.clear()
        self.prepared_splits.clear()
        self.fitted_synthesizers.clear()

@dataclass
class SynthesizerSpec:
    """
    Specification for a synthetic data generator.

    Attributes:
        name: Unique identifier for this synthesizer run (e.g., "tvae_balanced").
        synthesizer_cls: SDV single-table synthesizer class (e.g., TVAESynthesizer).
        kwargs: Keyword arguments passed to `synthesizer_cls(metadata, **kwargs)`.
        per_class: If True, splits the training data by target label, fits a
            separate synthesizer per class, and recombines the generated rows.
        target_class_ratios: Optional mapping `{label: proportion}` used only
            when `per_class=True` (e.g., `{0: 0.5, 1: 0.5}`). If None, preserves
            the original training class proportions.
        num_rows: Number of synthetic rows to generate. Defaults to `len(fit_df)`.
    """

    name: str
    synthesizer_cls: type
    kwargs: dict[str, Any] = field(default_factory=dict)
    per_class: bool = False
    target_class_ratios: dict[int, float] | None = None
    num_rows: int | None = None

@dataclass
class QualityEvaluationBundle:
    """Stores quality evaluation artifacts across all synthesizers."""

    summary: pd.DataFrame
    column_shapes: pd.DataFrame
    column_pair_trends: pd.DataFrame
    sdv_reports: dict[str, Any] = field(default_factory=dict)
    sdmetrics_reports: dict[str, QualityReport] = field(default_factory=dict)
