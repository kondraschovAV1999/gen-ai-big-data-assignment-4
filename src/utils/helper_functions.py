from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sdv.single_table import TVAESynthesizer, GaussianCopulaSynthesizer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.utils.config.config import SynthesizerSpec, logger


def build_default_synthesizers() -> list[SynthesizerSpec]:
    """Return the default synthesizer suite from the reference notebook."""
    return [
        SynthesizerSpec(
            name="gaussian_copula",
            synthesizer_cls=GaussianCopulaSynthesizer,
            kwargs={"default_distribution": "truncnorm"},
            per_class=False,
        ),
        SynthesizerSpec(
            name="tvae",
            synthesizer_cls=TVAESynthesizer,
            kwargs={"epochs": 100, "batch_size": 1500, "verbose": True},
            per_class=False,
        ),
        SynthesizerSpec(
            name="tvae_balanced",
            synthesizer_cls=TVAESynthesizer,
            kwargs={"epochs": 300, "batch_size": 1000, "verbose": True},
            per_class=True,
        ),
    ]


def build_default_classifiers(seed: int = 42) -> dict[str, Pipeline]:
    """Return default sklearn Pipelines matching the reference notebook."""
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=10_000, random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=seed,
                        n_jobs=-1,
                        class_weight=None,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", GradientBoostingClassifier(random_state=seed)),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    XGBClassifier(
                        random_state=seed,
                        eval_metric="logloss",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    LGBMClassifier(
                        random_state=seed,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

def save_dataframe_safe(
    df: pd.DataFrame,
    base_path: Path,
    preferred_format: str = "parquet",
) -> Path:
    """
    Save a DataFrame safely, working around the pandas/pyarrow ArrowKeyError bug.

    If `preferred_format == "parquet"`, tries pyarrow, then fastparquet, and
    automatically falls back to CSV with a clear warning if both fail.
    """
    if preferred_format == "parquet":
        parquet_path = base_path.with_suffix(".parquet")
        for engine in ("pyarrow", "fastparquet"):
            try:
                df.to_parquet(parquet_path, index=False, engine=engine)
                logger.info("Saved %s (engine=%s)", parquet_path, engine)
                return parquet_path
            except Exception as exc:
                logger.warning(
                    "Parquet write with engine='%s' failed (%s: %s).",
                    engine,
                    type(exc).__name__,
                    exc,
                )
        logger.warning(
            "Falling back to CSV for %s. To fix Parquet permanently, upgrade "
            "pandas & pyarrow (`pip install -U pandas pyarrow`) or install fastparquet.",
            base_path.name,
        )

    csv_path = base_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    logger.info("Saved %s", csv_path)
    return csv_path