import time
from typing import Sequence, Mapping, Any

import numpy as np
import pandas as pd
from sklearn import clone
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, balanced_accuracy_score, \
    roc_auc_score, average_precision_score, classification_report
from sklearn.pipeline import Pipeline

from src.utils.config.config import PipelineConfig, FEATURES, logger, METRIC_LABELS


class TSTRBenchmarkEvaluator:
    """Trains sklearn Pipelines on original and synthetic data and evaluates on real test."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    @staticmethod
    def split_sdv_table(
        synthetic_data: dict[str, pd.DataFrame],
        table_name: str,
        feature_columns: Sequence[str],
        target_col: str = "is_churn",
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Extract aligned user-level features and binary target from an SDV table."""
        df = synthetic_data[table_name].copy()
        y = pd.to_numeric(df.pop(target_col), errors="coerce")
        valid = y.notna() & y.isin([0, 1])

        X = df.loc[valid].reindex(columns=list(feature_columns))
        X = X.apply(pd.to_numeric, errors="coerce")
        y = y.loc[valid].astype(int)

        if X.empty:
            raise ValueError("SDV produced no rows with a valid binary churn label.")
        return X.reset_index(drop=True), y.reset_index(drop=True)

    def evaluate_training_source(
        self,
        dataset_name: str,
        X_train_source: pd.DataFrame,
        y_train_source: pd.Series,
        X_test_data: pd.DataFrame,
        y_test_data: pd.Series,
        classifiers: Mapping[str, Pipeline],
    ) -> pd.DataFrame:
        """Train fresh clones of every Pipeline on one source and evaluate on X_test."""
        X_tr = X_train_source.reindex(columns=list(FEATURES))
        X_te = X_test_data.reindex(columns=list(FEATURES))
        rows: list[dict[str, Any]] = []

        # Guard against single-class collapse (e.g., standard TVAE on rare churn)
        if y_train_source.nunique(dropna=True) < 2:
            logger.warning(
                "Skipping classifiers for '%s': only %d unique class(es) in target (%s).",
                dataset_name,
                y_train_source.nunique(dropna=True),
                y_train_source.value_counts(dropna=False).to_dict(),
            )
            for model_name in classifiers:
                rows.append(
                    {
                        "training_data": dataset_name,
                        "model": model_name,
                        "train_rows": len(X_tr),
                        "test_rows": len(X_te),
                        "precision": np.nan,
                        "recall": np.nan,
                        "f1": np.nan,
                        "accuracy": np.nan,
                        "balanced_accuracy": np.nan,
                        "roc_auc": np.nan,
                        "pr_auc": np.nan,
                        "train_seconds": np.nan,
                        "predict_seconds": np.nan,
                        "status": "skipped_single_class",
                    }
                )
            return pd.DataFrame(rows)

        for model_name, base_pipeline in classifiers.items():
            model = clone(base_pipeline)

            t0 = time.perf_counter()
            model.fit(X_tr, y_train_source)
            train_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            y_pred = model.predict(X_te)
            predict_seconds = time.perf_counter() - t0

            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_te)[:, 1]
            elif hasattr(model, "decision_function"):
                y_score = model.decision_function(X_te)
            else:
                y_score = y_pred.astype(float)

            rows.append(
                {
                    "training_data": dataset_name,
                    "model": model_name,
                    "train_rows": len(X_tr),
                    "test_rows": len(X_te),
                    "precision": precision_score(y_test_data, y_pred, zero_division=0),
                    "recall": recall_score(y_test_data, y_pred, zero_division=0),
                    "f1": f1_score(y_test_data, y_pred, zero_division=0),
                    "accuracy": accuracy_score(y_test_data, y_pred),
                    "balanced_accuracy": balanced_accuracy_score(y_test_data, y_pred),
                    "roc_auc": roc_auc_score(y_test_data, y_score),
                    "pr_auc": average_precision_score(y_test_data, y_score),
                    "train_seconds": train_seconds,
                    "predict_seconds": predict_seconds,
                    "status": "ok",
                }
            )

            if self.config.verbose:
                print(f"\n[{dataset_name}] {model_name}")
                print(
                    classification_report(
                        y_test_data,
                        y_pred,
                        labels=[0, 1],
                        target_names=["no_churn", "churn"],
                        zero_division=0,
                    )
                )

        return pd.DataFrame(rows)

    def evaluate_all(
        self,
        fit_df: pd.DataFrame,
        synthetic_datasets: Mapping[str, dict[str, pd.DataFrame]],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        classifiers: Mapping[str, Pipeline],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Benchmark all classifiers on original training data and each synthetic dataset.

        Returns:
            (results_df, pivoted_comparison_df)
        """
        X_orig = fit_df.drop(columns=self.config.target_col).reindex(
            columns=list(FEATURES)
        )
        y_orig = pd.to_numeric(
            fit_df[self.config.target_col], errors="raise"
        ).astype(int)

        X_test_eval = X_test.reindex(columns=list(FEATURES)).copy()
        y_test_eval = y_test.copy()

        frames: list[pd.DataFrame] = [
            self.evaluate_training_source(
                "original", X_orig, y_orig, X_test_eval, y_test_eval, classifiers
            )
        ]

        for name, synth_data in synthetic_datasets.items():
            X_s, y_s = self.split_sdv_table(
                synth_data, self.config.table_name, FEATURES, self.config.target_col
            )
            frames.append(
                self.evaluate_training_source(
                    name, X_s, y_s, X_test_eval, y_test_eval, classifiers
                )
            )

        results = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["model", "training_data"])
            .reset_index(drop=True)
        )

        comparison = results.pivot(
            index="model",
            columns="training_data",
            values=list(METRIC_LABELS.keys()),
        )
        return results, comparison