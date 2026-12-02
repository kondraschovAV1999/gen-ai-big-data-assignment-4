from pathlib import Path
from typing import Sequence, Mapping, Any

import pandas as pd
from matplotlib import pyplot as plt
from sdv.metadata import Metadata
from sdv.single_table import CopulaGANSynthesizer, CTGANSynthesizer, TVAESynthesizer, GaussianCopulaSynthesizer
from sklearn.pipeline import Pipeline

from src.utils.SynthesisEngine import SynthesisEngine
from src.utils.config.config import PipelineConfig, DEFAULT_DATE_COLS, DEFAULT_RAW_NUM_COLS, DEFAULT_RAW_CAT_COLS, \
    logger, SynthesizerSpec, QualityEvaluationBundle
from src.utils.data.DataManager import KKBoxDataManager
from src.utils.evaluation.QualityEvaluator import SyntheticQualityEvaluator
from src.utils.evaluation.TSTREvaluator import TSTRBenchmarkEvaluator
from src.utils.helper_functions import save_dataframe_safe, build_default_synthesizers, build_default_classifiers
from src.utils.visualization import ResultVisualizer


class TSTRPipeline:
    """
    End-to-end orchestrator for KKBox synthetic data generation and TSTR evaluation.

    Can be executed step-by-step (interactive notebook workflow) or in one call
    via `pipeline.run(synthesizers=..., classifiers=...)`.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.data_manager = KKBoxDataManager(self.config)
        self.synthesis_engine = SynthesisEngine(self.config)
        self.quality_evaluator = SyntheticQualityEvaluator(self.config)
        self.tstr_evaluator = TSTRBenchmarkEvaluator(self.config)
        self.visualizer = ResultVisualizer()

        # Stateful artifacts populated as each step runs
        self.train_transactions_: pd.DataFrame | None = None
        self.test_transactions_: pd.DataFrame | None = None
        self.y_train_raw_: pd.DataFrame | None = None
        self.y_test_raw_: pd.DataFrame | None = None
        self.labels_: pd.DataFrame | None = None

        self.validation_reports_: dict[str, dict[str, pd.DataFrame]] = {}
        self.X_train_: pd.DataFrame | None = None
        self.y_train_: pd.Series | None = None
        self.X_test_: pd.DataFrame | None = None
        self.y_test_: pd.Series | None = None

        self.fit_df_: pd.DataFrame | None = None
        self.fit_data_: dict[str, pd.DataFrame] | None = None
        self.metadata_: Metadata | None = None

        self.synthetic_datasets_: dict[str, dict[str, pd.DataFrame]] = {}
        self.quality_bundle_: QualityEvaluationBundle | None = None
        self.benchmark_results_: pd.DataFrame | None = None
        self.benchmark_comparison_: pd.DataFrame | None = None

    # Step 1: Load data
    def load_data(self) -> 'TSTRPipeline':
        (
            self.train_transactions_,
            self.test_transactions_,
            self.y_train_raw_,
            self.y_test_raw_,
            self.labels_,
        ) = self.data_manager.load_raw_splits()
        return self

    # Step 2: Validate data
    def validate_data(
            self,
            date_cols: Sequence[str] = DEFAULT_DATE_COLS,
            num_cols: Sequence[str] = DEFAULT_RAW_NUM_COLS,
            cat_cols: Sequence[str] = DEFAULT_RAW_CAT_COLS,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        if self.train_transactions_ is None or self.test_transactions_ is None:
            raise RuntimeError("Call load_data() before validate_data().")

        self.validation_reports_["train_raw"] = self.data_manager.validate_dataframe(
            self.train_transactions_,
            date_cols=date_cols,
            num_cols=num_cols,
            cat_cols=cat_cols,
            label="Train Transactions (Raw)",
            verbose=self.config.verbose,
        )
        self.validation_reports_["test_raw"] = self.data_manager.validate_dataframe(
            self.test_transactions_,
            date_cols=date_cols,
            num_cols=num_cols,
            cat_cols=cat_cols,
            label="Test Transactions (Raw)",
            verbose=self.config.verbose,
        )
        return self.validation_reports_

    # Step 3: Clean data
    def clean_data(self) -> 'TSTRPipeline':
        if (
                self.train_transactions_ is None
                or self.test_transactions_ is None
                or self.y_train_raw_ is None
                or self.y_test_raw_ is None
        ):
            raise RuntimeError("Call load_data() before clean_data().")

        self.train_transactions_ = self.data_manager.clean_transactions(
            self.train_transactions_, self.y_train_raw_, fit_thresholds=True
        )
        self.test_transactions_ = self.data_manager.clean_transactions(
            self.test_transactions_, self.y_test_raw_, fit_thresholds=False
        )
        return self

    # Step 4: Get user-level X, y
    def build_user_datasets(self) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        if (
                self.train_transactions_ is None
                or self.test_transactions_ is None
                or self.labels_ is None
        ):
            raise RuntimeError("Call load_data() and clean_data() first.")

        labels_series = self.labels_.set_index("msno")[self.config.target_col]
        self.X_train_, self.y_train_ = self.data_manager.make_user_level_dataset(
            self.train_transactions_, labels_series
        )
        self.X_test_, self.y_test_ = self.data_manager.make_user_level_dataset(
            self.test_transactions_, labels_series
        )

        # Leakage and schema assertions
        overlap = self.X_train_.index.intersection(self.X_test_.index)
        assert len(overlap) == 0, f"Train/test user leakage: {len(overlap)} users"
        assert list(self.X_train_.columns) == list(self.X_test_.columns)
        assert set(self.y_train_.unique()).issubset({0, 1})
        assert set(self.y_test_.unique()).issubset({0, 1})

        logger.info(
            "User-level datasets built: X_train=%s (churn=%.4f), X_test=%s (churn=%.4f)",
            self.X_train_.shape,
            self.y_train_.mean(),
            self.X_test_.shape,
            self.y_test_.mean(),
        )
        return self.X_train_, self.y_train_, self.X_test_, self.y_test_

    # Step 5: Prepare data & metadata for synthetic training/generation
    def prepare_synth_data(self) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], Metadata]:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Call build_user_datasets() before prepare_synth_data().")

        self.fit_df_, self.fit_data_, self.metadata_ = (
            self.data_manager.prepare_sdv_inputs(self.X_train_, self.y_train_)
        )
        return self.fit_df_, self.fit_data_, self.metadata_

    # Step 6 / 7: Generate synthetic data from user-provided synthesizer specs
    def generate_synthetic_datasets(
            self,
            synthesizers: Sequence[SynthesizerSpec] | None = None,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        if self.fit_df_ is None or self.metadata_ is None:
            raise RuntimeError("Call prepare_synth_data() before generating synthetic data.")

        specs = list(synthesizers) if synthesizers is not None else build_default_synthesizers()
        self.synthetic_datasets_ = self.synthesis_engine.generate_all(
            specs, self.fit_df_, self.metadata_
        )
        return self.synthetic_datasets_

    # Step 6 / 9: Evaluate synthetic data quality (SDV + sdmetrics QualityReport)
    def evaluate_synthetic_quality(self) -> QualityEvaluationBundle:
        if self.fit_data_ is None or self.metadata_ is None or not self.synthetic_datasets_:
            raise RuntimeError("Generate synthetic datasets before evaluating quality.")

        self.quality_bundle_ = self.quality_evaluator.evaluate_all(
            self.fit_data_, self.synthetic_datasets_, self.metadata_
        )
        return self.quality_bundle_

    # Step 8: Compare user-provided sklearn Pipeline classifiers
    def evaluate_classifiers(
            self,
            classifiers: Mapping[str, Pipeline] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if (
                self.fit_df_ is None
                or self.X_test_ is None
                or self.y_test_ is None
                or not self.synthetic_datasets_
        ):
            raise RuntimeError("Prepare data and generate synthetic datasets first.")

        clf_map = (
            classifiers
            if classifiers is not None
            else build_default_classifiers(self.config.seed)
        )
        self.benchmark_results_, self.benchmark_comparison_ = (
            self.tstr_evaluator.evaluate_all(
                self.fit_df_,
                self.synthetic_datasets_,
                self.X_test_,
                self.y_test_,
                clf_map,
            )
        )
        return self.benchmark_results_, self.benchmark_comparison_

    # Step 10a: Visualize results
    def visualize_results(
            self,
            distribution_features: Sequence[str] | None = None,
            show: bool = True,
            save: bool = True,
    ) -> dict[str, plt.Figure]:
        """Generate classifier, quality, and feature distribution figures."""
        figures: dict[str, plt.Figure] = {}
        out = self.config.output_dir

        if self.benchmark_results_ is not None:
            figures["classifier_metrics"] = self.visualizer.plot_classifier_metrics(
                self.benchmark_results_,
                save_path=(out / "tstr_classifier_metrics.png") if save else None,
                show=show,
            )

        if self.quality_bundle_ is not None:
            figures["quality_scores"] = self.visualizer.plot_quality_scores(
                self.quality_bundle_,
                save_path=(out / "synthetic_quality_scores.png") if save else None,
                show=show,
            )

        if self.fit_df_ is not None and self.synthetic_datasets_:
            figures["feature_distributions"] = self.visualizer.plot_feature_distributions(
                self.fit_df_,
                self.synthetic_datasets_,
                table_name=self.config.table_name,
                features=distribution_features,
                save_path=(out / "feature_distributions.png") if save else None,
                show=show,
            )

        return figures

    # Step 10b: Save synthetic datasets, quality reports, and TSTR tables
    def save_outputs(self) -> dict[str, Path]:
        """Persist synthetic datasets, quality summaries, and benchmark results."""
        saved: dict[str, Path] = {}
        out = self.config.output_dir
        table_name = self.config.table_name

        for name, synth_data in self.synthetic_datasets_.items():
            path = save_dataframe_safe(
                synth_data[table_name],
                out / f"{table_name}_synthetic_{name}",
                preferred_format=self.config.save_format,
            )
            saved[f"synthetic_{name}"] = path

        if self.quality_bundle_ is not None:
            q_summary_path = out / "synthetic_quality_summary.csv"
            self.quality_bundle_.summary.to_csv(q_summary_path, index=False)
            saved["quality_summary"] = q_summary_path

            q_shapes_path = out / "synthetic_quality_column_shapes.csv"
            self.quality_bundle_.column_shapes.to_csv(q_shapes_path, index=False)
            saved["quality_column_shapes"] = q_shapes_path

            q_pairs_path = out / "synthetic_quality_column_pair_trends.csv"
            self.quality_bundle_.column_pair_trends.to_csv(q_pairs_path, index=False)
            saved["quality_column_pair_trends"] = q_pairs_path

            # Save sdmetrics QualityReport objects if supported
            for name, report in self.quality_bundle_.sdmetrics_reports.items():
                report_path = out / f"quality_report_{name}.pkl"
                try:
                    report.save(str(report_path))
                    saved[f"quality_report_{name}"] = report_path
                except Exception as exc:
                    logger.warning("Could not serialize QualityReport '%s': %s", name, exc)

        if self.benchmark_results_ is not None:
            res_path = out / "tstr_benchmark_results.csv"
            self.benchmark_results_.to_csv(res_path, index=False)
            saved["benchmark_results"] = res_path

        if self.benchmark_comparison_ is not None:
            comp_path = out / "tstr_benchmark_comparison.csv"
            self.benchmark_comparison_.to_csv(comp_path)
            saved["benchmark_comparison"] = comp_path

        logger.info("Saved %d output artifacts to '%s'.", len(saved), out.resolve())
        return saved

    def run(
            self,
            synthesizers: Sequence[SynthesizerSpec] | None = None,
            classifiers: Mapping[str, Pipeline] | None = None,
            distribution_features: Sequence[str] | None = None,
            show_plots: bool = True,
            save_outputs: bool = True,
    ) -> dict[str, Any]:
        """Execute the complete 10-step pipeline end to end."""
        self.load_data()
        self.validate_data()
        self.clean_data()
        self.build_user_datasets()
        self.prepare_synth_data()
        self.generate_synthetic_datasets(synthesizers=synthesizers)
        self.evaluate_synthetic_quality()
        self.evaluate_classifiers(classifiers=classifiers)
        figures = self.visualize_results(
            distribution_features=distribution_features,
            show=show_plots,
            save=save_outputs,
        )
        saved_paths = self.save_outputs() if save_outputs else {}

        return {
            "quality_bundle": self.quality_bundle_,
            "benchmark_results": self.benchmark_results_,
            "benchmark_comparison": self.benchmark_comparison_,
            "figures": figures,
            "saved_paths": saved_paths,
        }


if __name__ == "__main__":
    config = PipelineConfig(
        seed=42,
        cutoff_date="2017-01-31",
        train_size=10_000,
        test_size=10_000,
        churn_ratio=0.06,
        output_dir=Path("output/kkbox_experiment_1"),
        save_format="parquet",  # Automatically falls back to CSV if pyarrow errors
    )

    # Pass any set of SDV synthesizers (joint or per-class)
    custom_synthesizers = [
        SynthesizerSpec(
            name="gaussian_copula",
            synthesizer_cls=GaussianCopulaSynthesizer,
            kwargs={"default_distribution": "truncnorm"},
            per_class=False,
        ),
        SynthesizerSpec(
            name="tvae",
            synthesizer_cls=TVAESynthesizer,
            kwargs={"epochs": 500, "batch_size": 1500, "verbose": True},
            per_class=False,
        ),
        SynthesizerSpec(
            name="tvae_balanced",
            synthesizer_cls=TVAESynthesizer,
            kwargs={"epochs": 300, "batch_size": 1000, "verbose": True},
            per_class=True,
            # Optional: set target_class_ratios={0: 0.5, 1: 0.5} to rebalance churn
        ),
        SynthesizerSpec(
            name="CTGAN",
            synthesizer_cls=CTGANSynthesizer,
            kwargs={"epochs": 300, "batch_size": 1000, "verbose": True},
        ),
        SynthesizerSpec(
            name="CopulaGAN",
            synthesizer_cls=CopulaGANSynthesizer,
            kwargs={"epochs": 300, "batch_size": 1000, "verbose": True, "default_distribution": "truncnorm"},
        )
    ]

    # Pass any dict of sklearn Pipelines
    custom_classifiers = build_default_classifiers(seed=config.seed)

    pipeline = TSTRPipeline(config)
    artifacts = pipeline.run(
        synthesizers=custom_synthesizers,
        classifiers=custom_classifiers,
        show_plots=False,
        save_outputs=True,
    )

    print("\n=== Synthetic Data Quality Summary ===")
    print(artifacts["quality_bundle"].summary.round(4).to_string(index=False))

    print("\n=== TSTR Classifier Benchmark ===")
    print(
        artifacts["benchmark_results"][
            [
                "training_data",
                "model",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
                "status",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
