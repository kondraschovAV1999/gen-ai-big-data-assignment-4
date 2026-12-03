from pathlib import Path
from typing import Sequence, Mapping, Any

import pandas as pd
from matplotlib import pyplot as plt
from sdv.metadata import Metadata
from sdv.single_table import CopulaGANSynthesizer, CTGANSynthesizer, TVAESynthesizer, GaussianCopulaSynthesizer
from sklearn.pipeline import Pipeline

from src.utils.SynthesisEngine import SynthesisEngine
from src.utils.config.config import PipelineConfig, DEFAULT_DATE_COLS, DEFAULT_RAW_NUM_COLS, DEFAULT_RAW_CAT_COLS, \
    logger, SynthesizerSpec, QualityEvaluationBundle, PipelineCache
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
        self.synthesizer_specs_: list[SynthesizerSpec] = []
        self.fitted_synthesizers_: dict[str, Any] = {}
        self.synthetic_datasets_: dict[str, dict[str, pd.DataFrame]] = {}
        self.quality_bundle_: QualityEvaluationBundle | None = None
        self.benchmark_results_: pd.DataFrame | None = None
        self.benchmark_comparison_: pd.DataFrame | None = None

    def set_output_dir(self, output_dir: Path | str) -> 'TSTRPipeline':
        """Redirect output_dir between scenario ratios without reloading data."""
        self.config.output_dir = Path(output_dir)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        if self.metadata_ is not None:
            meta_path = self.config.output_dir / f"{self.config.table_name}_metadata.json"
            self.metadata_.save_to_json(str(meta_path), mode="overwrite")
        return self

        # Step 1: Load data

    def load_data(
            self,
            cached_test_ids: pd.DataFrame | None = None,
            cached_test_tx: pd.DataFrame | None = None,
            cached_labels: pd.DataFrame | None = None,
    ) -> 'TSTRPipeline':
        (
            self.train_transactions_,
            self.test_transactions_,
            self.y_train_raw_,
            self.y_test_raw_,
            self.labels_,
        ) = self.data_manager.load_raw_splits(
            cached_test_ids=cached_test_ids,
            cached_test_tx=cached_test_tx,
            cached_labels=cached_labels,
        )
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
            plot_type: str = "auto",
            bins: int = 30,
            show: bool = True,
            save: bool = True,
            output_dir: Path | str | None = None,
    ) -> dict[str, dict[str, plt.Figure]]:
        """Generate classifier, quality, and feature distribution figures into subfolders."""
        figures: dict[str, dict[str, plt.Figure]] = {}
        target_dir = (
            Path(output_dir) if output_dir is not None else self.config.output_dir
        ) if save else None

        if self.benchmark_results_ is not None:
            figures["classifier_metrics"] = self.visualizer.plot_classifier_metrics(
                self.benchmark_results_,
                save_dir=target_dir,
                show=show,
            )

        if self.quality_bundle_ is not None:
            figures["quality_reports"] = self.visualizer.plot_quality_scores(
                self.quality_bundle_,
                save_dir=target_dir,
                show=show,
            )

        if self.fit_df_ is not None and self.synthetic_datasets_:
            figures["feature_distributions"] = self.visualizer.plot_feature_distributions(
                self.fit_df_,
                self.synthetic_datasets_,
                table_name=self.config.table_name,
                features=distribution_features,
                save_dir=target_dir,
                plot_type=plot_type,
                bins=bins,
                show=show,
            )

        return figures

    # Step 10b: Save synthetic datasets, quality reports, and TSTR tables
    def save_outputs(self) -> dict[str, Path]:
        """Persist synthetic datasets, quality summaries, and benchmark results."""
        saved: dict[str, Path] = {}
        out = self.config.output_dir
        table_name = self.config.table_name

        if self.fit_df_ is not None:
            real_path = save_dataframe_safe(
                self.fit_df_,
                out / f"{table_name}_real_train",
                preferred_format=self.config.save_format,
            )
            saved["real_train"] = real_path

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
            show_plots: bool = False,
            save_outputs: bool = True,
            cache: PipelineCache | None = None,
    ) -> dict[str, Any]:
        """
        Execute the full end-to-end 10-step pipeline.

        Pass a shared `PipelineCache()` instance across scenario loops to avoid
        reloading the test set, re-cleaning/aggregating data, and refitting
        synthesizers when only `num_rows` (ratio) or `train_size` changes.
        """
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        test_key = (
            self.config.test_size,
            self.config.seed,
            self.config.churn_ratio,
            self.config.cutoff_date,
        )
        prep_key = (
            self.config.train_size,
            self.config.test_size,
            self.config.seed,
            self.config.churn_ratio,
            self.config.cutoff_date,
            self.config.synth_sample_size,
            self.config.ref_expire_date,
            self.config.total_secs_clip_quantile,
            self.config.table_name,
            self.config.target_col,
        )

        # Steps 1–5: Load, validate, clean, aggregate, and prepare SDV metadata
        if cache is not None and prep_key in cache.prepared_splits:
            logger.info(
                "Cache hit for prepared splits (train_size=%d, test_size=%d) — "
                "skipping load, validation, cleaning, and feature aggregation.",
                self.config.train_size,
                self.config.test_size,
            )
            cached_prep = cache.prepared_splits[prep_key]
            self.X_train_ = cached_prep["X_train"]
            self.y_train_ = cached_prep["y_train"]
            self.X_test_ = cached_prep["X_test"]
            self.y_test_ = cached_prep["y_test"]
            self.fit_df_ = cached_prep["fit_df"].copy()
            self.fit_data_ = {self.config.table_name: self.fit_df_}
            self.metadata_ = cached_prep["metadata"]
            self.data_manager.total_secs_cap_ = cached_prep["total_secs_cap"]

            meta_path = self.config.output_dir / f"{self.config.table_name}_metadata.json"
            self.metadata_.save_to_json(str(meta_path), mode="overwrite")
        else:
            cached_test_ids = cached_test_tx = cached_labels = None
            if cache is not None and test_key in cache.raw_test_splits:
                cached_test_ids, cached_test_tx, cached_labels = cache.raw_test_splits[test_key]

            self.load_data(
                cached_test_ids=cached_test_ids,
                cached_test_tx=cached_test_tx,
                cached_labels=cached_labels,
            )

            if cache is not None and test_key not in cache.raw_test_splits:
                cache.raw_test_splits[test_key] = (
                    self.data_manager.last_test_ids_.copy(),
                    self.test_transactions_.copy(),
                    self.labels_.copy(),
                )

            self.validate_data()
            self.clean_data()
            self.build_user_datasets()
            self.prepare_synth_data()

            if cache is not None:
                cache.prepared_splits[prep_key] = {
                    "X_train": self.X_train_,
                    "y_train": self.y_train_,
                    "X_test": self.X_test_,
                    "y_test": self.y_test_,
                    "fit_df": self.fit_df_.copy(),
                    "metadata": self.metadata_,
                    "total_secs_cap": self.data_manager.total_secs_cap_,
                }

        # Steps 6–7: Fit (with cache reuse) and sample each synthesizer
        specs = list(synthesizers) if synthesizers is not None else build_default_synthesizers()
        self.synthesizer_specs_ = specs
        self.fitted_synthesizers_ = {}
        self.synthetic_datasets_ = {}

        for spec in specs:
            synth_key = (
                prep_key,
                spec.name,
                spec.synthesizer_cls.__qualname__,
                spec.per_class,
                _freeze_for_cache(spec.kwargs),
            )
            if cache is not None and synth_key in cache.fitted_synthesizers:
                logger.info(
                    "Cache hit for fitted synthesizer '%s' — sampling %s rows directly.",
                    spec.name,
                    spec.num_rows if spec.num_rows is not None else len(self.fit_df_),
                )
                fitted = cache.fitted_synthesizers[synth_key]
            else:
                fitted = self.synthesis_engine.fit_one(spec, self.fit_df_, self.metadata_)
                if cache is not None:
                    cache.fitted_synthesizers[synth_key] = fitted

            self.fitted_synthesizers_[spec.name] = fitted
            self.synthetic_datasets_[spec.name] = self.synthesis_engine.sample_one(
                spec, fitted, self.fit_df_
            )

        # Steps 8–10: Evaluate quality, benchmark classifiers, visualize, and save
        self.evaluate_synthetic_quality()
        self.evaluate_classifiers(classifiers=classifiers)
        figures = self.visualize_results(
            distribution_features=distribution_features,
            show=show_plots,
            save=save_outputs,
        )
        saved_paths = self.save_outputs() if save_outputs else {}

        return {
            "X_train": self.X_train_,
            "y_train": self.y_train_,
            "X_test": self.X_test_,
            "y_test": self.y_test_,
            "fit_df": self.fit_df_,
            "metadata": self.metadata_,
            "synthetic_datasets": self.synthetic_datasets_,
            "quality_bundle": self.quality_bundle_,
            "benchmark_results": self.benchmark_results_,
            "benchmark_comparison": self.benchmark_comparison_,
            "figures": figures,
            "saved_paths": saved_paths,
        }


def _freeze_for_cache(value: Any) -> Any:
    """Recursively convert kwargs (dicts, lists, sets) into hashable cache keys."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_for_cache(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_for_cache(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_for_cache(v) for v in value)
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


if __name__ == "__main__":
    train_sizes = [20, 30, 40, 50]
    test_size = 100_000
    ratios = [1, 2, 5, 8, 10]

    # Single shared cache across all train_sizes and ratios
    cache = PipelineCache()

    for train_size in train_sizes:
        for ratio in ratios:
            synth_train_size = train_size * ratio
            logger.info("Running train_size=%d with ratio=%d (%d synth rows).", train_size, ratio, synth_train_size)

            config = PipelineConfig(
                seed=42,
                cutoff_date="2017-01-31",
                train_size=train_size,
                test_size=test_size,
                churn_ratio=0.06,
                output_dir=Path(f"output/scenarios/small/{train_size}_gen_{synth_train_size}"),
                save_format="parquet",
            )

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

            custom_classifiers = build_default_classifiers(seed=config.seed)

            pipeline = TSTRPipeline(config)
            artifacts = pipeline.run(
                synthesizers=custom_synthesizers,
                classifiers=custom_classifiers,
                show_plots=False,
                save_outputs=True,
                cache=cache,
            )

            print("\n=== Synthetic Data Quality Summary ===")
            print(artifacts["quality_bundle"].summary.round(4).to_string(index=False))
