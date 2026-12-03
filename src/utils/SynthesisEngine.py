import time
import warnings
from typing import Sequence, Any, Mapping

import pandas as pd
from sdv.metadata import Metadata

from src.utils.config.config import PipelineConfig, SynthesizerSpec, logger


class SynthesisEngine:
    """Fits and samples arbitrary SDV synthesizers in joint or per-class mode."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def fit_one(
            self,
            spec: SynthesizerSpec,
            fit_df: pd.DataFrame,
            metadata: Metadata,
    ) -> Any:
        """Fit a single SynthesizerSpec without sampling yet (enables multi-ratio reuse)."""
        table_name = self.config.table_name
        target_col = self.config.target_col

        logger.info(
            "Fitting synthesizer '%s' (cls=%s, per_class=%s)...",
            spec.name,
            spec.synthesizer_cls.__name__,
            spec.per_class,
        )
        start = time.perf_counter()

        if not spec.per_class:
            synthesizer = spec.synthesizer_cls(metadata, **spec.kwargs)
            synthesizer.fit({table_name: fit_df})
            fitted: Any = synthesizer
        else:
            feature_cols = [c for c in fit_df.columns if c != target_col]
            classes = sorted(fit_df[target_col].dropna().unique().tolist())
            per_class_models: dict[int, Any] = {}

            for label in classes:
                class_data = fit_df.loc[
                    fit_df[target_col] == label, feature_cols
                ].reset_index(drop=True)

                class_metadata = Metadata.detect_from_dataframes(
                    data={table_name: class_data}
                )
                for col in feature_cols:
                    class_metadata.update_column(
                        column_name=col,
                        sdtype="numerical",
                        table_name=table_name,
                    )

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="We strongly recommend saving the metadata.*",
                    )
                    synthesizer = spec.synthesizer_cls(class_metadata, **spec.kwargs)
                    synthesizer.fit({table_name: class_data})
                    per_class_models[int(label)] = synthesizer

            fitted = per_class_models

        logger.info("Fitted '%s' in %.2fs.", spec.name, time.perf_counter() - start)
        return fitted

    def sample_one(
            self,
            spec: SynthesizerSpec,
            fitted: Any,
            fit_df: pd.DataFrame,
            num_rows: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Sample `num_rows` synthetic records from an already-fitted synthesizer."""
        n_rows = (
            num_rows
            if num_rows is not None
            else (spec.num_rows if spec.num_rows is not None else len(fit_df))
        )
        table_name = self.config.table_name
        target_col = self.config.target_col

        start = time.perf_counter()

        if not spec.per_class:
            synth_data = fitted.sample(num_rows=n_rows)
            if table_name not in synth_data:
                raise KeyError(
                    f"Expected table '{table_name}' in synthesizer output."
                )
            synth_df = synth_data[table_name].copy()
        else:
            classes = sorted(fitted.keys())
            if spec.target_class_ratios is not None:
                ratio_sum = sum(spec.target_class_ratios.values())
                if ratio_sum <= 0:
                    raise ValueError("target_class_ratios must sum to a positive value.")
                raw_counts = {
                    cls: int(round(n_rows * (spec.target_class_ratios.get(cls, 0.0) / ratio_sum)))
                    for cls in classes
                }
            else:
                orig_len = len(fit_df)
                raw_counts = {
                    cls: int(round(n_rows * (len(fit_df[fit_df[target_col] == cls]) / orig_len)))
                    for cls in classes
                }

            diff = n_rows - sum(raw_counts.values())
            if diff != 0 and classes:
                largest_cls = max(raw_counts, key=lambda c: raw_counts[c])
                raw_counts[largest_cls] = max(0, raw_counts[largest_cls] + diff)

            synthetic_parts: list[pd.DataFrame] = []
            for label in classes:
                n_samples = raw_counts.get(label, 0)
                if n_samples <= 0:
                    continue
                generated = fitted[label].sample(num_rows=n_samples)[table_name].copy()
                generated[target_col] = int(label)
                synthetic_parts.append(generated)

            synth_df = (
                pd.concat(synthetic_parts, ignore_index=True)
                .sample(frac=1.0, random_state=self.config.seed)
                .reset_index(drop=True)
            )

        elapsed = time.perf_counter() - start
        class_counts = synth_df[target_col].value_counts(dropna=False).to_dict()
        if synth_df[target_col].nunique(dropna=True) < 2:
            logger.warning(
                "Synthesizer '%s' collapsed to a single class! Value counts: %s. "
                "Downstream classifiers will be skipped for this dataset.",
                spec.name,
                class_counts,
            )
        else:
            logger.info(
                "Sampled '%s' (%d rows) in %.2fs | class_counts=%s",
                spec.name,
                len(synth_df),
                elapsed,
                class_counts,
            )

        return {table_name: synth_df}

    def fit_all(
            self,
            specs: Sequence[SynthesizerSpec],
            fit_df: pd.DataFrame,
            metadata: Metadata,
    ) -> dict[str, Any]:
        """Fit all synthesizer specs once and return `{name: fitted_model}`."""
        return {spec.name: self.fit_one(spec, fit_df, metadata) for spec in specs}

    def sample_all(
            self,
            specs: Sequence[SynthesizerSpec],
            fitted_models: Mapping[str, Any],
            fit_df: pd.DataFrame,
            num_rows: int | None = None,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        """Sample from all already-fitted synthesizers for a given `num_rows`."""
        return {
            spec.name: self.sample_one(
                spec, fitted_models[spec.name], fit_df, num_rows=num_rows
            )
            for spec in specs
        }

    def generate_one(
            self,
            spec: SynthesizerSpec,
            fit_df: pd.DataFrame,
            metadata: Metadata,
    ) -> dict[str, pd.DataFrame]:
        """Fit and sample a single SynthesizerSpec in one step."""
        fitted = self.fit_one(spec, fit_df, metadata)
        return self.sample_one(spec, fitted, fit_df)

    def generate_all(
            self,
            specs: Sequence[SynthesizerSpec],
            fit_df: pd.DataFrame,
            metadata: Metadata,
    ) -> dict[str, dict[str, pd.DataFrame]]:
        """Run all synthesizer specifications and return `{name: {table_name: df}}`."""
        outputs: dict[str, dict[str, pd.DataFrame]] = {}
        for spec in specs:
            outputs[spec.name] = self.generate_one(spec, fit_df, metadata)
        return outputs
