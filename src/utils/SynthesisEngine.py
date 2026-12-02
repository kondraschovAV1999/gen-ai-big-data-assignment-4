import time
import warnings
from typing import Sequence

import pandas as pd
from sdv.metadata import Metadata

from src.utils.config.config import PipelineConfig, SynthesizerSpec, logger


class SynthesisEngine:
    """Fits and samples arbitrary SDV synthesizers in joint or per-class mode."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def generate_one(
        self,
        spec: SynthesizerSpec,
        fit_df: pd.DataFrame,
        metadata: Metadata,
    ) -> dict[str, pd.DataFrame]:
        """Fit a single SynthesizerSpec and return an SDV 2.x table dictionary."""
        n_rows = spec.num_rows if spec.num_rows is not None else len(fit_df)
        table_name = self.config.table_name
        target_col = self.config.target_col

        logger.info(
            "Fitting synthesizer '%s' (cls=%s, per_class=%s, n_rows=%d)...",
            spec.name,
            spec.synthesizer_cls.__name__,
            spec.per_class,
            n_rows,
        )
        start = time.perf_counter()

        if not spec.per_class:
            synthesizer = spec.synthesizer_cls(metadata, **spec.kwargs)
            synthesizer.fit({table_name: fit_df})
            synth_data = synthesizer.sample(num_rows=n_rows)
            if table_name not in synth_data:
                raise KeyError(
                    f"Expected table '{table_name}' in synthesizer output."
                )
            synth_df = synth_data[table_name].copy()
        else:
            synth_df = self._generate_per_class(spec, fit_df, n_rows)

        elapsed = time.perf_counter() - start

        # Warn immediately if target collapsed to a single class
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
                "Finished '%s' in %.2fs | shape=%s | class_counts=%s",
                spec.name,
                elapsed,
                synth_df.shape,
                class_counts,
            )

        return {table_name: synth_df}

    def _generate_per_class(
        self,
        spec: SynthesizerSpec,
        fit_df: pd.DataFrame,
        total_rows: int,
    ) -> pd.DataFrame:
        """Fit a separate synthesizer per target class and recombine."""
        table_name = self.config.table_name
        target_col = self.config.target_col
        feature_cols = [c for c in fit_df.columns if c != target_col]
        classes = sorted(fit_df[target_col].dropna().unique().tolist())

        # Compute per-class sample counts
        if spec.target_class_ratios is not None:
            ratio_sum = sum(spec.target_class_ratios.values())
            if ratio_sum <= 0:
                raise ValueError("target_class_ratios must sum to a positive value.")
            raw_counts = {
                cls: int(round(total_rows * (spec.target_class_ratios.get(cls, 0.0) / ratio_sum)))
                for cls in classes
            }
        else:
            orig_len = len(fit_df)
            raw_counts = {
                cls: int(round(total_rows * (len(fit_df[fit_df[target_col] == cls]) / orig_len)))
                for cls in classes
            }

        # Adjust largest class for any rounding difference
        diff = total_rows - sum(raw_counts.values())
        if diff != 0 and classes:
            largest_cls = max(raw_counts, key=lambda c: raw_counts[c])
            raw_counts[largest_cls] = max(0, raw_counts[largest_cls] + diff)

        synthetic_parts: list[pd.DataFrame] = []
        for label in classes:
            n_samples = raw_counts.get(label, 0)
            if n_samples <= 0:
                continue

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
                generated = synthesizer.sample(num_rows=n_samples)[table_name].copy()

            generated[target_col] = int(label)
            synthetic_parts.append(generated)

        combined = (
            pd.concat(synthetic_parts, ignore_index=True)
            .sample(frac=1.0, random_state=self.config.seed)
            .reset_index(drop=True)
        )
        return combined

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