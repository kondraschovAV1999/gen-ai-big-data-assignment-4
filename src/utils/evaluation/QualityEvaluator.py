from typing import Mapping, Any

import numpy as np
import pandas as pd
from sdmetrics.reports import QualityReport
from sdv.metadata import Metadata

from src.utils.config.config import PipelineConfig, QualityEvaluationBundle, logger
from sdv.evaluation import evaluate_quality as sdv_evaluate_quality

_IS_UNIFIED_QUALITY_REPORT = True


class SyntheticQualityEvaluator:
    """Evaluates synthetic data using SDV `evaluate_quality` and `sdmetrics.QualityReport`."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def evaluate_all(
            self,
            fit_data: dict[str, pd.DataFrame],
            synthetic_datasets: Mapping[str, dict[str, pd.DataFrame]],
            metadata: Metadata,
    ) -> QualityEvaluationBundle:
        """Run both SDV and SDMetrics quality reports for every synthetic dataset."""
        table_name = self.config.table_name
        target_col = self.config.target_col
        real_df = fit_data[table_name]
        unified_meta = metadata.to_dict()
        single_table_meta = unified_meta["tables"][table_name]

        summary_rows: list[dict[str, Any]] = []
        shape_frames: list[pd.DataFrame] = []
        pair_frames: list[pd.DataFrame] = []
        sdv_reports: dict[str, Any] = {}
        sdmetrics_reports: dict[str, QualityReport] = {}

        for name, synth_data in synthetic_datasets.items():
            synth_df = synth_data[table_name]
            logger.info("Evaluating synthetic quality for '%s'...", name)

            # 1. SDV 2.x evaluate_quality
            sdv_report = sdv_evaluate_quality(
                real_data=fit_data,
                synthetic_data=synth_data,
                metadata=metadata,
                verbose=self.config.verbose,
            )
            sdv_reports[name] = sdv_report

            # 2. sdmetrics QualityReport
            sdm_report = QualityReport()
            if _IS_UNIFIED_QUALITY_REPORT:
                sdm_report.generate(
                    real_data=fit_data,
                    synthetic_data=synth_data,
                    metadata=unified_meta,
                    verbose=False,
                )
            else:
                sdm_report.generate(
                    real_data=real_df,
                    synthetic_data=synth_df,
                    metadata=single_table_meta,
                    verbose=False,
                )
            sdmetrics_reports[name] = sdm_report

            # Extract property scores from SDMetrics QualityReport
            props = sdm_report.get_properties().set_index("Property")["Score"]
            col_shapes_score = float(props.get("Column Shapes", np.nan))
            col_pairs_score = float(props.get("Column Pair Trends", np.nan))
            sdm_overall = float(sdm_report.get_score())
            sdv_overall = float(sdv_report.get_score())

            y_synth = pd.to_numeric(synth_df[target_col], errors="coerce")
            churn_rate = float(y_synth.mean()) if y_synth.notna().any() else np.nan
            churn_count = int((y_synth == 1).sum())
            n_classes = int(y_synth.dropna().nunique())

            summary_rows.append(
                {
                    "synthesizer": name,
                    "sdv_overall_score": sdv_overall,
                    "sdmetrics_overall_score": sdm_overall,
                    "column_shapes_score": col_shapes_score,
                    "column_pair_trends_score": col_pairs_score,
                    "churn_rate": churn_rate,
                    "churn_users": churn_count,
                    "n_classes": n_classes,
                }
            )

            # Detailed per-column & pair-trend frames from QualityReport
            shapes_detail = sdm_report.get_details("Column Shapes").copy()
            shapes_detail.insert(0, "synthesizer", name)
            shape_frames.append(shapes_detail)

            pairs_detail = sdm_report.get_details("Column Pair Trends").copy()
            pairs_detail.insert(0, "synthesizer", name)
            pair_frames.append(pairs_detail)

        summary_df = pd.DataFrame(summary_rows)
        column_shapes_df = (
            pd.concat(shape_frames, ignore_index=True) if shape_frames else pd.DataFrame()
        )
        column_pairs_df = (
            pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
        )

        return QualityEvaluationBundle(
            summary=summary_df,
            column_shapes=column_shapes_df,
            column_pair_trends=column_pairs_df,
            sdv_reports=sdv_reports,
            sdmetrics_reports=sdmetrics_reports,
        )
