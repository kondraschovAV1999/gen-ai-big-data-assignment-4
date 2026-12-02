import math
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
from matplotlib import pyplot as plt

from src.utils.config.config import METRIC_LABELS, logger, QualityEvaluationBundle, FEATURES
import numpy as np
import seaborn as sns

class ResultVisualizer:
    """Generates and saves TSTR, quality score, and feature distribution plots."""

    @staticmethod
    def plot_classifier_metrics(
        results: pd.DataFrame,
        save_path: Path | None = None,
        show: bool = True,
    sns=None) -> plt.Figure:
        """3x2 grouped bar chart comparing classifiers across training datasets."""
        metric_cols = list(METRIC_LABELS.keys())
        fig, axes = plt.subplots(3, 2, figsize=(16, 15))
        axes_flat = axes.flatten()

        for ax, metric in zip(axes_flat, metric_cols):
            sns.barplot(
                data=results,
                x="model",
                y=metric,
                hue="training_data",
                ax=ax,
                errorbar=None,
            )
            ax.set_title(METRIC_LABELS[metric], fontsize=13)
            ax.set_xlabel("Model")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=30)
            ax.legend(title="Training Dataset")

        fig.suptitle(
            "TSTR Classifier Benchmark: Original vs. Synthetic Training Data",
            fontsize=15,
            y=1.01,
        )
        plt.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Saved classifier metrics plot to %s", save_path)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    @staticmethod
    def plot_quality_scores(
        quality_bundle: QualityEvaluationBundle,
        save_path: Path | None = None,
        show: bool = True,
    sns=None) -> plt.Figure:
        """2-panel figure: overall quality scores + per-column Column Shapes heatmap."""
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [1.0, 1.4]}
        )

        # Panel 1: Overall, Column Shapes, and Column Pair Trends by synthesizer
        melted = quality_bundle.summary.melt(
            id_vars="synthesizer",
            value_vars=[
                "sdmetrics_overall_score",
                "column_shapes_score",
                "column_pair_trends_score",
            ],
            var_name="metric",
            value_name="score",
        )
        label_map = {
            "sdmetrics_overall_score": "Overall Score",
            "column_shapes_score": "Column Shapes",
            "column_pair_trends_score": "Column Pair Trends",
        }
        melted["metric"] = melted["metric"].map(label_map)

        sns.barplot(
            data=melted,
            x="synthesizer",
            y="score",
            hue="metric",
            ax=ax1,
            errorbar=None,
        )
        ax1.set_title("SDMetrics QualityReport Summary", fontsize=13)
        ax1.set_xlabel("Synthesizer")
        ax1.set_ylabel("Score (0 - 1)")
        ax1.set_ylim(0, 1.05)
        ax1.tick_params(axis="x", rotation=20)
        ax1.legend(title="Property")

        # Panel 2: Per-column Column Shapes heatmap
        if not quality_bundle.column_shapes.empty:
            pivot_shapes = quality_bundle.column_shapes.pivot(
                index="Column", columns="synthesizer", values="Score"
            )
            pivot_shapes = pivot_shapes.loc[
                pivot_shapes.mean(axis=1).sort_values().index
            ]
            sns.heatmap(
                pivot_shapes,
                annot=True,
                fmt=".2f",
                cmap="YlGnBu",
                vmin=0.0,
                vmax=1.0,
                ax=ax2,
            )
            ax2.set_title("Per-Column Shape Similarity (KS / TV Complement)", fontsize=13)
            ax2.set_xlabel("Synthesizer")
            ax2.set_ylabel("Column")
        else:
            ax2.set_visible(False)

        plt.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Saved quality scores plot to %s", save_path)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    @staticmethod
    def plot_feature_distributions(
        real_df: pd.DataFrame,
        synthetic_datasets: Mapping[str, dict[str, pd.DataFrame]],
        table_name: str,
        features: Sequence[str] | None = None,
        ncols: int = 3,
        save_path: Path | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Overlay real vs. synthetic KDE/histogram distributions for selected features."""
        cols = list(features) if features is not None else list(FEATURES)
        nrows = math.ceil(len(cols) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
        axes_flat = np.array(axes).reshape(-1)

        for idx, col in enumerate(cols):
            ax = axes_flat[idx]
            real_vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
            if real_vals.empty:
                ax.set_visible(False)
                continue

            # Clip plotting window to [p0.5, p99.5] of real data so extreme tails don't crush the view
            lo, hi = real_vals.quantile([0.005, 0.995])
            if lo == hi:
                lo, hi = real_vals.min() - 1.0, real_vals.max() + 1.0

            try:
                sns.kdeplot(
                    real_vals.clip(lo, hi),
                    ax=ax,
                    label="original",
                    linewidth=2.2,
                    color="black",
                    warn_singular=False,
                )
            except Exception:
                ax.hist(real_vals.clip(lo, hi), bins=30, density=True, alpha=0.4, label="original")

            for name, synth_data in synthetic_datasets.items():
                synth_vals = (
                    pd.to_numeric(synth_data[table_name][col], errors="coerce")
                    .dropna()
                    .clip(lo, hi)
                )
                try:
                    sns.kdeplot(
                        synth_vals,
                        ax=ax,
                        label=name,
                        linewidth=1.5,
                        linestyle="--",
                        warn_singular=False,
                    )
                except Exception:
                    ax.hist(synth_vals, bins=30, density=True, alpha=0.25, label=name)

            ax.set_title(col, fontsize=11)
            ax.set_xlabel("")
            ax.set_ylabel("Density")
            if idx == 0:
                ax.legend(fontsize=8)

        # Hide any unused subplot slots
        for j in range(len(cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(
            "Feature Distribution Comparison: Original vs. Synthetic",
            fontsize=15,
            y=1.01,
        )
        plt.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Saved feature distributions plot to %s", save_path)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig