"""
Publication-Ready Visualization Module for KKBox Synthetic Data & TSTR Pipeline.

Features:
  - Centralized `PlotStyleConfig` controlling font family, title/label/tick/legend
    sizes, DPI, color palettes, and per-plot figure sizes.
  - Individual classifier metric plots saved into a dedicated subfolder.
  - Individual feature distribution plots saved into a dedicated subfolder,
    automatically using discrete proportion bar charts for low-cardinality
    integer features and density histograms (or optional KDE) for continuous ones.
  - Separated Quality Report Summary bar chart and Per-Column Shape Similarity
    heatmap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config.config import (
    FEATURES,
    METRIC_LABELS,
    QualityEvaluationBundle,
    logger,
)

FIG_SIZE_SMALL = (4, 3)
FIG_SIZE_LARGE = (6, 4)


# ---------------------------------------------------------------------------
# Global Plot Style & Sizing Configuration
# ---------------------------------------------------------------------------
@dataclass
class PlotStyleConfig:
    """Global configuration for typography, legends, ticks, colors, and figure sizes."""

    # Typography
    font_family: str = "sans-serif"
    title_size: int = 14
    label_size: int = 12
    tick_size: int = 10
    legend_size: int = 8
    legend_title_size: int = 11
    annot_size: int = 10  # Heatmap cell annotation font size

    # Layout & export
    dpi: int = 300
    x_tick_rotation: int = 25
    palette: str | Sequence[str] = "colorblind"
    heatmap_cmap: str = "cividis"
    grid_alpha: float = 0.25

    # Individual figure sizes (width, height) in inches
    classifier_figsize: tuple[float, float] = FIG_SIZE_SMALL
    quality_summary_figsize: tuple[float, float] = FIG_SIZE_SMALL
    quality_heatmap_figsize: tuple[float, float] = FIG_SIZE_LARGE
    distribution_figsize: tuple[float, float] = FIG_SIZE_SMALL

    def to_rc_params(self) -> dict[str, object]:
        """Convert style settings into a Matplotlib rcParams dictionary."""
        return {
            "font.family": self.font_family,
            "axes.titlesize": self.title_size,
            "axes.labelsize": self.label_size,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "legend.fontsize": self.legend_size,
            "legend.title_fontsize": self.legend_title_size,
            "figure.dpi": self.dpi,
        }

    def apply_globally(self) -> None:
        """Apply these style settings globally to Matplotlib/Seaborn for the session."""
        plt.rcParams.update(self.to_rc_params())


# ---------------------------------------------------------------------------
# Result Visualizer
# ---------------------------------------------------------------------------
class ResultVisualizer:
    """Generates and saves individual TSTR, quality, and feature distribution plots."""

    def __init__(self, style: PlotStyleConfig | None = None) -> None:
        self.style = style or PlotStyleConfig()

    def _finalize_figure(
            self,
            fig: plt.Figure,
            save_path: Path | str | None,
            show: bool,
    ) -> plt.Figure:
        """Apply tight layout, optionally save to disk, and show or close the figure."""
        fig.tight_layout()
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=self.style.dpi, bbox_inches="tight")
            logger.info("Saved plot to %s", out_path)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    # -----------------------------------------------------------------------
    # 1. Classifier Metrics (Individual Plots in a Subfolder)
    # -----------------------------------------------------------------------
    def plot_classifier_metrics(
            self,
            results: pd.DataFrame,
            save_dir: Path | str | None = None,
            subfolder: str = "classifier_metrics",
            show: bool = True,
            figsize: tuple[float, float] | None = None,
    ) -> dict[str, plt.Figure]:
        """
        Generate one standalone grouped bar chart per classification metric.

        When `save_dir` is provided, plots are written to:
            `<save_dir>/<subfolder>/<metric>.png`
        """
        figures: dict[str, plt.Figure] = {}
        fig_size = figsize or self.style.classifier_figsize
        target_dir = (
            (Path(save_dir) / subfolder) if (save_dir is not None and subfolder)
            else (Path(save_dir) if save_dir is not None else None)
        )

        with plt.rc_context(self.style.to_rc_params()):
            for metric, display_label in METRIC_LABELS.items():
                if metric not in results.columns:
                    logger.warning("Metric '%s' not found in results; skipping.", metric)
                    continue

                fig, ax = plt.subplots(figsize=fig_size)
                sns.barplot(
                    data=results,
                    x="model",
                    y=metric,
                    hue="training_data",
                    palette=self.style.palette,
                    ax=ax,
                    errorbar=None,
                )
                ax.set_title("")
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_ylim(0, 1.3)
                ax.grid(axis="y", linestyle="--", alpha=self.style.grid_alpha)
                ax.tick_params(
                    axis="x",
                    rotation=self.style.x_tick_rotation,
                    labelsize=self.style.tick_size,
                )
                ax.tick_params(axis="y", labelsize=self.style.tick_size)
                ax.legend(
                    title=None,
                    fontsize=self.style.legend_size,
                    loc='best',
                    ncols=2
                )
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                save_path = (target_dir / f"{metric}.png") if target_dir is not None else None
                figures[metric] = self._finalize_figure(fig, save_path, show)

        return figures

    # -----------------------------------------------------------------------
    # 2. Quality Report Summary & Column Shapes Heatmap (Separated)
    # -----------------------------------------------------------------------
    def plot_quality_summary(
            self,
            quality_bundle: QualityEvaluationBundle,
            save_path: Path | str | None = None,
            show: bool = True,
            figsize: tuple[float, float] | None = None,
    ) -> plt.Figure:
        """Standalone grouped bar chart for SDMetrics QualityReport summary scores."""
        fig_size = figsize or self.style.quality_summary_figsize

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

        with plt.rc_context(self.style.to_rc_params()):
            fig, ax = plt.subplots(figsize=fig_size)
            sns.barplot(
                data=melted,
                x="synthesizer",
                y="score",
                hue="metric",
                palette=self.style.palette,
                ax=ax,
                errorbar=None,
            )
            ax.set_title("")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_ylim(0, 1.4)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(axis="y", linestyle="--", alpha=self.style.grid_alpha)
            ax.tick_params(
                axis="x",
                rotation=self.style.x_tick_rotation,
                labelsize=self.style.tick_size,
            )
            ax.tick_params(axis="y", labelsize=self.style.tick_size)
            ax.legend(
                title=None,
                fontsize=self.style.legend_size,
                loc='best',
                ncols=2
            )
            return self._finalize_figure(fig, save_path, show)

    def plot_quality_column_shapes(
            self,
            quality_bundle: QualityEvaluationBundle,
            save_path: Path | str | None = None,
            show: bool = True,
            figsize: tuple[float, float] | None = None,
    ) -> plt.Figure | None:
        """Standalone heatmap table for per-column shape similarity (KS / TV Complement)."""
        if quality_bundle.column_shapes.empty:
            logger.warning("Column shapes DataFrame is empty; skipping heatmap.")
            return None

        fig_size = figsize or self.style.quality_heatmap_figsize
        pivot_shapes = quality_bundle.column_shapes.pivot(
            index="Column", columns="synthesizer", values="Score"
        )
        pivot_shapes = pivot_shapes.loc[
            pivot_shapes.mean(axis=1).sort_values().index
        ]

        with plt.rc_context(self.style.to_rc_params()):
            fig, ax = plt.subplots(figsize=fig_size)
            sns.heatmap(
                pivot_shapes,
                annot=True,
                fmt=".2f",
                annot_kws={"size": self.style.annot_size},
                cmap=self.style.heatmap_cmap,
                vmin=0.0,
                vmax=1.0,
                ax=ax,
            )
            ax.set_title("")
            ax.set_xlabel("")
            ax.set_ylabel("")
            # ax.set_ylim(0, 1.08)
            # ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.tick_params(
                axis="x",
                rotation=self.style.x_tick_rotation,
                labelsize=self.style.tick_size,
            )
            ax.tick_params(axis="y", labelsize=self.style.tick_size)
            return self._finalize_figure(fig, save_path, show)

    def plot_quality_scores(
            self,
            quality_bundle: QualityEvaluationBundle,
            save_dir: Path | str | None = None,
            subfolder: str = "quality_reports",
            show: bool = True,
    ) -> dict[str, plt.Figure]:
        """
        Generate the separated Quality Report Summary and Column Shapes heatmap.

        When `save_dir` is provided, saves two separate files under `<save_dir>/<subfolder>/`:
            - `quality_report_summary.png`
            - `column_shapes_heatmap.png`
        """
        target_dir = (
            (Path(save_dir) / subfolder) if (save_dir is not None and subfolder)
            else (Path(save_dir) if save_dir is not None else None)
        )
        figures: dict[str, plt.Figure] = {}

        figures["quality_summary"] = self.plot_quality_summary(
            quality_bundle,
            save_path=(target_dir / "quality_report_summary.png") if target_dir else None,
            show=show,
        )
        heatmap_fig = self.plot_quality_column_shapes(
            quality_bundle,
            save_path=(target_dir / "column_shapes_heatmap.png") if target_dir else None,
            show=show,
        )
        if heatmap_fig is not None:
            figures["column_shapes_heatmap"] = heatmap_fig

        return figures

    # -----------------------------------------------------------------------
    # 3. Feature Distributions (Individual Plots in a Subfolder)
    # -----------------------------------------------------------------------
    @staticmethod
    def _is_discrete_feature(series: pd.Series, max_unique: int = 20) -> bool:
        """Return True if a numeric series looks discrete/low-cardinality (e.g., counts)."""
        clean = series.dropna()
        if clean.empty:
            return False
        if clean.nunique() <= max_unique and np.all(np.isclose(clean, np.round(clean))):
            return True
        return False

    def plot_feature_distributions(
            self,
            real_df: pd.DataFrame,
            synthetic_datasets: Mapping[str, dict[str, pd.DataFrame]],
            table_name: str,
            features: Sequence[str] | None = None,
            save_dir: Path | str | None = None,
            subfolder: str = "feature_distributions",
            plot_type: str = "auto",  # "auto" | "hist" | "hist_kde" | "kde"
            bins: int = 30,
            show: bool = True,
            figsize: tuple[float, float] | None = None,
    ) -> dict[str, plt.Figure]:
        """
        Generate one individual distribution comparison plot per feature.

        plot_type options:
            - "auto": Uses grouped proportion bars for discrete low-cardinality
              integer features, and overlapping density histograms for continuous ones.
            - "hist": Always plots binned density histograms (step outlines).
            - "hist_kde": Plots density histograms overlaid with smooth KDE curves.
            - "kde": Plots smooth KDE curves only.

        When `save_dir` is provided, plots are written to:
            `<save_dir>/<subfolder>/<feature>.png`
        """
        cols = list(features) if features is not None else list(FEATURES)
        fig_size = figsize or self.style.distribution_figsize
        target_dir = (
            (Path(save_dir) / subfolder) if (save_dir is not None and subfolder)
            else (Path(save_dir) if save_dir is not None else None)
        )
        figures: dict[str, plt.Figure] = {}

        with plt.rc_context(self.style.to_rc_params()):
            for col in cols:
                real_vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
                if real_vals.empty:
                    logger.warning("Feature '%s' has no valid numeric data; skipping.", col)
                    continue

                fig, ax = plt.subplots(figsize=fig_size)
                is_discrete = plot_type == "auto" and self._is_discrete_feature(real_vals)

                if is_discrete:
                    # Plot discrete relative frequencies as grouped bars
                    frames = [
                        pd.DataFrame(
                            {
                                col: np.round(real_vals).astype(int),
                                "Dataset": "original",
                            }
                        )
                    ]
                    for name, synth_data in synthetic_datasets.items():
                        s_vals = pd.to_numeric(
                            synth_data[table_name][col], errors="coerce"
                        ).dropna()
                        frames.append(
                            pd.DataFrame(
                                {
                                    col: np.round(s_vals).astype(int),
                                    "Dataset": name,
                                }
                            )
                        )

                    combined = pd.concat(frames, ignore_index=True)
                    prop_df = (
                        combined.groupby(["Dataset", col])
                        .size()
                        .groupby(level=0)
                        .transform(lambda x: x / x.sum())
                        .reset_index(name="Proportion")
                    )

                    sns.barplot(
                        data=prop_df,
                        x=col,
                        y="Proportion",
                        hue="Dataset",
                        palette=self.style.palette,
                        ax=ax,
                    )
                else:
                    # Clip plotting window to [p0.5, p99.5] of real data to avoid extreme tail squash
                    lo, hi = real_vals.quantile([0.005, 0.995])
                    if lo == hi:
                        lo, hi = real_vals.min() - 1.0, real_vals.max() + 1.0

                    bin_edges = np.linspace(lo, hi, bins + 1)
                    clipped_real = real_vals.clip(lo, hi)

                    if plot_type in ("auto", "hist", "hist_kde"):
                        ax.hist(
                            clipped_real,
                            bins=bin_edges,
                            density=True,
                            histtype="stepfilled",
                            alpha=0.2,
                            color="black",
                            edgecolor="black",
                            linewidth=0.6,
                            linestyle=":",
                            label="original",
                        )
                    if plot_type in ("kde", "hist_kde"):
                        sns.kdeplot(
                            clipped_real,
                            ax=ax,
                            color="black",
                            linewidth=0.8,
                            linestyle=":",
                            label="original" if plot_type == "kde" else None,
                            warn_singular=False,
                        )

                    colors = sns.color_palette(
                        self.style.palette, n_colors=max(len(synthetic_datasets), 1)
                    )
                    for color, (name, synth_data) in zip(colors, synthetic_datasets.items()):
                        synth_vals = (
                            pd.to_numeric(synth_data[table_name][col], errors="coerce")
                            .dropna()
                            .clip(lo, hi)
                        )
                        if plot_type in ("auto", "hist", "hist_kde"):
                            ax.hist(
                                synth_vals,
                                bins=bin_edges,
                                density=True,
                                histtype="step",
                                linewidth=1.0,
                                linestyle="-.",
                                color=color,
                                label=name,
                            )
                        if plot_type in ("kde", "hist_kde"):
                            sns.kdeplot(
                                synth_vals,
                                ax=ax,
                                color=color,
                                linewidth=1.0,
                                linestyle="-.",
                                label=name if plot_type == "kde" else None,
                                warn_singular=False,
                            )

                ax.set_title("")
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.grid(axis="y", linestyle="--", alpha=self.style.grid_alpha)
                ax.tick_params(axis="both", labelsize=self.style.tick_size)
                ax.legend(
                    title=None,
                    fontsize=self.style.legend_size,
                    loc="best",
                    ncols=2,
                )

                save_path = (target_dir / f"{col}.png") if target_dir is not None else None
                figures[col] = self._finalize_figure(fig, save_path, show)

        return figures

    # -----------------------------------------------------------------------
    # 4. Reload Saved Experiment Results & Regenerate Plots
    # -----------------------------------------------------------------------
    @staticmethod
    def _load_dataframe_safe(path: Path) -> pd.DataFrame:
        """Load a CSV or Parquet file safely."""
        if path.suffix.lower() == ".parquet":
            for engine in ("pyarrow", "fastparquet"):
                try:
                    return pd.read_parquet(path, engine=engine)
                except Exception:
                    continue
            csv_fallback = path.with_suffix(".csv")
            if csv_fallback.exists():
                return pd.read_csv(csv_fallback)
            raise RuntimeError(f"Could not read parquet file: {path}")
        return pd.read_csv(path)

    def visualize_from_dir(
            self,
            input_dir: Path | str,
            output_dir: Path | str,
            table_name: str = "kkbox_users",
            real_df: pd.DataFrame | None = None,
            distribution_features: Sequence[str] | None = None,
            plot_type: str = "auto",
            bins: int = 30,
            show: bool = False,
    ) -> dict[str, dict[str, plt.Figure]]:
        """
        Read saved experiment outputs from `input_dir` and write plots to `output_dir`.

        Expected files in `input_dir` (any missing section is skipped with a warning):
            - `tstr_benchmark_results.csv`
            - `synthetic_quality_summary.csv`
            - `synthetic_quality_column_shapes.csv`
            - `synthetic_quality_column_pair_trends.csv`
            - `{table_name}_synthetic_<name>.parquet` or `.csv`
            - Optional real training table (`{table_name}_real_train.parquet`/`.csv`
              or `{table_name}_original.parquet`/`.csv`), or pass `real_df` directly.
        """
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        if not in_path.exists():
            raise FileNotFoundError(f"Input directory does not exist: {in_path}")
        out_path.mkdir(parents=True, exist_ok=True)

        all_figures: dict[str, dict[str, plt.Figure]] = {}

        # 1. Classifier metrics
        benchmark_file = in_path / "tstr_benchmark_results.csv"
        if benchmark_file.exists():
            results_df = pd.read_csv(benchmark_file)
            all_figures["classifier_metrics"] = self.plot_classifier_metrics(
                results=results_df,
                save_dir=out_path,
                show=show,
            )
        else:
            logger.warning("Benchmark file not found at %s; skipping classifier plots.", benchmark_file)

        # 2. Quality report summary & column shapes heatmap
        summary_file = in_path / "synthetic_quality_summary.csv"
        shapes_file = in_path / "synthetic_quality_column_shapes.csv"
        pairs_file = in_path / "synthetic_quality_column_pair_trends.csv"

        if summary_file.exists():
            quality_bundle = QualityEvaluationBundle(
                summary=pd.read_csv(summary_file),
                column_shapes=pd.read_csv(shapes_file) if shapes_file.exists() else pd.DataFrame(),
                column_pair_trends=pd.read_csv(pairs_file) if pairs_file.exists() else pd.DataFrame(),
            )
            all_figures["quality_reports"] = self.plot_quality_scores(
                quality_bundle=quality_bundle,
                save_dir=out_path,
                show=show,
            )
        else:
            logger.warning("Quality summary not found at %s; skipping quality plots.", summary_file)

        # 3. Feature distributions
        prefix = f"{table_name}_synthetic_"
        synth_files: dict[str, Path] = {}
        for ext in ("*.parquet", "*.csv"):
            for fp in sorted(in_path.glob(f"{prefix}{ext}")):
                synth_name = fp.stem[len(prefix):]
                # Prefer parquet if both formats exist; otherwise keep csv
                if synth_name not in synth_files:
                    synth_files[synth_name] = fp

        if real_df is None:
            for candidate in (
                    f"{table_name}_real_train.parquet",
                    f"{table_name}_real_train.csv",
                    f"{table_name}_original.parquet",
                    f"{table_name}_original.csv",
                    "real_train.parquet",
                    "real_train.csv",
            ):
                cand_path = in_path / candidate
                if cand_path.exists():
                    real_df = self._load_dataframe_safe(cand_path)
                    logger.info("Loaded real training data from %s", cand_path)
                    break

        if real_df is not None and synth_files:
            synthetic_datasets = {
                name: {table_name: self._load_dataframe_safe(fp)}
                for name, fp in synth_files.items()
            }
            all_figures["feature_distributions"] = self.plot_feature_distributions(
                real_df=real_df,
                synthetic_datasets=synthetic_datasets,
                table_name=table_name,
                features=distribution_features,
                save_dir=out_path,
                plot_type=plot_type,
                bins=bins,
                show=show,
            )
        elif synth_files and real_df is None:
            logger.warning(
                "Found %d synthetic dataset(s) in %s, but no real training file "
                "(e.g., '%s_real_train.csv'). Pass `real_df` or save `fit_df_` to "
                "enable feature distribution plots.",
                len(synth_files),
                in_path,
                table_name,
            )

        return all_figures


def visualize_from_saved_results(
        input_dir: Path | str,
        output_dir: Path | str,
        style: PlotStyleConfig | None = None,
        table_name: str = "kkbox_users",
        real_df: pd.DataFrame | None = None,
        distribution_features: Sequence[str] | None = None,
        plot_type: str = "auto",
        bins: int = 30,
        show: bool = False,
) -> dict[str, dict[str, plt.Figure]]:
    """
    Convenience function to regenerate all plots from a saved experiment folder.

    Example:
        style = PlotStyleConfig(title_size=16, label_size=14, dpi=300)
        visualize_from_saved_results(
            input_dir="output/kkbox_experiment_1",
            output_dir="output/kkbox_experiment_1/paper_plots",
            style=style,
        )
    """
    visualizer = ResultVisualizer(style=style)
    return visualizer.visualize_from_dir(
        input_dir=input_dir,
        output_dir=output_dir,
        table_name=table_name,
        real_df=real_df,
        distribution_features=distribution_features,
        plot_type=plot_type,
        bins=bins,
        show=show,
    )

if __name__ == "__main__":
    base_dir = "E:\\Learning\\Towson University\\AIT 790 Research Methodology\\assignment_4\\src\\output"
    visualize_from_saved_results(
        input_dir=f"{base_dir}\\1k", output_dir=f"{base_dir}\\1k\\plots",
        style=PlotStyleConfig(), distribution_features=FEATURES, bins=30, plot_type="kde")
