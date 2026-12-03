from __future__ import annotations

import argparse
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
logger = logging.getLogger("scenario_visualizer")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

FOLDER_PATTERN = re.compile(r"^(\d+)_gen_(\d+)$")

DEFAULT_METRICS: tuple[str, ...] = (
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
)


# ---------------------------------------------------------------------------
# Global Plot Style Configuration
# ---------------------------------------------------------------------------
@dataclass
class ScenarioPlotConfig:
    """Global styling and layout configuration for scenario comparison charts."""

    # Typography
    font_family: str = "sans-serif"
    title_size: int = 14
    label_size: int = 12
    tick_size: int = 11
    legend_size: int = 10

    # Export & aesthetics
    dpi: int = 300
    figsize: tuple[float, float] = (4, 3)
    palette: str | Sequence[str] = "colorblind"
    grid_alpha: float = 0.25
    x_tick_rotation: int = 0
    ratio_tick_suffix: str = "x"  # Renders ratios as "1x", "2x", "5x", ...

    # Baseline & labeling behavior
    # "line": plots `original` as a horizontal dashed line across ratios
    # "bar":  includes `original` as a bar in every ratio group
    # "none": omits `original` from the chart
    original_baseline_mode: str = "line"
    churn_baseline_mode: str = "bar"
    show_labels: bool = False  # False = paper-ready (no titles, x/y/legend labels)
    legend_ncols: int = 2
    legend_loc: str = "best"

    def to_rc_params(self) -> dict[str, object]:
        return {
            "font.family": self.font_family,
            "axes.titlesize": self.title_size,
            "axes.labelsize": self.label_size,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "legend.fontsize": self.legend_size,
            "figure.dpi": self.dpi,
        }


# ---------------------------------------------------------------------------
# Data Loading & Aggregation Across Scenario Folders
# ---------------------------------------------------------------------------
def _format_ratio_value(synth_size: int, train_size: int) -> int | float:
    """Return an int ratio when exact (e.g., 2.0 -> 2), otherwise rounded float."""
    ratio = synth_size / train_size
    if math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
        return int(round(ratio))
    return round(ratio, 2)


def _iter_scenario_csvs(
        input_dir: Path | str,
        filename: str,
        train_sizes: Sequence[int] | None = None,
        ratios: Sequence[int | float] | None = None,
) -> tuple[list[pd.DataFrame], int]:
    """Scan `<train_size>_gen_<synth_train_size>` folders and load `filename`."""
    base_path = Path(input_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {base_path}")

    train_size_filter = set(train_sizes) if train_sizes is not None else None
    ratio_filter = (
        {round(float(r), 4) for r in ratios} if ratios is not None else None
    )

    frames: list[pd.DataFrame] = []
    matched_folders = 0

    for child in sorted(base_path.iterdir()):
        if not child.is_dir():
            continue

        match = FOLDER_PATTERN.match(child.name)
        if not match:
            continue

        train_size = int(match.group(1))
        synth_train_size = int(match.group(2))
        if train_size <= 0:
            logger.warning("Skipping folder '%s': train_size must be > 0.", child.name)
            continue

        ratio = _format_ratio_value(synth_train_size, train_size)

        if train_size_filter is not None and train_size not in train_size_filter:
            continue
        if ratio_filter is not None and round(float(ratio), 4) not in ratio_filter:
            continue

        matched_folders += 1
        csv_path = child / filename
        if not csv_path.exists():
            logger.warning(
                "Missing '%s' in scenario folder '%s'; skipping.",
                filename,
                child.name,
            )
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            logger.warning("Failed to read '%s': %s; skipping.", csv_path, exc)
            continue

        df["train_size"] = train_size
        df["synth_train_size"] = synth_train_size
        df["ratio"] = ratio
        df["scenario_folder"] = child.name
        frames.append(df)

    return frames, matched_folders


def load_scenario_results(
        input_dir: Path | str,
        train_sizes: Sequence[int] | None = None,
        ratios: Sequence[int | float] | None = None,
        results_filename: str = "tstr_benchmark_results.csv",
) -> pd.DataFrame:
    """
    Scan `input_dir` for `<train_size>_gen_<synth_train_size>` subfolders and
    concatenate their TSTR benchmark CSVs into one DataFrame.
    """
    frames, matched_folders = _iter_scenario_csvs(
        input_dir=input_dir,
        filename=results_filename,
        train_sizes=train_sizes,
        ratios=ratios,
    )

    if not frames:
        raise ValueError(
            f"No valid '{results_filename}' files found under '{input_dir}' "
            f"(matched_folders={matched_folders}, train_sizes={train_sizes}, ratios={ratios})."
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["train_size", "ratio", "model", "training_data"]
    ).reset_index(drop=True)

    logger.info(
        "Loaded %d TSTR rows from %d scenario folder(s) under %s.",
        len(combined),
        len(frames),
        input_dir,
    )
    return combined


def load_quality_summary_results(
        input_dir: Path | str,
        train_sizes: Sequence[int] | None = None,
        ratios: Sequence[int | float] | None = None,
        quality_filename: str = "synthetic_quality_summary.csv",
) -> pd.DataFrame:
    """
    Scan `input_dir` for `<train_size>_gen_<synth_train_size>` subfolders and
    concatenate their `synthetic_quality_summary.csv` files into one DataFrame.
    """
    frames, matched_folders = _iter_scenario_csvs(
        input_dir=input_dir,
        filename=quality_filename,
        train_sizes=train_sizes,
        ratios=ratios,
    )

    if not frames:
        raise ValueError(
            f"No valid '{quality_filename}' files found under '{input_dir}' "
            f"(matched_folders={matched_folders}, train_sizes={train_sizes}, ratios={ratios})."
        )

    combined = pd.concat(frames, ignore_index=True)

    # Normalize minor spelling variance if present in CSV header
    if "synthesizer" not in combined.columns and "sythesizer" in combined.columns:
        combined = combined.rename(columns={"sythesizer": "synthesizer"})

    required_cols = {"synthesizer", "churn_rate"}
    missing = required_cols - set(combined.columns)
    if missing:
        raise ValueError(
            f"'{quality_filename}' is missing required column(s): {sorted(missing)}"
        )

    combined = combined.sort_values(
        ["train_size", "ratio", "synthesizer"]
    ).reset_index(drop=True)

    logger.info(
        "Loaded %d quality summary rows from %d scenario folder(s) under %s.",
        len(combined),
        len(frames),
        input_dir,
    )
    return combined


# ---------------------------------------------------------------------------
# Scenario Visualizer
# ---------------------------------------------------------------------------
class ScenarioVisualizer:
    """Produces ratio-comparison bar charts for TSTR metrics and synthetic churn rates."""

    def __init__(self, style: ScenarioPlotConfig | None = None) -> None:
        self.style = style or ScenarioPlotConfig()

    def plot_metric_across_ratios(
            self,
            df: pd.DataFrame,
            metric: str,
            model: str,
            train_size: int,
            ratios: Sequence[int | float] | None = None,
            synthesizers: Sequence[str] | None = None,
            save_path: Path | str | None = None,
            show: bool = False,
            figsize: tuple[float, float] | None = None,
    ) -> plt.Figure | None:
        """
        Plot one grouped bar chart for a fixed (metric, model, train_size) across ratios.
        """
        if metric not in df.columns:
            logger.warning("Metric '%s' not present in loaded data; skipping.", metric)
            return None

        subset = df[(df["model"] == model) & (df["train_size"] == train_size)].copy()
        if subset.empty:
            logger.warning(
                "No data found for model='%s', train_size=%d; skipping.",
                model,
                train_size,
            )
            return None

        if ratios is not None:
            allowed_ratios = {round(float(r), 4) for r in ratios}
            subset = subset[
                subset["ratio"].map(lambda r: round(float(r), 4)).isin(allowed_ratios)
            ]

        if subset.empty:
            logger.warning(
                "No data left after ratio filtering for model='%s', train_size=%d.",
                model,
                train_size,
            )
            return None

        # Separate original baseline from synthetic training datasets
        orig_rows = subset[subset["training_data"] == "original"]
        synth_rows = subset[subset["training_data"] != "original"].copy()

        if synthesizers is not None:
            synth_rows = synth_rows[synth_rows["training_data"].isin(synthesizers)]

        if self.style.original_baseline_mode == "bar":
            plot_df = pd.concat([orig_rows, synth_rows], ignore_index=True)
        else:
            plot_df = synth_rows

        if plot_df.empty:
            logger.warning(
                "No rows to plot for metric='%s', model='%s', train_size=%d.",
                metric,
                model,
                train_size,
            )
            return None

        # Order x-axis ratios numerically and format labels (e.g., "1x", "2x", ...)
        ordered_ratios = sorted(
            plot_df["ratio"].unique().tolist(), key=lambda x: float(x)
        )
        suffix = self.style.ratio_tick_suffix
        ratio_labels = [f"{r}{suffix}" for r in ordered_ratios]
        label_lookup = dict(zip(ordered_ratios, ratio_labels))
        plot_df = plot_df.copy()
        plot_df["ratio_label"] = plot_df["ratio"].map(label_lookup)

        # Deterministic hue ordering
        if synthesizers is not None:
            hue_order = [s for s in synthesizers if s in set(plot_df["training_data"])]
            if (
                    self.style.original_baseline_mode == "bar"
                    and "original" in set(plot_df["training_data"])
            ):
                hue_order = ["original"] + hue_order
        else:
            present_sources = sorted(plot_df["training_data"].unique().tolist())
            if "original" in present_sources:
                present_sources = ["original"] + [
                    s for s in present_sources if s != "original"
                ]
            hue_order = present_sources

        fig_size = figsize or self.style.figsize

        with plt.rc_context(self.style.to_rc_params()):
            fig, ax = plt.subplots(figsize=fig_size)

            sns.barplot(
                data=plot_df,
                x="ratio_label",
                y=metric,
                hue="training_data",
                order=ratio_labels,
                hue_order=hue_order,
                palette=self.style.palette,
                errorbar=None,
                ax=ax,
            )

            # Draw original real-data baseline as a horizontal reference line
            if (
                    self.style.original_baseline_mode == "line"
                    and not orig_rows.empty
                    and orig_rows[metric].notna().any()
            ):
                orig_score = float(orig_rows[metric].dropna().mean())
                ax.axhline(
                    orig_score,
                    color="black",
                    linestyle="--",
                    linewidth=1.8,
                    label="original",
                    zorder=5,
                )

            if self.style.show_labels:
                ax.set_title(f"{metric} | {model} (train_size={train_size})")
                ax.set_xlabel("Synthetic-to-Real Ratio")
                ax.set_ylabel(metric)
            else:
                ax.set_title("")
                ax.set_xlabel("")
                ax.set_ylabel("")

            ax.set_ylim(0, 1.05)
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
                loc=self.style.legend_loc,
                ncols=self.style.legend_ncols,
            )

            fig.tight_layout()
            if save_path is not None:
                out_file = Path(save_path)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(out_file, dpi=self.style.dpi, bbox_inches="tight")
                logger.info("Saved %s", out_file)

            if show:
                plt.show()
            else:
                plt.close(fig)

        return fig

    def plot_churn_rate_across_ratios(
            self,
            quality_df: pd.DataFrame,
            train_size: int,
            ratios: Sequence[int | float] | None = None,
            synthesizers: Sequence[str] | None = None,
            reference_churn_rate: float | None = None,
            baseline_mode: str | None = None,
            ylim: tuple[float, float] | None = None,
            save_path: Path | str | None = None,
            show: bool = False,
            figsize: tuple[float, float] | None = None,
    ) -> plt.Figure | None:
        """
        Plot a grouped bar chart of synthetic `churn_rate` across ratios for a fixed `train_size`,
        optionally displaying the original churn rate as a bar, dashed line, or both.
        """
        mode = baseline_mode or self.style.churn_baseline_mode
        subset = quality_df[quality_df["train_size"] == train_size].copy()
        if subset.empty:
            logger.warning(
                "No quality summary data found for train_size=%d; skipping churn_rate plot.",
                train_size,
            )
            return None

        if ratios is not None:
            allowed_ratios = {round(float(r), 4) for r in ratios}
            subset = subset[
                subset["ratio"].map(lambda r: round(float(r), 4)).isin(allowed_ratios)
            ]

        if subset.empty:
            logger.warning(
                "No quality summary data left after ratio filtering for train_size=%d.",
                train_size,
            )
            return None

        # Detect optional `original` / `real` rows already present in the CSV
        is_orig = subset["synthesizer"].astype(str).str.lower().isin({"original", "real"})
        orig_rows = subset[is_orig].copy()
        synth_rows = subset[~is_orig].copy()

        if synthesizers is not None:
            synth_rows = synth_rows[synth_rows["synthesizer"].isin(synthesizers)]

        if synth_rows.empty and orig_rows.empty:
            logger.warning(
                "No rows to plot for churn_rate (train_size=%d).",
                train_size,
            )
            return None

        # Resolve baseline churn rate value (explicit arg > CSV original row > CSV column)
        baseline_val: float | None = None
        if reference_churn_rate is not None:
            baseline_val = float(reference_churn_rate)
        elif not orig_rows.empty and orig_rows["churn_rate"].notna().any():
            baseline_val = float(orig_rows["churn_rate"].dropna().mean())
        else:
            for col in ("real_churn_rate", "original_churn_rate", "target_churn_rate"):
                if col in subset.columns and subset[col].notna().any():
                    baseline_val = float(subset[col].dropna().mean())
                    break

        # Order x-axis ratios numerically and format labels ("1x", "2x", ...)
        base_ratios_source = synth_rows if not synth_rows.empty else orig_rows
        ordered_ratios = sorted(
            base_ratios_source["ratio"].unique().tolist(), key=lambda x: float(x)
        )

        # Build plot DataFrame, injecting synthetic "original" bar rows if needed
        if mode in {"bar", "both"}:
            if not orig_rows.empty:
                orig_bar_df = orig_rows.copy()
                orig_bar_df["synthesizer"] = "original"
            elif baseline_val is not None:
                orig_bar_df = pd.DataFrame(
                    {
                        "train_size": train_size,
                        "ratio": ordered_ratios,
                        "synthesizer": "original",
                        "churn_rate": baseline_val,
                    }
                )
            else:
                logger.warning(
                    "churn_baseline_mode='%s' requested, but no original churn_rate "
                    "was found in CSV or passed via `reference_churn_rate`.",
                    mode,
                )
                orig_bar_df = pd.DataFrame()

            plot_df = pd.concat([orig_bar_df, synth_rows], ignore_index=True)
        else:
            plot_df = synth_rows.copy()

        if plot_df.empty:
            return None

        suffix = self.style.ratio_tick_suffix
        ratio_labels = [f"{r}{suffix}" for r in ordered_ratios]
        label_lookup = dict(zip(ordered_ratios, ratio_labels))
        plot_df["ratio_label"] = plot_df["ratio"].map(label_lookup)

        # Deterministic hue ordering with "original" first when plotted as a bar
        present_set = set(plot_df["synthesizer"])
        if synthesizers is not None:
            hue_order = [s for s in synthesizers if s in present_set]
        else:
            hue_order = sorted(s for s in present_set if s != "original")

        if mode in {"bar", "both"} and "original" in present_set:
            hue_order = ["original"] + hue_order

        fig_size = figsize or self.style.figsize

        with plt.rc_context(self.style.to_rc_params()):
            fig, ax = plt.subplots(figsize=fig_size)

            sns.barplot(
                data=plot_df,
                x="ratio_label",
                y="churn_rate",
                hue="synthesizer",
                order=ratio_labels,
                hue_order=hue_order,
                palette=self.style.palette,
                errorbar=None,
                ax=ax,
            )

            if mode in {"line", "both"} and baseline_val is not None:
                ax.axhline(
                    baseline_val,
                    color="black",
                    linestyle="--",
                    linewidth=1.8,
                    label="original" if mode == "line" else None,
                    zorder=5,
                )

            if self.style.show_labels:
                ax.set_title(f"Churn Rate | train_size={train_size}")
                ax.set_xlabel("Synthetic-to-Real Ratio")
                ax.set_ylabel("Churn Rate")
            else:
                ax.set_title("")
                ax.set_xlabel("")
                ax.set_ylabel("")

            if ylim is not None:
                ax.set_ylim(*ylim)
            else:
                max_val = float(plot_df["churn_rate"].dropna().max())
                if baseline_val is not None:
                    max_val = max(max_val, baseline_val)
                ax.set_ylim(0, min(1.05, max(max_val * 1.5, 0.1)))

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
                loc=self.style.legend_loc,
                ncols=self.style.legend_ncols,
            )

            fig.tight_layout()
            if save_path is not None:
                out_file = Path(save_path)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(out_file, dpi=self.style.dpi, bbox_inches="tight")
                logger.info("Saved %s", out_file)

            if show:
                plt.show()
            else:
                plt.close(fig)

        return fig

    def generate_all_plots(
            self,
            input_dir: Path | str,
            output_dir: Path | str,
            metrics: Sequence[str] | None = None,
            models: Sequence[str] | None = None,
            train_sizes: Sequence[int] | None = None,
            ratios: Sequence[int | float] | None = None,
            synthesizers: Sequence[str] | None = None,
            include_churn_rate: bool = True,
            quality_filename: str = "synthetic_quality_summary.csv",
            reference_churn_rate: float | None = None,
            show: bool = False,
            save_aggregated_csv: bool = True,
    ) -> tuple[pd.DataFrame, dict[tuple[int, str, str], plt.Figure]]:
        """
        Load matching scenario folders from `input_dir` and write requested charts to `output_dir`.

        Output layout:
            <output_dir>/
                aggregated_scenario_results.csv   (if save_aggregated_csv=True)
                aggregated_quality_summary.csv    (if include_churn_rate and save_aggregated_csv)
                train_<train_size>/
                    <model>_<metric>.png
                    churn_rate.png                (if include_churn_rate=True)

        Returns:
            (aggregated_df, figures_dict) where keys are (train_size, model, metric)
            and (train_size, "quality", "churn_rate") for churn-rate charts.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        df = load_scenario_results(
            input_dir=input_dir,
            train_sizes=train_sizes,
            ratios=ratios,
        )

        if save_aggregated_csv:
            agg_csv = out_path / "aggregated_scenario_results.csv"
            df.to_csv(agg_csv, index=False)
            logger.info("Saved aggregated results table to %s", agg_csv)

        selected_train_sizes = (
            list(train_sizes)
            if train_sizes is not None
            else sorted(df["train_size"].unique().tolist())
        )
        selected_models = (
            list(models)
            if models is not None
            else sorted(df["model"].unique().tolist())
        )
        selected_metrics = (
            list(metrics)
            if metrics is not None
            else [m for m in DEFAULT_METRICS if m in df.columns]
        )

        figures: dict[tuple[int, str, str], plt.Figure] = {}
        total_planned = (
                len(selected_train_sizes) * len(selected_models) * len(selected_metrics)
        )
        logger.info(
            "Generating up to %d TSTR figure(s): train_sizes=%s, models=%s, metrics=%s",
            total_planned,
            selected_train_sizes,
            selected_models,
            selected_metrics,
        )

        for t_size in selected_train_sizes:
            for model in selected_models:
                for metric in selected_metrics:
                    save_file = out_path / f"train_{t_size}" / f"{model}_{metric}.png"
                    fig = self.plot_metric_across_ratios(
                        df=df,
                        metric=metric,
                        model=model,
                        train_size=t_size,
                        ratios=ratios,
                        synthesizers=synthesizers,
                        save_path=save_file,
                        show=show,
                    )
                    if fig is not None:
                        figures[(t_size, model, metric)] = fig

        # Churn rate comparison across ratios from synthetic_quality_summary.csv
        if include_churn_rate:
            try:
                quality_df = load_quality_summary_results(
                    input_dir=input_dir,
                    train_sizes=train_sizes,
                    ratios=ratios,
                    quality_filename=quality_filename,
                )
            except ValueError as exc:
                logger.warning("Skipping churn_rate plots: %s", exc)
            else:
                if save_aggregated_csv:
                    agg_quality_csv = out_path / "aggregated_quality_summary.csv"
                    quality_df.to_csv(agg_quality_csv, index=False)
                    logger.info("Saved aggregated quality summary to %s", agg_quality_csv)

                quality_train_sizes = (
                    list(train_sizes)
                    if train_sizes is not None
                    else sorted(quality_df["train_size"].unique().tolist())
                )
                for t_size in quality_train_sizes:
                    save_file = out_path / f"train_{t_size}" / "churn_rate.png"
                    fig = self.plot_churn_rate_across_ratios(
                        quality_df=quality_df,
                        train_size=t_size,
                        ratios=ratios,
                        synthesizers=synthesizers,
                        reference_churn_rate=reference_churn_rate,
                        save_path=save_file,
                        show=show,
                    )
                    if fig is not None:
                        figures[(t_size, "quality", "churn_rate")] = fig

        logger.info("Done. Generated %d figure(s) in %s.", len(figures), out_path)
        return df, figures


# ---------------------------------------------------------------------------
# Convenience Function
# ---------------------------------------------------------------------------
def compare_scenarios(
        input_dir: Path | str,
        output_dir: Path | str,
        metrics: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        train_sizes: Sequence[int] | None = None,
        ratios: Sequence[int | float] | None = None,
        synthesizers: Sequence[str] | None = None,
        include_churn_rate: bool = True,
        quality_filename: str = "synthetic_quality_summary.csv",
        reference_churn_rate: float | None = None,
        style: ScenarioPlotConfig | None = None,
        show: bool = False,
        save_aggregated_csv: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[int, str, str], plt.Figure]]:
    """
    One-call helper to load scenario folders and export configured ratio-comparison plots.
    """
    visualizer = ScenarioVisualizer(style=style)
    return visualizer.generate_all_plots(
        input_dir=input_dir,
        output_dir=output_dir,
        metrics=metrics,
        models=models,
        train_sizes=train_sizes,
        ratios=ratios,
        synthesizers=synthesizers,
        include_churn_rate=include_churn_rate,
        quality_filename=quality_filename,
        reference_churn_rate=reference_churn_rate,
        show=show,
        save_aggregated_csv=save_aggregated_csv,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare TSTR metrics and churn rates across synthetic-to-real scaling ratios."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Base folder containing <train_size>_gen_<synth_train_size> subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Folder where generated comparison figures will be saved.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["f1", "pr_auc", "balanced_accuracy"],
        help="Metrics to plot (e.g., precision recall f1 balanced_accuracy roc_auc pr_auc).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Classifier names to plot (default: all found in CSVs).",
    )
    parser.add_argument(
        "--train-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Train sizes to include (e.g., 100 500).",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=None,
        help="Synthetic-to-real ratios to include (e.g., 1 2 5 8 10).",
    )
    parser.add_argument(
        "--synthesizers",
        nargs="+",
        default=None,
        help="Optional subset of synthesizer names to plot.",
    )
    parser.add_argument(
        "--baseline-mode",
        choices=["line", "bar", "none"],
        default="line",
        help="How to display the 'original' baseline (default: line).",
    )
    parser.add_argument(
        "--skip-churn-rate",
        action="store_true",
        help="Skip generating churn_rate ratio plots from synthetic_quality_summary.csv.",
    )
    parser.add_argument(
        "--quality-filename",
        default="synthetic_quality_summary.csv",
        help="Filename inside each scenario folder containing synthesizer and churn_rate.",
    )
    parser.add_argument(
        "--reference-churn-rate",
        type=float,
        default=None,
        help="Optional reference real churn rate (e.g., 0.06) for the dashed baseline line.",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Include figure titles and x/y axis labels.",
    )
    parser.add_argument(
        "--churn-baseline-mode",
        choices=["bar", "line", "both", "none"],
        default="bar",
        help="How to display the original churn rate (default: bar).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    plot_style = ScenarioPlotConfig(
        original_baseline_mode=args.baseline_mode,
        churn_baseline_mode=args.churn_baseline_mode,
        show_labels=args.show_labels,
    )

    compare_scenarios(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        metrics=args.metrics,
        models=args.models,
        train_sizes=args.train_sizes,
        ratios=args.ratios,
        synthesizers=args.synthesizers,
        include_churn_rate=not args.skip_churn_rate,
        quality_filename=args.quality_filename,
        reference_churn_rate=args.reference_churn_rate,
        style=plot_style,
        show=False,
    )
