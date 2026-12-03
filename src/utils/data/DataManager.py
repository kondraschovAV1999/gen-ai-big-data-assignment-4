from typing import Sequence

import pandas as pd
from sdv.metadata import Metadata

from src.utils.config.config import PipelineConfig, logger, DEFAULT_DATE_COLS, DEFAULT_RAW_NUM_COLS, \
    DEFAULT_RAW_CAT_COLS, FEATURES
from src.utils.data.data import sample_splits, load, load_labels
from src.utils.data.features import aggregate, engineer_features


class KKBoxDataManager:
    """Handles loading, validating, cleaning, and user-level aggregation."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.total_secs_cap_: float | None = None
        self.last_test_ids_: pd.DataFrame | None = None

    def load_raw_splits(
        self,
        cached_test_ids: pd.DataFrame | None = None,
        cached_test_tx: pd.DataFrame | None = None,
        cached_labels: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Sample disjoint user splits and load transactions & labels via `src.utils.data`.

        If `cached_test_ids` and `cached_test_tx` are provided and match the sampled
        test user IDs, the expensive test transaction load is skipped.

        Returns:
            (train_transactions, test_transactions, y_train_df, y_test_df, all_labels_df)
        """
        logger.info(
            "Sampling user splits (train=%d, test=%d, churn_ratio=%.3f, seed=%d)...",
            self.config.train_size,
            self.config.test_size,
            self.config.churn_ratio,
            self.config.seed,
        )
        train_ids, test_ids = sample_splits(
            train_size=self.config.train_size,
            test_size=self.config.test_size,
            seed=self.config.seed,
            churn_ratio=self.config.churn_ratio,
        )
        self.last_test_ids_ = test_ids

        train_tx = load(
            train_ids["msno"].tolist(), cutoff_date=self.config.cutoff_date
        )

        # Reuse preloaded test transactions when the sampled test users are identical
        if (
            cached_test_tx is not None
            and cached_test_ids is not None
            and set(test_ids["msno"]) == set(cached_test_ids["msno"])
        ):
            logger.info(
                "Reusing cached raw test transactions (%d rows) — skipping disk/DB load.",
                len(cached_test_tx),
            )
            test_tx = cached_test_tx.copy()
        else:
            test_tx = load(
                test_ids["msno"].tolist(), cutoff_date=self.config.cutoff_date
            )

        labels = cached_labels.copy() if cached_labels is not None else load_labels()

        y_train = labels[labels["msno"].isin(train_tx["msno"])].copy()
        y_test = labels[labels["msno"].isin(test_tx["msno"])].copy()

        logger.info(
            "Loaded train: %d rows (%d users) | test: %d rows (%d users)",
            len(train_tx),
            train_tx["msno"].nunique(),
            len(test_tx),
            test_tx["msno"].nunique(),
        )
        return train_tx, test_tx, y_train, y_test, labels

    @staticmethod
    def validate_dataframe(
            df: pd.DataFrame,
            date_cols: Sequence[str] | None = DEFAULT_DATE_COLS,
            num_cols: Sequence[str] | None = DEFAULT_RAW_NUM_COLS,
            cat_cols: Sequence[str] | None = DEFAULT_RAW_CAT_COLS,
            metadata: Metadata | None = None,
            table_name: str | None = None,
            label: str = "Dataset",
            verbose: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Inspect date, numerical, and categorical columns plus optional SDV metadata."""
        present_dates = [c for c in (date_cols or []) if c in df.columns]
        present_nums = [c for c in (num_cols or []) if c in df.columns]
        present_cats = [c for c in (cat_cols or []) if c in df.columns]
        n_rows = len(df)
        reports: dict[str, pd.DataFrame] = {}

        if verbose:
            logger.info(
                "=== %s Validation: %s rows x %d columns ===",
                label,
                f"{n_rows:,}",
                df.shape[1],
            )

        # 1. Date columns
        if present_dates:
            date_rows = []
            for col in present_dates:
                s = df[col]
                na = int(s.isna().sum())
                date_rows.append(
                    {
                        "column": col,
                        "dtype": str(s.dtype),
                        "na_count": na,
                        "na_pct": round(na / n_rows * 100, 2) if n_rows else 0.0,
                        "min": s.min(),
                        "max": s.max(),
                        "nunique": int(s.nunique(dropna=True)),
                    }
                )
            reports["dates"] = pd.DataFrame(date_rows).set_index("column")

        # 2. Numerical columns
        if present_nums:
            num_rows = []
            for col in present_nums:
                s = df[col]
                na = int(s.isna().sum())
                is_num = pd.api.types.is_numeric_dtype(s)
                num_rows.append(
                    {
                        "column": col,
                        "dtype": str(s.dtype),
                        "na_count": na,
                        "neg_count": int((s < 0).sum()) if is_num else None,
                        "min": s.min() if is_num else None,
                        "mean": s.mean() if is_num else None,
                        "std": s.std() if is_num else None,
                        "p995": s.quantile(0.995) if is_num else None,
                        "max": s.max() if is_num else None,
                        "nunique": int(s.nunique(dropna=True)),
                    }
                )
            reports["numerical"] = pd.DataFrame(num_rows).set_index("column")

        # 3. Categorical columns
        if present_cats:
            cat_rows = []
            for col in present_cats:
                s = df[col]
                na = int(s.isna().sum())
                is_num = pd.api.types.is_numeric_dtype(s)
                cat_rows.append(
                    {
                        "column": col,
                        "dtype": str(s.dtype),
                        "na_count": na,
                        "neg_count": int((s < 0).sum()) if is_num else None,
                        "nunique": int(s.nunique(dropna=True)),
                        "min": s.min() if is_num else None,
                        "max": s.max() if is_num else None,
                        "top_value": s.mode().iloc[0] if not s.dropna().empty else None,
                    }
                )
            reports["categorical"] = pd.DataFrame(cat_rows).set_index("column")

        # 4. Optional SDV 2.x metadata check
        if metadata is not None:
            try:
                metadata.validate()
                if table_name is None:
                    raise ValueError(
                        "table_name is required when validating SDV 2.x table data."
                    )
                metadata.validate_table(data={table_name: df}, table_name=table_name)
                logger.info("SDV metadata and table validation passed for '%s'.", table_name)
            except Exception as exc:
                logger.error("SDV metadata validation failed: %s", exc)
                raise

        return reports

    def clean_transactions(
            self,
            df: pd.DataFrame,
            y_split: pd.DataFrame,
            fit_thresholds: bool = False,
    ) -> pd.DataFrame:
        """
        Clean raw transaction rows and align with split labels.

        - Fixes negative `total_secs` to 0.
        - Clips extreme upper `total_secs` tail using a threshold fitted on train only
          (`fit_thresholds=True`) and reused on test (`fit_thresholds=False`).
        - Replaces corrupted pre-2015 `membership_expire_date` values with
          `ref_expire_date` (`2015-01-01`) rather than NaT to avoid downstream crashes.
        """
        ref_date = pd.Timestamp(self.config.ref_expire_date)
        clean_df = pd.merge(df.copy(), y_split, on="msno")

        # 1. Fix negative total_secs and apply train-fitted upper clip threshold
        neg_secs = int((clean_df["total_secs"] < 0).sum())
        clean_df.loc[clean_df["total_secs"] < 0, "total_secs"] = 0

        if fit_thresholds or self.total_secs_cap_ is None:
            self.total_secs_cap_ = float(
                clean_df["total_secs"].quantile(self.config.total_secs_clip_quantile)
            )
            logger.info(
                "Fitted total_secs upper clip (p%.1f) on train: %.2f (zeroed %d negative rows)",
                self.config.total_secs_clip_quantile * 100,
                self.total_secs_cap_,
                neg_secs,
            )
        else:
            logger.info(
                "Applied train-fitted total_secs upper clip (%.2f) to split (zeroed %d negative rows)",
                self.total_secs_cap_,
                neg_secs,
            )

        clean_df["total_secs"] = clean_df["total_secs"].clip(upper=self.total_secs_cap_)

        # 2. Replace corrupted pre-ref_date membership_expire_date with ref_date
        clean_df["membership_expire_date"] = pd.to_datetime(
            clean_df["membership_expire_date"], errors="coerce"
        )
        bad_expire = (
                clean_df["membership_expire_date"].isna()
                | (clean_df["membership_expire_date"] < ref_date)
        )
        logger.info(
            "Corrupted/missing membership_expire_date rows replaced with %s: %d",
            self.config.ref_expire_date,
            int(bad_expire.sum()),
        )
        clean_df.loc[bad_expire, "membership_expire_date"] = ref_date

        return clean_df

    def make_user_level_dataset(
            self,
            transactions: pd.DataFrame,
            labels_by_user: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Engineer transaction features and aggregate to one row per user."""
        if transactions.empty:
            raise ValueError("No transaction rows were provided for aggregation.")

        tx_features = engineer_features(
            transactions, cutoff_date=self.config.cutoff_date
        )
        X = aggregate(tx_features)

        # Align labels by msno index, dropping users with unavailable labels
        y = labels_by_user.reindex(X.index)
        valid = y.notna()
        X = X.loc[valid].copy()
        y = y.loc[valid].astype(int).copy()

        # Enforce exact feature schema and numeric dtypes
        X = X.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce")
        return X, y

    def prepare_sdv_inputs(
            self,
            X_train: pd.DataFrame,
            y_train: pd.Series,
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], Metadata]:
        """
        Build the user-level SDV training table (excluding `msno`) and SDV 2.x Metadata.

        Returns:
            (fit_df, fit_data_dict, metadata)
        """
        real_user_train = X_train.copy()
        real_user_train[self.config.target_col] = y_train.reindex(
            real_user_train.index
        ).astype(int)
        real_user_train = real_user_train.reset_index(drop=True)

        assert "msno" not in real_user_train.columns, "User ID leaked into SDV table."
        assert real_user_train[self.config.target_col].notna().all()

        if self.config.sample_size is None:
            fit_df = real_user_train.copy()
        else:
            n_fit = min(int(self.config.sample_size), len(real_user_train))
            fit_df = real_user_train.sample(
                n=n_fit, random_state=self.config.seed
            ).copy()

        fit_data = {self.config.table_name: fit_df}

        metadata = Metadata.detect_from_dataframes(data=fit_data)
        for col in FEATURES:
            metadata.update_column(
                column_name=col,
                sdtype="numerical",
                table_name=self.config.table_name,
            )
        metadata.update_column(
            column_name=self.config.target_col,
            sdtype="categorical",
            table_name=self.config.table_name,
        )
        metadata.validate()

        metadata_path = self.config.output_dir / f"{self.config.table_name}_metadata.json"
        metadata.save_to_json(str(metadata_path), mode="overwrite")
        logger.info(
            "Prepared SDV table %s (churn=%.4f) and saved metadata to %s",
            fit_df.shape,
            fit_df[self.config.target_col].mean(),
            metadata_path,
        )
        return fit_df, fit_data, metadata
