"""Demand forecasting models, censoring-aware estimation, and uncertainty intervals (FR-02, FR-03, FR-05)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from canteen_planner.config import ProjectPaths, load_team_config
from canteen_planner.eda import FORBIDDEN_LEAKAGE_FEATURES


CATEGORICAL_FEATURES = ["item_id", "meal_slot", "price_band", "day_type", "weather_condition"]
NUMERIC_FEATURES = [
    "day_of_week",
    "is_weekend",
    "event_flag",
    "item_lag1_demand",
    "item_roll7_mean",
    "item_roll7_std",
    "item_dow_bucket_mean",
    "item_censored_rate_lag7",
]
MODEL_FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Explicit static check preventing target leakage in model inputs
assert not set(MODEL_FEATURE_COLUMNS).intersection(FORBIDDEN_LEAKAGE_FEATURES), "Leakage column in features!"


def build_causal_features(ledger_df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal lag/rolling features per item using only prior non-closed days."""
    df = ledger_df.copy()
    df["service_date_dt"] = pd.to_datetime(df["service_date"])
    df = df.sort_values(["item_id", "service_date_dt"]).reset_index(drop=True)

    df["day_of_week"] = df["service_date_dt"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Mask closed days when computing rolling historical demand so closures do not drag down forecasts (NFR-03)
    df["_active_demand"] = np.where(df["is_closed_day"], np.nan, df["estimated_unconstrained_demand"].astype(float))
    df["_active_censor"] = np.where(df["is_closed_day"], np.nan, df["is_censored"].astype(float))

    lag1_list = []
    roll7_mean_list = []
    roll7_std_list = []
    dow_mean_list = []
    censor7_list = []

    for _, grp in df.groupby("item_id", sort=False):
        dem_series = grp["_active_demand"]
        cen_series = grp["_active_censor"]
        # Forward-fill across closed days before shifting so lag-1 gets last OPEN service demand
        last_open = dem_series.ffill().shift(1)
        # Expanding/rolling on non-null prior values
        r_mean = dem_series.dropna().rolling(7, min_periods=1).mean().reindex(grp.index).ffill().shift(1)
        r_std = dem_series.dropna().rolling(7, min_periods=2).std().reindex(grp.index).ffill().shift(1)
        c_rate = cen_series.dropna().rolling(7, min_periods=1).mean().reindex(grp.index).ffill().shift(1)

        # Fallback for very first day of history: use item's initial training baseline or group median later
        lag1_list.append(last_open)
        roll7_mean_list.append(r_mean)
        roll7_std_list.append(r_std)
        censor7_list.append(c_rate)

        # Weekend vs weekday expanding mean strictly up to t-1
        dow_vals = []
        wkday_hist: list[float] = []
        wkend_hist: list[float] = []
        for idx_row, row in grp.iterrows():
            bucket = wkend_hist if row["is_weekend"] == 1 else wkday_hist
            dow_vals.append(float(np.mean(bucket)) if bucket else np.nan)
            if not np.isnan(row["_active_demand"]):
                bucket.append(float(row["_active_demand"]))
        dow_mean_list.append(pd.Series(dow_vals, index=grp.index))

    df["item_lag1_demand"] = pd.concat(lag1_list).reindex(df.index)
    df["item_roll7_mean"] = pd.concat(roll7_mean_list).reindex(df.index)
    df["item_roll7_std"] = pd.concat(roll7_std_list).reindex(df.index)
    df["item_dow_bucket_mean"] = pd.concat(dow_mean_list).reindex(df.index)
    df["item_censored_rate_lag7"] = pd.concat(censor7_list).reindex(df.index)

    # Clean initial-day NaNs using item's first active value (only needed on day 1 before lag exists; day 1 is inside train fold)
    item_defaults = df.groupby("item_id")["_active_demand"].transform("median").fillna(50.0)
    df["item_lag1_demand"] = df["item_lag1_demand"].fillna(item_defaults)
    df["item_roll7_mean"] = df["item_roll7_mean"].fillna(df["item_lag1_demand"])
    df["item_dow_bucket_mean"] = df["item_dow_bucket_mean"].fillna(df["item_roll7_mean"])
    df["item_roll7_std"] = df["item_roll7_std"].fillna(8.0)
    df["item_censored_rate_lag7"] = df["item_censored_rate_lag7"].fillna(0.0)

    df = df.drop(columns=["_active_demand", "_active_censor", "service_date_dt"])
    slot_order = {"Breakfast": 0, "Lunch": 1, "Snacks": 2}
    df["_slot_rank"] = df["meal_slot"].map(slot_order).fillna(9)
    df = df.sort_values(["service_date", "_slot_rank", "item_id"]).drop(columns=["_slot_rank"]).reset_index(drop=True)
    return df


@dataclass
class RollingSeasonalBaseline:
    """Simple, interpretable seasonal/rolling baseline using causal item weekday/weekend rolling stats."""

    item_global_means: dict[str, float]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in X.iterrows():
            r7 = float(row.get("item_roll7_mean", np.nan))
            dow_m = float(row.get("item_dow_bucket_mean", np.nan))
            fallback = float(self.item_global_means.get(str(row["item_id"]), 60.0))
            if np.isnan(dow_m) and np.isnan(r7):
                base = fallback
            elif np.isnan(dow_m):
                base = r7
            elif np.isnan(r7):
                base = dow_m
            else:
                base = 0.55 * dow_m + 0.45 * r7
            # Small seasonal event bump in baseline only if event_flag is set
            if int(row.get("event_flag", 0)) == 1:
                base *= 1.15
            preds.append(max(1.0, base))
        return np.asarray(preds, dtype=float)


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    wape = float(100.0 * np.sum(np.abs(y_true - y_pred)) / max(np.sum(np.abs(y_true)), 1.0))
    bias = float(np.mean(y_pred - y_true))
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "WAPE_pct": round(wape, 2),
        "Bias": round(bias, 3),
    }


def train_and_evaluate_models(
    ledger_df: pd.DataFrame,
    paths: ProjectPaths | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run chronological split, evaluate baseline & ML candidates, fit quantile intervals, and persist model."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()
    team_cfg = load_team_config(p)
    seed = int(team_cfg.get("random_seed", 20261005))

    feat_df = build_causal_features(ledger_df)
    active_df = feat_df.loc[~feat_df["is_closed_day"]].copy()

    unique_dates = sorted(active_df["service_date"].unique().tolist())
    if len(unique_dates) < 21:
        raise ValueError("Need at least 21 active service dates for chronological train/val/holdout splits.")

    # Chronological split: ~67% train, ~16.5% validation/calibration, ~16.5% holdout (last 7 active days)
    holdout_days = 7
    val_days = 7
    train_end_idx = max(14, len(unique_dates) - holdout_days - val_days)
    val_end_idx = len(unique_dates) - holdout_days

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[train_end_idx:val_end_idx])
    test_dates = set(unique_dates[val_end_idx:])

    train_df = active_df.loc[active_df["service_date"].isin(train_dates)].copy()
    val_df = active_df.loc[active_df["service_date"].isin(val_dates)].copy()
    test_df = active_df.loc[active_df["service_date"].isin(test_dates)].copy()

    X_train, y_train = train_df[MODEL_FEATURE_COLUMNS], train_df["estimated_unconstrained_demand"].to_numpy(dtype=float)
    X_val, y_val = val_df[MODEL_FEATURE_COLUMNS], val_df["estimated_unconstrained_demand"].to_numpy(dtype=float)
    X_test, y_test = test_df[MODEL_FEATURE_COLUMNS], test_df["estimated_unconstrained_demand"].to_numpy(dtype=float)

    # 1. Seasonal / Rolling Baseline
    item_means = train_df.groupby("item_id")["estimated_unconstrained_demand"].mean().to_dict()
    baseline_model = RollingSeasonalBaseline(item_global_means=item_means)

    # 2. Naive Censoring-Unaware Model (trained on raw units_sold instead of unconstrained demand for AT-01 contrast)
    naive_pipe = Pipeline(
        [
            ("prep", _make_preprocessor()),
            ("reg", GradientBoostingRegressor(random_state=seed, n_estimators=120, max_depth=3, min_samples_leaf=5)),
        ]
    )
    naive_pipe.fit(X_train, train_df["units_sold"].to_numpy(dtype=float))

    # 3. Candidate Censoring-Aware ML Models
    candidates: dict[str, Pipeline] = {
        "Ridge_CensoringAware": Pipeline(
            [("prep", _make_preprocessor()), ("reg", Ridge(alpha=2.0))]
        ),
        "RandomForest_CensoringAware": Pipeline(
            [
                ("prep", _make_preprocessor()),
                ("reg", RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=2, random_state=seed)),
            ]
        ),
        "GBR_CensoringAware": Pipeline(
            [
                ("prep", _make_preprocessor()),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=150, learning_rate=0.06, max_depth=3, min_samples_leaf=2, random_state=seed
                    ),
                ),
            ]
        ),
    }

    results_rows: list[dict[str, Any]] = []

    # Evaluate baseline and naive
    for name, val_pred, test_pred in [
        ("SeasonalRollingBaseline", baseline_model.predict(X_val), baseline_model.predict(X_test)),
        ("Naive_ObservedSales_GBR", naive_pipe.predict(X_val), naive_pipe.predict(X_test)),
    ]:
        vm = _compute_metrics(y_val, np.clip(val_pred, 0, None))
        tm = _compute_metrics(y_test, np.clip(test_pred, 0, None))
        results_rows.append(
            {
                "model_name": name,
                "censoring_aware": False if "Naive" in name else True,
                "val_MAE": vm["MAE"],
                "val_RMSE": vm["RMSE"],
                "val_WAPE_pct": vm["WAPE_pct"],
                "holdout_MAE": tm["MAE"],
                "holdout_RMSE": tm["RMSE"],
                "holdout_WAPE_pct": tm["WAPE_pct"],
                "holdout_Bias": tm["Bias"],
            }
        )

    best_name = ""
    best_val_mae = float("inf")
    best_pipe: Pipeline | None = None

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        val_pred = np.clip(pipe.predict(X_val), 0, None)
        test_pred = np.clip(pipe.predict(X_test), 0, None)
        vm = _compute_metrics(y_val, val_pred)
        tm = _compute_metrics(y_test, test_pred)
        results_rows.append(
            {
                "model_name": name,
                "censoring_aware": True,
                "val_MAE": vm["MAE"],
                "val_RMSE": vm["RMSE"],
                "val_WAPE_pct": vm["WAPE_pct"],
                "holdout_MAE": tm["MAE"],
                "holdout_RMSE": tm["RMSE"],
                "holdout_WAPE_pct": tm["WAPE_pct"],
                "holdout_Bias": tm["Bias"],
            }
        )
        if vm["MAE"] < best_val_mae:
            best_val_mae = vm["MAE"]
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None

    # Refit quantile regressors on Train+Val? No—fit quantile regressors on Train, calibrate conformal margins on Val,
    # then evaluate honestly on Holdout, and finally store production model trained on Train+Val (or store split-verified model + refit).
    # Let's keep holdout completely untouched for the reported holdout metrics!
    q10_pipe = Pipeline(
        [
            ("prep", _make_preprocessor()),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.10, n_estimators=120, learning_rate=0.06, max_depth=3, min_samples_leaf=5, random_state=seed
                ),
            ),
        ]
    )
    q90_pipe = Pipeline(
        [
            ("prep", _make_preprocessor()),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.90, n_estimators=120, learning_rate=0.06, max_depth=3, min_samples_leaf=5, random_state=seed
                ),
            ),
        ]
    )
    q10_pipe.fit(X_train, y_train)
    q90_pipe.fit(X_train, y_train)

    # Conformalized Quantile Regression (CQR) adjustment on validation fold for calibrated 80% intervals (P10..P90)
    val_p50 = np.clip(best_pipe.predict(X_val), 1.0, None)
    val_p10 = np.minimum(np.clip(q10_pipe.predict(X_val), 0.0, None), val_p50)
    val_p90 = np.maximum(np.clip(q90_pipe.predict(X_val), 1.0, None), val_p50)
    nonconformity = np.maximum(val_p10 - y_val, y_val - val_p90)
    cqr_margin = float(max(0.0, np.quantile(nonconformity, 0.80)))

    # Evaluate intervals and by-item errors on untouched holdout fold
    test_p50 = np.clip(best_pipe.predict(X_test), 1.0, None)
    test_p10 = np.clip(np.minimum(q10_pipe.predict(X_test) - cqr_margin, test_p50 - 2.0), 0.0, None)
    test_p90 = np.maximum(q90_pipe.predict(X_test) + cqr_margin, test_p50 + 2.0)
    test_baseline = baseline_model.predict(X_test)
    test_naive = np.clip(naive_pipe.predict(X_test), 0.0, None)

    holdout_df = test_df.copy()
    holdout_df["baseline_pred"] = np.round(test_baseline, 1)
    holdout_df["naive_observed_pred"] = np.round(test_naive, 1)
    holdout_df["pred_p10"] = np.round(test_p10, 1)
    holdout_df["pred_p50"] = np.round(test_p50, 1)
    holdout_df["pred_p90"] = np.round(test_p90, 1)
    holdout_df["abs_error"] = np.abs(holdout_df["estimated_unconstrained_demand"] - holdout_df["pred_p50"]).round(2)
    holdout_df["signed_error"] = (holdout_df["pred_p50"] - holdout_df["estimated_unconstrained_demand"]).round(2)
    holdout_df["within_p10_p90"] = (
        (holdout_df["estimated_unconstrained_demand"] >= holdout_df["pred_p10"])
        & (holdout_df["estimated_unconstrained_demand"] <= holdout_df["pred_p90"])
    )

    interval_coverage_pct = round(100.0 * float(holdout_df["within_p10_p90"].mean()), 2)

    # Residual sigma per item for parametric Newsvendor safety calculation
    val_residuals = y_val - val_p50
    val_with_res = val_df[["item_id"]].copy()
    val_with_res["res"] = val_residuals
    per_item_sigma = (
        val_with_res.groupby("item_id")["res"]
        .apply(lambda s: float(max(4.0, np.sqrt(np.mean(s**2)))))
        .to_dict()
    )

    results_df = pd.DataFrame(results_rows).sort_values("holdout_MAE").reset_index(drop=True)

    # Generate Model Comparison & Forecast Interval Plot (Fig 4)
    fig4_path = p.figures_dir / "fig4_baseline_vs_model_holdout.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    sns.barplot(data=results_df, y="model_name", x="holdout_MAE", hue="model_name", legend=False, ax=axes[0], palette="viridis")
    axes[0].set_title("Fig 4A. Holdout MAE: Baseline vs. Candidate ML Models")
    axes[0].set_xlabel("Holdout Mean Absolute Error (Units)")
    axes[0].set_ylabel("")
    axes[0].set_xlim(0, float(results_df["holdout_MAE"].max()) * 1.18)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)

    # Plot holdout P10-P90 uncertainty bands for top staple item VEG_THALI
    sample_item = "VEG_THALI"
    sub = holdout_df.loc[holdout_df["item_id"] == sample_item].sort_values("service_date")
    if not sub.empty:
        axes[1].fill_between(sub["service_date"], sub["pred_p10"], sub["pred_p90"], color="#aec7e8", alpha=0.45, label="P10-P90 Interval")
        axes[1].plot(sub["service_date"], sub["pred_p50"], marker="o", color="#1f77b4", label="ML Forecast (P50)")
        axes[1].plot(sub["service_date"], sub["baseline_pred"], linestyle="--", color="#ff7f0e", label="Rolling Baseline")
        axes[1].plot(sub["service_date"], sub["estimated_unconstrained_demand"], marker="D", color="#2ca02c", label="Actual Est. Demand")
        axes[1].set_title(f"Fig 4B. Holdout Forecast Intervals ({sample_item})")
        axes[1].set_xlabel("Holdout Service Date")
        axes[1].set_ylabel("Units")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig4_path, dpi=180)
    plt.close(fig)

    # Per-item holdout error breakdown (CP-3)
    by_item_errors = (
        holdout_df.groupby(["item_id", "item_name", "meal_slot"], as_index=False)
        .agg(
            holdout_services=("service_date", "count"),
            actual_mean=("estimated_unconstrained_demand", "mean"),
            baseline_MAE=("baseline_pred", lambda s: float(mean_absolute_error(holdout_df.loc[s.index, "estimated_unconstrained_demand"], s))),
            model_MAE=("abs_error", "mean"),
            interval_coverage_pct=("within_p10_p90", lambda s: 100.0 * float(s.mean())),
        )
    )
    for c in ("actual_mean", "baseline_MAE", "model_MAE", "interval_coverage_pct"):
        by_item_errors[c] = by_item_errors[c].round(2)

    artifact = {
        "model_version": team_cfg.get("model_version", "demand_model_v1"),
        "selected_model_name": best_name,
        "point_model": best_pipe,
        "q10_model": q10_pipe,
        "q90_model": q90_pipe,
        "baseline_model": baseline_model,
        "naive_observed_model": naive_pipe,
        "cqr_margin": cqr_margin,
        "per_item_sigma": per_item_sigma,
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "split_dates": {
            "train": sorted(list(train_dates)),
            "validation": sorted(list(val_dates)),
            "holdout": sorted(list(test_dates)),
        },
        "interval_coverage_pct": interval_coverage_pct,
    }

    if save_artifacts:
        joblib.dump(artifact, p.model_artifact)
        meta_out = {
            "model_version": artifact["model_version"],
            "selected_model_name": best_name,
            "cqr_margin": round(cqr_margin, 3),
            "interval_coverage_pct": interval_coverage_pct,
            "per_item_sigma": {k: round(v, 2) for k, v in per_item_sigma.items()},
            "split_counts": {"train": len(train_df), "val": len(val_df), "holdout": len(test_df)},
            "feature_columns": MODEL_FEATURE_COLUMNS,
        }
        with p.model_metadata.open("w", encoding="utf-8") as fh:
            json.dump(meta_out, fh, indent=2)
        results_df.to_csv(p.reports_dir / "results_table.csv", index=False)
        holdout_df.to_csv(p.reports_dir / "holdout_errors.csv", index=False)
        by_item_errors.to_csv(p.reports_dir / "holdout_errors_by_item.csv", index=False)

    return {
        "artifact": artifact,
        "results_df": results_df,
        "holdout_df": holdout_df,
        "by_item_errors": by_item_errors,
        "interval_coverage_pct": interval_coverage_pct,
        "figure_path": str(fig4_path),
    }


def load_model_artifact(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Load the saved demand model artifact from disk."""
    p = paths or ProjectPaths.from_root()
    return joblib.load(p.model_artifact)


def predict_demand_with_intervals(artifact: dict[str, Any], features_df: pd.DataFrame) -> pd.DataFrame:
    """Predict point forecast, P10/P50/P90 uncertainty intervals, baseline, and naive reference."""
    X = features_df[MODEL_FEATURE_COLUMNS]
    p50 = np.clip(artifact["point_model"].predict(X), 1.0, None)
    cqr = float(artifact["cqr_margin"])
    p10 = np.clip(np.minimum(artifact["q10_model"].predict(X) - cqr, p50 - 2.0), 0.0, None)
    p90 = np.maximum(artifact["q90_model"].predict(X) + cqr, p50 + 2.0)
    baseline = artifact["baseline_model"].predict(X)
    naive = np.clip(artifact["naive_observed_model"].predict(X), 1.0, None)

    out = features_df.copy()
    out["baseline_pred"] = np.round(baseline, 1)
    out["naive_observed_pred"] = np.round(naive, 1)
    out["pred_p10"] = np.round(p10, 1)
    out["pred_p50"] = np.round(p50, 1)
    out["pred_p90"] = np.round(p90, 1)
    out["uncertainty_width"] = np.round(p90 - p10, 1)
    out["item_sigma"] = out["item_id"].map(artifact["per_item_sigma"]).fillna(10.0)
    return out
