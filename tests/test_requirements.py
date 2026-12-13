"""Requirement-to-test verification suite for ML-05 Smart Canteen Food Waste Planner."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from canteen_planner.acceptance import (
    run_at01_censoring_check,
    run_at02_event_cancellation,
    run_at03_shortage_penalty_sensitivity,
)
from canteen_planner.cli import main as cli_main, run_full_pipeline
from canteen_planner.config import ProjectPaths, load_item_cost_matrix
from canteen_planner.data_generator import generate_synthetic_dataset
from canteen_planner.eda import FORBIDDEN_LEAKAGE_FEATURES
from canteen_planner.modeling import (
    MODEL_FEATURE_COLUMNS,
    build_causal_features,
    predict_demand_with_intervals,
    train_and_evaluate_models,
)
from canteen_planner.optimizer import compute_safe_quantity_row, forecast_upcoming_service
from canteen_planner.overrides import apply_manager_overrides, load_manager_overrides, save_closure_override, save_manager_override
from canteen_planner.reconciliation import reconcile_inventory_ledger
from canteen_planner.simulator import simulate_three_policies


@pytest.fixture()
def isolated_paths(tmp_path: Path) -> ProjectPaths:
    """Create an isolated temporary project root with copied config files."""
    repo_root = ProjectPaths.from_root().root
    shutil.copytree(repo_root / "config", tmp_path / "config")
    p = ProjectPaths.from_root(tmp_path)
    p.ensure_dirs()
    generate_synthetic_dataset(paths=p, overwrite=True)
    return p


def test_fr01_reconciliation_and_disposal(isolated_paths: ProjectPaths) -> None:
    """FR-01: Verify prepared = sold + leftover when no disposal is documented, plus disposal & mismatch flagging."""
    ledger, summary = reconcile_inventory_ledger(paths=isolated_paths, apply_closures=True, save_outputs=True)
    assert summary["reconciled_exact_count"] > 300
    assert summary["reconciled_with_disposal_count"] == 1
    assert summary["mismatch_flagged_count"] == 1
    mismatch = ledger.loc[ledger["reconciliation_status"] == "MISMATCH_FLAGGED"]
    assert len(mismatch) == 1
    assert int(mismatch.iloc[0]["reconciliation_diff"]) != 0


def test_fr02_baseline_and_candidate_models_and_no_leakage(isolated_paths: ProjectPaths) -> None:
    """FR-02 & T3: Verify baseline + candidate ML models train chronologically with zero target leakage."""
    assert not set(MODEL_FEATURE_COLUMNS).intersection(FORBIDDEN_LEAKAGE_FEATURES)
    ledger, _ = reconcile_inventory_ledger(paths=isolated_paths, apply_closures=True, save_outputs=True)
    train_res = train_and_evaluate_models(ledger, paths=isolated_paths, save_artifacts=True)
    results = train_res["results_df"]
    assert "SeasonalRollingBaseline" in set(results["model_name"])
    assert len(results) >= 4
    assert isolated_paths.model_artifact.exists()


def test_fr03_safe_quantity_and_censoring(isolated_paths: ProjectPaths) -> None:
    """FR-03: Verify Newsvendor critical fractile yields lower buffer for expensive perishables than staples."""
    ledger, summary = reconcile_inventory_ledger(paths=isolated_paths, apply_closures=True, save_outputs=True)
    assert summary["censored_service_count"] > 0
    assert summary["spot_calibrated_uplift_factor"] > 1.0

    staple = compute_safe_quantity_row(
        pred_p10=95, pred_p50=115, pred_p90=135, item_sigma=12,
        waste_penalty=18, shortage_penalty=24, shelf_life_slots=1,
        can_carryover=False, min_batch_prep=20, max_safe_prep=220,
    )
    perishable = compute_safe_quantity_row(
        pred_p10=55, pred_p50=70, pred_p90=85, item_sigma=12,
        waste_penalty=82, shortage_penalty=62, shelf_life_slots=1,
        can_carryover=False, min_batch_prep=15, max_safe_prep=135,
    )
    assert staple["critical_fractile"] > 0.5
    assert staple["recommended_prep_qty"] > 115
    assert perishable["critical_fractile"] < 0.5
    assert perishable["recommended_prep_qty"] < 70


def test_fr04_three_policy_cost_simulation(isolated_paths: ProjectPaths) -> None:
    """FR-04: Simulate waste cost and lost-sales cost across three policies."""
    out = run_full_pipeline(paths=isolated_paths)
    sim_df = out["simulation_summary"]
    policies = sim_df["policy"].tolist()
    assert len([x for x in policies if x.startswith(("1.", "2.", "3."))]) == 3
    assert {"total_waste_cost", "total_lost_sales_cost", "total_penalty_cost"}.issubset(sim_df.columns)


def test_fr05_uncertainty_and_manager_override(isolated_paths: ProjectPaths) -> None:
    """FR-05: Verify per-item P10-P90 uncertainty intervals and manager override persistence."""
    out = run_full_pipeline(paths=isolated_paths)
    ledger = pd.read_csv(isolated_paths.reconciled_ledger)
    calendar = pd.read_csv(isolated_paths.event_calendar)
    from canteen_planner.modeling import load_model_artifact

    artifact = load_model_artifact(isolated_paths)
    plan = forecast_upcoming_service(ledger, calendar, artifact, target_date="2026-10-14", paths=isolated_paths)
    assert (plan["pred_p90"] >= plan["pred_p50"]).all()
    assert (plan["pred_p50"] >= plan["pred_p10"]).all()

    # Empty overrides must still compute final_expected_*_cost columns for dashboard rendering
    empty_merged = apply_manager_overrides(plan, load_manager_overrides(isolated_paths))
    assert {
        "final_prep_qty",
        "final_expected_waste_cost",
        "final_expected_shortage_cost",
        "final_expected_total_cost",
        "override_safety_warning",
    }.issubset(empty_merged.columns)
    assert bool((~empty_merged["is_overridden"]).all())

    rec_val = int(plan.loc[plan["item_id"] == "VEG_THALI", "recommended_prep_qty"].iloc[0])
    save_manager_override(
        service_date="2026-10-14",
        meal_slot="Lunch",
        item_id="VEG_THALI",
        model_recommended_qty=rec_val,
        manager_override_qty=rec_val + 15,
        reason="Department seminar expected extra turnout",
        paths=isolated_paths,
    )
    ovr_df = load_manager_overrides(isolated_paths)
    merged = apply_manager_overrides(plan, ovr_df)
    row = merged.loc[merged["item_id"] == "VEG_THALI"].iloc[0]
    assert bool(row["is_overridden"]) is True
    assert int(row["final_prep_qty"]) == rec_val + 15


def test_nfr01_shelf_life_and_safety_guardrails() -> None:
    """NFR-01: Extreme shortage penalty cannot push 1-slot perishable quantity beyond max_safe_prep."""
    res = compute_safe_quantity_row(
        pred_p10=90, pred_p50=120, pred_p90=145, item_sigma=20,
        waste_penalty=40, shortage_penalty=500, shelf_life_slots=1,
        can_carryover=False, min_batch_prep=15, max_safe_prep=135,
        shortage_multiplier=3.0,
    )
    assert res["recommended_prep_qty"] <= 135
    assert res["guardrail_triggered"] is True


def test_nfr02_declared_assumptions_and_horizon(isolated_paths: ProjectPaths) -> None:
    """NFR-02: Verify savings estimates explicitly declare currency, costs, assumptions, and horizon."""
    ledger, _ = reconcile_inventory_ledger(paths=isolated_paths, apply_closures=True, save_outputs=True)
    train_res = train_and_evaluate_models(ledger, paths=isolated_paths, save_artifacts=True)
    feats = build_causal_features(ledger)
    holdout_dates = set(train_res["artifact"]["split_dates"]["holdout"])
    holdout_preds = predict_demand_with_intervals(
        train_res["artifact"],
        feats.loc[feats["service_date"].isin(holdout_dates) & (~feats["is_closed_day"])],
    )
    sim = simulate_three_policies(holdout_preds, paths=isolated_paths, save_outputs=True)
    disc = sim["disclosure"]
    assert disc["currency"] == "INR"
    assert disc["active_days_in_horizon"] == 7
    assert len(disc["assumptions"]) >= 4
    assert len(disc["item_cost_table"]) == len(load_item_cost_matrix(isolated_paths))


def test_nfr03_manual_closure_day_correction(isolated_paths: ProjectPaths) -> None:
    """NFR-03: Verify manual closure overrides mark and exclude unusual closure dates from active demand."""
    save_closure_override(
        service_date="2026-09-22",
        is_closed=True,
        reason="Unexpected municipal bandh closure",
        paths=isolated_paths,
    )
    ledger, summary = reconcile_inventory_ledger(paths=isolated_paths, apply_closures=True, save_outputs=True)
    assert "2026-09-22" in summary["closed_dates"]
    closed_rows = ledger.loc[ledger["service_date"] == "2026-09-22"]
    assert bool(closed_rows["is_closed_day"].all()) is True
    assert bool((closed_rows["day_type"] == "Closure").all()) is True


def test_at01_censored_bestseller_uplift(isolated_paths: ProjectPaths) -> None:
    """AT-01: Best-selling items selling out early are not treated as unconstrained demand."""
    run_full_pipeline(paths=isolated_paths)
    ledger = pd.read_csv(isolated_paths.reconciled_ledger)
    from canteen_planner.modeling import load_model_artifact

    artifact = load_model_artifact(isolated_paths)
    at01 = run_at01_censoring_check(ledger, artifact)
    assert at01["passed"] is True
    assert at01["checks"]["observed_sales_not_fabricated"] is True
    assert at01["checks"]["censoring_aware_pred_gt_naive_observed"] is True


def test_at02_event_cancellation_response(isolated_paths: ProjectPaths) -> None:
    """AT-02: Cancelling a planned event reduces recommended prep advice."""
    run_full_pipeline(paths=isolated_paths)
    ledger = pd.read_csv(isolated_paths.reconciled_ledger)
    calendar = pd.read_csv(isolated_paths.event_calendar)
    from canteen_planner.modeling import load_model_artifact

    artifact = load_model_artifact(isolated_paths)
    at02 = run_at02_event_cancellation(ledger, calendar, artifact, paths=isolated_paths)
    assert at02["passed"] is True
    assert at02["metrics"]["total_prep_qty_cancelled"] < at02["metrics"]["total_prep_qty_with_event"]


def test_at03_shortage_penalty_tradeoff(isolated_paths: ProjectPaths) -> None:
    """AT-03: Changing shortage penalty shifts prep quantity and waste/shortage trade-off monotonically."""
    run_full_pipeline(paths=isolated_paths)
    ledger = pd.read_csv(isolated_paths.reconciled_ledger)
    calendar = pd.read_csv(isolated_paths.event_calendar)
    from canteen_planner.modeling import load_model_artifact

    artifact = load_model_artifact(isolated_paths)
    at03 = run_at03_shortage_penalty_sensitivity(ledger, calendar, artifact, paths=isolated_paths)
    assert at03["passed"] is True


def test_cli_graceful_error_handling() -> None:
    """T6: CLI rejects invalid item IDs or negative quantities cleanly with non-zero exit code."""
    rc_bad_qty = cli_main(["override", "--date", "2026-10-14", "--slot", "Lunch", "--item", "VEG_THALI", "--qty", "-5", "--reason", "test"])
    assert rc_bad_qty != 0
    rc_bad_item = cli_main(["override", "--date", "2026-10-14", "--slot", "Lunch", "--item", "INVALID_ITEM", "--qty", "10", "--reason", "test"])
    assert rc_bad_item != 0


def test_t6_streamlit_dashboard_renders_cleanly(isolated_paths: ProjectPaths) -> None:
    """T6: Verify structured app modules compile, initialize artifacts, scrub ML jargon, and run end-to-end."""
    import importlib.util
    import py_compile
    import re

    app_dir = ProjectPaths.from_root().root / "app"
    for py_file in app_dir.rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)

    dashboard_path = app_dir / "dashboard.py"
    spec = importlib.util.spec_from_file_location("canteen_dashboard", str(dashboard_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)
    assert callable(mod.ensure_app_ready)
    mod.ensure_app_ready(isolated_paths)
    assert isolated_paths.reconciled_ledger.exists()
    assert isolated_paths.model_artifact.exists()

    # Verify UI display labels contain zero ML / model jargon
    from app.services.planner_service import METHOD_DISPLAY_MAP, POLICY_DISPLAY_MAP

    for display_label in list(METHOD_DISPLAY_MAP.values()) + list(POLICY_DISPLAY_MAP.values()):
        assert not re.search(r"\b(ml|model|randomforest|gbr|ridge)\b", display_label, re.IGNORECASE)

    # Execute all 5 pages end-to-end (including empty overrides state)
    mod.main(paths=isolated_paths, execute_all_pages=True)

