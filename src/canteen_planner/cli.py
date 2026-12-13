"""Command-line interface for the Smart Canteen Food Waste Planner (T6)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import pandas as pd

from canteen_planner.acceptance import run_all_acceptance_tests
from canteen_planner.config import ProjectPaths, load_item_cost_matrix, load_team_config
from canteen_planner.data_generator import generate_synthetic_dataset
from canteen_planner.eda import run_eda_and_validity
from canteen_planner.modeling import (
    build_causal_features,
    load_model_artifact,
    predict_demand_with_intervals,
    train_and_evaluate_models,
)
from canteen_planner.optimizer import forecast_upcoming_service
from canteen_planner.overrides import (
    apply_manager_overrides,
    load_manager_overrides,
    save_closure_override,
    save_manager_override,
)
from canteen_planner.reconciliation import reconcile_inventory_ledger
from canteen_planner.simulator import simulate_three_policies


def run_full_pipeline(paths: ProjectPaths | None = None, regenerate_raw: bool = False) -> dict[str, object]:
    """Run full pipeline: raw generation (if needed), reconciliation, EDA, training, simulation, and ATs."""
    p = paths or ProjectPaths.from_root()
    p.ensure_dirs()

    if regenerate_raw or not p.raw_daily_log.exists():
        generate_synthetic_dataset(paths=p, overwrite=True)

    ledger_df, rec_summary = reconcile_inventory_ledger(paths=p, apply_closures=True, save_outputs=True)
    eda_summary = run_eda_and_validity(ledger_df, rec_summary, paths=p)
    train_res = train_and_evaluate_models(ledger_df, paths=p, save_artifacts=True)

    holdout_feats = build_causal_features(ledger_df)
    holdout_dates = set(train_res["artifact"]["split_dates"]["holdout"])
    holdout_rows = holdout_feats.loc[holdout_feats["service_date"].isin(holdout_dates) & (~holdout_feats["is_closed_day"])]
    holdout_preds = predict_demand_with_intervals(train_res["artifact"], holdout_rows)

    sim_res = simulate_three_policies(holdout_preds, paths=p, save_outputs=True)
    calendar_df = pd.read_csv(p.event_calendar)
    at_res = run_all_acceptance_tests(ledger_df, calendar_df, train_res["artifact"], paths=p, save_outputs=True)

    return {
        "reconciliation": rec_summary,
        "eda": eda_summary,
        "results_table": train_res["results_df"],
        "simulation_summary": sim_res["summary_df"],
        "acceptance": at_res,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canteen-planner",
        description="ML-05 Smart Canteen Food Waste Planner CLI (Reconciliation, Forecasting, Simulation, Overrides)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-all", help="Execute full end-to-end pipeline, models, simulation, and acceptance tests.")
    p_run.add_argument("--regenerate-raw", action="store_true", help="Regenerate synthetic raw logs before running.")

    p_fc = sub.add_parser("forecast", help="Forecast demand and recommend safe prep quantities for a service date.")
    p_fc.add_argument("--date", required=True, help="Target service date (YYYY-MM-DD).")
    p_fc.add_argument("--event", type=int, choices=[0, 1], default=None, help="Override event_flag (0=off, 1=on).")
    p_fc.add_argument("--weather", choices=["Clear", "Humid", "Rainy"], default=None, help="Override weather condition.")
    p_fc.add_argument("--shortage-mult", type=float, default=1.0, help="Shortage penalty multiplier (e.g. 0.5, 1.0, 2.0).")
    p_fc.add_argument("--waste-mult", type=float, default=1.0, help="Waste penalty multiplier.")
    p_fc.add_argument("--strict-perishable", action="store_true", help="Enforce strict 1-slot perishability across all items.")

    p_ovr = sub.add_parser("override", help="Record a manager prep quantity override (FR-05).")
    p_ovr.add_argument("--date", required=True, help="Service date (YYYY-MM-DD).")
    p_ovr.add_argument("--slot", required=True, choices=["Breakfast", "Lunch", "Snacks"], help="Meal slot.")
    p_ovr.add_argument("--item", required=True, help="Item ID (e.g. VEG_THALI).")
    p_ovr.add_argument("--qty", type=int, required=True, help="Manager override quantity.")
    p_ovr.add_argument("--reason", required=True, help="Operational reason for override.")

    p_cls = sub.add_parser("mark-closure", help="Manually mark or clear an unusual closure day (NFR-03).")
    p_cls.add_argument("--date", required=True, help="Service date (YYYY-MM-DD).")
    p_cls.add_argument("--closed", choices=["true", "false"], required=True, help="Closure status.")
    p_cls.add_argument("--reason", required=True, help="Reason for unusual closure or reopening.")

    sub.add_parser("acceptance-tests", help="Run AT-01, AT-02, AT-03 verification tests.")
    sub.add_parser("build-report", help="Generate mandatory final_report.pdf from verified pipeline artifacts.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root()

    try:
        if args.command == "run-all":
            out = run_full_pipeline(paths=paths, regenerate_raw=bool(args.regenerate_raw))
            print("=== RECONCILIATION SUMMARY (FR-01 / NFR-03) ===")
            print(json.dumps(out["reconciliation"], indent=2))
            print("\n=== MODEL COMPARISON (FR-02) ===")
            print(out["results_table"].to_string(index=False))
            print("\n=== THREE-POLICY SIMULATION (FR-04 / NFR-02) ===")
            print(out["simulation_summary"].to_string(index=False))
            print(f"\n=== ACCEPTANCE TESTS PASSED: {out['acceptance']['all_acceptance_tests_passed']} ===")
            return 0 if out["acceptance"]["all_acceptance_tests_passed"] else 1

        if args.command == "forecast":
            if not paths.model_artifact.exists() or not paths.reconciled_ledger.exists():
                run_full_pipeline(paths=paths)
            ledger_df = pd.read_csv(paths.reconciled_ledger)
            calendar_df = pd.read_csv(paths.event_calendar)
            artifact = load_model_artifact(paths)
            plan = forecast_upcoming_service(
                ledger_df,
                calendar_df,
                artifact,
                target_date=args.date,
                event_flag_override=args.event,
                weather_override=args.weather,
                shortage_multiplier=args.shortage_mult,
                waste_multiplier=args.waste_mult,
                strict_single_slot_perishability=bool(args.strict_perishable),
                paths=paths,
            )
            overrides = load_manager_overrides(paths)
            plan = apply_manager_overrides(plan, overrides)
            cols = [
                "meal_slot",
                "item_id",
                "pred_p10",
                "pred_p50",
                "pred_p90",
                "critical_fractile",
                "recommended_prep_qty",
                "final_prep_qty",
                "guardrail_note",
                "override_safety_warning",
            ]
            team_cfg = load_team_config(paths)
            print(f"Forecast & Prep Plan for {args.date} | Model: {artifact['selected_model_name']} | Currency: {team_cfg['currency_symbol']}")
            print(plan[cols].to_string(index=False))
            print("Note: No automated food-safety judgments; shelf-life & batch caps enforced per NFR-01.")
            return 0

        if args.command == "override":
            if args.qty < 0:
                print("Error: Override quantity cannot be negative.", file=sys.stderr)
                return 2
            items_df = load_item_cost_matrix(paths)
            if args.item.upper() not in set(items_df["item_id"]):
                print(f"Error: Unknown item_id '{args.item}'. Valid: {sorted(items_df['item_id'].tolist())}", file=sys.stderr)
                return 2
            rec_qty = 0
            if paths.model_artifact.exists() and paths.reconciled_ledger.exists():
                ledger_df = pd.read_csv(paths.reconciled_ledger)
                calendar_df = pd.read_csv(paths.event_calendar)
                artifact = load_model_artifact(paths)
                plan = forecast_upcoming_service(ledger_df, calendar_df, artifact, target_date=args.date, paths=paths)
                m = plan.loc[plan["item_id"] == args.item.upper()]
                if not m.empty:
                    rec_qty = int(m.iloc[0]["recommended_prep_qty"])
            df_ovr = save_manager_override(
                service_date=args.date,
                meal_slot=args.slot,
                item_id=args.item,
                model_recommended_qty=rec_qty,
                manager_override_qty=args.qty,
                reason=args.reason,
                paths=paths,
            )
            print(f"Saved manager override ({len(df_ovr)} total override rows).")
            return 0

        if args.command == "mark-closure":
            is_closed = args.closed == "true"
            save_closure_override(service_date=args.date, is_closed=is_closed, reason=args.reason, paths=paths)
            _, rec_summary = reconcile_inventory_ledger(paths=paths, apply_closures=True, save_outputs=True)
            print(f"Updated closure override for {args.date} (is_closed={is_closed}). Closed dates: {rec_summary['closed_dates']}")
            return 0

        if args.command == "acceptance-tests":
            if not paths.model_artifact.exists() or not paths.reconciled_ledger.exists():
                run_full_pipeline(paths=paths)
            ledger_df = pd.read_csv(paths.reconciled_ledger)
            calendar_df = pd.read_csv(paths.event_calendar)
            artifact = load_model_artifact(paths)
            res = run_all_acceptance_tests(ledger_df, calendar_df, artifact, paths=paths, save_outputs=True)
            print(json.dumps(res, indent=2))
            return 0 if res["all_acceptance_tests_passed"] else 1

        if args.command == "build-report":
            from canteen_planner.report_builder import build_final_report_pdf

            pdf_path = build_final_report_pdf(paths=paths)
            print(f"Generated mandatory final report: {pdf_path}")
            return 0

    except Exception as exc:  # Graceful CLI error handling (T6)
        print(f"Command failed gracefully: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
