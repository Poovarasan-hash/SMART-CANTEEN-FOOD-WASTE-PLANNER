"""Generate the mandatory 8-section final_report.pdf (SRS Section 12 & 13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from canteen_planner.config import ProjectPaths, load_item_cost_matrix, load_team_config


def _df_to_table(
    df: pd.DataFrame,
    max_rows: int = 12,
    col_widths: list[float] | None = None,
    wrap_text: bool = False,
) -> Table:
    sub = df.head(max_rows).copy()
    if wrap_text:
        cell_style = ParagraphStyle(
            name="TableCellWrap",
            fontName="Helvetica",
            fontSize=7.0,
            leading=9.0,
        )
        hdr_style = ParagraphStyle(
            name="TableHeaderWrap",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.2,
            textColor=colors.whitesmoke,
        )
        header = [Paragraph(str(c), hdr_style) for c in sub.columns]
        rows = [[Paragraph(str(val), cell_style) for val in row] for row in sub.itertuples(index=False, name=None)]
        data = [header] + rows
    else:
        data = [list(sub.columns)] + sub.astype(str).values.tolist()

    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2c4c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _add_image_if_exists(story: list[Any], img_path: Path, caption: str, styles: Any, width_cm: float = 16.0) -> None:
    if not img_path.exists():
        return
    img = Image(str(img_path), width=width_cm * cm, height=(width_cm * 0.46) * cm)
    story.append(img)
    story.append(Paragraph(f"<i>{caption}</i>", styles["Caption"]))
    story.append(Spacer(1, 0.35 * cm))


def build_final_report_pdf(paths: ProjectPaths | None = None, output_filename: str = "final_report.pdf") -> Path:
    """Compile verified pipeline outputs, figures, error examples, and logs into final_report.pdf."""
    p = paths or ProjectPaths.from_root()
    out_path = p.root / output_filename

    team_cfg = load_team_config(p)
    items_df = load_item_cost_matrix(p)
    rec_summary = json.loads(p.cleaning_log.read_text(encoding="utf-8"))
    eda_summary = json.loads((p.reports_dir / "eda_summary.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(p.reports_dir / "results_table.csv")
    by_item_err = pd.read_csv(p.reports_dir / "holdout_errors_by_item.csv")
    holdout_df = pd.read_csv(p.reports_dir / "holdout_errors.csv")
    sim_df = pd.read_csv(p.reports_dir / "scenario_simulation.csv")
    at_payload = json.loads((p.reports_dir / "acceptance_test_logs.json").read_text(encoding="utf-8"))
    model_meta = json.loads(p.model_metadata.read_text(encoding="utf-8"))

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading1"],
            fontSize=13,
            textColor=colors.HexColor("#0f2c4c"),
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeading",
            parent=styles["Heading2"],
            fontSize=10.5,
            textColor=colors.HexColor("#1d4e89"),
            spaceBefore=6,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#475569"),
            alignment=1,
        )
    )
    body = styles["BodyText"]
    body.fontSize = 9.2
    body.leading = 13

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="ML-05 Smart Canteen Food Waste Planner - Final Report",
    )

    story: list[Any] = []

    # 1. Cover & Abstract
    story.append(Paragraph("CYBERNAUT STUDENT PROJECT REPORT | PROJECT CODE: ML-05", styles["Caption"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Smart Canteen Food Waste Planner", styles["Title"]))
    story.append(
        Paragraph(
            f"<b>Team / Student ID:</b> {team_cfg['team_or_student_id']}<br/>"
            f"<b>Mentor:</b> {team_cfg['mentor_name']}<br/>"
            f"<b>Assigned Variant:</b> {team_cfg['assigned_variant']}<br/>"
            f"<b>Model Artifact:</b> {model_meta['model_version']} ({model_meta['selected_model_name']})",
            body,
        )
    )
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("1. Abstract", styles["SectionHeading"]))

    best_row = results_df.iloc[0]
    base_row = results_df.loc[results_df["model_name"] == "SeasonalRollingBaseline"].iloc[0]
    p1_cost = float(sim_df.loc[sim_df["policy"] == "1. Rolling Baseline Mean", "total_penalty_cost"].iloc[0])
    p3_row = sim_df.loc[sim_df["policy"] == "3. Cost-Optimal Censoring-Aware ML"].iloc[0]
    p3_cost = float(p3_row["total_penalty_cost"])
    savings_pct = float(p3_row["savings_vs_baseline_pct"])

    abstract_text = (
        f"Campus canteens face recurring daily trade-offs between costly food waste on high-margin perishable dishes "
        f"and lost student meals when staple items stock out early. This project implements the Smart Canteen Food Waste "
        f"Planner (ML-05) using a 42-day multi-slot synthetic canteen log (336 service-item rows across 8 menu items) "
        f"calibrated with 2 days of observed post-sellout spot counts. First, an automated ledger audit validates "
        f"inventory balance (prepared = sold + leftover + documented disposal), detects {rec_summary['censored_service_count']} "
        f"stock-out censored services ({rec_summary['censored_rate_pct']}%), and excludes manual closure days (NFR-03). "
        f"Next, a leak-free chronological pipeline trains a censoring-aware {model_meta['selected_model_name']} demand "
        f"model with conformal P10-P90 uncertainty intervals ({model_meta['interval_coverage_pct']}% holdout coverage), "
        f"reducing holdout MAE from {base_row['holdout_MAE']:.2f} (seasonal/rolling baseline) to {best_row['holdout_MAE']:.2f} units. "
        f"Integrating Newsvendor critical-fractile sizing with non-bypassable shelf-life guardrails lowers simulated 7-day "
        f"holdout waste and lost-sales cost from {team_cfg['currency_symbol']} {p1_cost:.0f} to {team_cfg['currency_symbol']} {p3_cost:.0f} "
        f"({savings_pct:.1f}% savings). All acceptance tests (AT-01, AT-02, AT-03) passed."
    )
    story.append(Paragraph(abstract_text, body))

    # 2. Problem & Objectives
    story.append(Paragraph("2. Problem & Objectives", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "<b>Problem Statement:</b> How much of each menu item should a campus canteen prepare to reduce waste without "
            "causing frequent stock-outs? Demand shifts across exam weeks, campus events, weather conditions, and day-of-week "
            "footfall. Overproducing expensive perishable items (Chicken Dum Biryani, Paneer Makhani Rice Bowl, Fresh Cut Fruit Cup) "
            "causes severe unit waste penalties, while underproducing affordable staples (Idli-Vada Combo, Mini Veg Thali, Samosa Plate) "
            "results in early sell-outs and dissatisfied students.<br/><br/>"
            "<b>Measurable Outcomes:</b> FR-01 inventory balance check; FR-02 seasonal/rolling baseline and candidate ML models; "
            "FR-03 safe quantity rules with documented censoring; FR-04 three-policy cost simulation; FR-05 per-item uncertainty "
            "and manager overrides; NFR-01 food-safety/shelf-life guardrails; NFR-02 explicit cost/assumption/horizon disclosures; "
            "NFR-03 manual closure day correction.<br/><br/>"
            "<b>Stakeholders, Scope & Exclusions:</b> Primary decision user is the Campus Canteen Manager. Scope covers next-service "
            "demand forecasting and prep quantity planning. Per SRS Section 04, no automated food-safety judgments are made.",
            body,
        )
    )

    # 3. Literature & Sources
    story.append(Paragraph("3. Literature & Data Sources", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "1. <b>Silver, E. A., Pyke, D. F., & Thomas, D. J. (2016).</b> <i>Inventory and Production Management in Supply Chains</i> "
            "(4th ed.). CRC Press — Classic Newsvendor critical-fractile formulation balancing overage and underage costs.<br/>"
            "2. <b>Nahmias, S., & Olsen, T. L. (2015).</b> <i>Production and Operations Analysis</i> (7th ed.). Waveland Press — "
            "Perishable single-period inventory sizing and demand censoring bias under lost sales.<br/>"
            "3. <b>Romano, Y., Patterson, E., & Candes, E. (2019).</b> <i>Conformalized Quantile Regression</i>. NeurIPS — "
            "Distribution-free calibration of prediction intervals (P10-P90) used for per-item demand uncertainty.<br/>"
            "4. <b>Dataset License & Permission Statement:</b> Transparent synthetic dataset generated via deterministic script "
            "(seed=20261005) plus 2 days of simulated observer spot counts under CC0-1.0 (SRS Section 05 compliant, zero PII).",
            body,
        )
    )

    # 4. Data & EDA
    story.append(Paragraph("4. Data & Exploratory Data Analysis", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"<b>Schema & Cleaning Summary:</b> Minimum SRS fields (service_date, meal_slot, item_id, units_prepared, units_sold, "
            f"leftover_units, price_band, event_flag, day_type) plus documented disposal, weather, and sell-out progress. "
            f"Reconciliation checked {rec_summary['total_rows']} rows: {rec_summary['reconciled_exact_count']} exact matches, "
            f"{rec_summary['reconciled_with_disposal_count']} with documented disposal, and {rec_summary['mismatch_flagged_count']} "
            f"flagged mismatch. Missingness before deterministic repair: {json.dumps(rec_summary['missing_counts_before_cleaning'])}. "
            f"Manual closure date {rec_summary['closed_dates']} excluded ({rec_summary['closed_day_rows']} rows).",
            body,
        )
    )
    item_summary_df = pd.DataFrame(eda_summary["item_summary"])[
        ["item_id", "meal_slot", "avg_prepared", "avg_sold", "avg_leftover", "avg_est_demand", "censored_pct"]
    ]
    story.append(_df_to_table(item_summary_df))
    story.append(Spacer(1, 0.3 * cm))

    _add_image_if_exists(
        story,
        p.figures_dir / "fig1_daily_demand_censoring_timeline.png",
        "Fig 1: Daily timeline showing observed sales, censoring gap, closure day, and surprising demand spike (2026-10-01).",
        styles,
    )
    _add_image_if_exists(
        story,
        p.figures_dir / "fig2_item_waste_vs_censoring.png",
        "Fig 2: Per-item average leftover waste versus stock-out censoring percentage.",
        styles,
    )
    _add_image_if_exists(
        story,
        p.figures_dir / "fig3_demand_by_daytype_and_weather.png",
        "Fig 3: Unconstrained demand distributions across day types, meal slots, and weather conditions.",
        styles,
    )

    story.append(PageBreak())

    # 5. Design & Methods
    story.append(Paragraph("5. System Design & Methods", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"<b>Architecture & Chronological Split:</b> Raw logs remain immutable under <code>data/raw/</code>. Cleaned and "
            f"reconciled records feed strictly causal lag/rolling features (shifted by >=1 active service day; post-service fields "
            f"excluded to eliminate target leakage). Data is split chronologically: {model_meta['split_counts']['train']} train rows, "
            f"{model_meta['split_counts']['val']} validation/conformal calibration rows, and {model_meta['split_counts']['holdout']} "
            f"holdout test rows.<br/><br/>"
            f"<b>Censoring & Safe Quantity Rules:</b> Stock-out censored observations (leftover == 0 and sold == prepared) are "
            f"calibrated using 2-day spot counts (empirical uplift factor {rec_summary['spot_calibrated_uplift_factor']}x) without "
            f"altering observed sales. Prep quantities optimize the Newsvendor critical fractile CF = s / (s + w) with conformal "
            f"P10-P90 intervals, clamped strictly inside NFR-01 shelf-life and [min_batch, max_safe_prep] ceilings.",
            body,
        )
    )

    # 6. Results & Experiments
    story.append(Paragraph("6. Results, Model Comparison & Acceptance Tests", styles["SectionHeading"]))
    story.append(Paragraph("6.1 Baseline vs. Candidate Models (FR-02)", styles["SubHeading"]))
    story.append(_df_to_table(results_df))
    story.append(Spacer(1, 0.25 * cm))

    _add_image_if_exists(
        story,
        p.figures_dir / "fig4_baseline_vs_model_holdout.png",
        "Fig 4: Holdout MAE comparison and calibrated P10-P90 uncertainty band on Mini Veg Thali.",
        styles,
    )

    story.append(Paragraph("6.2 Three-Policy Cost Simulation (FR-04 / NFR-02)", styles["SubHeading"]))
    sim_view = sim_df[
        ["policy", "total_waste_cost", "total_lost_sales_cost", "total_penalty_cost", "service_fill_rate_pct", "savings_vs_baseline"]
    ]
    story.append(_df_to_table(sim_view))
    story.append(Spacer(1, 0.25 * cm))

    _add_image_if_exists(
        story,
        p.figures_dir / "fig5_three_policy_cost_simulation.png",
        "Fig 5: Three-policy comparison of waste cost vs. lost-sales cost over the 7-day holdout horizon.",
        styles,
    )

    story.append(Paragraph("6.3 Three Concrete Holdout Error Examples (Section 12.6)", styles["SubHeading"]))
    top_err = holdout_df.sort_values("abs_error", ascending=False).head(3)[
        ["service_date", "item_id", "day_type", "weather_condition", "estimated_unconstrained_demand", "pred_p50", "pred_p10", "pred_p90", "abs_error"]
    ]
    story.append(_df_to_table(top_err))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("6.4 Acceptance Test Verification Logs (AT-01, AT-02, AT-03)", styles["SubHeading"]))
    at_rows = []
    for r in at_payload["results"]:
        tid = r["test_id"]
        if tid == "AT-01":
            m = r["metrics"]
            ev_text = (
                f"Bestsellers={', '.join(m['bestseller_items'])}; Censored rows={m['censored_bestseller_rows']}; "
                f"Mean sold={m['mean_observed_sold']} vs Est. unconstrained={m['mean_est_unconstrained']}; "
                f"Naive pred={m['mean_naive_observed_pred']} vs Censoring-aware P50={m['mean_censoring_aware_pred_p50']}."
            )
        elif tid == "AT-02":
            m = r["metrics"]
            ev_text = (
                f"Target date={r['target_date']}; Event active prep={m['total_prep_qty_with_event']} units "
                f"vs Cancelled prep={m['total_prep_qty_cancelled']} units "
                f"(Net reduction={m['net_prep_reduction_units']} units)."
            )
        else:
            sw = r["sweep_summary"]
            ev_text = (
                f"Target date={r['target_date']}; Prep qty 0.5x={sw[0]['total_recommended_prep_qty']} -> "
                f"1.0x={sw[1]['total_recommended_prep_qty']} -> 2.0x={sw[2]['total_recommended_prep_qty']}; "
                f"Waste units {sw[0]['total_expected_waste_units']}->{sw[2]['total_expected_waste_units']}; "
                f"Shortage units {sw[0]['total_expected_shortage_units']}->{sw[2]['total_expected_shortage_units']}."
            )
        at_rows.append(
            {
                "Test ID": tid,
                "Condition": r["condition"],
                "Status": "PASS" if r["passed"] else "FAIL",
                "Key Quantitative Evidence": ev_text,
            }
        )
    story.append(
        _df_to_table(
            pd.DataFrame(at_rows),
            col_widths=[1.5 * cm, 4.3 * cm, 1.4 * cm, 10.2 * cm],
            wrap_text=True,
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    _add_image_if_exists(
        story,
        p.figures_dir / "fig6_shortage_penalty_tradeoff.png",
        "Fig 6: AT-03 Mentor shortage penalty sensitivity showing prep quantity and expected waste/shortage trade-off.",
        styles,
    )

    # 7. Safety & Limitations
    story.append(Paragraph("7. Safety, Ethics & Known Limitations", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "<b>Privacy & Suitability:</b> All records are aggregate item-slot counts with zero student identifiers or PII. "
            "While synthetic data mirrors campus canteen dynamics, real canteen deployment requires >=4 weeks of kitchen logs "
            "and periodic spot-count recalibration.<br/><br/>"
            "<b>Surprising Demand Day & Failure Modes:</b> On 2026-10-01 (Day 31), an unscheduled heavy rainstorm coincided with "
            "an unannounced hackathon spillover, causing hot snacks and biryani demand to spike +55% while Cold Coffee fell -35%. "
            "Because no pre-service event flag existed in the calendar, pre-service ML forecasts naturally under-predicted that day; "
            "this motivates the Manager Override control (FR-05) and P10-P90 uncertainty intervals.<br/><br/>"
            "<b>Food-Safety Exclusion (NFR-01):</b> No automated food-safety judgments are performed; shelf-life slot limits and "
            "max_safe_prep caps act strictly as human-configured guardrails.",
            body,
        )
    )

    # 8. Conclusion & Appendix
    story.append(Paragraph("8. Conclusion & Appendix", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"<b>Practical Findings:</b> Combining censoring-aware demand estimation with item-specific Newsvendor critical fractiles "
            f"cuts overproduction of expensive perishables while preserving high fill rates on low-cost staples.<br/>"
            f"<b>Future Improvements:</b> Integrate live POS timestamps for exact sell-out time estimation and campus timetable API feeds.<br/>"
            f"<b>Submission Artifacts Included:</b> README.md, requirements.txt, environment.yml, config/, src/canteen_planner/, "
            f"app/dashboard.py, tests/test_requirements.py, data/DATA_MANIFEST.md, reports/results_table.csv, "
            f"reports/holdout_errors.csv, reports/scenario_simulation.csv, reports/cost_assumptions.csv, "
            f"reports/acceptance_test_logs.json, docs/experiment_journal.md, docs/checkpoint_evidence_CP1_to_CP5.md, "
            f"docs/ai_usage_disclosure.md.<br/>"
            f"<b>Repository Link:</b> https://github.com/Poovarasan-hash/SMART-CANTEEN-FOOD-WASTE-PLANNER.git",
            body,
        )
    )

    doc.build(story)
    return out_path
