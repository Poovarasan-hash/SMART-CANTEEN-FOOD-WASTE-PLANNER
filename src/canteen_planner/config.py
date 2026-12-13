"""Configuration and path helpers for the Smart Canteen Food Waste Planner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical file paths used across pipeline modules, CLI, tests, and dashboard."""

    root: Path
    config_dir: Path
    team_config: Path
    item_cost_matrix: Path
    data_raw_dir: Path
    data_processed_dir: Path
    raw_daily_log: Path
    spot_counts_2days: Path
    event_calendar: Path
    closure_overrides: Path
    manager_overrides: Path
    reconciled_ledger: Path
    cleaning_log: Path
    models_dir: Path
    model_artifact: Path
    model_metadata: Path
    reports_dir: Path
    figures_dir: Path
    docs_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "ProjectPaths":
        base = Path(root) if root is not None else get_project_root()
        config_dir = base / "config"
        data_raw = base / "data" / "raw"
        data_processed = base / "data" / "processed"
        models_dir = base / "models"
        reports_dir = base / "reports"
        return cls(
            root=base,
            config_dir=config_dir,
            team_config=config_dir / "team_config.json",
            item_cost_matrix=config_dir / "item_cost_matrix.json",
            data_raw_dir=data_raw,
            data_processed_dir=data_processed,
            raw_daily_log=data_raw / "canteen_daily_log_raw.csv",
            spot_counts_2days=data_raw / "spot_counts_2days.csv",
            event_calendar=data_raw / "event_calendar.csv",
            closure_overrides=data_raw / "closure_overrides.csv",
            manager_overrides=data_processed / "manager_overrides.csv",
            reconciled_ledger=data_processed / "reconciled_ledger.csv",
            cleaning_log=data_processed / "cleaning_log.json",
            models_dir=models_dir,
            model_artifact=models_dir / "demand_model_v1.joblib",
            model_metadata=models_dir / "demand_model_v1_meta.json",
            reports_dir=reports_dir,
            figures_dir=reports_dir / "figures",
            docs_dir=base / "docs",
        )

    def ensure_dirs(self) -> None:
        """Create required output directories if they do not exist."""
        for directory in (
            self.config_dir,
            self.data_raw_dir,
            self.data_processed_dir,
            self.models_dir,
            self.reports_dir,
            self.figures_dir,
            self.docs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_team_config(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Load team metadata, currency, and global planning policy settings."""
    p = paths or ProjectPaths.from_root()
    with p.team_config.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_item_cost_matrix(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Load per-item unit cost, selling price, penalties, and shelf-life rules."""
    p = paths or ProjectPaths.from_root()
    with p.item_cost_matrix.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    df = pd.DataFrame(payload["items"])
    df["currency"] = payload.get("currency", "INR")
    return df


def df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored markdown table without external dependencies."""
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(val).replace("\n", " ") for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])
