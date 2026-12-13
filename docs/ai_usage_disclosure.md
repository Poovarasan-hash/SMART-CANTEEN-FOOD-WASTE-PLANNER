# AI Usage Disclosure (SRS Section 09 / T7 & Section 14)

- **Project**: Smart Canteen Food Waste Planner (`ML-05`)
- **AI Assistance Scope**: AI coding assistance was used to structure the modular Python package (`src/canteen_planner/`), write unit/acceptance tests (`tests/test_requirements.py`), scaffold the Streamlit manager dashboard (`app/dashboard.py`), and format documentation templates.
- **Student Verification & Ownership**:
  - Every data assumption, cost matrix value, shelf-life guardrail, and modeling choice (censoring uplift from 2-day spot counts, chronological train/validation/holdout splitting, Newsvendor critical fractile sizing, and conformal P10-P90 intervals) was verified directly against `SRS.pdf` requirements (`FR-01`..`FR-05`, `NFR-01`..`NFR-03`, `AT-01`..`AT-03`).
  - All code executes deterministically in the local `.venv` environment (`uv` + Python 3.12) and passes `pytest` without mocked demand targets or fabricated observed sales.
  - No external proprietary APIs or unverified third-party code snippets were copied.
