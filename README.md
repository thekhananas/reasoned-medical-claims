# Reasoned Medical Claims

Pre-submission medical claim verification, denial prediction, and counterfactual fix workbench for home-care billing teams across three payers: **Northwind Health Plan (`PY01`)**, **Harbor Medicaid Plan (`PY02`)**, and **Summit Care Partners (`PY03`)**.

Rather than training a black-box classifier to imitate written billing policies, the system runs a **leakage-safe deterministic rule engine** over a merged submission timeline, applies **empirically learned per-payer denial precedence**, uses a **shallow decision tree** to surface undocumented contract drift (such as Summit's whole-hour Amendment 3), and checks every proposed claim edit at both the **single-claim** and **full-batch** levels before counting revenue as recoverable.

## Key Results

- **Historical reproduction (3,830 claims)**: **98.4%** exact-code accuracy overall, and **99.97%** excluding irreducible `D99` manual reviews (61 claims, flat ~1.6% base rate across payers and services).
- **Unsubmitted batch (546 claims)**: **377** ready to send (`$36,277.50`), **169** predicted denials plus **1** clean claim (`C019010`, `$32.40`) affected by a shared authorization — **170 claims** needing review and **`$7,143.80` net recoverable** (`$948.80` safe auto-fixes + `$6,227.40` manager-approved edits − `$32.40` shared-balance tradeoff).
- **Undocumented rule discovery**: Holding `D10` out of the rule engine, a depth-3 decision tree on claim fields alone rediscovers Summit Care's whole-hour Amendment 3 rule at **100% precision and 100% recall** on residual denials (`scripts/d10_discovery_experiment.py`).

## Architecture & Decision Flow

Editable Excalidraw sources, 300-DPI PNGs, and vector PDFs live in `reports/diagrams/` (reproducible via `uv run python scripts/generate_diagrams.py`).

### System Architecture
([PDF](reports/diagrams/system_architecture.pdf) · [Excalidraw](reports/diagrams/system_architecture.excalidraw))

![System Architecture](reports/diagrams/system_architecture.png)

### Claim Review & Counterfactual Fix Flowchart
([PDF](reports/diagrams/claim_decision_flowchart.pdf) · [Excalidraw](reports/diagrams/claim_decision_flowchart.excalidraw))

![Claim Review & Counterfactual Fix Flowchart](reports/diagrams/claim_decision_flowchart.png)

## Quickstart

Requires Python `>=3.12.3` and [`uv`](https://docs.astral.sh/uv/). Place the synthetic data pack under `data/Resonance - graduate preparation data/` (gitignored).

```bash
# Install dependencies
uv sync

# Launch the interactive pre-submission claim workbench
uv run streamlit run app.py

# Run the unit and regression test suite (37 tests)
uv run pytest

# Generate predictions.csv (claim_id,status,denial_code) for all 546 unsubmitted claims
uv run python scripts/make_predictions.py

# Build the prioritized agency worklist and revenue summary under reports/worklist/
uv run python scripts/run_fix_engine.py

# Re-run EDA checks, publication figures, and architecture diagrams
uv run python scripts/eda_checks.py
uv run python scripts/eda_figures.py
uv run python scripts/generate_diagrams.py
```

## Repository Structure

| Path | Purpose |
|---|---|
| `src/reasoned_medical_claims/cleaning.py` | Canonical cleaning for claims, authorizations, and EVV visit logs |
| `src/reasoned_medical_claims/rule_features.py` | Leakage-safe rule flags (`D01`–`D10`) evaluated in submission order |
| `src/reasoned_medical_claims/precedence.py` | Empirical per-payer denial priority waterfall solver |
| `src/reasoned_medical_claims/timeline.py` | Multi-pass shared timeline scorer and `predictions.csv` formatter |
| `src/reasoned_medical_claims/fix_engine.py` | Tiered fix planner with claim-level and full-batch counterfactual checks |
| `app.py` | Live Streamlit workbench for triaging claims and testing edits |
| `scripts/` | Reproducible EDA, plotting, tie-audit, D10 ML discovery, prediction, worklist, and diagram runners |
| `reports/` | EDA report (`eda_report.md`), publication figures (`figures/`), agency worklist (`worklist/`), and diagrams (`diagrams/`) |
| `tests/test_claims_engine.py` | 37 synthetic edge-case and real-data regression tests |
| `predictions.csv` | Final payer predictions for all 546 unsubmitted claims |
