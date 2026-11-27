"""Entry point: write predictions.csv, the file the data README asks for.

Upstream: timeline.score_timeline over the clean data from cleaning.load_all.
Downstream: predictions.csv at the repo root (claim_id,status,denial_code).
Key invariant: predictions describe the claims exactly as they stand, before any
fix, with one row per claim in claims_to_check.csv, matched by claim_id.

    uv run python scripts/make_predictions.py
"""

from pathlib import Path

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.timeline import predictions_frame, score_timeline

ROOT = Path(__file__).resolve().parents[1]

d = load_all()
tl = score_timeline(d["history"], d["to_check"], d["auth"], d["evv"])
pred = predictions_frame(tl, d["to_check"])
pred.to_csv(ROOT / "predictions.csv", index=False)
print(f"wrote predictions.csv: {len(pred)} rows, {(pred.status == 'paid').sum()} paid, "
      f"{(pred.status == 'denied').sum()} denied")
