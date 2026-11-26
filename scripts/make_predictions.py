"""Write predictions.csv (claim_id,status,denial_code) for every claim in claims_to_check.csv.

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
