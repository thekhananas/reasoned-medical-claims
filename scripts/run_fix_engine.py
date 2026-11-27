"""Entry point: build the agency worklist and print the checks a reviewer needs.

Upstream: fix_engine.build_fix_plan over the clean data from cleaning.load_all.
Downstream: reports/worklist/agency_worklist.csv and worklist_summary.md.
Key invariant: this script only reports; every decision lives in fix_engine.py.

    uv run python scripts/run_fix_engine.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.fix_engine import build_fix_plan, export_worklist, recovery_totals, summarise

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 200)
ROOT = Path(__file__).resolve().parents[1]

d = load_all()
plan = build_fix_plan(d["history"], d["to_check"], d["auth"], d["evv"])
csv, md = export_worklist(plan, ROOT / "reports" / "worklist")
wl = plan.worklist

print(f"timeline passes: {plan.timeline.passes}; batch re-score passes: {plan.batch.passes}")
print("\n=== Revenue impact (unsubmitted claims) ===")
print(summarise(plan).to_string())
tot = recovery_totals(plan)
print(f"\ngross recoverable {tot['gross']:,.2f} = {tot['auto_fix']:,.2f} (AUTO_FIX) + {tot['approval']:,.2f} "
      f"(APPROVAL_REQUIRED); batch collision loss -{tot['loss']:,.2f} ({', '.join(tot['lost_claims'])}); "
      f"net recoverable {tot['net']:,.2f}")
edited = wl[wl.action_tier.isin(["AUTO_FIX", "APPROVAL_REQUIRED"])]
print(f"\nclaim-level counterfactuals: {len(edited)} edited claims, "
      f"{(edited.counterfactual_status == 'PAID').sum()} pass all ten rules")
print(f"batch-level: {(edited.batch_status == 'PAID').sum()} of {len(edited)} edited claims still pass together; "
      f"{len(plan.collisions)} collision(s)")
if len(plan.collisions):
    print(plan.collisions.to_string(index=False))

# Two known fixes (C021766, C021797) and both sides of the batch collision (C019627 hurts C019010).
for cid in ["C021766", "C021797", "C019627", "C019010"]:
    r = wl[wl.claim_id == cid].iloc[0]
    print(f"\n=== {cid} ({r.payer} {r.service_code}, {r.units} units, ${r.billed_amount:.2f}) ===")
    print(f"predicted_payer_code: {r.predicted_payer_code}; active_violations: {r.active_violations}")
    print(f"action_tier: {r.action_tier}; proposed_edits: {r.proposed_edits}")
    print(f"counterfactual_status: {r.counterfactual_status}; batch_status: {r.batch_status}")
    print(f"dollars_at_risk: {r.dollars_at_risk:.2f}; dollars_recoverable: {r.dollars_recoverable:.2f}")
    for o in r.options:
        print("  -", o)
print(f"\nwrote {csv.relative_to(ROOT)} and {md.relative_to(ROOT)}")
