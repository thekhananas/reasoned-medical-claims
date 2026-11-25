"""Same-day tie audit for the balance rules (D02 authorization units, D06 PY02 daily units).

Claims are processed in (submitted_date, claim_id) order. When two claims share
a submission date AND draw on the same balance, claim_id decides which one goes
first. This script counts those ties and reruns the whole timeline with the
claim_id order reversed, to see whether any flag or prediction depends on it.

    uv run python scripts/tie_audit.py
"""

from __future__ import annotations

import pandas as pd

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.timeline import score_timeline

d = load_all()
H, T, A, E = d["history"], d["to_check"], d["auth"], d["evv"]
both = pd.concat([H.assign(src="history"), T.assign(src="to_check")], ignore_index=True)

# --- 1. count same-day groups that share a balance
auth_ties = both[both.auth_id.notna()].groupby(["auth_id", "submitted_date"]).filter(lambda g: len(g) > 1)
py02 = both[both.payer == "PY02"]
day_ties = py02.groupby(["patient_id", "date_of_service", "submitted_date"]).filter(lambda g: len(g) > 1)
print("=== Same-day ties sharing a balance ===")
print(f"authorization (D02): {auth_ties.groupby(['auth_id', 'submitted_date']).ngroups} groups, "
      f"{len(auth_ties)} claims ({(auth_ties.src == 'to_check').sum()} unsubmitted)")
print(f"PY02 member-day (D06): {day_ties.groupby(['patient_id', 'date_of_service', 'submitted_date']).ngroups} groups, "
      f"{len(day_ties)} claims ({(day_ties.src == 'to_check').sum()} unsubmitted)")

# --- 2. rerun with the tie-break reversed and compare
fwd = score_timeline(H, T, A, E, tie_ascending=True)
rev = score_timeline(H, T, A, E, tie_ascending=False)
print("\n=== Forward vs reversed claim_id tie-break ===")
for name, a, b in [("history", fwd.history, rev.history), ("to_check", fwd.to_check, rev.to_check)]:
    m = a.merge(b, on="claim_id", suffixes=("_f", "_r"))
    for col in ["flag_D02", "flag_D06", "auth_remaining_before", "day_paid_units_before"]:
        diff = m[(m[f"{col}_f"] != m[f"{col}_r"]) & ~(m[f"{col}_f"].isna() & m[f"{col}_r"].isna())]
        print(f"{name:9s} {col:24s} differs on {len(diff)} claims")
    if "rule_pred_f" in m:
        diff = m[m.rule_pred_f != m.rule_pred_r]
        print(f"{name:9s} {'rule_pred':24s} differs on {len(diff)} claims"
              + (": " + ", ".join(f"{r.claim_id} {r.rule_pred_f}->{r.rule_pred_r}" for r in diff.itertuples())
                 if len(diff) else ""))
print(f"passes: forward {fwd.passes}, reversed {rev.passes}")

# Which tied claims could matter at all: a tie only matters if the balance runs out inside the group.
f = pd.concat([fwd.history, fwd.to_check])
tied = f[f.claim_id.isin(auth_ties.claim_id)]
grp = tied.groupby(["auth_id", "submitted_date"]).agg(units=("units", "sum"), rem=("auth_remaining_before", "max"))
tight = grp[grp.units > grp.rem]
print(f"\nauthorization tie groups where the group's units exceed the balance: {len(tight)}")
if len(tight):
    print(tight.to_string())
