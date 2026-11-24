"""Two checks before building the fix engine.

1. Iterative timeline: unsubmitted claims the rules predict as denied must not
   use up authorization units (D02) or daily units (D06). Does that remove the
   3 paid history claims wrongly flagged D02?
2. The 14 corrected claims (frequency code 7): what changed from the original
   claim, and which rules still fire?

    uv run python scripts/pre_fix_checks.py
"""

from __future__ import annotations

import pandas as pd

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.precedence import CODES, FLAGS, derive_orders, predict
from reasoned_medical_claims.rule_features import build_features

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

d = load_all()
H, T, A, E = d["history"], d["to_check"], d["auth"], d["evv"]


def run(t_status: pd.Series):
    tl = pd.concat([H, T.assign(status=t_status.values, label="UNKNOWN")], ignore_index=True)
    F = build_features(tl, A, E)
    return F[F.claim_id.isin(H.claim_id)].copy(), F[F.claim_id.isin(T.claim_id)].copy()


# ------------------------------------------------------------------ check 1
status = pd.Series("paid", index=T.index)
Fh, Ft = run(status)
orders = derive_orders(Fh)
print("=== Check 1: iterative timeline ===")
print(f"pass 0 (all unsubmitted assumed paid): D02 flags on paid history = "
      f"{int((Fh.flag_D02 & (Fh.label == 'PAID')).sum())}")
for i in range(1, 11):
    pred = predict(Ft, orders)
    # Ft is in submission order, T is in file order: map by claim_id, never by position.
    pred_by_id = dict(zip(Ft.claim_id, pred))
    new_status = T.claim_id.map(lambda c: "paid" if pred_by_id[c] == "PAID" else "denied")
    new_status.index = T.index
    changed = int((new_status != status).sum())
    status = new_status
    Fh, Ft = run(status)
    fp = Fh[Fh.flag_D02 & (Fh.label == "PAID")]
    print(f"pass {i}: unsubmitted predicted denied = {(status == 'denied').sum()}, "
          f"status changes = {changed}, D02 flags on paid history = {len(fp)}, "
          f"D06 flags on paid history = {int((Fh.flag_D06 & (Fh.label == 'PAID')).sum())}")
    if changed == 0:
        break

hist_pred = predict(Fh, derive_orders(Fh))
acc = (hist_pred == Fh.label).mean()
print(f"history exact-code accuracy after convergence: {acc:.2%} "
      f"(excl. D99 {(hist_pred == Fh.label)[Fh.label != 'D99'].mean():.2%})")
cm = pd.crosstab(Fh.label, hist_pred)
print("history misses:")
miss = Fh.assign(pred=hist_pred.values)[hist_pred.values != Fh.label.values]
print(miss.groupby(["label", "pred"]).size().to_string())

# show the 3 originally-flagged claims and why
Fh0, _ = run(pd.Series("paid", index=T.index))
orig_fp = Fh0[Fh0.flag_D02 & (Fh0.label == "PAID")].claim_id
print("\nOriginal false-positive D02 claims, before vs after:")
cols = ["claim_id", "payer", "auth_id", "units", "submitted_date", "auth_remaining_before", "flag_D02"]
print(Fh0[Fh0.claim_id.isin(orig_fp)][cols].merge(
    Fh[Fh.claim_id.isin(orig_fp)][["claim_id", "auth_remaining_before", "flag_D02"]],
    on="claim_id", suffixes=("_before", "_after")).to_string(index=False))
for cid in orig_fp:
    aid = Fh0.loc[Fh0.claim_id == cid, "auth_id"].iloc[0]
    sd = Fh0.loc[Fh0.claim_id == cid, "submitted_date"].iloc[0]
    prior = Ft[(Ft.auth_id == aid) & (Ft.submitted_date <= sd)]
    if len(prior):
        print(f"  {cid}: unsubmitted claims on {aid} submitted earlier -> "
              + ", ".join(f"{r.claim_id} ({r.units}u, predicted {p})"
                          for r, p in zip(prior.itertuples(), predict(prior, orders))))

# ------------------------------------------------------------------ check 2
print("\n=== Check 2: corrected claims (frequency code 7) ===")
pred_t = predict(Ft, orders)
C = Ft[Ft.frequency_code == 7].assign(rule_pred=pred_t[Ft.frequency_code == 7].values)
O = Fh.set_index("claim_id")
compare = ["payer", "patient_id", "service_code", "date_of_service", "submitted_date", "units",
           "auth_id", "modifier", "billed_amount"]
rows = []
for r in C.itertuples():
    o = O.loc[r.original_claim_id]
    diffs = [f"{c}: {o[c] if pd.notna(o[c]) else '—'} → {getattr(r, c) if pd.notna(getattr(r, c)) else '—'}"
             for c in compare if str(o[c]) != str(getattr(r, c)) and c != "submitted_date"]
    fired = [c for c in CODES if getattr(r, f"flag_{c}")]
    rows.append(dict(corrected=r.claim_id, original=r.original_claim_id, payer=r.payer,
                     original_denial=o["label"], original_remark=o["remark"],
                     what_changed="; ".join(diffs) or "nothing except dates",
                     days_to_submit=r.days_to_submit, rules_firing=",".join(fired) or "none",
                     predicted=r.rule_pred))
out = pd.DataFrame(rows).sort_values(["original_denial", "corrected"])
print(out.to_string(index=False))
print("\nSummary: original denial -> predicted outcome of the correction")
print(pd.crosstab(out.original_denial, out.predicted).to_string())
