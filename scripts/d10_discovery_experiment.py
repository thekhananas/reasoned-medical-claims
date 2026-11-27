"""Experiment: could a shallow tree have found PY03 'amendment 3' (D10) without being told?

Switch the D10 rule off, take the claims the remaining rules call PAID, and ask a
depth-3 tree which of them were actually denied.
Upstream: the scored history from timeline.py.
Downstream: printed tree rules and precision/recall; nothing in the pipeline uses it.
Key invariant: the tree sees claim fields only. Adjudication fields (remark, status,
paid_amount) are never features; the real outcome is only the target.
Caveats: precision and recall are measured on the same claims the tree was fit on,
and the D10 labels include the 12 that cleaning.py relabels from remarks.

    uv run python scripts/d10_discovery_experiment.py
"""

import re

import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier, export_text

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.precedence import derive_orders, predict
from reasoned_medical_claims.timeline import score_timeline

d = load_all()
H = score_timeline(d["history"], d["to_check"], d["auth"], d["evv"]).history
H["flag_D10"] = False                                    # hold the rule out
H["pred_no_d10"] = predict(H, derive_orders(H)).values

pool = H[H.pred_no_d10 == "PAID"].copy()                 # claims the rules now call PAID
y = (pool.label != "PAID").astype(int)                   # residual: actually denied
print(f"pool: {len(pool)} claims predicted PAID without D10; {y.sum()} were denied "
      f"({(pool.label == 'D10').sum()} D10, {(pool.label == 'D99').sum()} D99)")
print(f"the other {(H.label == 'D10').sum() - (pool.label == 'D10').sum()} D10 claims also break another rule, "
      "so the remaining rules already predict a denial for them")

X = pd.get_dummies(pool[["payer", "service_code"]], dtype=int).copy()
X["units_mod_4"] = pool.units % 4
X["day_of_week"] = pool.date_of_service.dt.day_of_week
X["dos_ordinal"] = pool.date_of_service.map(pd.Timestamp.toordinal)
X["has_modifier"] = pool.modifier.notna().astype(int)

tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(X, y)
rules = export_text(tree, feature_names=list(X.columns), show_weights=True)
# show date thresholds as dates: a split at x.5 separates day floor(x) from the next day
rules = re.sub(r"dos_ordinal (<=|>) +([\d.]+)", lambda m: f"date_of_service {m.group(1)} "
               f"{pd.Timestamp.fromordinal(int(float(m.group(2)))).date()}", rules)
print("\n" + rules)

flagged = tree.predict(X) == 1
is_d10 = (pool.label == "D10").astype(int)
print(f"tree flags {flagged.sum()} claims")
print(f"precision for amendment 3 (flagged claims that are D10): {precision_score(is_d10, flagged):.1%}")
print(f"recall for amendment 3 (D10 claims the tree flags):      {recall_score(is_d10, flagged):.1%}")
print(f"flagged dates of service run {pool.date_of_service[flagged].min().date()} to "
      f"{pool.date_of_service[flagged].max().date()}; the rule as found in the remarks starts 2026-07-01")
