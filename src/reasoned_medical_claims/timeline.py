"""Step 4: score history and unsubmitted claims together, on one timeline.

Upstream: clean tables (cleaning.py), rule flags (rule_features.py), payer orders (precedence.py).
Downstream: predictions.csv via `predictions_frame`, the fix engine, and the EDA report.
Key invariant: the two claim files interleave by submission date and share
authorizations, so the balance rules (D02, D06) and duplicates (D05) must see both.
An unsubmitted claim the rules expect to be denied uses no units. That
prediction depends on the balances, and the balances depend on the predictions,
so the scoring repeats until no prediction changes (3 passes on this data).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from reasoned_medical_claims.precedence import derive_orders, predict
from reasoned_medical_claims.rule_features import build_features


@dataclass
class TimelineResult:
    history: pd.DataFrame      # history claims with rule flags
    to_check: pd.DataFrame     # unsubmitted claims with rule flags and `rule_pred`
    orders: dict[str, list[str]]  # per-payer priority order learned from history
    passes: int                # how many passes it took for predictions to stop changing


def score_timeline(history: pd.DataFrame, to_check: pd.DataFrame, auth: pd.DataFrame,
                   evv: pd.DataFrame, max_passes: int = 10,
                   tie_ascending: bool = True) -> TimelineResult:
    """Score both files until the unsubmitted claims' predictions settle.

    `tie_ascending=False` reverses the claim_id order for same-day ties; it exists
    only for the tie audit, which showed the results don't depend on it.
    """
    status = {c: "paid" for c in to_check.claim_id}  # first pass: assume every unsubmitted claim pays
    for n in range(1, max_passes + 1):
        tl = pd.concat([history, to_check.assign(status=to_check.claim_id.map(status).values,
                                                 label="UNKNOWN")], ignore_index=True)
        F = build_features(tl, auth, evv, tie_ascending=tie_ascending)
        Fh = F[F.claim_id.isin(history.claim_id)].copy()
        Ft = F[F.claim_id.isin(to_check.claim_id)].copy()
        # History's own flags shift a little as unsubmitted claims start or stop
        # using units, so the payer orders are relearned on every pass.
        orders = derive_orders(Fh)
        Ft["rule_pred"] = predict(Ft, orders).values
        # build_features returns rows in submission order, not file order. Match
        # predictions back by claim_id: matching by position once handed claims
        # each other's outcomes.
        new = {c: ("paid" if p == "PAID" else "denied") for c, p in zip(Ft.claim_id, Ft.rule_pred)}
        if new == status:
            break
        status = new
    return TimelineResult(Fh.reset_index(drop=True), Ft.reset_index(drop=True), orders, n)


def predictions_frame(tl: TimelineResult, to_check: pd.DataFrame) -> pd.DataFrame:
    """The data README's schema: claim_id,status,denial_code, one row per unsubmitted claim.

    Rows follow the order of `claims_to_check.csv` and are matched by claim_id.
    Status uses the history file's own values (`paid` / `denied`); paid rows have
    an empty denial_code.
    """
    pred = dict(zip(tl.to_check.claim_id, tl.to_check.rule_pred))
    out = pd.DataFrame({"claim_id": to_check.claim_id.astype(str).values})
    code = out.claim_id.map(pred)
    if code.isna().any():
        raise ValueError(f"no prediction for {code.isna().sum()} claims")
    out["status"] = code.map(lambda p: "paid" if p == "PAID" else "denied")
    out["denial_code"] = code.where(code != "PAID", "")
    return out
