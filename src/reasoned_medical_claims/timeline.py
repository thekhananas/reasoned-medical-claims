"""Score history and unsubmitted claims on one shared timeline.

The two claim files interleave in submission date and share authorizations,
so balance rules (D02 authorization units, D06 daily units) and the duplicate
rule (D05) must see both. Unsubmitted claims have no outcome yet, so we
predict one: a claim the rules expect to be denied must not use up units.
That prediction depends on the balances, which depend on the predictions,
so we repeat until nothing changes (usually 3 passes).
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
    passes: int


def score_timeline(history: pd.DataFrame, to_check: pd.DataFrame, auth: pd.DataFrame,
                   evv: pd.DataFrame, max_passes: int = 10,
                   tie_ascending: bool = True) -> TimelineResult:
    status = {c: "paid" for c in to_check.claim_id}  # pass 0: assume every unsubmitted claim pays
    for n in range(1, max_passes + 1):
        tl = pd.concat([history, to_check.assign(status=to_check.claim_id.map(status).values,
                                                 label="UNKNOWN")], ignore_index=True)
        F = build_features(tl, auth, evv, tie_ascending=tie_ascending)
        Fh = F[F.claim_id.isin(history.claim_id)].copy()
        Ft = F[F.claim_id.isin(to_check.claim_id)].copy()
        orders = derive_orders(Fh)
        Ft["rule_pred"] = predict(Ft, orders).values
        # Ft is in submission order: map back by claim_id, never by position.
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
