"""Leakage-safe rule-trigger features derived from the payer manuals.

Each `flag_Dxx` column is True when the claim breaks the rule that maps to
denial code Dxx, according to the plain reading of the payer .md files.
Stateful checks (auth drawdown, daily max, duplicates) only look at claims
submitted *before* this one (ties broken by claim_id), so the same code can
score unsubmitted claims without peeking at the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIMELY_FILING_DAYS = {"PY02": None, "PY03": 60}  # PY01 handled below
PY01_BULLETIN_DOS = pd.Timestamp("2026-08-01")
PY02_WEEKEND_DOS = pd.Timestamp("2026-09-01")
PY02_DAILY_MAX = 32
# PY03 "contract amendment 3": bill whole hours (units % 4 == 0). Not in any
# .md file; recovered from denial remarks. Applies by date of service.
PY03_AMENDMENT3_DOS = pd.Timestamp("2026-07-01")


def evv_units_allowed(minutes: float, payer: str) -> int:
    if np.isnan(minutes):
        return 0
    full, rem = divmod(int(minutes), 15)
    if payer == "PY01" and rem >= 8:  # 8-minute rule
        full += 1
    return full


def timely_limit(payer: str, dos: pd.Timestamp) -> float:
    if payer == "PY01":
        return 45 if dos >= PY01_BULLETIN_DOS else 30
    lim = TIMELY_FILING_DAYS[payer]
    return np.inf if lim is None else lim


def required_modifier(payer: str, service: str, dos: pd.Timestamp) -> str | None:
    if payer != "PY02" or service != "T1019":
        return None
    if dos >= PY02_WEEKEND_DOS and dos.day_of_week >= 5:
        return "U3"
    return "U2"


def build_features(claims: pd.DataFrame, auth: pd.DataFrame, evv: pd.DataFrame,
                   prior: pd.DataFrame | None = None, tie_ascending: bool = True) -> pd.DataFrame:
    """`prior` = other claims on the same timeline (with `status`), used to seed
    auth drawdown / daily totals / duplicates. NOTE: claims_history and
    claims_to_check interleave in submitted_date, so scoring either file needs
    the other one on the timeline (see reports/eda_report.md, check 3)."""
    df = claims.copy()

    # --- EVV: aggregate visits per patient/service/day by verification status
    ev = evv.groupby(["patient_id", "service_code", "visit_date", "verification_status"])["minutes"] \
            .sum().unstack(fill_value=np.nan)
    ev.columns = [f"evv_min_{c}" for c in ev.columns]
    df = df.merge(ev, how="left", left_on=["patient_id", "service_code", "date_of_service"],
                  right_index=True)
    for c in ["evv_min_verified", "evv_min_rejected", "evv_min_manual_edit_pending"]:
        if c not in df:
            df[c] = np.nan
    df["evv_units_allowed"] = [evv_units_allowed(m, p) for m, p in zip(df.evv_min_verified, df.payer)]

    # --- Authorization join
    a = auth.rename(columns={"patient_id": "auth_patient", "payer_id": "auth_payer",
                             "service_code": "auth_service"})
    df = df.merge(a, how="left", on="auth_id")
    df["auth_found"] = df["auth_patient"].notna()

    # --- static flags
    df["flag_D07"] = df["auth_id"].isna()
    df["flag_D08"] = df["auth_id"].notna() & (
        ~df["auth_found"]
        | (df["auth_patient"] != df["patient_id"])
        | (df["auth_service"] != df["service_code"])
        | (df["auth_payer"] != df["payer"])
        | (df["date_of_service"] < df["start_date"])
        | (df["date_of_service"] > df["end_date"])
    ).fillna(True)
    df["flag_D01"] = df["evv_min_verified"].isna()
    df["flag_D09"] = ~df["flag_D01"] & (df["units"] > df["evv_units_allowed"])
    df["timely_limit"] = [timely_limit(p, d) for p, d in zip(df.payer, df.date_of_service)]
    df["flag_D03"] = df["days_to_submit"] > df["timely_limit"]
    df["required_modifier"] = [required_modifier(p, s, d) for p, s, d in
                               zip(df.payer, df.service_code, df.date_of_service)]
    df["flag_D04"] = df["required_modifier"].notna() & (df["modifier"].fillna("") != df["required_modifier"].fillna(""))
    df["flag_D10"] = (df["payer"] == "PY03") & (df["units"] % 4 != 0) & \
        (df["date_of_service"] >= PY03_AMENDMENT3_DOS)

    # --- stateful flags, processed in submission order
    hist = prior.assign(_prior=True) if prior is not None else df.iloc[0:0].assign(_prior=True)
    seq = pd.concat([hist, df.assign(_prior=False)], ignore_index=True)
    # Same-day ties break on claim_id. `tie_ascending=False` reverses that, for the tie audit.
    seq = seq.sort_values(["submitted_date", "claim_id"], ascending=[True, tie_ascending],
                          kind="stable").reset_index(drop=True)
    units_auth = dict(zip(auth.auth_id, auth.units_authorized))
    auth_used: dict[str, int] = {}
    day_paid: dict[tuple, int] = {}
    seen: set[tuple] = set()
    rem_before, day_before, dup = [], [], []
    has_status = "status" in seq.columns
    for r in seq.itertuples(index=False):
        key = (r.patient_id, r.service_code, r.date_of_service, r.payer)
        dkey = (r.patient_id, r.payer, r.date_of_service)
        total = units_auth.get(r.auth_id)
        rem_before.append(np.nan if total is None else total - auth_used.get(r.auth_id, 0))
        day_before.append(day_paid.get(dkey, 0))
        # A corrected claim (frequency 7) naming the claim it replaces is not a
        # duplicate (billing_basics.md). Anything else repeating the key is.
        is_correction = r.frequency_code == 7 and pd.notna(r.original_claim_id) and str(r.original_claim_id) != ""
        dup.append(key in seen and not is_correction)
        seen.add(key)
        # Known outcome -> use it. No status -> assume paid; timeline.score_timeline
        # passes predicted statuses for unsubmitted claims.
        status = getattr(r, "status", None) if has_status else None
        paid = status == "paid" if isinstance(status, str) else True
        if paid:
            if total is not None:
                auth_used[r.auth_id] = auth_used.get(r.auth_id, 0) + r.units
            day_paid[dkey] = day_paid.get(dkey, 0) + r.units
    seq["auth_remaining_before"] = rem_before
    seq["day_paid_units_before"] = day_before
    seq["flag_D05"] = dup
    out = seq[~seq["_prior"]].drop(columns="_prior")
    # Flags come back as object dtype when `prior` lacks them; ~ on a Python bool is -2, so cast first.
    for col in [c for c in out.columns if c.startswith("flag_")]:
        out[col] = out[col].astype(bool)
    out["flag_D02"] = out["auth_remaining_before"].notna() & ~out["flag_D08"] & \
        (out["units"] > out["auth_remaining_before"].astype(float))
    out["flag_D06"] = (out["payer"] == "PY02") & (out["day_paid_units_before"] + out["units"] > PY02_DAILY_MAX)
    return out.reset_index(drop=True)

