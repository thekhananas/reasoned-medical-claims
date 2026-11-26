"""Step 2: check every claim against each payer rule, one yes/no flag per code.

`flag_Dxx` is True when a claim breaks the rule behind denial code Dxx, read
plainly from the payer manuals and bulletins, plus one PY03 contract rule
found in the denial remarks.
Upstream: clean claims, authorizations and EVV visits from cleaning.py.
Downstream: precedence.py picks one code from the flags; timeline.py and
fix_engine.py call `build_features`.
Key invariant: a claim only sees claims submitted before it (same-day ties go
by claim_id), so unsubmitted claims are scored without looking ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIMELY_FILING_DAYS = {"PY02": None, "PY03": 60}  # PY02 has no limit; PY01 depends on the date, see timely_limit
# PY01 bulletin 2026-07: services from this date get 45 days to file instead of 30.
PY01_BULLETIN_DOS = pd.Timestamp("2026-08-01")
# PY02 notice 2026-08: weekend personal care needs modifier U3 from this date.
PY02_WEEKEND_DOS = pd.Timestamp("2026-09-01")
# PY02 manual: at most 32 paid units per member per day, all services combined.
PY02_DAILY_MAX = 32
# PY03 "contract amendment 3": bill whole hours only (units a multiple of 4).
# It is in no manual or bulletin. We found it in the denial remarks and dated
# it from the data; it applies by date of service.
PY03_AMENDMENT3_DOS = pd.Timestamp("2026-07-01")


def evv_units_allowed(minutes: float, payer: str) -> int:
    """Billable 15-minute units for a day's verified minutes, using the payer's rounding."""
    if np.isnan(minutes):
        return 0
    full, rem = divmod(int(minutes), 15)
    # PY01 uses the 8-minute rule: a leftover of 8+ minutes earns one more unit.
    # PY02 and PY03 pay whole 15-minute units only.
    if payer == "PY01" and rem >= 8:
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
    """Return `claims` with its rule flags and the balances behind them.

    `prior` holds other claims on the same timeline, each with a `status`. They are
    not returned, but they use up authorization units, daily units and duplicate
    keys. History and unsubmitted claims interleave in submission date, so scoring
    either file needs the other one on the timeline (reports/eda_report.md, 3b).
    """
    df = claims.copy()

    # Payers add up same-day visits, and only verified time counts as evidence of
    # care (billing_basics.md). Keep the other statuses: the fix engine uses them
    # to say why EVV is missing.
    ev = evv.groupby(["patient_id", "service_code", "visit_date", "verification_status"])["minutes"] \
            .sum().unstack(fill_value=np.nan)
    ev.columns = [f"evv_min_{c}" for c in ev.columns]
    df = df.merge(ev, how="left", left_on=["patient_id", "service_code", "date_of_service"],
                  right_index=True)
    for c in ["evv_min_verified", "evv_min_rejected", "evv_min_manual_edit_pending"]:
        if c not in df:
            df[c] = np.nan
    df["evv_units_allowed"] = [evv_units_allowed(m, p) for m, p in zip(df.evv_min_verified, df.payer)]

    a = auth.rename(columns={"patient_id": "auth_patient", "payer_id": "auth_payer",
                             "service_code": "auth_service"})
    df = df.merge(a, how="left", on="auth_id")
    df["auth_found"] = df["auth_patient"].notna()

    # Rules that depend on this claim alone.
    df["flag_D07"] = df["auth_id"].isna()
    df["flag_D08"] = df["auth_id"].notna() & (
        ~df["auth_found"]
        | (df["auth_patient"] != df["patient_id"])
        | (df["auth_service"] != df["service_code"])
        | (df["auth_payer"] != df["payer"])
        | (df["date_of_service"] < df["start_date"])
        | (df["date_of_service"] > df["end_date"])
    ).fillna(True)   # an auth_id the authorization table doesn't know counts as invalid
    df["flag_D01"] = df["evv_min_verified"].isna()
    # Units can only exceed verified time when there is verified time; otherwise it's D01.
    df["flag_D09"] = ~df["flag_D01"] & (df["units"] > df["evv_units_allowed"])
    df["timely_limit"] = [timely_limit(p, d) for p, d in zip(df.payer, df.date_of_service)]
    df["flag_D03"] = df["days_to_submit"] > df["timely_limit"]
    df["required_modifier"] = [required_modifier(p, s, d) for p, s, d in
                               zip(df.payer, df.service_code, df.date_of_service)]
    df["flag_D04"] = df["required_modifier"].notna() & (df["modifier"].fillna("") != df["required_modifier"].fillna(""))
    df["flag_D10"] = (df["payer"] == "PY03") & (df["units"] % 4 != 0) & \
        (df["date_of_service"] >= PY03_AMENDMENT3_DOS)

    # Rules that depend on earlier claims (D02, D05, D06). Walk the whole timeline
    # in submission order so each claim sees only what came before it.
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
        # D05 counts every earlier claim, paid or denied: billing_basics.md says a
        # repeat is a duplicate "whatever happened to the first one". The exception
        # is a corrected claim (frequency 7) that names the claim it replaces.
        is_correction = r.frequency_code == 7 and pd.notna(r.original_claim_id) and str(r.original_claim_id) != ""
        dup.append(key in seen and not is_correction)
        seen.add(key)
        # D02 and D06 count only paid claims, because a denied claim uses no units.
        # History claims carry their real status. Claims without one are assumed
        # paid; timeline.score_timeline passes predicted statuses for unsubmitted claims.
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
    # When `prior` is given, flag columns come back as plain Python objects, padded
    # with NaN for the prior rows. On a Python bool, ~True is -2, which counts as
    # true, so D02 below would ignore D08. Cast to real booleans before combining.
    for col in [c for c in out.columns if c.startswith("flag_")]:
        out[col] = out[col].astype(bool)
    # Only check the balance of an authorization that really fits this claim; D08 covers the rest.
    out["flag_D02"] = out["auth_remaining_before"].notna() & ~out["flag_D08"] & \
        (out["units"] > out["auth_remaining_before"].astype(float))
    out["flag_D06"] = (out["payer"] == "PY02") & (out["day_paid_units_before"] + out["units"] > PY02_DAILY_MAX)
    return out.reset_index(drop=True)

