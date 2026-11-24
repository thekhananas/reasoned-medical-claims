"""Canonical cleaning for the Exchange4Health claims data pack.

Every normalization rule here was found by the raw-export audit in
`scripts/eda_checks.py` (see reports/eda_report.md, section 2).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "Resonance - graduate preparation data"

# Nine raw spellings map onto three payer IDs.
PAYER_ALIASES = {
    "PY01": "PY01", "NORTHWIND HP": "PY01", "NORTHWIND HEALTH PLAN": "PY01",
    "PY02": "PY02", "HARBOR MEDICAID": "PY02", "HARBOR MEDICAID PLAN": "PY02",
    "PY03": "PY03", "SUMMIT CARE": "PY03", "SUMMIT CARE PARTNERS": "PY03",
}
NULL_TOKENS = {"", "NULL", "NAN", "NONE", "N/A", "NA"}


def _str(s: pd.Series, upper: bool = True) -> pd.Series:
    s = s.astype("string").str.strip()
    if upper:
        s = s.str.upper()
    return s.mask(s.str.upper().isin(NULL_TOKENS))


def parse_date(s: pd.Series) -> pd.Series:
    """Exports mix ISO `YYYY-MM-DD` and US `MM/DD/YYYY`. Parse each explicitly
    (never let pandas guess day-first) and fail loudly on anything else."""
    s = _str(s)
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    us = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    out = iso.fillna(us)
    bad = s.notna() & out.isna()
    if bad.any():
        raise ValueError(f"Unparseable dates: {s[bad].unique()[:10]}")
    return out


def clean_claims(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for c in ["claim_id", "agency_id", "patient_id", "service_code", "auth_id",
              "modifier", "original_claim_id"]:
        df[c] = _str(df[c])
    payer = _str(df["payer"])
    df["payer_raw"] = raw["payer"]
    df["payer"] = payer.map(PAYER_ALIASES)
    if df["payer"].isna().any():
        raise ValueError(f"Unknown payer spellings: {payer[df['payer'].isna()].unique()}")
    df["date_of_service"] = parse_date(df["date_of_service"])
    df["submitted_date"] = parse_date(df["submitted_date"])
    df["units"] = pd.to_numeric(df["units"]).astype(int)
    df["billed_amount"] = pd.to_numeric(df["billed_amount"]).round(2)
    df["frequency_code"] = _str(df["frequency_code"]).astype(int)
    if "status" in df:
        df["status"] = _str(df["status"]).str.lower()
        df["paid_amount"] = pd.to_numeric(df["paid_amount"]).round(2)
        df["denial_code"] = _str(df["denial_code"])
        df["remark"] = _str(df["remark"], upper=False)
    # Exact-row export duplicates (same claim_id, every field identical) are
    # artefacts of the export, not payer duplicates (D05). Drop them.
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "payer_raw"])
    if df["claim_id"].duplicated().any():
        raise ValueError("claim_id still not unique after dropping exact duplicates")
    if "denial_code" in df:
        # Some PY03 amendment-3 denials were exported as D99 with an amendment
        # remark. Keep the raw code, but the canonical label is D10.
        df["denial_code_raw"] = df["denial_code"]
        amend = df["remark"].str.contains("amendment 3", case=False, na=False)
        df.loc[amend, "denial_code"] = "D10"
        df["label"] = df["denial_code"].fillna("PAID")
    df["days_to_submit"] = (df["submitted_date"] - df["date_of_service"]).dt.days
    df["implied_rate"] = (df["billed_amount"] / df["units"]).round(2)
    df["dos_weekday"] = df["date_of_service"].dt.day_of_week  # 5,6 = weekend
    return df.reset_index(drop=True)


def clean_authorizations(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for c in ["auth_id", "patient_id", "payer_id", "service_code"]:
        df[c] = _str(df[c])
    df["start_date"] = parse_date(df["start_date"])
    df["end_date"] = parse_date(df["end_date"])
    df["units_authorized"] = pd.to_numeric(df["units_authorized"]).astype(int)
    return df


def clean_evv(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for c in ["visit_id", "caregiver_id", "patient_id", "service_code"]:
        df[c] = _str(df[c])
    df["verification_status"] = _str(df["verification_status"]).str.lower()
    df["clock_in"] = pd.to_datetime(df["clock_in"], format="%Y-%m-%d %H:%M")
    df["clock_out"] = pd.to_datetime(df["clock_out"], format="%Y-%m-%d %H:%M")
    df["minutes"] = (df["clock_out"] - df["clock_in"]).dt.total_seconds() / 60
    # A visit belongs to the clock-in date, even past midnight (billing_basics.md).
    df["visit_date"] = df["clock_in"].dt.normalize()
    return df


def _read(name: str, data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False)


def load_all(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    return {
        "history": clean_claims(_read("claims_history", data_dir)),
        "to_check": clean_claims(_read("claims_to_check", data_dir)),
        "auth": clean_authorizations(_read("authorizations", data_dir)),
        "evv": clean_evv(_read("evv_visits", data_dir)),
    }
