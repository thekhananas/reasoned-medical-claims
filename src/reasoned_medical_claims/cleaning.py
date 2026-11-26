"""Step 1 of the pipeline: turn the raw CSV exports into clean, typed tables.

Upstream: the four CSV files in the data pack, read as plain text so nothing is guessed.
Downstream: every other module gets its data from `load_all()` and trusts it.
Key invariant: anything unexpected (an unknown payer spelling, an unreadable date,
a repeated claim_id) stops the run loudly instead of slipping through.
The rules here come from the raw-export audit in reports/eda_report.md, section 2.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "Resonance - graduate preparation data"

# The exports spell the three payers nine different ways.
PAYER_ALIASES = {
    "PY01": "PY01", "NORTHWIND HP": "PY01", "NORTHWIND HEALTH PLAN": "PY01",
    "PY02": "PY02", "HARBOR MEDICAID": "PY02", "HARBOR MEDICAID PLAN": "PY02",
    "PY03": "PY03", "SUMMIT CARE": "PY03", "SUMMIT CARE PARTNERS": "PY03",
}
NULL_TOKENS = {"", "NULL", "NAN", "NONE", "N/A", "NA"}


def _str(s: pd.Series, upper: bool = True) -> pd.Series:
    """Trim and upper-case codes, and turn null-like text into a real missing value."""
    s = s.astype("string").str.strip()
    if upper:
        s = s.str.upper()
    return s.mask(s.str.upper().isin(NULL_TOKENS))


def parse_date(s: pd.Series) -> pd.Series:
    """Read dates written either as 2026-06-09 or as 06/09/2026.

    Each format is parsed with its exact pattern. A guessing parser could read
    06/09 as 9 June instead of 6 September without any warning, and dates drive
    the filing-limit and bulletin rules, so a wrong guess would mean wrong denials.
    """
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
    df["payer_raw"] = raw["payer"]   # kept for the data-quality report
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
        # 12 PY03 denials were exported as D99 ("other"), but their remark names
        # contract amendment 3, which is D10. Relabel them so D99 means only "no
        # known reason". The remark fixes the label here and is never a model input;
        # the exported code stays in denial_code_raw.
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
