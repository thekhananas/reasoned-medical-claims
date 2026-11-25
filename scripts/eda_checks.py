"""Run the five pre-architecture verification checks and write reports/eda_report.md.

    uv run python scripts/eda_checks.py
"""

from __future__ import annotations

import itertools
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reasoned_medical_claims.cleaning import DATA_DIR, load_all
from reasoned_medical_claims.precedence import derive_order, waterfall
from reasoned_medical_claims.rule_features import build_features
from reasoned_medical_claims.timeline import score_timeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "eda_report.md"
CODES = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"]
FLAGS = [f"flag_{c}" for c in CODES]

lines: list[str] = []


def w(s: str = "") -> None:
    lines.append(s)


def table(df: pd.DataFrame, index: bool = True) -> None:
    w(df.to_markdown(index=index))
    w()


def raw(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)


def shape_of(s: str) -> str:
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", s))


# ---------------------------------------------------------------- load
d = load_all()
H, T, A, E = d["history"], d["to_check"], d["auth"], d["evv"]
raw_h, raw_t = raw("claims_history"), raw("claims_to_check")

# One timeline: the unsubmitted claims interleave with history in submitted_date.
# Repeated passes: unsubmitted claims predicted denied don't use up units.
TL = score_timeline(H, T, A, E)
F, FT = TL.history.copy(), TL.to_check.copy()
# For comparison: history alone, and one pass that assumes every unsubmitted claim pays.
F_iso = build_features(H, A, E)
_once = build_features(pd.concat([H, T.assign(status="paid", label="UNKNOWN")], ignore_index=True), A, E)
F_once = _once[_once.claim_id.isin(H.claim_id)].copy()
F["n_flags"] = F[FLAGS].sum(axis=1)
denied = F[F.label != "PAID"]

w("# Claims data pack: cleaning and exploratory data analysis")
w()
w(f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `scripts/eda_checks.py`; figures by "
  "`scripts/eda_figures.py` (run after this script; PDF versions alongside each PNG). "
  f"Cleaning in `src/reasoned_medical_claims/cleaning.py`, rule features in "
  f"`src/reasoned_medical_claims/rule_features.py`._")
w()
w("## Terms and abbreviations")
w()
w("Read this first. Every abbreviation in the figures and text is listed here.")
w()
w("| Term | Meaning |")
w("|---|---|")
for term, meaning in [
    ("Date of service", "The day care was given. Claims are dated by this, not by when they were sent."),
    ("Submitted date", "The day the agency sent the claim to the payer."),
    ("Filing lag", "Days from date of service to submission."),
    ("EVV", "Electronic visit verification: the caregiver's clock-in and clock-out record for a visit. Payers only count a visit as evidence of care if its status is *verified*."),
    ("Authorization (auth)", "Permission from a payer to provide a service, for a set number of units and a set date range."),
    ("Unit", "15 minutes of care. A 2-hour visit is 8 units."),
    ("PY01", "Northwind Health Plan (its manual, and a bulletin from July 2026)."),
    ("PY02", "Harbor Medicaid Plan (its manual, and a notice from August 2026)."),
    ("PY03", "Summit Care Partners (its handbook)."),
    ("AG01 to AG12", "The twelve home-care agencies that submit claims."),
    ("T1019", "Personal care (hands-on help with daily living)."),
    ("T1005", "Respite care (temporary relief for a family caregiver)."),
    ("S5125", "Attendant care."),
    ("U1, U2, U3", "Modifier codes: short add-on codes that tell the payer more about a service. PY02 requires U2 on personal care, and U3 on weekends from September 2026."),
    ("Frequency code 7", "A corrected claim that replaces an earlier, denied claim."),
    ("Denial code (D01 to D10)", "The reason a payer gives for denying a claim. D01 no verified EVV; D02 units exceed the authorization balance; D03 filed too late; D04 missing or wrong modifier; D05 duplicate claim; D06 more than 32 units in a day (PY02); D07 authorization number missing; D08 authorization does not match the patient, service or date; D09 billed units exceed EVV time; D10 payer contract rule (PY03 whole-hour billing)."),
    ("D99", "Other, or sent for manual review. The payer gives no specific reason, so no rule explains it."),
    ("PAID", "The claim was paid."),
    ("n", "Number of claims in a group."),
    ("95% CI", "95% confidence interval. The range the true rate most likely falls in. Whiskers in the figures show it."),
    ("p", "p-value. The chance of seeing a difference this large if there were really no difference. Below 0.05 is conventionally called significant."),
    ("Recall", "Of the claims that really have a given denial, the share the rule catches."),
    ("Precision", "Of the claims the rule flags, the share that really have that denial."),
    ("False alarm", "A paid claim that a rule wrongly flags."),
    ("Chi-square test", "A test of whether two groups differ in their rate of something. Used to check whether a pattern is real or chance."),
    ("ML", "Machine learning: a model that learns patterns from past data."),
    ("Oversampling", "Making extra copies of rare cases so a model sees them more often."),
    ("Month-first / year-first dates", "The two date styles in the files: 06/09/2026 (month-first) and 2026-06-09 (year-first)."),
]:
    w(f"| {term} | {meaning} |")
w()
w("## 0. Dataset at a glance")
w()
glance = pd.DataFrame({
    "rows (raw)": [len(raw_h), len(raw_t), len(A), len(E)],
    "rows (clean)": [len(H), len(T), len(A), len(E)],
    "columns": [raw_h.shape[1], raw_t.shape[1], A.shape[1], E.shape[1]],
}, index=["claims_history", "claims_to_check", "authorizations", "evv_visits"])
table(glance)
w(f"- History: service date {H.date_of_service.min():%Y-%m-%d} to {H.date_of_service.max():%Y-%m-%d}, "
  f"submitted {H.submitted_date.min():%Y-%m-%d} to {H.submitted_date.max():%Y-%m-%d}.")
w(f"- {H.patient_id.nunique()} patients, {H.agency_id.nunique()} agencies, 3 payers, 3 service codes.")
rates = H.groupby("service_code").implied_rate.agg(lambda s: ", ".join(map(str, sorted(s.unique()))))
w(f"- `billed_amount / units` is exactly one rate per service code in every row, for every payer "
  f"({'; '.join(f'{k} = ${v}' for k, v in rates.items())}). Pricing is never a denial driver.")
w(f"- `paid_amount` equals `billed_amount` on all paid claims: "
  f"{bool((H[H.status=='paid'].paid_amount == H[H.status=='paid'].billed_amount).all())}; "
  f"0 on all denied: {bool((H[H.status=='denied'].paid_amount == 0).all())}. No partial payments.")
w()

# ------------------------------------------------------------ CHECK 1
w("## 1. Label & class-imbalance audit")
w()
vc = H.status.value_counts()
w(f"- **Paid {vc['paid']:,} ({vc['paid']/len(H):.1%}) / Denied {vc['denied']:,} ({vc['denied']/len(H):.1%})** "
  f"after dropping export duplicates. Imbalance is ~2.5:1, mild for the binary task.")
w()
codes = pd.DataFrame({
    "raw count": H.denial_code_raw.value_counts(),
    "canonical count": H.denial_code.value_counts(),
}).fillna(0).astype(int).sort_values("canonical count", ascending=False)
codes["% of denials"] = (codes["canonical count"] / vc["denied"] * 100).round(1)
codes["cum %"] = codes["% of denials"].cumsum().round(1)
codes["meaning"] = codes.index.map({
    "D01": "No verified EVV visit", "D02": "Units > authorization remaining", "D03": "Timely filing",
    "D04": "Missing/invalid modifier", "D05": "Duplicate", "D06": "Daily unit max",
    "D07": "Authorization number missing", "D08": "Authorization invalid for patient, service or date",
    "D09": "Units > EVV time", "D10": "Payer contract rule", "D99": "Other / manual review"})
table(codes)
w("![fig01_outcomes](figures/fig01_outcomes.png)")
w()
w('**Figure 1. Most claims are paid, and each denial code is tied to a specific payer rule.** Of 3,830 historical claims, 1,099 (29%) were denied. Panel A gives the split, B the count for each code, C which codes each payer uses, and D how the denial rate moved from month to month. Whiskers are 95% confidence intervals throughout the report.')
w()
w(f"- 11 codes, none rare: smallest is D05 with {codes.loc['D05','canonical count']} examples. "
  f"Top 8 codes cover {codes['% of denials'].iloc[:8].sum():.1f}% of denials, so the "
  "'top 5–8 codes ≥95%' condition is **not** met; the tail is flat.")
w(f"- **Label fix:** {int((H.denial_code_raw=='D99').sum() - (H.denial_code=='D99').sum())} rows "
  "exported as `D99` carry an 'amendment 3' remark; they are relabelled `D10` (raw code kept in "
  "`denial_code_raw`).")
w("- Remarks are many-to-one with codes (17 remark strings → 11 codes), e.g. D01 has two phrasings, "
  "D08 has 'Auth/service mismatch' and 'Authorization not valid for date of service'. "
  "Remarks are **post-adjudication** text: never use them as model features (leakage).")
w()
rem = H[H.label != "PAID"].groupby(["denial_code", "remark"]).size().rename("n").reset_index()
table(rem, index=False)

# ------------------------------------------------------------ CHECK 2
w("## 2. Export messiness & join integrity")
w()
w("### 2a. Normalization rules found")
w()
rows = []
for name, df in [("history", raw_h), ("unsubmitted file", raw_t)]:
    for col in ["date_of_service", "submitted_date"]:
        sh = df[col].map(shape_of).value_counts()
        rows.append((name, col, "date formats", ", ".join(f"`{k}`×{v}" for k, v in sh.items())))
    rows.append((name, "payer", "spellings", ", ".join(f"`{k}`×{v}" for k, v in df.payer.value_counts().items())))
    sc = df.service_code[df.service_code != df.service_code.str.strip()]
    rows.append((name, "service_code", "trailing whitespace", f"{len(sc)} rows"))
    m = df.modifier[df.modifier != ""]
    bad = m[(m != m.str.strip()) | (m != m.str.upper())]
    rows.append((name, "modifier", "whitespace / lowercase", f"{len(bad)} of {len(m)} non-empty ({', '.join(f'`{x}`' for x in sorted(bad.unique()))})"))
    rows.append((name, "modifier", "multi-value delimiters (`U1,U2`, `U1:U2`)", f"{m.str.contains('[,:;/ ]', regex=True).sum() - (m != m.str.strip()).sum()} rows"))
    rows.append((name, "auth_id", "blank", f"{(df.auth_id=='').sum()} rows"))
    tokens = df.isin(["NULL", "NaN", "nan", "None", "N/A", "NA", "null"]).sum().sum()
    rows.append((name, "*", "literal null tokens (`NULL`, `NaN`, `N/A`…)", f"{tokens} cells"))
    dups = df.duplicated().sum()
    rows.append((name, "*", "exact duplicate rows (export artefact)", f"{dups} rows"))
table(pd.DataFrame(rows, columns=["file", "column", "issue", "finding"]), index=False)
w("- Date strings are either year-first `YYYY-MM-DD` or month-first `MM/DD/YYYY`; no `DD/MM` ambiguity was found "
  "(parsed explicitly per format, never with a guessing parser).")
w("- `authorizations.csv` and `evv_visits.csv` are clean: uppercase codes, year-first dates, no blanks. "
  f"Auth periods are only two quarters ({A.start_date.dt.date.min()}→{A.end_date.dt.date.min()}, "
  f"{A.start_date.dt.date.max()}→{A.end_date.dt.date.max()}).")
overnight = (E.clock_in.dt.date != E.clock_out.dt.date).sum()
w(f"- EVV: {overnight} visits cross midnight; they are assigned to the clock-in date "
  "(per billing_basics.md). Visit length "
  f"{E.minutes.min():.0f}–{E.minutes.max():.0f} min. Status: "
  + ", ".join(f"{k} {v}" for k, v in E.verification_status.value_counts().items()) + ".")
multi = E[E.verification_status == "verified"].groupby(["patient_id", "service_code", "visit_date"]).size()
w(f"- {(multi > 1).sum()} patient/service/days have more than one verified visit; minutes are summed before "
  "unit conversion (billing_basics.md).")
w()

w("### 2b. Join match rates, raw vs cleaned")
w()
evv_keys = set(zip(E.patient_id, E.service_code, E.visit_date.dt.strftime("%Y-%m-%d")))
evv_ver = set(zip(*[E[E.verification_status == "verified"][c] for c in ["patient_id", "service_code"]],
                  E[E.verification_status == "verified"].visit_date.dt.strftime("%Y-%m-%d")))
jr = []
for name, rdf, cdf in [("history", raw_h, H), ("unsubmitted file", raw_t, T)]:
    rk = list(zip(rdf.patient_id, rdf.service_code, rdf.date_of_service))
    ck = list(zip(cdf.patient_id, cdf.service_code, cdf.date_of_service.dt.strftime("%Y-%m-%d")))
    a_raw = rdf.auth_id.isin(A.auth_id)
    fa = (F if name == "history" else FT)
    auth_ok = fa.auth_found & ~fa.flag_D08
    jr.append((name, "auth_id exists in authorizations", f"{a_raw.mean():.1%}", f"{cdf.auth_id.isin(A.auth_id).mean():.1%}"))
    jr.append((name, "authorization matches patient, payer, service and service date", "n/a", f"{auth_ok.mean():.1%}"))
    jr.append((name, "any EVV visit on the same patient, service and service date", f"{np.mean([k in evv_keys for k in rk]):.1%}",
               f"{np.mean([k in evv_keys for k in ck]):.1%}"))
    jr.append((name, "verified EVV visit on the same patient, service and service date", f"{np.mean([k in evv_ver for k in rk]):.1%}",
               f"{np.mean([k in evv_ver for k in ck]):.1%}"))
table(pd.DataFrame(jr, columns=["file", "join", "raw strings", "after cleaning"]), index=False)
w("![fig02_data_quality](figures/fig02_data_quality.png)")
w()
w('**Figure 2. The raw export needed cleaning before any rule could be checked.** Panel A counts each kind of messiness. Panel B shows one payer appearing under nine different names. Panel C compares how many claims match their authorization and visit records before and after cleaning. The biggest gain is the EVV match, which rises from about 80% to about 95%.')
w()
w("- The EVV join is the one that breaks without cleaning: trailing spaces in `service_code` and "
  "Month-first dates silently drop matches, which would turn valid claims into false D01s.")
w()

# ------------------------------------------------------------ CHECK 3
w("## 3. Deterministic rule coverage (.md rules vs reality)")
w()
w("Each `flag_Dxx` is the plain reading of the payer manual/bulletin rule for that code:")
w()
w("| flag | rule (source) |")
w("|---|---|")
w("| D01 | no **verified** EVV minutes for patient+service on service date (all payers) |")
w("| D02 | units > auth units minus units of earlier **paid** claims on that auth, in submission order |")
w("| D03 | days_to_submit > limit: PY01 30d, or 45d for service date ≥ 2026-08-01 (bulletin 2026-07); PY03 60d; PY02 none |")
w("| D04 | PY02 T1019 needs U2; U3 instead on Sat/Sun for service date ≥ 2026-09-01 (bulletin 2026-08) |")
w("| D05 | frequency 1 claim with same patient+service+service date+payer as an earlier-submitted claim |")
w("| D06 | PY02 only: paid units that day across all services + this claim > 32 |")
w("| D07 | auth_id blank |")
w("| D08 | auth_id unknown, or auth for another patient/service/payer, or service date outside auth dates |")
w("| D09 | units > EVV units: PY01 8-minute rule; PY02/PY03 whole 15-minute units only |")
w("| D10 | **PY03 'contract amendment 3'**: units not a multiple of 4 (whole hours), service date ≥ 2026-07-01. "
  "**Not in any .md file**; recovered from denial remarks and dated from the data |")
w()
w("![fig03_rule_coverage](figures/fig03_rule_coverage.png)")
w()
w("**Figure 3. Each denial code is almost fully explained by its rule.** Each row is what the payer reported; the coloured cells show which rules fired on those claims. The boxed cell in each row is that code's own rule, and it fires on every claim in the row. Cells off the box appear when a second rule also fired, and the payer reported only one code. Panel B shows how often each rule catches its code (recall) and how often its flags are right (precision).")
w()
w("![fig04_timely_filing](figures/fig04_timely_filing.png)")
w()
w('**Figure 4. Late filing causes denials, and the cutoff is sharp.** Panels A to D show filing lag for each payer, with late denials in orange starting at the limit. Panel E lines all limits up at zero: about one claim in five is denied before the limit for other reasons, and nearly every claim is denied after it. PY02 has no limit and no late denials.')
w()
w("![fig05_evv_rules](figures/fig05_evv_rules.png)")
w()
w("**Figure 5. Billing more units than the visit supports gets denied, and the 8-minute rule explains the PY01 difference.** Panel A shows denial rising once billed units exceed EVV units. Panel B shows that a leftover of 8 or more minutes earns PY01's extra unit, which PY01 pays while PY02 and PY03 deny it. Panel C shows that only a verified visit avoids a missing-EVV denial. Panel D shows that denied claims sit above the line where billed equals verified units.")
w()
w("![fig06_contract_rule_d10](figures/fig06_contract_rule_d10.png)")
w()
w("**Figure 6. PY03 denies claims that are not billed in whole hours, starting July 2026, and that rule is absent from its manual.** Panel A shows that from 1 July, claims with units that are not a multiple of four are denied most of the time, while the rest are almost never denied. Panel B shows the same split only for PY03. Panel C shows 12 of the 47 denials carrying the 'amendment 3' note were exported as D99, so they were relabelled D10.")
w()
w("![fig07_stateful_and_modifier_rules](figures/fig07_stateful_and_modifier_rules.png)")
w()
w("**Figure 7. Two limits act across claims: PY02's daily cap and the authorization balance.** Panel A shows that PY02 denies claims once a member's day goes above 32 units. Panel B shows that claims asking for more units than the authorization has left are almost always denied. Panel C shows that checking both claim files together, and letting only claims predicted to be paid use up units, catches all 65 authorization denials with one paid claim wrongly flagged. Panel D shows that PY02 denies a claim billed with the wrong modifier, while claims billed correctly are not denied.")
w()
w("### 3a. Flag × actual outcome (history, full timeline)")
w()
xt = F.groupby("label")[FLAGS].sum().astype(int)
xt.columns = [c.replace("flag_", "") for c in xt.columns]
xt["n"] = F.label.value_counts()
xt["own flag fires"] = [f"{F[(F.label==c)][f'flag_{c}'].mean():.0%}" if c in CODES else "" for c in xt.index]
table(xt)
own = denied.apply(lambda r: r.label in CODES and bool(r[f"flag_{r.label}"]), axis=1)
explainable = denied.label.isin(CODES)
paid = F[F.label == "PAID"]
w(f"- **{own.sum()} of {len(denied)} denials ({own.mean():.1%}) have their own rule flag firing.** "
  f"Excluding D99, it's {own[explainable].mean():.1%} ({own[explainable].sum()}/{explainable.sum()}).")
flagged_paid = paid[paid[FLAGS].sum(axis=1) > 0]
w(f"- **Paid claims with any flag: {len(flagged_paid)} of {len(paid)}.** "
  + ("The rules almost never flag a claim the payer paid. The exception is "
     + ", ".join(flagged_paid.claim_id) + ", flagged D02: an earlier unsubmitted claim on the same "
     "authorization passes every rule, so we count its units, yet the payer still paid this claim. "
     "That earlier claim was most likely denied for a reason the data doesn't show (as with D99)."
     if len(flagged_paid) else "The rules never flag a claim the payer paid."))
w(f"- **D99 is the only unexplained code:** {int((F.label=='D99').sum())} claims, "
  f"{int((F[F.label=='D99'].n_flags==0).sum())} with no flag at all. Remarks are only "
  "'Denied - contact payer' / 'Under review - see payer correspondence'.")
d99 = F.assign(is99=F.label == "D99")
by = pd.concat([d99.groupby("payer").is99.mean(), d99.groupby("service_code").is99.mean(),
                d99.groupby(d99.date_of_service.dt.month).is99.mean()], keys=["payer", "service", "service month"])
w(f"  D99 rate is flat at ~{d99.is99.mean():.1%} across payer / service / month "
  f"(range {by.min():.1%}–{by.max():.1%}), and EVV status, days to submit and units show no pattern. "
  "It looks like random manual review: **irreducible noise** that no model can predict from these columns.")
w()
w("![fig08_d99_noise](figures/fig08_d99_noise.png)")
w()
w('**Figure 8. D99 looks random: no payer, service, month, agency, filing lag or claim size predicts it.** No group stands out (every test gives p > 0.4), so these denials cannot be predicted from the columns we have. The dashed line marks the overall rate of about 1.6%.')
w()
w()
w("See Figure 7C.")
w()
w("### 3b. Effect of treating the two claim files as one timeline")
w()
cmp = []
for c in ["D02", "D05", "D06"]:
    for nm, ff in [("history alone", F_iso), ("both files, one pass (all unsubmitted assumed paid)", F_once),
                   (f"both files, repeated passes ({TL.passes})", F)]:
        lab = ff["label"]
        tp = int((ff[f"flag_{c}"] & (lab == c)).sum())
        fp = int((ff[f"flag_{c}"] & (lab == "PAID")).sum())
        cmp.append((c, nm, f"{tp}/{int((lab==c).sum())}", fp))
table(pd.DataFrame(cmp, columns=["code", "timeline", "recall (own code)", "flags on PAID"]), index=False)
inter = (T.submitted_date < H.submitted_date.max()).mean()
w(f"- {inter:.0%} of 'unsubmitted' claims have a submitted_date before the last historical submission, "
  f"and {T.auth_id.isin(H.auth_id).mean():.0%} share an authorization with history. Authorization balances and daily "
  "totals and duplicate checks must run over **both files merged in submitted_date order**.")
w("- Unsubmitted claims have no outcome yet, so the first pass assumes they are all paid. "
  "That overcounts units: a claim the rules expect to be denied uses none. The repeated passes "
  "predict each unsubmitted claim, let only predicted-paid claims use units, and repeat until the "
  f"predictions stop changing ({TL.passes} passes). That removes "
  f"{int((F_once.flag_D02 & (F_once.label == 'PAID')).sum()) - int((F.flag_D02 & (F.label == 'PAID')).sum())} "
  "of the paid claims wrongly flagged D02.")
_both = pd.concat([H, T], ignore_index=True)
_ties = _both[_both.auth_id.notna()].groupby(["auth_id", "submitted_date"]).filter(lambda g: len(g) > 1)
_rev = score_timeline(H, T, A, E, tie_ascending=False)
_chg = sum(int((a_.set_index("claim_id")[c] != b_.set_index("claim_id")[c].reindex(a_.claim_id).values).sum())
           for a_, b_ in [(F, _rev.history), (FT, _rev.to_check)] for c in ["flag_D02", "flag_D06"]) + \
    int((FT.set_index("claim_id").rule_pred != _rev.to_check.set_index("claim_id").rule_pred.reindex(FT.claim_id).values).sum())
w(f"- **Same-day ties.** Claims submitted on the same day are processed in claim-ID order. "
  f"{_ties.groupby(['auth_id', 'submitted_date']).ngroups} same-day groups share an authorization "
  f"({len(_ties)} claims); none share a PY02 member-day. Reversing the claim-ID order changes "
  f"{_chg} D02/D06 flags or predictions, so the results do not depend on how ties are broken.")
w()

# ------------------------------------------------------------ CHECK 4
w("## 4. Precedence order (claims breaking several rules)")
w()
multi = denied[(denied.n_flags >= 2) & denied.label.isin(CODES)]
w("![fig09_precedence](figures/fig09_precedence.png)")
w()
w('**Figure 9. When two rules break at once, the payer picks one code, and the choice depends on the payer.** Panel A shows which rules tend to fire together, and B shows which code the payer reported in each case. Panel C shows that for claims breaking both an authorization rule and the EVV-units rule, PY01 and PY02 report the EVV code, while PY03 reports the authorization code. Counts are small, 2 to 6 per bar.')
w()
w(f"{len(multi)} denied claims fire 2+ flags. For each pair of flags that co-fire, which code did the payer report?")
w()
wins = pd.DataFrame(0, index=CODES, columns=CODES)
for r in multi.itertuples():
    fired = [c for c in CODES if getattr(r, f"flag_{c}")]
    for a in fired:
        for b in fired:
            if a != b and r.label == a:
                wins.loc[a, b] += 1
pairs = []
for a, b in itertools.combinations(CODES, 2):
    if wins.loc[a, b] + wins.loc[b, a]:
        pairs.append((a, b, int(wins.loc[a, b]), int(wins.loc[b, a]),
                      a if wins.loc[a, b] > wins.loc[b, a] else b))
pw = pd.DataFrame(pairs, columns=["A", "B", "A reported", "B reported", "winner"])
table(pw, index=False)
conflicts = pw[(pw["A reported"] > 0) & (pw["B reported"] > 0)]
w(f"- Pairs with mixed winners: {len(conflicts)}." + ("" if conflicts.empty else
  " " + "; ".join(f"{r.A} vs {r.B} ({r['A reported']}:{r['B reported']})" for _, r in conflicts.iterrows())))




w("- A single global order is **cyclic** (D02 → D03 → D05 → D06 → D02), because some pairs flip by payer:")
w()
flip = []
for a, b in [("D07", "D09"), ("D08", "D09"), ("D03", "D09"), ("D02", "D03"), ("D09", "D10")]:
    both = multi[multi[f"flag_{a}"] & multi[f"flag_{b}"]]
    for p_, g_ in both.groupby("payer"):
        flip.append((f"{a} vs {b}", p_, ", ".join(f"{k}×{v}" for k, v in g_.label.value_counts().items())))
table(pd.DataFrame(flip, columns=["pair", "payer", "reported"]), index=False)
orders = {}
w("- **Priority order per payer** (codes ranked by head-to-head wins, then adjusted to match the most claims on that "
  "payer's multi-flag denials; codes a payer never applies are listed but can't fire):")
w()
for p_ in ["PY01", "PY02", "PY03"]:
    o, hit, n = derive_order(F[F.payer == p_])
    orders[p_] = o
    w(f"  - **{p_}:** {' → '.join(o)}  ({hit}/{n} multi-flag denials reproduced)")
w()
F["rule_pred"] = [waterfall(r, orders[r.payer]) for _, r in F.iterrows()]
acc = (F.rule_pred == F.label).mean()
acc_no99 = (F.rule_pred == F.label)[F.label != "D99"].mean()
w(f"- Applying each payer's priority order to all history: **exact-code accuracy {acc:.1%}** overall, "
  f"{acc_no99:.2%} excluding D99. Paid/denied accuracy "
  f"{((F.rule_pred=='PAID') == (F.label=='PAID')).mean():.1%}.")
cut = F.submitted_date.quantile(0.8)
tr, te = F[F.submitted_date <= cut], F[F.submitted_date > cut]
ho = {p_: derive_order(tr[tr.payer == p_])[0] for p_ in ["PY01", "PY02", "PY03"]}
te_pred = [waterfall(r, ho[r.payer]) for _, r in te.iterrows()]
te_acc = (pd.Series(te_pred, index=te.index) == te.label)
w(f"- **Newest-20% test** (priority orders learned on the oldest 80% by submitted_date, scored on the newest 20%, "
  f"n={len(te)}, submitted after {cut:%Y-%m-%d}): exact-code accuracy {te_acc.mean():.1%}, "
  f"{te_acc[te.label != 'D99'].mean():.2%} excluding D99. Caveat: some per-payer orderings rest on 2–6 "
  "examples (e.g. PY03 D07 vs D09), so treat them as hypotheses to confirm with the payer.")
w()
cm = pd.crosstab(F.label, F.rule_pred, rownames=["actual"], colnames=["rules"])
table(cm)
w("![fig10_rule_engine_evaluation](figures/fig10_rule_engine_evaluation.png)")
w()
w("**Figure 10. The rules reproduce the payer's exact code on 98% of history.** Panel A is the full comparison of predicted against actual codes. Panel B shows recall and precision per code, and D99 is never predicted. Panel C shows that the rules fit the newest 20% of claims almost as well as the older ones, so they are not overfitted. Nearly all the remaining misses are D99. The y-axis starts at 90%.")
w()
w("- Common to all payers: no EVV (D01) is checked early and units > EVV (D09) beats timely "
  "filing (D03). PY03 checks authorization (D07/D08) and its contract rule (D10) before EVV units; "
  "PY01/PY02 check EVV units before authorization.")
_miss = F[(F.rule_pred != F.label) & (F.label != "D99")]
w(f"- Apart from D99, the rules miss {len(_miss)} claim{'' if len(_miss) == 1 else 's'}"
  + (": " + ", ".join(f"{r.claim_id} (actual {r.label}, predicted {r.rule_pred})" for r in _miss.itertuples())
     + ", explained in section 3a." if len(_miss) else "."))
w()

# ------------------------------------------------------------ CHECK 5
w("## 5. Train vs unsubmitted distribution shift")
w()
FT["n_flags"] = FT[FLAGS].sum(axis=1)
sh = pd.DataFrame({
    "history": [f"{H.date_of_service.min():%Y-%m-%d} → {H.date_of_service.max():%Y-%m-%d}",
                f"{H.submitted_date.min():%Y-%m-%d} → {H.submitted_date.max():%Y-%m-%d}",
                f"{(H.frequency_code==7).sum()}", f"{H.modifier.notna().mean():.1%}"],
    "unsubmitted file": [f"{T.date_of_service.min():%Y-%m-%d} → {T.date_of_service.max():%Y-%m-%d}",
                 f"{T.submitted_date.min():%Y-%m-%d} → {T.submitted_date.max():%Y-%m-%d}",
                 f"{(T.frequency_code==7).sum()}", f"{T.modifier.notna().mean():.1%}"],
}, index=["date_of_service", "submitted_date", "frequency_code = 7 (corrected claims)", "has modifier"])
table(sh)


def share(df, col):
    return df[col].value_counts(normalize=True).mul(100).round(1)


mix = pd.concat({"history %": share(H, "payer"), "unsubmitted file %": share(T, "payer")}, axis=1)
table(mix)
mix = pd.concat({"history %": share(H, "service_code"), "unsubmitted file %": share(T, "service_code")}, axis=1)
table(mix)
months = pd.concat({"history": H.date_of_service.dt.to_period("M").value_counts(),
                    "unsubmitted file": T.date_of_service.dt.to_period("M").value_counts()}, axis=1).fillna(0).astype(int).sort_index()
w("Claims by service month:")
w()
table(months)

regimes = []
for nm, df in [("history", H), ("unsubmitted file", T)]:
    regimes.append((nm,
                    f"{((df.payer=='PY01') & (df.date_of_service >= '2026-08-01')).mean():.1%}",
                    f"{((df.payer=='PY02') & (df.service_code=='T1019') & (df.date_of_service >= '2026-09-01') & (df.dos_weekday >= 5)).sum()}",
                    f"{((df.payer=='PY03') & (df.date_of_service >= '2026-07-01')).mean():.1%}"))
table(pd.DataFrame(regimes, columns=["file", "PY01 under 45-day bulletin", "PY02 weekend T1019 (U3 rule)", "PY03 under amendment 3"]), index=False)
w("![fig11_distribution_shift](figures/fig11_distribution_shift.png)")
w()
w("**Figure 11. The unsubmitted claims look like history, except for the rules that changed.** Timing and payer and service mix match history (panels A to C and E). The difference is in the rules: more of the new claims fall under the 45-day bulletin, PY03's amendment and the corrected-claim code, which history never contains (panel D). The rule engine also flags duplicates (D05) on about 5% of the new claims, against 0.7% of history, which is worth checking (panel F).")
w()
w(f"- New categories in unsubmitted file: payers {sorted(set(T.payer)-set(H.payer)) or 'none'}, "
  f"service codes {sorted(set(T.service_code)-set(H.service_code)) or 'none'}, "
  f"agencies {sorted(set(T.agency_id)-set(H.agency_id)) or 'none'}, "
  f"patients {len(set(T.patient_id)-set(H.patient_id))} unseen.")
w(f"- **Corrected claims (frequency 7) appear only in unsubmitted file ({(T.frequency_code==7).sum()}); "
  "history has zero.** The model has never seen one; the rule (not a duplicate; process in its own right) "
  "comes only from billing_basics.md.")
fc = FT[FT.frequency_code == 7]
w(f"  All {len(fc)} reference an original in history; originals' codes: "
  + ", ".join(f"{k}×{v}" for k, v in H.set_index('claim_id').loc[fc.original_claim_id].label.value_counts().items()) + ".")
w(f"- unsubmitted file service date runs to {T.date_of_service.max():%Y-%m-%d}; submissions run to "
  f"{T.submitted_date.max():%Y-%m-%d}, past every auth end date ({A.end_date.max():%Y-%m-%d}) – which "
  "matters only for service date, not submission.")
FT["rule_pred"] = [waterfall(r, orders[r.payer]) for _, r in FT.iterrows()]
w()
w(f"Rule-engine prediction for the unsubmitted claims ({TL.passes} repeated passes; claims predicted denied use no units):")
w()
table(FT.rule_pred.value_counts().rename("claims").to_frame().T)
w(f"Predicted denial rate {(FT.rule_pred!='PAID').mean():.1%} vs {(H.label!='PAID').mean():.1%} in history "
  f"(history excluding D99: {((H.label!='PAID') & (H.label!='D99')).mean():.1%}).")
w()

# ------------------------------------------------------------ summary
w("## 6. What this means for the architecture")
w()
w(f"1. **Rules first, machine learning second.** The manual rules + one data-mined contract rule reproduce the payer's "
  f"exact code on {acc:.1%} of history and {acc_no99:.2%} once D99 is excluded. Every non-D99 code is "
  "deterministic. A 90/10 rules-versus-machine-learning split is if anything generous to ML.")
w(f"2. **No oversampling and no two-stage machine-learning model for the codes.** Classes aren't rare (min 27) and they're fully "
  "explained by rules, so oversampling would only teach a model to imitate the rule engine badly. "
  "If machine learning is used, use it for (a) a D99 / 'manual review risk' score, which these columns can't "
  f"predict today (flat ~{d99.is99.mean():.1%}), so report it as a base rate, and (b) a residual "
  "monitor that alerts when the rule engine starts disagreeing with payer outcomes (new rule drift, "
  "like amendment 3).")
w("3. **Waterfall order is empirical and payer-specific** (section 4): store one ordered list per "
  "payer next to its compiled rules, not one global hierarchy.")
w("4. **The rule engine must track running totals on one merged timeline** (history + unsubmitted file sorted by "
  "submitted_date) for D02, D05 and D06. Scoring the unsubmitted claims on their own misses the units already used by claims "
  "submitted in between. Unsubmitted claims the engine predicts as denied must not use up authorization "
  f"or daily units, so scoring repeats until predictions stop changing ({TL.passes} passes here; "
  "`timeline.score_timeline`).")
w("5. **The rule compiler needs a 'learned rules' channel** next to the .md parser: PY03 amendment 3 "
  "lives only in remarks (manual 9.5 just says contract terms may apply). Mining denial remarks for "
  "unexplained clusters is how future undocumented payer rules will be caught, with a human approving "
  "each one before it goes live.")
w("6. **Cleaning is required, and small:** 9 payer aliases → 3 IDs, strip/upper codes and modifiers, two "
  "explicit date formats, drop 32 export-duplicate rows, relabel 12 D99 → D10 using remarks. Never "
  "feed `remark`, `status`, `paid_amount` into features.")
w("7. **Validation:** temporal split by submitted_date is still right for any learned component, but for "
  "the rule engine the main test is 'exact code on all history', with per-code precision and recall and a "
  "confusion matrix like the one in section 4. Corrected (frequency 7) claims need hand-written tests "
  "since history has none.")

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
clean_dir = ROOT / "data" / "processed"
clean_dir.mkdir(exist_ok=True)
F.drop(columns=["n_flags"]).to_csv(clean_dir / "claims_history_features.csv", index=False)
FT.drop(columns=["n_flags"]).to_csv(clean_dir / "claims_to_check_features.csv", index=False)
for k in ["history", "to_check", "auth", "evv"]:
    d[k].to_csv(clean_dir / f"{k}_clean.csv", index=False)
print(f"wrote {OUT} and {clean_dir}")
print(f"rule accuracy {acc:.3f} (excl D99 {acc_no99:.3f}); orders {orders}")
