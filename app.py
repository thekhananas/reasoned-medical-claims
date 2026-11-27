"""Live demo: pre-submission claim workbench for agency billing managers and reviewers.

Upstream: the same pipeline as the scripts (cleaning -> rules -> timeline -> fix engine),
scored once per session and cached.
Downstream: people. A billing manager triages the prioritized queue on the left; a reviewer
inspects the active claim, tests an edit, and checks shared-authorization impact on the right.
Key invariant: the app decides nothing itself. Verdicts come from fix_engine.py, and every
re-check runs the engine's own single-claim and timeline checks, so the screen always matches
the worklist files.

    uv run streamlit run app.py
"""

from __future__ import annotations

import html
import math
import re

import pandas as pd
import streamlit as st

from reasoned_medical_claims.cleaning import load_all
from reasoned_medical_claims.fix_engine import (build_fix_plan, claim_checker, export_frame,
                                                recovery_totals)
from reasoned_medical_claims.rule_features import PY02_DAILY_MAX, PY03_AMENDMENT3_DOS, timely_limit
from reasoned_medical_claims.timeline import score_timeline

st.set_page_config(page_title="Pre-submission claim check", layout="wide", initial_sidebar_state="collapsed")

PAYER = {"PY01": "Northwind Health Plan", "PY02": "Harbor Medicaid Plan", "PY03": "Summit Care Partners"}
PAYER_SHORT = {"PY01": "Northwind", "PY02": "Harbor", "PY03": "Summit"}
SERVICE = {"T1019": "Personal care", "T1005": "Respite care", "S5125": "Attendant care"}
DENIAL_SHORT = {
    "D01": "no verified visit record",
    "D02": "over authorization balance",
    "D03": "past timely filing limit",
    "D04": "missing or wrong modifier",
    "D05": "duplicate claim",
    "D06": "over 32-unit daily limit",
    "D07": "missing authorization number",
    "D08": "wrong or expired authorization",
    "D09": "more units than verified visit time",
    "D10": "partial hours billed",
    "D99": "manual payer review",
}
MODIFIER_LABEL = {
    "(none)": "None",
    "U1": "U1 — Standard",
    "U2": "U2 — Harbor weekday",
    "U3": "U3 — Harbor weekend",
}
TIER_LABEL = {
    "CLEAN": "Ready to send",
    "AUTO_FIX": "Ready to fix",
    "APPROVAL_REQUIRED": "Needs approval",
    "WORKFLOW_HOLD": "Needs EVV or auth",
    "HARD_STOP": "Do not bill",
}
TIER_TONE = {
    "CLEAN": "ok",
    "AUTO_FIX": "spruce",
    "APPROVAL_REQUIRED": "slate",
    "WORKFLOW_HOLD": "hold",
    "HARD_STOP": "deny",
}
STORIES = [
    ("C021766", "Two rules", "Summit claim over EVV time and not in whole hours."),
    ("C021703", "Duplicate", "Repeats a denied claim; resubmit as a corrected claim capped at 32 units."),
    ("C019627", "Shared auth", "Fixing this claim uses authorization units that C019010 also needs."),
    ("C020368", "On hold", "No authorization units left, and 18 units is not whole hours."),
    ("C019478", "Too late", "Submitted 63 days after service; Northwind allows 45 days."),
]
NONE = "(none)"
EDIT_KEYS = {"units": "e_units", "modifier": "e_mod", "auth_id": "e_auth",
             "frequency_code": "e_freq", "original_claim_id": "e_orig"}

# Map rule codes to the claim fields they implicate, so only broken fields draw the eye.
BROKEN_FIELD_MAP = {
    "D01": {"Date of service"},
    "D02": {"Units", "Authorization"},
    "D03": {"Submitted"},
    "D04": {"Modifier"},
    "D05": {"Claim type", "Original claim"},
    "D06": {"Units"},
    "D07": {"Authorization"},
    "D08": {"Authorization"},
    "D09": {"Units"},
    "D10": {"Units"},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --paper: #F7F8FA;
  --surface: #FFFFFF;
  --ink: #102A3A;
  --muted: #526675;
  --rule: #DDE3E8;
  --spruce: #0F6B5D;
  --spruce-tint: #EBF5F3;
  --deny: #B42318;
  --deny-tint: #FEF3F2;
  --hold: #9A5B00;
  --hold-tint: #FEF8EC;
  --slate-tint: #EFF3F6;
  --sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
  background: var(--paper);
  color: var(--ink);
  font-family: var(--sans);
  font-variant-numeric: tabular-nums;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp input, .stApp textarea, .stApp button {
  font-family: var(--sans);
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
/* Remove Streamlit's floating "Press Enter to submit form" overlay that clips inside narrow inputs */
[data-testid="InputInstructions"] { display: none !important; }
/* Allow pill groups to wrap cleanly inside narrow columns */
[data-testid="stButtonGroup"] > div { flex-wrap: wrap !important; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1480px; }

/* Top workbench header: clear purpose on the left, reconciled net total on the right */
.wb-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 0.75rem 2rem; padding-bottom: 0.9rem; margin-bottom: 0.9rem;
  border-bottom: 1px solid var(--rule);
}
.wb-head h1 {
  font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em;
  margin: 0 0 0.22rem; padding: 0; color: var(--ink); line-height: 1.15;
}
.wb-head .subtitle {
  color: var(--muted); font-size: 0.96rem; margin: 0; max-width: 60ch;
}
.wb-total { text-align: right; }
@media (max-width: 1100px) { .wb-total { text-align: left; } }
.wb-total .amount {
  font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em;
  color: var(--spruce); line-height: 1.1; white-space: nowrap;
}
.wb-total .caption {
  font-size: 0.85rem; color: var(--muted); margin-top: 0.22rem;
}

/* Active claim ledger sheet */
.sheet {
  background: var(--surface); border: 1px solid var(--rule); border-radius: 8px;
  padding: 1.25rem 1.4rem; margin-bottom: 1rem;
}
.sheet-top {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
  gap: 1rem; padding-bottom: 1rem; border-bottom: 1px solid var(--rule);
}
.claim-title {
  font-size: 1.32rem; font-weight: 700; letter-spacing: -0.015em;
  color: var(--ink); margin: 0 0 0.2rem;
}
.claim-meta {
  font-size: 0.92rem; color: var(--muted); margin: 0 0 0.55rem;
}
.tier-badge {
  display: inline-block; padding: 0.16rem 0.62rem; border-radius: 4px;
  font-size: 0.82rem; font-weight: 600; line-height: 1.35;
}
.tier-ok { background: var(--spruce-tint); color: var(--spruce); }
.tier-spruce { background: var(--spruce); color: #FFFFFF; }
.tier-slate { background: var(--slate-tint); color: var(--ink); }
.tier-hold { background: var(--hold-tint); color: var(--hold); }
.tier-deny { background: var(--deny-tint); color: var(--deny); }

/* Signature element: the adjudication stamp */
.stamp-pair {
  display: flex; align-items: flex-end; gap: 1.4rem; flex-wrap: wrap;
}
.stamp-slot .stamp-cap {
  font-size: 0.76rem; color: var(--muted); margin-bottom: 0.28rem;
}
.stamp {
  display: inline-block; padding: 0.3rem 0.8rem 0.34rem;
  border: 2.5px solid currentColor; border-radius: 5px;
  font-weight: 700; font-size: 1.25rem; letter-spacing: 0.06em;
  text-transform: uppercase; transform: rotate(-3deg); line-height: 1.05;
}
.stamp small {
  display: block; font-size: 0.72rem; letter-spacing: 0.02em;
  text-transform: none; font-weight: 600; margin-top: 0.08rem;
}
.stamp.paid { color: var(--spruce); }
.stamp.denied { color: var(--deny); }
.stamp.landed { animation: thunk 0.28s cubic-bezier(0.2, 0.9, 0.3, 1.2) both; }
@keyframes thunk {
  from { transform: rotate(-3deg) scale(1.45); opacity: 0; }
  to { transform: rotate(-3deg) scale(1); opacity: 1; }
}
@media (prefers-reduced-motion: reduce) { .stamp.landed { animation: none; } }

/* Cohesive diagnosis & recommendation card */
.diagnosis {
  margin-top: 1rem; padding: 0.9rem 1.05rem; border-radius: 6px;
  background: var(--paper); border-left: 3px solid var(--ink);
}
.diagnosis.deny { background: var(--deny-tint); border-left-color: var(--deny); }
.diagnosis.hold { background: var(--hold-tint); border-left-color: var(--hold); }
.diagnosis.spruce { background: var(--spruce-tint); border-left-color: var(--spruce); }
.diagnosis .d-head {
  font-size: 0.96rem; font-weight: 600; color: var(--ink); margin: 0 0 0.35rem;
}
.diagnosis p {
  margin: 0 0 0.45rem; font-size: 0.91rem; color: var(--ink);
  max-width: 72ch; line-height: 1.52;
}
.diagnosis p:last-child { margin-bottom: 0; }
.diagnosis .d-action { color: var(--ink); }

/* Claim fields: clean fields stay quiet; implicated fields carry a semantic accent */
.ledger-grid {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.55rem; margin: 1rem 0 0.9rem;
}
@media (max-width: 1100px) {
  .ledger-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.ledger-cell {
  background: var(--paper); border: 1px solid var(--rule); border-radius: 5px;
  padding: 0.45rem 0.65rem;
}
.ledger-cell.flagged {
  background: var(--deny-tint); border-color: #F2B8B5; border-left: 3px solid var(--deny);
}
.ledger-cell .k { font-size: 0.74rem; color: var(--muted); }
.ledger-cell.flagged .k { color: var(--deny); font-weight: 600; }
.ledger-cell .v { font-size: 0.94rem; font-weight: 600; color: var(--ink); margin-top: 0.06rem; }

.evidence-list {
  margin: 0.3rem 0 0; padding-left: 1.15rem; font-size: 0.89rem;
  color: var(--muted); max-width: 72ch; line-height: 1.52;
}
.evidence-list li { margin-bottom: 0.26rem; }

/* Inline shared-authorization and live re-check verdict bars */
.callout {
  padding: 0.78rem 0.98rem; border-radius: 6px; margin: 0.7rem 0;
  font-size: 0.91rem; line-height: 1.5; max-width: 74ch;
}
.callout.hold { background: var(--hold-tint); border-left: 3px solid var(--hold); color: var(--ink); }
.callout.spruce { background: var(--spruce-tint); border-left: 3px solid var(--spruce); color: var(--ink); }
.callout.deny { background: var(--deny-tint); border-left: 3px solid var(--deny); color: var(--ink); }
.callout.neutral { background: var(--paper); border-left: 3px solid var(--muted); color: var(--ink); }

.section-label {
  font-size: 0.88rem; font-weight: 600; color: var(--ink); margin: 0.85rem 0 0.3rem;
}
.queue-note {
  font-size: 0.84rem; color: var(--muted); margin: 0.2rem 0 1.65rem;
}
.nw { white-space: nowrap; }
</style>
"""


# --------------------------------------------------------------------------- data (scored once)
@st.cache_data(show_spinner="Checking unsubmitted claims against payer rules...")
def load():
    d = load_all()
    plan = build_fix_plan(d["history"], d["to_check"], d["auth"], d["evv"])
    return d, plan


@st.cache_resource(show_spinner=False)
def checker():
    d, plan = load()
    return claim_checker(d["history"], d["to_check"], d["auth"], d["evv"], plan.timeline)


@st.cache_data(show_spinner="Checking whether this edit affects any other claim...")
def downstream(cid: str, edits: tuple) -> list[dict]:
    """Claims that the edit pushes into D02/D06 by using shared units first."""
    d, plan = load()
    T2 = d["to_check"].copy().set_index("claim_id")
    for k, v in edits:
        T2.loc[cid, k] = v
    tl = score_timeline(d["history"], T2.reset_index(), d["auth"], d["evv"])
    before = dict(zip(plan.timeline.to_check.claim_id, plan.timeline.to_check.rule_pred))
    return [dict(claim_id=r.claim_id, before=before[r.claim_id], after=r.rule_pred,
                 billed=float(r.billed_amount), auth_id=r.auth_id)
            for r in tl.to_check.itertuples()
            if r.claim_id != cid and r.rule_pred in ("D02", "D06") and before[r.claim_id] != r.rule_pred]


def money(x: float) -> str:
    return f"${x:,.2f}"


def signed(x: float) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + money(abs(x))


def hrs(units: int) -> str:
    h = units / 4
    return f"{h:g} {'hour' if h == 1 else 'hours'}"


def fmt_range(start, end) -> str:
    return f"{start:%-d %b} to {end:%-d %b %Y}"


def claim_row(cid: str) -> pd.Series:
    d, _ = load()
    T = d["to_check"]
    return T[T.claim_id == cid].iloc[0]


def blank(v) -> bool:
    return v is None or (not isinstance(v, str) and pd.isna(v)) or v == ""


# --------------------------------------------------------------------------- inspector state
def load_inputs():
    """Populate the edit controls with the claim exactly as submitted."""
    c = claim_row(st.session_state.claim_pick)
    st.session_state.e_units = int(c.units)
    st.session_state.e_mod = NONE if blank(c.modifier) else c.modifier
    st.session_state.e_auth = NONE if blank(c.auth_id) else c.auth_id
    st.session_state.e_freq = int(c.frequency_code)
    st.session_state.e_orig = "" if blank(c.original_claim_id) else c.original_claim_id
    st.session_state.result = None


def pick(cid: str):
    st.session_state.claim_pick = cid
    load_inputs()


def form_edits() -> dict:
    s = st.session_state
    return {
        "units": int(s.e_units),
        "modifier": None if s.e_mod == NONE else s.e_mod,
        "auth_id": None if s.e_auth == NONE else s.e_auth,
        "frequency_code": int(s.e_freq),
        "original_claim_id": s.e_orig.strip().upper() or None,
    }


def evaluate_edits(cid: str, edits: dict):
    """Run the engine's single-claim check and, when rescued, the shared-balance check."""
    _, plan = load()
    cx = checker()
    c = claim_row(cid)
    w = plan.worklist.set_index("claim_id").loc[cid]
    rate = cx.rate[c.service_code]
    edited = c.copy()
    for k, v in edits.items():
        edited[k] = v
    edited["billed_amount"] = round(edits["units"] * rate, 2)
    after, fired = cx.recheck(edited)
    changed = {k: v for k, v in edits.items()
               if not (blank(v) and blank(c[k])) and (blank(v) or blank(c[k]) or v != c[k])}
    if "units" in changed:
        changed["billed_amount"] = edited["billed_amount"]
    impact = (downstream(cid, tuple(sorted(changed.items(), key=lambda kv: kv[0])))
              if changed and after == "PAID" and w.predicted_payer_code != "PAID" else None)
    st.session_state.result = dict(
        cid=cid, after=after, fired=fired, billed=float(edited["billed_amount"]),
        changed=bool(changed), impact=impact,
    )


def apply_recommended():
    """Fill the engine's recommended edits and run the re-check in one click."""
    _, plan = load()
    cid = st.session_state.claim_pick
    edits = plan.worklist.set_index("claim_id").loc[cid, "proposed_edits"]
    load_inputs()
    for k, v in edits.items():
        if k in EDIT_KEYS:
            st.session_state[EDIT_KEYS[k]] = int(v) if k in ("units", "frequency_code") else v
    evaluate_edits(cid, form_edits())


# --------------------------------------------------------------------------- plain-English narrative copy
def stamp_html(code: str, landed: bool = False) -> str:
    cls = "stamp paid" if code == "PAID" else "stamp denied"
    cls += " landed" if landed else ""
    inner = "Paid" if code == "PAID" else f"Denied<small>{code}</small>"
    return f'<div class="{cls}">{inner}</div>'


def collision_partner_ids(plan, cid: str) -> list[str]:
    wl = plan.worklist.set_index("claim_id")
    w = wl.loc[cid]
    partners = list(w.harms_claims) if w.harms_claims else []
    if w.batch_collision:
        hit = plan.collisions[plan.collisions.claim_id == cid]
        for r in hit.itertuples():
            partners.extend(re.findall(r"C\d{6}", str(r.caused_by)))
    return list(dict.fromkeys(partners))


def describe_claim(c, f, w, cx, plan) -> tuple[str, str, str]:
    """Turn the engine's structured verdict into clear, cohesive billing prose.

    Returns (headline, why_paragraph, next_step_paragraph).
    """
    payer_name = PAYER_SHORT[c.payer]
    code = w.predicted_payer_code
    active = list(w.active_violations)
    edits = w.proposed_edits or {}
    units = int(c.units)

    if code == "PAID":
        return (
            f"Ready to send — {payer_name} should pay this claim",
            f"This claim passes every {payer_name} rule on its own and is expected to pay {money(c.billed_amount)}.",
            "",
        )

    # Headline: state plainly who will deny it and the primary reason.
    headline = f"{payer_name} would deny this claim: {DENIAL_SHORT[code]} ({code})"

    # Build a natural "Why" paragraph from the active violations.
    reasons: list[str] = []
    if "D03" in active:
        lim = int(timely_limit(c.payer, c.date_of_service))
        reasons.append(
            f"it was submitted {int(c.days_to_submit)} days after the visit, past {payer_name}'s {lim}-day filing limit"
        )
    if "D05" in active:
        orig, o_out = cx.original_of(c)
        if orig is None:
            reasons.append("it duplicates an earlier claim for the same patient, service, and date")
        elif o_out == "PAID":
            when = "was already" if orig in cx.history_ids else "is already expected to be"
            reasons.append(f"it duplicates claim {orig}, which {when} paid")
        elif orig not in cx.history_ids:
            reasons.append(f"the same service is already billed on unsubmitted claim {orig}")
        else:
            reasons.append(f"it repeats claim {orig} (previously denied for {DENIAL_SHORT.get(o_out, o_out)}) without being marked as a corrected claim")
    if "D01" in active:
        if pd.notna(f.evv_min_manual_edit_pending):
            reasons.append("the caregiver's visit was manually edited and is still waiting for EVV aggregator approval")
        elif pd.notna(f.evv_min_rejected):
            reasons.append("the EVV visit record was rejected by the aggregator")
        else:
            reasons.append("there is no verified EVV visit record for this patient, service, and date")
    if "D07" in active:
        reasons.append("the authorization number is missing")
    elif "D08" in active:
        reasons.append(f"authorization {c.auth_id} does not match this patient, service, or date")
    if "D04" in active:
        req = f.required_modifier
        when_mod = "weekend personal care (from 1 Sep 2026)" if req == "U3" else "personal care"
        given = "no modifier" if blank(c.modifier) else f"modifier {c.modifier}"
        reasons.append(f"{payer_name} requires modifier {req} for {when_mod}, but the claim carries {given}")
    if "D10" in active:
        reasons.append(f"it bills {units} units ({hrs(units)}), whereas Summit only pays in whole hours (multiples of 4 units)")
    if "D09" in active:
        reasons.append(
            f"the verified visit of {int(f.evv_min_verified)} minutes only supports {int(f.evv_units_allowed)} units "
            f"({hrs(int(f.evv_units_allowed))}), not {units}"
        )
    if "D02" in active:
        left = max(int(cx.auth_remaining(c.auth_id, c.submitted_date, c.claim_id)), 0)
        if left == 0:
            reasons.append(f"authorization {c.auth_id} has no units remaining")
        else:
            reasons.append(f"authorization {c.auth_id} only has {left} units left, short of the {units} billed")
    if "D06" in active:
        used = int(f.day_paid_units_before)
        if used == 0:
            reasons.append(f"the claim alone exceeds Harbor's {PY02_DAILY_MAX}-unit daily cap per member")
        else:
            reasons.append(
                f"{used} units are already paid for this member on that day, leaving "
                f"{max(PY02_DAILY_MAX - used, 0)} units under Harbor's {PY02_DAILY_MAX}-unit daily cap"
            )

    if len(reasons) == 1:
        why = f"This claim will be denied because {reasons[0]}."
    elif len(reasons) == 2:
        why = f"Two issues block payment: {reasons[0]}, and {reasons[1]}."
    else:
        why = f"{len(reasons)} issues block payment: " + "; ".join(reasons[:-1]) + f"; and {reasons[-1]}."

    # Build a clear, human next-step recommendation.
    if w.action_tier == "HARD_STOP":
        if "D03" in active:
            next_step = "Do not submit this claim — missed filing deadlines cannot be corrected on the claim."
        elif "D05" in active:
            orig, o_out = cx.original_of(c)
            if orig and orig not in cx.history_ids and not bool(cx.F.loc[orig, "flag_D03"]):
                next_step = f"Do not submit this duplicate. Fix unsubmitted claim {orig} instead."
            else:
                next_step = "Do not submit this claim; it cannot be billed as it stands."
        else:
            next_step = "Do not submit this claim — no billable units remain under the payer's limits."
        return headline, why, next_step

    if w.action_tier == "WORKFLOW_HOLD":
        steps: list[str] = []
        if "D01" in active:
            if pd.notna(f.evv_min_manual_edit_pending):
                steps.append("Hold this claim until the EVV aggregator marks the edited visit as verified.")
            elif pd.notna(f.evv_min_rejected):
                steps.append("Correct the visit clock-in/clock-out times and resubmit to EVV before billing.")
            else:
                steps.append("Verify whether the date of service or service code is wrong before billing.")
        if ("D07" in active or "D08" in active) and len(cx.candidate_auths(c)) == 0:
            steps.append(f"Request an active {payer_name} authorization covering this patient, service, and date.")
        if "D02" in active:
            whole = c.payer == "PY03" and c.date_of_service >= PY03_AMENDMENT3_DOS
            evv_cap = float(f.evv_units_allowed) if pd.notna(f.evv_min_verified) else math.inf
            day_cap = PY02_DAILY_MAX - float(f.day_paid_units_before) if c.payer == "PY02" else math.inf
            x = min(float(units), evv_cap, day_cap)
            target = int((x // 4) * 4) if whole else int(x)
            if target > 0:
                steps.append(
                    f"Ask {payer_name} to extend the authorization by {target} units, then bill {target} units"
                    + (" (whole hours)." if whole else ".")
                )
        next_step = " ".join(steps) if steps else "Hold this claim for manual billing review."
        return headline, why, next_step

    # Editable tiers (AUTO_FIX / APPROVAL_REQUIRED)
    actions: list[str] = []
    if "frequency_code" in edits and "original_claim_id" in edits:
        actions.append(f"resubmit as a corrected claim (code 7) referencing {edits['original_claim_id']}")
    if "auth_id" in edits:
        cand = cx.candidate_auths(c)
        if len(cand) > 1:
            choices = ", ".join(f"{a.auth_id} ({int(a.remaining)}u left)" for a in cand.itertuples())
            actions.append(f"choose a valid authorization ({choices})")
        else:
            a_row = cand[cand.auth_id == edits["auth_id"]]
            if len(a_row):
                a0 = a_row.iloc[0]
                actions.append(
                    f"attach authorization {a0.auth_id} ({int(a0.remaining)} units left, "
                    f"{fmt_range(a0.start_date, a0.end_date)})"
                )
            else:
                actions.append(f"attach authorization {edits['auth_id']}")
    if "modifier" in edits:
        actions.append(f"set modifier to {edits['modifier']}")
    if "units" in edits:
        new_u = int(edits["units"])
        new_amt = float(edits["billed_amount"])
        diff = float(c.billed_amount) - new_amt
        actions.append(
            f"lower units from {units} to {new_u} ({money(new_amt)} instead of {money(c.billed_amount)}, "
            f"{money(diff)} less)"
        )

    if actions:
        joined = actions[0] if len(actions) == 1 else ", and ".join([", ".join(actions[:-1]), actions[-1]])
        joined = joined[0].upper() + joined[1:]
        next_step = f"{joined} to clear every rule."
    else:
        next_step = "Review the suggested edit below and re-check the claim."

    # Helpful alternative when a unit write-down is severe or EVV/auth could be extended.
    if "units" in edits:
        new_u = int(edits["units"])
        if "D02" in active and new_u < 0.5 * units:
            left = max(int(cx.auth_remaining(edits.get("auth_id", c.auth_id), c.submitted_date, c.claim_id)), 0)
            need = units - left
            next_step = (
                f"Ask {payer_name} to extend the authorization by {need} units so you can bill all {units} units "
                f"({money(c.billed_amount)}). As a fallback, you can bill {new_u} units ({money(edits['billed_amount'])}) now."
            )
        elif "D09" in active:
            evv_cap = float(f.evv_units_allowed) if pd.notna(f.evv_min_verified) else math.inf
            day_cap = PY02_DAILY_MAX - float(f.day_paid_units_before) if c.payer == "PY02" else math.inf
            if evv_cap <= day_cap:
                next_step += (
                    " If the caregiver actually worked longer, check the EVV clock-in and clock-out times first"
                    " — edited visits must be re-verified before billing."
                )
        elif "D02" in active:
            left = max(int(cx.auth_remaining(edits.get("auth_id", c.auth_id), c.submitted_date, c.claim_id)), 0)
            need = units - left
            if need > 0:
                next_step += f" Alternatively, ask {payer_name} to extend the authorization by {need} units."

    return headline, why, next_step


def supporting_records(c, f, cx) -> list[str]:
    out = []
    rounding = "8-minute rounding" if c.payer == "PY01" else "whole 15-minute units"
    if pd.notna(f.evv_min_verified):
        out.append(
            f"Visit verification (EVV): {int(f.evv_min_verified)} verified minutes — "
            f"payable as {int(f.evv_units_allowed)} units ({hrs(int(f.evv_units_allowed))}, {rounding})."
        )
    else:
        out.append("Visit verification (EVV): no verified visit found for this patient, service, and date.")
    if pd.notna(f.evv_min_manual_edit_pending):
        out.append(f"Pending EVV edit: {int(f.evv_min_manual_edit_pending)} minutes awaiting aggregator verification.")
    if pd.notna(f.evv_min_rejected):
        out.append(f"Rejected EVV visit: {int(f.evv_min_rejected)} minutes rejected by the aggregator.")

    if blank(c.auth_id):
        out.append("Authorization: none listed on this claim.")
    elif pd.isna(f.units_authorized):
        out.append(f"Authorization: {c.auth_id} was not found in the authorization file.")
    else:
        left = cx.auth_remaining(c.auth_id, c.submitted_date, c.claim_id)
        owner = ""
        if (f.auth_patient, f.auth_service, f.auth_payer) != (c.patient_id, c.service_code, c.payer):
            owner = f" Belongs to {f.auth_patient} ({SERVICE.get(f.auth_service, f.auth_service)}, {PAYER_SHORT.get(f.auth_payer, f.auth_payer)})."
        out.append(
            f"Authorization {c.auth_id}: {left:.0f} of {int(f.units_authorized)} units remaining "
            f"({fmt_range(f.start_date, f.end_date)}).{owner}"
        )

    if c.payer == "PY02":
        used = int(f.day_paid_units_before)
        out.append(
            f"Harbor daily cap: {used} units already paid for this member on {c.date_of_service:%-d %b %Y}, "
            f"leaving {max(PY02_DAILY_MAX - used, 0)} of {PY02_DAILY_MAX} units."
        )
        out.append(f"Filing time: submitted {int(c.days_to_submit)} days after care (Harbor has no filing limit).")
    else:
        out.append(
            f"Filing time: submitted {int(c.days_to_submit)} days after care "
            f"({PAYER_SHORT[c.payer]} allows {int(f.timely_limit)} days)."
        )
    return out


# --------------------------------------------------------------------------- workbench sections
def render_header(plan):
    wl = plan.worklist
    tot = recovery_totals(plan)
    in_shared = wl.batch_collision | wl.harms_claims.map(bool)
    to_review = int(((wl.action_tier != "CLEAN") | in_shared).sum())
    st.markdown(
        f'<div class="wb-head">'
        f'<div><h1>Pre-submission claim check</h1>'
        f'<p class="subtitle">Catch and fix claims that payers would deny, before you submit them.</p></div>'
        f'<div class="wb-total"><div class="amount">{money(tot["net"])} recoverable</div>'
        f'<div class="caption">{to_review:,} of {len(wl):,} claims need review before billing</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_filters(plan):
    wl = plan.worklist
    in_shared = wl.batch_collision | wl.harms_claims.map(bool)
    counts = {
        "FLAGGED": int(((wl.action_tier != "CLEAN") | in_shared).sum()),
        "AUTO_FIX": int((wl.action_tier == "AUTO_FIX").sum()),
        "APPROVAL_REQUIRED": int((wl.action_tier == "APPROVAL_REQUIRED").sum()),
        "WORKFLOW_HOLD": int((wl.action_tier == "WORKFLOW_HOLD").sum()),
        "HARD_STOP": int((wl.action_tier == "HARD_STOP").sum()),
        "SHARED": int(in_shared.sum()),
        "CLEAN": int((wl.action_tier == "CLEAN").sum()),
    }
    bucket_labels = {
        "FLAGGED": f"All to review ({counts['FLAGGED']})",
        "AUTO_FIX": f"Ready to fix ({counts['AUTO_FIX']})",
        "APPROVAL_REQUIRED": f"Needs approval ({counts['APPROVAL_REQUIRED']})",
        "WORKFLOW_HOLD": f"Needs EVV or auth ({counts['WORKFLOW_HOLD']})",
        "HARD_STOP": f"Do not bill ({counts['HARD_STOP']})",
        "SHARED": f"Shared balance ({counts['SHARED']})",
        "CLEAN": f"Ready to send ({counts['CLEAN']})",
    }
    bucket = st.pills(
        "Filter queue", list(bucket_labels.keys()), default="FLAGGED",
        format_func=bucket_labels.get, label_visibility="collapsed",
    ) or "FLAGGED"

    p1, p2, p3 = st.columns([1.4, 3.6, 1.0], vertical_alignment="center")
    payer = p1.selectbox(
        "Payer", ["ALL"] + list(PAYER.keys()),
        format_func=lambda p: "All payers" if p == "ALL" else PAYER[p],
        label_visibility="collapsed",
    )

    if bucket == "FLAGGED":
        mask = (wl.action_tier != "CLEAN") | in_shared
    elif bucket == "SHARED":
        mask = in_shared
    else:
        mask = wl.action_tier == bucket
    if payer != "ALL":
        mask = mask & (wl.payer == payer)

    view = wl[mask].sort_values(["dollars_recoverable", "dollars_at_risk"], ascending=False)
    export = export_frame(plan)
    export = export[export.claim_id.isin(view.claim_id)]

    # Only show a narrowed-view summary when the user actively filters away from the default full queue.
    if bucket != "FLAGGED" or payer != "ALL":
        if bucket == "CLEAN":
            note = f"{len(view):,} ready-to-send claims ({money(view.billed_amount.sum())} billed)"
        else:
            note = f"{len(view):,} claims match this filter ({money(view.dollars_recoverable.sum())} recoverable)"
        p2.markdown(f'<div class="queue-note" style="margin:0;">{html.escape(note)}</div>', unsafe_allow_html=True)

    p3.download_button(
        "Export CSV", export.to_csv(index=False).encode(), "agency_worklist.csv",
        "text/csv", width="stretch",
        help="Downloads the actionable claims matching your current filter.",
    )
    return view


def render_queue(plan, view: pd.DataFrame):
    wl = plan.worklist.set_index("claim_id")

    st.markdown('<div class="section-label" style="margin-top:0.2rem;">Sample cases</div>', unsafe_allow_html=True)
    story_ids = [s[0] for s in STORIES]
    story_labels = {cid: short for cid, short, _ in STORIES}

    def on_story_pick():
        sel = st.session_state.get("story_pills")
        if sel and sel != st.session_state.claim_pick:
            pick(sel)

    current_story = st.session_state.claim_pick if st.session_state.claim_pick in story_ids else None
    if st.session_state.get("story_pills") != current_story:
        st.session_state.story_pills = current_story
    st.pills(
        "Sample cases", story_ids, key="story_pills",
        format_func=story_labels.get, on_change=on_story_pick,
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="queue-note">Check a row below, or use Jump to any claim, to inspect and test fixes.</div>',
        unsafe_allow_html=True,
    )

    table = pd.DataFrame({
        "Claim": view.claim_id.values,
        "Payer": view.payer.map(PAYER_SHORT).values,
        "Code": view.predicted_payer_code.map(lambda c: "Paid" if c == "PAID" else c).values,
        "Recoverable": view.dollars_recoverable.values,
        "Status": view.action_tier.map(TIER_LABEL).values,
    })
    event = st.dataframe(
        table, key="queue_table", hide_index=True, width="stretch", height=500,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "Claim": st.column_config.TextColumn(width="small"),
            "Payer": st.column_config.TextColumn(width="small"),
            "Code": st.column_config.TextColumn(width="small"),
            "Recoverable": st.column_config.NumberColumn(format="dollar", width="small"),
            "Status": st.column_config.TextColumn(width="medium"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    if rows:
        clicked_cid = str(table.iloc[rows[0]]["Claim"])
        if clicked_cid != st.session_state.get("_last_table_sel"):
            st.session_state._last_table_sel = clicked_cid
            if clicked_cid != st.session_state.claim_pick:
                pick(clicked_cid)
                st.rerun()

    all_ids = story_ids + wl.drop(index=story_ids).sort_values(
        ["dollars_recoverable", "dollars_at_risk"], ascending=False
    ).index.tolist()
    st.selectbox(
        "Jump to any claim", all_ids, key="claim_pick", on_change=load_inputs,
        format_func=lambda c: f"{c} — {PAYER_SHORT[wl.loc[c, 'payer']]} {SERVICE[wl.loc[c, 'service_code']].lower()} "
                              f"({TIER_LABEL[wl.loc[c, 'action_tier']].lower()})",
    )


def render_claim_sheet(d, plan, cx):
    wl = plan.worklist.set_index("claim_id")
    F = plan.timeline.to_check.set_index("claim_id")
    A = d["auth"].set_index("auth_id")

    cid = st.session_state.claim_pick
    c, f, w = claim_row(cid), F.loc[cid], wl.loc[cid]
    res = st.session_state.get("result")
    has_res = bool(res and res["cid"] == cid)

    before_code = w.predicted_payer_code
    tone = TIER_TONE[w.action_tier]
    badge = f'<span class="tier-badge tier-{tone}">{TIER_LABEL[w.action_tier]}</span>'

    if has_res:
        stamps = (
            f'<div class="stamp-pair">'
            f'<div class="stamp-slot"><div class="stamp-cap">As submitted</div>{stamp_html(before_code)}</div>'
            f'<div class="stamp-slot"><div class="stamp-cap">After edit</div>'
            f'{stamp_html(res["after"], landed=True)}</div>'
            f'</div>'
        )
    else:
        stamps = (
            f'<div class="stamp-pair">'
            f'<div class="stamp-slot"><div class="stamp-cap">Expected verdict</div>'
            f'{stamp_html(before_code)}</div>'
            f'</div>'
        )

    headline, why_text, next_step = describe_claim(c, f, w, cx, plan)
    if before_code == "PAID":
        diag_cls = "diagnosis spruce"
    else:
        diag_cls = f"diagnosis {tone if tone in ('deny', 'hold') else ''}"

    action_html = (
        f'<p class="d-action"><strong>Recommended action:</strong> {html.escape(next_step)}</p>'
        if next_step else ""
    )

    # Claim fields grid (implicated fields flagged inline)
    flagged_keys = set()
    for code in w.active_violations:
        flagged_keys |= BROKEN_FIELD_MAP.get(code, set())

    freq = int(c.frequency_code)
    fields = [
        ("Units", f"{int(c.units)} ({hrs(int(c.units))})"),
        ("Billed", money(c.billed_amount)),
        ("Modifier", "None" if blank(c.modifier) else c.modifier),
        ("Authorization", "None" if blank(c.auth_id) else c.auth_id),
        ("Date of service", f"{c.date_of_service:%-d %b %Y}"),
        ("Submitted", f"{c.submitted_date:%-d %b %Y} ({int(c.days_to_submit)}d)"),
        ("Claim type", "New (1)" if freq == 1 else "Corrected (7)"),
        ("Original claim", "None" if blank(c.original_claim_id) else c.original_claim_id),
    ]
    cells_html = "".join(
        f'<div class="ledger-cell {"flagged" if k in flagged_keys else ""}">'
        f'<div class="k">{html.escape(k)}</div>'
        f'<div class="v">{html.escape(str(v))}</div></div>'
        for k, v in fields
    )
    ev_html = "".join(f"<li>{html.escape(r)}</li>" for r in supporting_records(c, f, cx))

    st.markdown(
        f'<div class="sheet">'
        f'<div class="sheet-top">'
        f'<div>'
        f'<div class="claim-title">{html.escape(cid)} — {html.escape(PAYER[c.payer])}</div>'
        f'<div class="claim-meta">{html.escape(SERVICE[c.service_code])} ({html.escape(c.service_code)}) '
        f'for patient {html.escape(c.patient_id)}, billed by {html.escape(c.agency_id)}</div>'
        f'{badge}'
        f'</div>'
        f'{stamps}'
        f'</div>'
        f'<div class="{diag_cls}">'
        f'<div class="d-head">{html.escape(headline)}</div>'
        f'<p>{html.escape(why_text)}</p>'
        f'{action_html}'
        f'</div>'
        f'<div class="ledger-grid">{cells_html}</div>'
        f'<div class="section-label">Supporting records</div>'
        f'<ul class="evidence-list">{ev_html}</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Shared-authorization callout (suppressed when live re-check already displays the same impact)
    partners = collision_partner_ids(plan, cid)
    live_has_impact = bool(has_res and res.get("impact"))
    if (w.harms_claims or w.batch_collision) and not live_has_impact:
        if w.harms_claims:
            msg = (
                f"Shared authorization tradeoff: fixing {cid} uses authorization units that "
                f"{', '.join(w.harms_claims)} also needs, which would cause {', '.join(w.harms_claims)} "
                "to be denied unless the authorization is extended."
            )
        else:
            p_list = ", ".join(partners) or "another claim"
            msg = (
                f"Shared authorization tradeoff: this claim is clean on its own, but fixing {p_list} "
                f"uses up the authorization units it needs. Extend the authorization or decide which claim to prioritize."
            )
        c_msg, c_btn = st.columns([2.6, 1.4], vertical_alignment="center")
        c_msg.markdown(f'<div class="callout hold">{html.escape(msg)}</div>', unsafe_allow_html=True)
        if partners:
            c_btn.button(
                f"Inspect {partners[0]}", key=f"jump_{cid}_{partners[0]}",
                on_click=pick, args=(partners[0],), width="stretch",
            )

    # Live edit and re-check workbench
    with st.container(border=True):
        rate = cx.rate[c.service_code]
        live_billed = round(int(st.session_state.e_units) * rate, 2)
        live_delta = live_billed - float(c.billed_amount)
        delta_txt = f' (<span class="nw">{signed(live_delta)}</span>)' if live_delta else ""

        h1, h2, h3 = st.columns([2.0, 1.4, 0.9], vertical_alignment="center")
        h1.markdown(
            f'<div class="section-label" style="margin:0;">Test a fix — <span class="nw">{money(live_billed)}</span>{delta_txt}</div>',
            unsafe_allow_html=True,
        )
        h2.button(
            "Apply fix", on_click=apply_recommended, disabled=not w.proposed_edits,
            type="primary" if w.proposed_edits else "secondary", width="stretch",
            help="Fills in the recommended changes and immediately re-checks the claim." if w.proposed_edits
            else "No edit on the claim itself can clear this denial.",
        )
        h3.button("Reset", on_click=load_inputs, width="stretch")

        auths = [NONE] + sorted(A.index[A.patient_id == c.patient_id].tolist())
        if st.session_state.e_auth not in auths:
            auths.append(st.session_state.e_auth)

        def auth_label(a):
            if a == NONE:
                return "No authorization"
            if a not in A.index:
                return f"{a} (not in file)"
            r = A.loc[a]
            return f"{a} — {PAYER_SHORT[r.payer_id]} {SERVICE[r.service_code]} ({fmt_range(r.start_date, r.end_date)})"

        with st.form("edit_claim", border=False):
            # Keep every label strictly 1 short line and bottom-aligned so controls never shift vertically.
            r1a, r1b, r1c = st.columns([0.9, 1.25, 1.65], vertical_alignment="bottom")
            r1a.number_input(
                "Units", min_value=1, max_value=96, step=1, key="e_units",
                help="1 unit equals 15 minutes of care (4 units = 1 hour).",
            )
            r1b.selectbox(
                "Modifier", [NONE, "U1", "U2", "U3"], key="e_mod",
                format_func=MODIFIER_LABEL.get,
                help="Service modifier code. Harbor Medicaid requires U2 for weekday personal care and U3 for weekend personal care from 1 Sep 2026.",
            )
            r1c.selectbox(
                "Authorization", auths, key="e_auth", format_func=auth_label,
                help="Payer prior authorization covering this patient, service, and date.",
            )

            r2a, r2b, r2c = st.columns([1.25, 1.35, 1.0], vertical_alignment="bottom")
            r2a.radio(
                "Claim type", [1, 7], key="e_freq", horizontal=True,
                format_func=lambda x: "New (1)" if x == 1 else "Corrected (7)",
                help="Use Corrected (7) only when resubmitting an earlier denied claim.",
            )
            r2b.text_input(
                "Original claim ID", key="e_orig", placeholder="e.g. C004766",
                help="Required when Claim type is Corrected (7).",
            )
            submitted = r2c.form_submit_button("Re-check", type="primary", width="stretch")

        if submitted:
            evaluate_edits(cid, form_edits())
            st.rerun()

        if has_res:
            delta = res["billed"] - float(c.billed_amount)
            delta_html = f'<span class="nw">{html.escape(signed(delta))}</span>' if delta else "no change"
            if res["after"] == "PAID" and before_code != "PAID":
                cls = "spruce"
                verdict_html = (
                    f'Cleared — this edit passes every rule and recovers '
                    f'<span class="nw">{html.escape(money(res["billed"]))}</span> '
                    f'(was <span class="nw">{html.escape(money(c.billed_amount))}</span>, {delta_html}).'
                )
            elif res["after"] != "PAID":
                cls = "deny"
                reasons = html.escape(", ".join(f"{DENIAL_SHORT[v]} ({v})" for v in res["fired"]))
                verdict_html = f'Still denied ({html.escape(res["after"])}): {reasons}.'
            else:
                cls = "neutral"
                verdict_html = (
                    f'Passes every rule (<span class="nw">{html.escape(money(res["billed"]))}</span>, '
                    f'{delta_html}).'
                )
            st.markdown(f'<div class="callout {cls}">{verdict_html}</div>', unsafe_allow_html=True)

            if res["impact"]:
                imp_lines = " ".join(
                    f"Fixing this claim uses units on {i['auth_id']} that {i['claim_id']} ({money(i['billed'])}) needs, "
                    f"which would push {i['claim_id']} from {'paid' if i['before'] == 'PAID' else i['before']} to {i['after']}."
                    for i in res["impact"]
                )
                ic1, ic2 = st.columns([2.6, 1.4], vertical_alignment="center")
                ic1.markdown(
                    f'<div class="callout hold"><strong>Shared authorization impact:</strong> {html.escape(imp_lines)}</div>',
                    unsafe_allow_html=True,
                )
                first_hit = res["impact"][0]["claim_id"]
                ic2.button(
                    f"Inspect {first_hit}", key=f"imp_jump_{cid}_{first_hit}",
                    on_click=pick, args=(first_hit,), width="stretch",
                )
            elif res["impact"] is not None:
                st.caption("No other unsubmitted claim is affected by this edit.")


# --------------------------------------------------------------------------- main
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    d, plan = load()
    cx = checker()
    if "claim_pick" not in st.session_state:
        st.session_state.claim_pick = STORIES[0][0]
        load_inputs()

    render_header(plan)
    view = render_filters(plan)

    left, right = st.columns([0.92, 1.48], gap="large")
    with left:
        render_queue(plan, view)
    with right:
        render_claim_sheet(d, plan, cx)


main()
