"""Step 5: turn predicted denials on unsubmitted claims into an agency worklist.

Upstream: the scored timeline (timeline.py), plus clean authorizations and EVV visits.
Downstream: reports/worklist/ (CSV + Markdown summary) via scripts/run_fix_engine.py.
Key invariant: money only counts as recoverable through an edit that passes all
ten rules on its own claim AND still passes when every edit is applied together.

For every unsubmitted claim the rules predict as denied, this module works out:

- `predicted_payer_code`  the single code the payer is expected to report
- `active_violations`     every rule the claim breaks, in that payer's priority order
- `action_tier`           what the agency has to do:
      AUTO_FIX           safe edit, no money lost (modifier, a unique valid authorization)
      APPROVAL_REQUIRED  an edit that bills less, or a choice between authorizations
      WORKFLOW_HOLD      needs someone outside the claim (EVV record, new authorization)
      HARD_STOP          cannot be billed as is (late, duplicate, no billable time left)
- `proposed_edits`, `options`, `dollars_at_risk`, `dollars_recoverable`

A claim takes the strictest tier among its violations, because every violation
must be cleared before it pays. A HARD_STOP gets no edits or fix advice at all:
nothing on the claim can make it payable, so advice would only waste a biller's time.

Every proposed edit is checked twice, because each check misses something the
other one sees:
1. Claim level: the edited claim is re-run through all ten rules at its own place
   in the timeline. This proves the edit fixes that claim, but it assumes every
   other claim stays as it is. An edit that fails here goes to a person instead.
2. Batch level: all edits are applied together and the whole timeline is
   re-scored. A rescued claim now uses authorization or daily units, which can
   leave too few for a later claim. Only this run can see that.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reasoned_medical_claims.precedence import CODES, predict
from reasoned_medical_claims.rule_features import (PY02_DAILY_MAX, PY03_AMENDMENT3_DOS,
                                                   build_features, timely_limit)
from reasoned_medical_claims.timeline import TimelineResult, score_timeline

TIERS = ["CLEAN", "AUTO_FIX", "APPROVAL_REQUIRED", "WORKFLOW_HOLD", "HARD_STOP"]
SEVERITY = {t: i for i, t in enumerate(TIERS)}
EDIT_TIERS = ("AUTO_FIX", "APPROVAL_REQUIRED")
UNIT_RULES = {"D02", "D06", "D09", "D10"}
BASE_COLS = ["claim_id", "agency_id", "payer", "patient_id", "service_code", "date_of_service",
             "submitted_date", "units", "auth_id", "modifier", "frequency_code", "original_claim_id",
             "billed_amount", "days_to_submit", "implied_rate", "dos_weekday"]


@dataclass
class FixPlan:
    worklist: pd.DataFrame      # one row per unsubmitted claim (CLEAN rows included)
    collisions: pd.DataFrame    # batch-level: claims hurt by other claims' fixes
    batch: TimelineResult       # timeline re-scored with all edits applied
    timeline: TimelineResult    # timeline before any edits


def _money(x: float) -> str:
    return f"${x:,.2f}"


class _Context:
    """Lookups shared by every claim's plan: outcomes, balances, rates, and a timeline to re-check edits against."""

    def __init__(self, H, T, A, E, tl: TimelineResult):
        self.H, self.T, self.A, self.E, self.tl = H, T, A, E, tl
        self.F = tl.to_check.set_index("claim_id")
        # Each service code has one rate in the data (billed_amount = units x rate).
        self.rate = H.groupby("service_code").implied_rate.agg(lambda s: s.mode().iloc[0]).to_dict()
        pred = dict(zip(tl.to_check.claim_id, tl.to_check.rule_pred))
        # Outcome of every claim on the timeline: real for history, predicted for unsubmitted.
        self.outcome = {**dict(zip(H.claim_id, H.label)), **pred}
        both = pd.concat([H, T], ignore_index=True)
        both["outcome"] = both.claim_id.map(self.outcome)
        self.both = both
        self.history_ids = set(H.claim_id)
        # (patient, service, date) already billed by some claim: used to keep EVV hints from creating duplicates.
        self.billed_keys = set(zip(both.patient_id, both.service_code, both.date_of_service))
        # Claims that use up authorization units: paid history plus unsubmitted claims predicted to pay.
        self.drawers = both[(both.outcome == "PAID") & both.auth_id.notna()][
            ["auth_id", "submitted_date", "claim_id", "units"]]
        self.auth_total = dict(zip(A.auth_id, A.units_authorized))
        # Every claim with its real or predicted status, so one edited claim can be
        # re-checked at its own place in the timeline.
        self.prior = pd.concat([
            H.assign(status=H.status),
            T.assign(status=T.claim_id.map(lambda c: "paid" if pred[c] == "PAID" else "denied"),
                     label="UNKNOWN"),
        ], ignore_index=True)

    def auth_remaining(self, auth_id, submitted_date, claim_id) -> float:
        """Units left on an authorization just before this claim, in submission order."""
        total = self.auth_total.get(auth_id)
        if total is None:
            return 0.0
        d = self.drawers[self.drawers.auth_id == auth_id]
        before = (d.submitted_date < submitted_date) | ((d.submitted_date == submitted_date) & (d.claim_id < claim_id))
        return float(total - d.loc[before & (d.claim_id != claim_id), "units"].sum())

    def candidate_auths(self, c) -> pd.DataFrame:
        """Authorizations that fit this claim's patient, payer, service and date, with units left."""
        A = self.A
        m = A[(A.patient_id == c.patient_id) & (A.payer_id == c.payer) & (A.service_code == c.service_code)
              & (A.start_date <= c.date_of_service) & (A.end_date >= c.date_of_service)].copy()
        m["remaining"] = [self.auth_remaining(a, c.submitted_date, c.claim_id) for a in m.auth_id]
        return m[m.remaining > 0]

    def original_of(self, c) -> tuple[str | None, str | None]:
        """Earliest earlier claim with the same patient, service, date and payer, and its outcome."""
        b = self.both
        key = (b.patient_id == c.patient_id) & (b.service_code == c.service_code) & \
              (b.date_of_service == c.date_of_service) & (b.payer == c.payer) & (b.claim_id != c.claim_id)
        earlier = b[key & ((b.submitted_date < c.submitted_date) |
                           ((b.submitted_date == c.submitted_date) & (b.claim_id < c.claim_id)))]
        if earlier.empty:
            return None, None
        orig = earlier.sort_values(["submitted_date", "claim_id"]).iloc[0].claim_id
        return orig, self.outcome[orig]

    def recheck(self, claim: pd.Series) -> tuple[str, list[str]]:
        """Run all ten rules on one edited claim at its own place in the timeline.

        Every other claim keeps its current outcome, so this cannot see what other
        edits do to the balances. The batch run in build_fix_plan covers that.
        """
        one = pd.DataFrame([claim[BASE_COLS]])
        prior = self.prior[self.prior.claim_id != claim.claim_id]
        f = build_features(one, self.A, self.E, prior=prior)
        fired = [c for c in CODES if bool(f.iloc[0][f"flag_{c}"])]
        return predict(f, self.tl.orders).iloc[0], fired


def claim_checker(H: pd.DataFrame, T: pd.DataFrame, A: pd.DataFrame, E: pd.DataFrame,
                  timeline: TimelineResult) -> _Context:
    """The same lookups the fix engine uses, for re-checking hand-edited claims (app.py)."""
    return _Context(H, T, A, E, timeline)


def _plan_claim(cx: _Context, c: pd.Series) -> dict:
    """Work out one unsubmitted claim's tier, edits, advice and dollars."""
    f = cx.F.loc[c.claim_id]
    order = cx.tl.orders[c.payer]
    active = [code for code in order if bool(f[f"flag_{code}"])]
    row = dict(claim_id=c.claim_id, agency_id=c.agency_id, payer=c.payer, patient_id=c.patient_id,
               service_code=c.service_code, date_of_service=c.date_of_service.date(),
               submitted_date=c.submitted_date.date(), units=int(c.units), billed_amount=float(c.billed_amount),
               predicted_payer_code=f.rule_pred, active_violations=active)
    if f.rule_pred == "PAID":
        return {**row, "action_tier": "CLEAN", "proposed_edits": {}, "options": [],
                "counterfactual_status": "PAID", "dollars_at_risk": 0.0, "dollars_recoverable": 0.0}

    tiers, edits = [], {}
    stops, fixes = [], []   # stops explain why a claim can't be billed; fixes are actions to take
    rate = cx.rate[c.service_code]

    # D03: past the filing limit. Nothing on the claim can change that.
    if "D03" in active:
        lim = timely_limit(c.payer, c.date_of_service)
        tiers.append("HARD_STOP")
        stops.append(f"D03: submitted {int(c.days_to_submit)} days after the date of service; "
                     f"{c.payer} accepts claims up to {int(lim)} days. The payer will not pay it.")

    # D05: duplicate. Recoverable only as a corrected claim, and only if the original
    # was already adjudicated, was denied, and this claim is still within the filing limit.
    # If the original is another unsubmitted claim, the fix belongs on that claim instead.
    if "D05" in active:
        orig, o_out = cx.original_of(c)
        if orig is None:
            tiers.append("HARD_STOP")
            stops.append("D05: matches an earlier claim for the same patient, service, date and payer. Do not submit.")
        elif o_out == "PAID":
            tiers.append("HARD_STOP")
            when = "was" if orig in cx.history_ids else "is expected to be"
            stops.append(f"D05: duplicate of {orig}, which {when} paid. Do not submit this claim.")
        elif orig not in cx.history_ids:
            tiers.append("HARD_STOP")
            if "D03" in active:
                stops.append(f"D05: it also duplicates unsubmitted claim {orig}.")
            elif bool(cx.F.loc[orig, "flag_D03"]):
                stops.append(f"D05: duplicates unsubmitted claim {orig}, which is also past {c.payer}'s filing "
                             "limit. Neither claim can be billed.")
            else:
                stops.append(f"D05: the same service is already on unsubmitted claim {orig} (expected denial "
                             f"{o_out}). Fix that claim instead, and do not submit this one.")
        elif "D03" in active:
            stops.append(f"D05: duplicate of {orig}, which was denied ({o_out}). A corrected claim would also be "
                         f"past {c.payer}'s filing limit, so it cannot be resubmitted.")
        else:
            tiers.append("APPROVAL_REQUIRED")
            edits["frequency_code"] = 7
            edits["original_claim_id"] = orig
            fixes.append(f"D05: duplicate of {orig}, which was denied ({o_out}). Resubmit this as a corrected claim: "
                         f"frequency_code 7, original_claim_id {orig}.")
    hard = "HARD_STOP" in tiers   # from here on, a hard stop gets no fix advice

    # D01: the EVV record has to be fixed by a person, outside the claim, so this is a hold.
    if "D01" in active and not hard:
        tiers.append("WORKFLOW_HOLD")
        if pd.notna(f.evv_min_manual_edit_pending):
            fixes.append("D01: the visit record was edited by a coordinator and is waiting for the EVV aggregator "
                         "to accept it (manual_edit_pending). Hold the claim until it shows as verified.")
        elif pd.notna(f.evv_min_rejected):
            fixes.append("D01: the aggregator rejected this visit record. Correct the clock-in/clock-out and "
                         "resubmit it for verification; do not bill until it is verified.")
        else:
            # Only suggest visits no other claim already bills, so the hint can't create a duplicate.
            E = cx.E
            near = E[(E.patient_id == c.patient_id) & (E.verification_status == "verified") &
                     ((E.visit_date - c.date_of_service).abs() <= pd.Timedelta(days=2))]
            near = near[[(v.patient_id, v.service_code, v.visit_date) not in cx.billed_keys
                         for v in near.itertuples()]]
            hint = ("; unbilled verified visits for this patient nearby: " + ", ".join(
                f"{v.service_code} on {v.visit_date.date()}" for v in near.itertuples())) if len(near) else ""
            fixes.append("D01: no visit record exists for this patient, service and date. Check whether the "
                         f"claim has the wrong date or service code{hint}.")

    # D07/D08: attach an authorization automatically only when exactly one fits.
    # A choice between several is a human decision.
    auth_id = c.auth_id if pd.notna(c.auth_id) else None
    if ("D07" in active or "D08" in active) and not hard:
        cand = cx.candidate_auths(c)
        code = "D07" if "D07" in active else "D08"
        if len(cand) == 0:
            tiers.append("WORKFLOW_HOLD")
            auth_id = None
            fixes.append(f"{code}: no active {c.payer} authorization with units left covers this patient, "
                         f"service and date. Request one from {c.payer} before billing.")
        elif len(cand) == 1:
            a = cand.iloc[0]
            auth_id = edits["auth_id"] = a.auth_id
            tiers.append("AUTO_FIX")
            fixes.append(f"{code}: use authorization {a.auth_id} ({int(a.remaining)} units left, "
                         f"{a.start_date.date()} to {a.end_date.date()}).")
        else:
            tiers.append("APPROVAL_REQUIRED")
            best = cand.sort_values("remaining", ascending=False).iloc[0]
            auth_id = edits["auth_id"] = best.auth_id
            fixes.append(f"{code}: {len(cand)} authorizations could cover this claim; choose one: " + ", ".join(
                f"{a.auth_id} ({int(a.remaining)} units left)" for a in cand.itertuples()) + ".")

    # D04: the required modifier follows from payer, service and date, so setting it loses nothing.
    if "D04" in active and not hard:
        edits["modifier"] = f.required_modifier
        tiers.append("AUTO_FIX")
        why = "weekend personal care from 1 Sep 2026" if f.required_modifier == "U3" else "personal care"
        fixes.append(f"D04: set modifier {f.required_modifier} ({c.payer} rule for {why}).")

    # Units (D02, D06, D09, D10): a claim can bill no more than the tightest of
    # verified EVV time, the authorization balance and PY02's daily cap, in whole
    # hours for PY03 from July. This also runs when a newly attached authorization
    # has fewer units left than the claim bills. Any cut bills less, so it needs approval.
    if not hard and (auth_id is not None or UNIT_RULES & set(active)):
        evv_cap = float(f.evv_units_allowed) if pd.notna(f.evv_min_verified) else math.inf
        auth_cap = cx.auth_remaining(auth_id, c.submitted_date, c.claim_id) if auth_id else math.inf
        day_used = float(f.day_paid_units_before) if c.payer == "PY02" else 0.0
        day_cap = PY02_DAILY_MAX - day_used if c.payer == "PY02" else math.inf
        whole_hours = c.payer == "PY03" and c.date_of_service >= PY03_AMENDMENT3_DOS

        def billable(limit: float) -> int:   # cap at `limit`, in whole hours where PY03 requires them
            x = min(float(c.units), limit)
            return int((x // 4) * 4) if whole_hours else int(x)

        cap = billable(min(evv_cap, auth_cap, day_cap))
        if cap < c.units:
            caps = {"EVV-verified time": evv_cap, "authorization balance": auth_cap, "PY02 daily cap": day_cap}
            binding = min(caps, key=caps.get)
            # What the claim could bill if the authorization were not the limit.
            target = billable(min(evv_cap, day_cap))
            extend_by = int(target - max(auth_cap, 0))
            others = []
            if "D10" in active:
                others.append(f"D10: {c.payer} bills whole hours only, so {int(c.units)} units cannot be billed as is.")
            if "D09" in active:
                others.append(f"D09: the verified visit time supports {int(evv_cap)} units, not {int(c.units)}.")
            day_note = None
            if binding == "PY02 daily cap" or "D06" in active:
                day_note = ("D06: this claim alone is over PY02's 32-unit daily cap for a member." if day_used == 0
                            else f"D06: {int(day_used)} units are already paid for this member that day; "
                                 "PY02 allows 32.")
            # Nothing fits. If only the authorization is short, an extension can save
            # the claim; any other limit leaves nothing to bill.
            if cap <= 0:
                if binding == "authorization balance" and target > 0:
                    tiers.append("WORKFLOW_HOLD")
                    fixes.append(f"D02: the authorization has no units left for this claim. Ask {c.payer} to extend "
                                 f"it by {extend_by} units and bill {target} units, or hold the claim.")
                    fixes += others + ([day_note] if day_note else [])
                else:
                    tiers.append("HARD_STOP")
                    stops.append(f"Units: nothing billable remains ({binding} allows {caps[binding]:.0f} units"
                                 f"{', whole hours only' if whole_hours else ''}). Do not bill this claim.")
            else:
                tiers.append("APPROVAL_REQUIRED")
                edits["units"] = cap
                edits["billed_amount"] = round(cap * rate, 2)
                delta = round((c.units - cap) * rate, 2)
                parts = [f"{k} {v:.0f}" for k, v in caps.items() if math.isfinite(v)]
                write_down = (f"bill {cap} instead of {int(c.units)} units (−{_money(delta)}); limits: "
                              f"{', '.join(parts)}{'; PY03 bills whole hours only' if whole_hours else ''}.")
                alt = None
                if binding == "authorization balance" and target > cap:
                    alt = (f"ask {c.payer} to extend the authorization by {extend_by} units and bill "
                           f"{'all ' if target == c.units else ''}{target}.")
                elif binding == "EVV-verified time":
                    alt = (f"review the EVV record ({f.evv_min_verified:.0f} verified minutes). If time is missing, "
                           "correct it; the edit stays pending until the aggregator accepts it.")
                # A cut that keeps less than half the units throws away more money than it
                # saves, so lead with the option that keeps the full amount.
                if alt and cap < 0.5 * c.units:
                    fixes += [f"Recommended: {alt}", f"Fallback: {write_down}"]
                else:
                    fixes.append(f"Units: {write_down}")
                    if alt:
                        fixes.append(f"Or: {alt}")
                if day_note:
                    fixes.append(day_note)

    tier = max(tiers, key=SEVERITY.get) if tiers else "WORKFLOW_HOLD"
    if not tiers:
        fixes.append(f"{f.rule_pred}: no automatic fix is defined; review manually.")
    if tier == "HARD_STOP":      # a unit limit of zero can also make a hard stop, after advice was written
        edits, fixes = {}, []

    # Check 1 (claim level): an edit that doesn't clear the claim is not a fix,
    # so the claim goes to a person instead.
    cf_status, cf_fired = "not attempted", []
    if tier in EDIT_TIERS:
        edited = c.copy()
        for k, v in edits.items():
            edited[k] = v
        cf_status, cf_fired = cx.recheck(edited)
        if cf_status != "PAID":
            tier = "WORKFLOW_HOLD"
            fixes.append(f"Check: the proposed edits still leave {cf_status} "
                         f"(rules firing: {', '.join(cf_fired)}); needs manual review.")
    recoverable = 0.0
    if tier in EDIT_TIERS and cf_status == "PAID":
        recoverable = float(edits.get("billed_amount", c.billed_amount))
    return {**row, "action_tier": tier, "proposed_edits": edits if tier in EDIT_TIERS else {},
            "options": stops + fixes, "counterfactual_status": cf_status,
            "dollars_at_risk": float(c.billed_amount), "dollars_recoverable": round(recoverable, 2)}


def build_fix_plan(H: pd.DataFrame, T: pd.DataFrame, A: pd.DataFrame, E: pd.DataFrame,
                   timeline: TimelineResult | None = None) -> FixPlan:
    """Plan every unsubmitted claim, then re-score the timeline with all edits applied at once."""
    tl = timeline or score_timeline(H, T, A, E)
    cx = _Context(H, T, A, E, tl)
    rows = [_plan_claim(cx, c) for _, c in T.iterrows()]
    wl = pd.DataFrame(rows)

    # Check 2 (batch level): apply every edit at once and re-score the whole timeline.
    T2 = T.copy().set_index("claim_id")
    for r in wl[wl.action_tier.isin(EDIT_TIERS)].itertuples():
        for k, v in r.proposed_edits.items():
            T2.loc[r.claim_id, k] = v
    T2 = T2.reset_index()
    batch = score_timeline(H, T2, A, E)
    after = dict(zip(batch.to_check.claim_id, batch.to_check.rule_pred))
    wl["batch_status"] = wl.claim_id.map(after)
    before = dict(zip(tl.to_check.claim_id, tl.to_check.rule_pred))
    # A collision is a claim the batch newly pushes into D02/D06, or an edited claim
    # whose own fix no longer holds once the other fixes use the units first.
    hurt = wl[wl.batch_status.isin(["D02", "D06"]) &
              ((wl.claim_id.map(before) != wl.batch_status) | (wl.action_tier.isin(EDIT_TIERS)))]
    collisions = hurt[["claim_id", "payer", "patient_id", "units", "action_tier", "predicted_payer_code",
                       "batch_status", "billed_amount"]].copy()
    # Name the rescued claims that use up the balance: edited claims, submitted earlier,
    # on the same authorization (D02) or the same PY02 member-day (D06).
    B = pd.concat([batch.history, batch.to_check], ignore_index=True).set_index("claim_id")
    rescued = set(wl[wl.action_tier.isin(EDIT_TIERS) & (wl.batch_status == "PAID")].claim_id)
    causes, causers = [], []
    for r in collisions.itertuples():
        me = B.loc[r.claim_id]
        if r.batch_status == "D02":
            same = B[(B.auth_id == me.auth_id)]
        else:
            same = B[(B.patient_id == me.patient_id) & (B.payer == me.payer) &
                     (B.date_of_service == me.date_of_service)]
        earlier = same[(same.submitted_date < me.submitted_date) |
                       ((same.submitted_date == me.submitted_date) & (same.index < r.claim_id))]
        mine = [(c, int(u)) for c, u in earlier.units.items() if c in rescued]
        causes.append(", ".join(f"{c} ({u}u)" for c, u in mine) or "—")
        causers.append(mine)
    collisions["auth_id"] = [B.loc[c, "auth_id"] for c in collisions.claim_id]
    collisions["caused_by"] = causes
    wl["batch_collision"] = wl.claim_id.isin(collisions.claim_id)
    wl["clean_before_batch"] = wl.action_tier == "CLEAN"
    wl["harms_claims"] = [[] for _ in range(len(wl))]
    idx = {c: i for i, c in enumerate(wl.claim_id)}
    rate = H.groupby("service_code").implied_rate.agg(lambda s: s.mode().iloc[0]).to_dict()

    for r, mine in zip(collisions.itertuples(), causers):
        me, v = B.loc[r.claim_id], idx[r.claim_id]
        if r.batch_status == "D02":
            left, pool = max(int(me.auth_remaining_before), 0), f"authorization {me.auth_id}"
            ask = f"ask {r.payer} to extend {me.auth_id} by {int(r.units) - left} units"
        else:
            left = max(PY02_DAILY_MAX - int(me.day_paid_units_before), 0)
            pool, ask = "the PY02 daily cap for this member", "move one of the visits' claims to a review"
        names = ", ".join(c for c, _ in mine) or "another claim"
        worth = _money(left * rate[me.service_code]) if left else "$0.00"
        remedy = (f"Either {ask}, or bill {left} units." if left else f"Either {ask}, or hold this claim.")
        lead = "Expected to be paid as is, but" if wl.at[v, "clean_before_batch"] else "Batch check:"
        wl.at[v, "options"] = wl.at[v, "options"] + [
            f"{lead} once {names} is fixed, {pool} has {left} units ({worth}) left for this "
            f"{int(r.units)}-unit claim, so it would be denied {r.batch_status}. {remedy}"]
        if wl.at[v, "clean_before_batch"]:
            wl.at[v, "dollars_at_risk"] = float(r.billed_amount)
        for c, u in mine:
            k = idx[c]
            wl.at[k, "harms_claims"] = wl.at[k, "harms_claims"] + [r.claim_id]
            wl.at[k, "options"] = wl.at[k, "options"] + [
                f"Batch check: this fix uses {u} units of {pool} that {r.claim_id} "
                f"({_money(r.billed_amount)}) also needs; {r.claim_id} would then be denied {r.batch_status}. "
                "Decide which claim gets the units before approving."]
            if wl.at[k, "action_tier"] == "AUTO_FIX":   # trading one claim for another is a human decision
                wl.at[k, "action_tier"] = "APPROVAL_REQUIRED"
    # A rescue the batch run undoes is not recoverable money.
    wl.loc[wl.batch_collision & wl.action_tier.isin(EDIT_TIERS), "dollars_recoverable"] = 0.0
    return FixPlan(wl, collisions.reset_index(drop=True), batch, tl)


def recovery_totals(plan: FixPlan) -> dict:
    """Gross recoverable, minus clean claims that other fixes would push into denial."""
    wl = plan.worklist
    by_tier = wl.groupby("action_tier").dollars_recoverable.sum()
    lost = wl[wl.batch_collision & wl.clean_before_batch]
    gross = round(float(wl.dollars_recoverable.sum()), 2)
    loss = round(float(lost.billed_amount.sum()), 2)
    return dict(auto_fix=round(float(by_tier.get("AUTO_FIX", 0)), 2),
                approval=round(float(by_tier.get("APPROVAL_REQUIRED", 0)), 2),
                gross=gross, loss=loss, net=round(gross - loss, 2), lost_claims=list(lost.claim_id))


def summarise(plan: FixPlan) -> pd.DataFrame:
    """Claims, billed, at-risk and recoverable dollars per tier, with a total row."""
    wl = plan.worklist
    s = wl.groupby("action_tier").agg(claims=("claim_id", "count"), billed=("billed_amount", "sum"),
                                      at_risk=("dollars_at_risk", "sum"),
                                      recoverable=("dollars_recoverable", "sum")).reindex(TIERS).fillna(0)
    s.loc["Total"] = s.sum()
    s["claims"] = s["claims"].astype(int)
    return s.round(2)


def export_frame(plan: FixPlan) -> pd.DataFrame:
    """The worklist exactly as written to agency_worklist.csv (app.py offers the same rows)."""
    # Every claim that needs action, including clean claims another claim's fix would hurt.
    keep = (plan.worklist.action_tier != "CLEAN") | plan.worklist.batch_collision
    wl = plan.worklist[keep].sort_values(
        ["dollars_recoverable", "dollars_at_risk"], ascending=False).copy()
    wl["active_violations"] = wl.active_violations.map(lambda v: "|".join(v))
    wl["proposed_edits"] = wl.proposed_edits.map(lambda d: json.dumps(d, default=str) if d else "")
    wl["options"] = wl.options.map(lambda o: " / ".join(o))
    wl["harms_claims"] = wl.harms_claims.map(lambda v: "|".join(v))
    return wl


def export_worklist(plan: FixPlan, out_dir: Path) -> tuple[Path, Path]:
    """Write the agency worklist CSV and its Markdown summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "agency_worklist.csv"
    export_frame(plan).to_csv(csv, index=False)

    s = summarise(plan)
    tot = recovery_totals(plan)
    n_lost = len(tot["lost_claims"])
    lines = ["# Agency worklist: unsubmitted claims", "",
             f"{len(plan.worklist)} unsubmitted claims scored; {int((plan.worklist.action_tier != 'CLEAN').sum())} "
             "are expected to be denied as they stand"
             + (f", and {n_lost} clean claim{'' if n_lost == 1 else 's'} would be denied if other fixes go ahead"
                if n_lost else "")
             + ". Each one is listed in `agency_worklist.csv`, sorted by the money a fix would recover.", "",
             "| Tier | What it means | Claims | Billed | Recoverable |", "|---|---|---:|---:|---:|"]
    meaning = {"CLEAN": "Expected to be paid as is", "AUTO_FIX": "Safe edit, no money lost",
               "APPROVAL_REQUIRED": "Edit that bills less, or a choice to make",
               "WORKFLOW_HOLD": "Needs an EVV fix or a new authorization first",
               "HARD_STOP": "Cannot be billed as is", "Total": ""}
    meaning["Total"] = "Gross recoverable"
    for t, r in s.iterrows():
        lines.append(f"| {t} | {meaning[t]} | {int(r.claims)} | {_money(r.billed)} | {_money(r.recoverable)} |")
    if n_lost:
        lines.append(f"| Batch collision loss ({', '.join(tot['lost_claims'])}) | Clean claim denied once another "
                     f"claim is fixed | {n_lost} | | −{_money(tot['loss'])} |")
    lines.append(f"| **Net recoverable** | | | | **{_money(tot['net'])}** |")
    lines += ["", f"Gross recoverable {_money(tot['gross'])} = {_money(tot['auto_fix'])} (AUTO_FIX) + "
              f"{_money(tot['approval'])} (APPROVAL_REQUIRED). Net recoverable subtracts the clean claims "
              "that other fixes would push into denial, assuming the biller takes no further action.", "",
              "**Recoverable** counts only claims whose edits pass all ten rules on their own "
              "and still pass when every edit is applied together.", ""]
    c = plan.collisions
    lines.append(f"**Batch check:** {len(c)} claim{'' if len(c) == 1 else 's'} {'is' if len(c) == 1 else 'are'} pushed into D02 or D06 when all fixes are applied together."
                 if len(c) else "**Batch check:** applying every fix together pushes no other claim into D02 or D06.")
    if len(c):
        lines += ["Fixing the claims in the last column uses up units these claims need. The fixes that cause "
                  "this need approval, and the affected claims are excluded from recoverable money.", "",
                  "| Claim | Payer | Tier | Before | After all fixes | Units taken by |", "|---|---|---|---|---|---|"]
        lines += [f"| {r.claim_id} | {r.payer} | {r.action_tier} | {r.predicted_payer_code} | {r.batch_status} | "
                  f"{r.caused_by} |" for r in c.itertuples()]
    by_code = plan.worklist[plan.worklist.action_tier != "CLEAN"].groupby(
        ["predicted_payer_code", "action_tier"]).size().unstack(fill_value=0)
    lines += ["", "## By predicted denial code", "", by_code.to_markdown(), ""]
    md = out_dir / "worklist_summary.md"
    md.write_text("\n".join(lines) + "\n")
    return csv, md
