"""Edge cases for the rule engine and fix engine.

Synthetic tests build tiny claim, authorization and EVV tables so each rule is
checked in isolation. Regression tests run the real data once (module fixture).

    uv run pytest
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reasoned_medical_claims.cleaning import clean_evv, load_all
from reasoned_medical_claims.fix_engine import EDIT_TIERS, build_fix_plan, export_worklist, recovery_totals
from reasoned_medical_claims.rule_features import (build_features, evv_units_allowed, required_modifier,
                                                   timely_limit)
from reasoned_medical_claims.precedence import predict
from reasoned_medical_claims.timeline import predictions_frame, score_timeline

ROOT = Path(__file__).resolve().parents[1]
RATE = {"T1019": 6.1, "T1005": 4.8, "S5125": 5.4}


# --------------------------------------------------------------------------- helpers
def claim(claim_id="C1", payer="PY02", patient="PT1", service="T1005", dos="2026-09-10", submitted=None,
          units=8, auth_id="A1", modifier=None, frequency_code=1, original_claim_id=None, status=None):
    dos = pd.Timestamp(dos)
    sub = pd.Timestamp(submitted) if submitted else dos + pd.Timedelta(days=5)
    row = dict(claim_id=claim_id, agency_id="AG001", payer=payer, patient_id=patient, service_code=service,
               date_of_service=dos, submitted_date=sub, units=units, auth_id=auth_id, modifier=modifier,
               frequency_code=frequency_code, original_claim_id=original_claim_id,
               billed_amount=round(units * RATE[service], 2), days_to_submit=(sub - dos).days,
               implied_rate=RATE[service], dos_weekday=dos.day_of_week)
    if status:
        row["status"] = status
    return row


def auth(auth_id="A1", payer="PY02", patient="PT1", service="T1005", units=200):
    return dict(auth_id=auth_id, patient_id=patient, payer_id=payer, service_code=service,
                start_date=pd.Timestamp("2026-09-01"), end_date=pd.Timestamp("2026-11-30"), units_authorized=units)


def evv(*visits):
    """visits: (patient, service, clock_in, clock_out, status)"""
    raw = pd.DataFrame([dict(visit_id=f"V{i}", caregiver_id="CG1", patient_id=p, service_code=s, clock_in=a,
                             clock_out=b, verification_status=st) for i, (p, s, a, b, st) in enumerate(visits)])
    return clean_evv(raw.astype(str))


def flags(claims, auths, visits, prior=None):
    f = build_features(pd.DataFrame(claims), pd.DataFrame(auths), visits,
                       prior=pd.DataFrame(prior) if prior else None)
    return f.set_index("claim_id")


def first_weekday(start, weekday):
    d = pd.Timestamp(start)
    while d.day_of_week != weekday:
        d += pd.Timedelta(days=1)
    return d


DAY = ("PT1", "T1005", "2026-09-10 09:00", "2026-09-10 11:00", "verified")  # 120 min = 8 units


# --------------------------------------------------------------------------- EVV
def test_midnight_crossing_visit_belongs_to_clock_in_date():
    v = evv(("PT1", "T1005", "2026-09-10 22:00", "2026-09-11 01:00", "verified"))  # 180 min
    f = flags([claim("C1", dos="2026-09-10", units=12), claim("C2", dos="2026-09-11", units=12)], [auth()], v)
    assert not f.loc["C1", "flag_D01"] and not f.loc["C1", "flag_D09"]
    assert f.loc["C2", "flag_D01"], "the clock-out date must not count as a visit day"


def test_multiple_visits_same_day_are_summed():
    v = evv(("PT1", "T1005", "2026-09-10 08:00", "2026-09-10 09:00", "verified"),
            ("PT1", "T1005", "2026-09-10 14:00", "2026-09-10 15:01", "verified"))  # 60 + 61 = 121 min
    f = flags([claim("C1", units=8), claim("C2", units=9, patient="PT1", dos="2026-09-10",
                                           submitted="2026-09-16")], [auth()], v)
    assert f.loc["C1", "evv_units_allowed"] == 8
    assert not f.loc["C1", "flag_D09"] and f.loc["C2", "flag_D09"]


def test_unverified_visits_do_not_count():
    for status in ["manual_edit_pending", "rejected"]:
        v = evv(("PT1", "T1005", "2026-09-10 09:00", "2026-09-10 11:00", status))
        assert flags([claim()], [auth()], v).loc["C1", "flag_D01"]


@pytest.mark.parametrize("minutes,payer,expected", [
    (68, "PY01", 5), (67, "PY01", 4),       # 8-minute rule: 4 full units + 8 min earns a 5th
    (68, "PY02", 4), (74, "PY03", 4),       # whole 15-minute units only
    (75, "PY02", 5), (np.nan, "PY01", 0),
])
def test_unit_rounding_by_payer(minutes, payer, expected):
    assert evv_units_allowed(minutes, payer) == expected


# --------------------------------------------------------------------------- dates and modifiers
def test_py01_timely_filing_moves_from_30_to_45_days_on_1_aug():
    assert timely_limit("PY01", pd.Timestamp("2026-07-31")) == 30
    assert timely_limit("PY01", pd.Timestamp("2026-08-01")) == 45
    assert timely_limit("PY03", pd.Timestamp("2026-08-01")) == 60
    assert np.isinf(timely_limit("PY02", pd.Timestamp("2026-08-01")))
    v = evv(("PT1", "T1005", "2026-07-31 09:00", "2026-07-31 11:00", "verified"),
            ("PT1", "T1005", "2026-08-01 09:00", "2026-08-01 11:00", "verified"))
    a = [{**auth(payer="PY01"), "start_date": pd.Timestamp("2026-06-01")}]
    f = flags([claim("C1", payer="PY01", dos="2026-07-31", submitted="2026-08-31"),     # 31 days
               claim("C2", payer="PY01", dos="2026-08-01", submitted="2026-09-01")], a, v)  # 31 days
    assert f.loc["C1", "flag_D03"] and not f.loc["C2", "flag_D03"]


def test_py02_weekend_personal_care_needs_u3_from_1_sep():
    sat_before = first_weekday("2026-08-20", 5)
    sat_after, mon_after = first_weekday("2026-09-01", 5), first_weekday("2026-09-01", 0)
    assert required_modifier("PY02", "T1019", sat_before) == "U2"
    assert required_modifier("PY02", "T1019", sat_after) == "U3"
    assert required_modifier("PY02", "T1019", mon_after) == "U2"
    assert required_modifier("PY02", "T1005", sat_after) is None
    assert required_modifier("PY01", "T1019", sat_after) is None


# --------------------------------------------------------------------------- duplicates and corrections
def test_duplicate_of_a_denied_original_is_still_a_duplicate():
    prior = [claim("C0", submitted="2026-09-12", status="denied")]
    f = flags([claim("C1", submitted="2026-09-20")], [auth()], evv(DAY), prior=prior)
    assert f.loc["C1", "flag_D05"]


def test_corrected_claim_is_exempt_only_when_it_names_the_original():
    prior = [claim("C0", submitted="2026-09-12", status="denied")]
    f = flags([claim("C1", submitted="2026-09-20", frequency_code=7, original_claim_id="C0"),
               claim("C2", submitted="2026-09-21", frequency_code=7, original_claim_id=None)],
              [auth()], evv(DAY), prior=prior)
    assert not f.loc["C1", "flag_D05"]
    assert f.loc["C2", "flag_D05"], "a frequency-7 claim without original_claim_id is not a valid correction"


def test_corrected_claim_still_faces_every_other_rule():
    prior = [claim("C0", submitted="2026-09-12", status="denied")]
    f = flags([claim("C1", units=10, submitted="2026-09-20", frequency_code=7, original_claim_id="C0")],
              [auth()], evv(DAY), prior=prior)
    assert f.loc["C1", "flag_D09"] and not f.loc["C1", "flag_D05"]


# --------------------------------------------------------------------------- balances
def test_denied_claims_do_not_use_authorization_units():
    v = evv(DAY, ("PT1", "T1005", "2026-09-11 09:00", "2026-09-11 11:00", "verified"))
    for status, expect_d02 in [("denied", False), ("paid", True)]:
        prior = [claim("C0", units=20, submitted="2026-09-12", status=status)]
        f = flags([claim("C1", dos="2026-09-11", units=8, submitted="2026-09-20")], [auth(units=24)], v, prior)
        assert f.loc["C1", "flag_D02"] == expect_d02


def test_py02_daily_cap_counts_all_services():
    v = evv(("PT1", "T1005", "2026-09-10 08:00", "2026-09-10 14:00", "verified"),   # 24 units
            ("PT1", "S5125", "2026-09-10 15:00", "2026-09-10 18:00", "verified"))   # 12 units
    prior = [claim("C0", service="T1005", units=24, submitted="2026-09-12", status="paid")]
    a = [auth(), auth("A2", service="S5125")]
    f = flags([claim("C1", service="S5125", auth_id="A2", units=12, submitted="2026-09-20")], a, v, prior)
    assert f.loc["C1", "flag_D06"]  # 24 + 12 > 32


# --------------------------------------------------------------------------- authorization ownership
def test_d02_does_not_fire_on_an_authorization_for_someone_else():
    # Regression: with prior claims, flag columns arrived as Python objects and ~True == -2 (truthy),
    # so D02 fired even when the authorization belonged to another patient (D08).
    prior = [claim("C0", patient="PT2", units=20, submitted="2026-09-12", status="paid")]
    v = evv(DAY, ("PT2", "T1005", "2026-09-10 09:00", "2026-09-10 14:00", "verified"))
    f = flags([claim("C1", units=8, submitted="2026-09-20")], [auth(patient="PT2", units=24)], v, prior)
    assert f.loc["C1", "flag_D08"] and not f.loc["C1", "flag_D02"]



# --------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def real():
    d = load_all()
    plan = build_fix_plan(d["history"], d["to_check"], d["auth"], d["evv"])
    return d, plan, plan.worklist.set_index("claim_id")


def test_rules_reproduce_history(real):
    _, plan, _ = real
    h = plan.timeline.history
    pred = predict(h, plan.timeline.orders)
    assert (pred != "D99").all(), "D99 has no rule, so the engine must never predict it"
    explained = h.label.values != "D99"
    assert (pred.values == h.label.values)[explained].mean() >= 0.999   # quality floor, not a snapshot


def test_c021301_keeps_its_rule_prediction(real):
    _, _, wl = real
    assert wl.loc["C021301", "predicted_payer_code"] == "PAID"  # not flipped using later history labels


def test_timeline_is_independent_of_row_order(real):
    d, plan, _ = real
    shuffled = d["to_check"].sample(frac=1, random_state=7).reset_index(drop=True)
    again = score_timeline(d["history"], shuffled, d["auth"], d["evv"])
    a = dict(zip(plan.timeline.to_check.claim_id, plan.timeline.to_check.rule_pred))
    b = dict(zip(again.to_check.claim_id, again.to_check.rule_pred))
    assert a == b


# --------------------------------------------------------------------------- predictions.csv
def test_predictions_match_the_readme_schema(real):
    d, plan, _ = real
    pred = predictions_frame(plan.timeline, d["to_check"])
    assert list(pred.columns) == ["claim_id", "status", "denial_code"]
    assert len(pred) == len(d["to_check"]) == 546
    assert list(pred.claim_id) == list(d["to_check"].claim_id) and pred.claim_id.is_unique
    assert pred.claim_id.notna().all() and pred.status.notna().all()
    assert set(pred.status) <= {"paid", "denied"}
    paid = pred.status == "paid"
    assert (pred.denial_code[paid] == "").all()
    assert pred.denial_code[~paid].isin([f"D{i:02d}" for i in range(1, 11)]).all()


def test_predictions_file_is_current(real):
    d, plan, _ = real
    on_disk = pd.read_csv(ROOT / "predictions.csv", dtype=str, keep_default_na=False)
    expected = predictions_frame(plan.timeline, d["to_check"])
    assert list(on_disk.columns) == list(expected.columns)
    assert on_disk.values.tolist() == expected.astype(str).values.tolist()


# --------------------------------------------------------------------------- fix engine invariants
def test_auto_fix_never_bills_less_or_hurts_another_claim(real):
    _, _, wl = real
    auto = wl[wl.action_tier == "AUTO_FIX"]
    assert len(auto) > 0
    for r in auto.itertuples():
        assert "units" not in r.proposed_edits and "billed_amount" not in r.proposed_edits
        assert r.dollars_recoverable == r.billed_amount
        assert r.harms_claims == [], "a fix that costs another claim needs approval"


def test_every_proposed_edit_passes_all_rules(real):
    _, _, wl = real
    edited = wl[wl.action_tier.isin(EDIT_TIERS)]
    assert (edited.counterfactual_status == "PAID").all()


def test_hard_stops_carry_no_edits_or_fix_advice(real):
    _, _, wl = real
    advice = re.compile(r"Units: bill|use authorization|extend|Recommended|Resubmit|frequency_code 7|Fix that")
    for r in wl[wl.action_tier == "HARD_STOP"].itertuples():
        assert r.proposed_edits == {}
        assert r.dollars_recoverable == 0
        assert not any(advice.search(o) for o in r.options), (r.Index, r.options)


def test_recoverable_totals_add_up(real):
    _, plan, wl = real
    t = recovery_totals(plan)
    assert t["gross"] == round(t["auto_fix"] + t["approval"], 2) == round(wl.dollars_recoverable.sum(), 2)
    lost = wl[wl.batch_collision & wl.clean_before_batch]
    assert t["loss"] == round(lost.billed_amount.sum(), 2) and t["lost_claims"] == list(lost.index)
    assert t["net"] == round(t["gross"] - t["loss"], 2)
    # money is only recoverable through a verified edit that survives the batch check
    paying = wl[wl.dollars_recoverable > 0]
    assert paying.action_tier.isin(EDIT_TIERS).all() and (paying.counterfactual_status == "PAID").all()
    assert not paying.batch_collision.any()


def test_evv_hints_never_point_at_an_already_billed_visit(real):
    d, _, wl = real
    both = pd.concat([d["history"], d["to_check"]])
    billed = set(zip(both.patient_id, both.service_code, both.date_of_service.dt.date.astype(str)))
    for cid, r in wl[wl.predicted_payer_code == "D01"].iterrows():
        for o in r.options:
            for svc, day in re.findall(r"(\w+) on (\d{4}-\d{2}-\d{2})", o.split("nearby:")[-1] if "nearby:" in o else ""):
                assert (r.patient_id, svc, day) not in billed, (cid, svc, day)
    assert not any("nearby" in o for o in wl.loc["C019559", "options"])  # its only nearby visit is billed


# --------------------------------------------------------------------------- claim regressions
def test_c021766_clears_d09_and_d10_at_20_units(real):
    _, _, wl = real
    r = wl.loc["C021766"]
    assert set(r.active_violations) == {"D09", "D10"} and r.action_tier == "APPROVAL_REQUIRED"
    assert r.proposed_edits["units"] == 20
    assert r.counterfactual_status == "PAID" and r.batch_status == "PAID"


def test_c021797_writes_down_to_auth_balance(real):
    _, _, wl = real
    r = wl.loc["C021797"]
    assert r.active_violations == ["D02"] and r.action_tier == "APPROVAL_REQUIRED"
    assert r.proposed_edits["units"] == 18 and r.counterfactual_status == "PAID"
    assert any("extend the authorization by 10 units" in o for o in r.options)


def test_c019478_late_claim_gets_no_auth_or_unit_advice(real):
    _, _, wl = real
    r = wl.loc["C019478"]
    assert r.action_tier == "HARD_STOP" and r.proposed_edits == {}
    assert len(r.options) == 1 and r.options[0].startswith("D03:")


def test_c020822_duplicate_of_a_late_claim_is_not_resubmitted(real):
    _, _, wl = real
    for cid in ["C020822", "C021742"]:
        assert wl.loc[cid, "action_tier"] == "HARD_STOP"
    text = " ".join(wl.loc["C020822", "options"])
    assert "C021742" in text and "corrected claim" not in text and "frequency_code" not in text


def test_c021703_becomes_a_corrected_claim(real):
    _, _, wl = real
    r = wl.loc["C021703"]
    assert r.action_tier == "APPROVAL_REQUIRED"
    assert r.proposed_edits["frequency_code"] == 7 and r.proposed_edits["original_claim_id"] == "C004766"
    assert r.proposed_edits["units"] == 32       # daily cap 32 binds before EVV's 35
    assert r.counterfactual_status == "PAID" and r.batch_status == "PAID"


def test_c020368_hold_warns_about_both_rules(real):
    _, _, wl = real
    r = wl.loc["C020368"]
    text = " ".join(r.options)
    assert r.action_tier == "WORKFLOW_HOLD"
    assert "D02" in text and "extend it by 16 units and bill 16 units" in text   # whole-hour target, not 18
    assert "D10" in text and "whole hours" in text


def test_c019361_deep_write_down_leads_with_the_extension(real):
    _, _, wl = real
    r = wl.loc["C019361"]
    assert r.proposed_edits["units"] == 2 and r.units == 9
    assert r.options[0].startswith("Recommended:") and "extend the authorization" in r.options[0]
    assert r.options[1].startswith("Fallback: bill 2 instead of 9")


def test_c020215_single_claim_over_daily_cap_wording(real):
    _, _, wl = real
    text = " ".join(wl.loc["C020215", "options"])
    assert "this claim alone is over PY02's 32-unit daily cap" in text and "0 units" not in text


def test_c019627_fix_that_costs_c019010_needs_approval(real):
    _, _, wl = real
    assert wl.loc["C019627", "action_tier"] == "APPROVAL_REQUIRED"
    assert wl.loc["C019627", "harms_claims"] == ["C019010"]


def test_harmed_clean_claim_is_on_the_worklist_with_its_remedy(real, tmp_path):
    _, plan, _ = real
    csv, _ = export_worklist(plan, tmp_path)
    out = pd.read_csv(csv).set_index("claim_id")
    text = out.loc["C019010", "options"]
    assert out.loc["C019010", "batch_collision"]
    assert "C019627" in text and "AUTH13920" in text
    assert "2 units ($10.80)" in text and "extend AUTH13920 by 4 units" in text and "bill 2 units" in text
