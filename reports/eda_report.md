# Claims data pack: cleaning and exploratory data analysis

_Generated 2026-11-27 03:04 by `scripts/eda_checks.py`; figures by `scripts/eda_figures.py` (run after this script; PDF versions alongside each PNG). Cleaning in `src/reasoned_medical_claims/cleaning.py`, rule features in `src/reasoned_medical_claims/rule_features.py`._

## Terms and abbreviations

Read this first. Every abbreviation in the figures and text is listed here.

| Term | Meaning |
|---|---|
| Date of service | The day care was given. Claims are dated by this, not by when they were sent. |
| Submitted date | The day the agency sent the claim to the payer. |
| Filing lag | Days from date of service to submission. |
| EVV | Electronic visit verification: the caregiver's clock-in and clock-out record for a visit. Payers only count a visit as evidence of care if its status is *verified*. |
| Authorization (auth) | Permission from a payer to provide a service, for a set number of units and a set date range. |
| Unit | 15 minutes of care. A 2-hour visit is 8 units. |
| PY01 | Northwind Health Plan (its manual, and a bulletin from July 2026). |
| PY02 | Harbor Medicaid Plan (its manual, and a notice from August 2026). |
| PY03 | Summit Care Partners (its handbook). |
| AG01 to AG12 | The twelve home-care agencies that submit claims. |
| T1019 | Personal care (hands-on help with daily living). |
| T1005 | Respite care (temporary relief for a family caregiver). |
| S5125 | Attendant care. |
| U1, U2, U3 | Modifier codes: short add-on codes that tell the payer more about a service. PY02 requires U2 on personal care, and U3 on weekends from September 2026. |
| Frequency code 7 | A corrected claim that replaces an earlier, denied claim. |
| Denial code (D01 to D10) | The reason a payer gives for denying a claim. D01 no verified EVV; D02 units exceed the authorization balance; D03 filed too late; D04 missing or wrong modifier; D05 duplicate claim; D06 more than 32 units in a day (PY02); D07 authorization number missing; D08 authorization does not match the patient, service or date; D09 billed units exceed EVV time; D10 payer contract rule (PY03 whole-hour billing). |
| D99 | Other, or sent for manual review. The payer gives no specific reason, so no rule explains it. |
| PAID | The claim was paid. |
| n | Number of claims in a group. |
| 95% CI | 95% confidence interval. The range the true rate most likely falls in. Whiskers in the figures show it. |
| p | p-value. The chance of seeing a difference this large if there were really no difference. Below 0.05 is conventionally called significant. |
| Recall | Of the claims that really have a given denial, the share the rule catches. |
| Precision | Of the claims the rule flags, the share that really have that denial. |
| False alarm | A paid claim that a rule wrongly flags. |
| Chi-square test | A test of whether two groups differ in their rate of something. Used to check whether a pattern is real or chance. |
| ML | Machine learning: a model that learns patterns from past data. |
| Oversampling | Making extra copies of rare cases so a model sees them more often. |
| Month-first / year-first dates | The two date styles in the files: 06/09/2026 (month-first) and 2026-06-09 (year-first). |

## 0. Dataset at a glance

|                 |   rows (raw) |   rows (clean) |   columns |
|:----------------|-------------:|---------------:|----------:|
| claims_history  |         3862 |           3830 |        17 |
| claims_to_check |          546 |            546 |        13 |
| authorizations  |          780 |            780 |         7 |
| evv_visits      |         5076 |           5076 |         9 |

- History: service date 2026-06-01 to 2026-10-20, submitted 2026-06-02 to 2027-01-31.
- 300 patients, 12 agencies, 3 payers, 3 service codes.
- `billed_amount / units` is exactly one rate per service code in every row, for every payer (S5125 = $5.4; T1005 = $4.8; T1019 = $6.1). Pricing is never a denial driver.
- `paid_amount` equals `billed_amount` on all paid claims: True; 0 on all denied: True. No partial payments.

## 1. Label & class-imbalance audit

- **Paid 2,731 (71.3%) / Denied 1,099 (28.7%)** after dropping export duplicates. Imbalance is ~2.5:1, mild for the binary task.

|     |   raw count |   canonical count |   % of denials |   cum % | meaning                                            |
|:----|------------:|------------------:|---------------:|--------:|:---------------------------------------------------|
| D09 |         239 |               239 |           21.7 |    21.7 | Units > EVV time                                   |
| D03 |         218 |               218 |           19.8 |    41.5 | Timely filing                                      |
| D01 |         181 |               181 |           16.5 |    58   | No verified EVV visit                              |
| D06 |          79 |                79 |            7.2 |    65.2 | Daily unit max                                     |
| D07 |          75 |                75 |            6.8 |    72   | Authorization number missing                       |
| D08 |          70 |                70 |            6.4 |    78.4 | Authorization invalid for patient, service or date |
| D02 |          65 |                65 |            5.9 |    84.3 | Units > authorization remaining                    |
| D99 |          73 |                61 |            5.6 |    89.9 | Other / manual review                              |
| D10 |          35 |                47 |            4.3 |    94.2 | Payer contract rule                                |
| D04 |          37 |                37 |            3.4 |    97.6 | Missing/invalid modifier                           |
| D05 |          27 |                27 |            2.5 |   100.1 | Duplicate                                          |

![fig01_outcomes](figures/fig01_outcomes.png)

**Figure 1. Most claims are paid, and each denial code is tied to a specific payer rule.** Of 3,830 historical claims, 1,099 (29%) were denied. Panel A gives the split, B the count for each code, C which codes each payer uses, and D how the denial rate moved from month to month. Whiskers are 95% confidence intervals throughout the report.

- 11 codes, none rare: smallest is D05 with 27 examples. Top 8 codes cover 89.9% of denials, so the 'top 5–8 codes ≥95%' condition is **not** met; the tail is flat.
- **Label fix:** 12 rows exported as `D99` carry an 'amendment 3' remark; they are relabelled `D10` (raw code kept in `denial_code_raw`).
- Remarks are many-to-one with codes (17 remark strings → 11 codes), e.g. D01 has two phrasings, D08 has 'Auth/service mismatch' and 'Authorization not valid for date of service'. Remarks are **post-adjudication** text: never use them as model features (leakage).

| denial_code   | remark                                                       |   n |
|:--------------|:-------------------------------------------------------------|----:|
| D01           | EVV verification not found                                   |  87 |
| D01           | No EVV record matched to this date of service                |  94 |
| D02           | Authorization exhausted                                      |  25 |
| D02           | Units exceed remaining authorization                         |  40 |
| D03           | Claim received after timely filing limit                     | 218 |
| D04           | Invalid or missing modifier for procedure code               |  37 |
| D05           | Duplicate of previously submitted claim                      |  27 |
| D06           | Daily unit maximum exceeded for member                       |  79 |
| D07           | Prior authorization number missing                           |  75 |
| D08           | Auth/service mismatch                                        |  36 |
| D08           | Authorization not valid for date of service                  |  34 |
| D09           | Billed units exceed EVV verified duration                    | 239 |
| D10           | Contract amendment 3: services must be billed in whole hours |  28 |
| D10           | Units not billable per amendment 3 (hourly increments)       |  19 |
| D99           | Denied - contact payer                                       |  32 |
| D99           | Under review - see payer correspondence                      |  29 |

## 2. Export messiness & join integrity

### 2a. Normalization rules found

| file             | column          | issue                                       | finding                                                                                                                                                                                 |
|:-----------------|:----------------|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| history          | date_of_service | date formats                                | `9999-99-99`×3405, `99/99/9999`×457                                                                                                                                                     |
| history          | submitted_date  | date formats                                | `9999-99-99`×3439, `99/99/9999`×423                                                                                                                                                     |
| history          | payer           | spellings                                   | `PY01`×1090, `PY02`×1045, `PY03`×796, `Harbor Medicaid Plan`×180, `NORTHWIND HP`×178, `Harbor Medicaid`×172, `Northwind Health Plan`×153, `SUMMIT CARE`×132, `Summit Care Partners`×116 |
| history          | service_code    | trailing whitespace                         | 176 rows                                                                                                                                                                                |
| history          | modifier        | whitespace / lowercase                      | 134 of 838 non-empty (` U1`, ` U2`, `U1 `, `U2 `, `U3 `, `u1`, `u2`, `u3`)                                                                                                              |
| history          | modifier        | multi-value delimiters (`U1,U2`, `U1:U2`)   | 0 rows                                                                                                                                                                                  |
| history          | auth_id         | blank                                       | 84 rows                                                                                                                                                                                 |
| history          | *               | literal null tokens (`NULL`, `NaN`, `N/A`…) | 0 cells                                                                                                                                                                                 |
| history          | *               | exact duplicate rows (export artefact)      | 32 rows                                                                                                                                                                                 |
| unsubmitted file | date_of_service | date formats                                | `9999-99-99`×473, `99/99/9999`×73                                                                                                                                                       |
| unsubmitted file | submitted_date  | date formats                                | `9999-99-99`×483, `99/99/9999`×63                                                                                                                                                       |
| unsubmitted file | payer           | spellings                                   | `PY01`×147, `PY02`×142, `PY03`×109, `Harbor Medicaid Plan`×31, `Harbor Medicaid`×26, `SUMMIT CARE`×25, `Summit Care Partners`×23, `NORTHWIND HP`×22, `Northwind Health Plan`×21         |
| unsubmitted file | service_code    | trailing whitespace                         | 34 rows                                                                                                                                                                                 |
| unsubmitted file | modifier        | whitespace / lowercase                      | 10 of 108 non-empty (` U1`, ` U2`, `U1 `, `U2 `, `U3 `, `u1`, `u2`, `u3`)                                                                                                               |
| unsubmitted file | modifier        | multi-value delimiters (`U1,U2`, `U1:U2`)   | 0 rows                                                                                                                                                                                  |
| unsubmitted file | auth_id         | blank                                       | 9 rows                                                                                                                                                                                  |
| unsubmitted file | *               | literal null tokens (`NULL`, `NaN`, `N/A`…) | 0 cells                                                                                                                                                                                 |
| unsubmitted file | *               | exact duplicate rows (export artefact)      | 0 rows                                                                                                                                                                                  |

- Date strings are either year-first `YYYY-MM-DD` or month-first `MM/DD/YYYY`; no `DD/MM` ambiguity was found (parsed explicitly per format, never with a guessing parser).
- `authorizations.csv` and `evv_visits.csv` are clean: uppercase codes, year-first dates, no blanks. Auth periods are only two quarters (2026-06-01→2026-08-31, 2026-09-01→2026-11-30).
- EVV: 191 visits cross midnight; they are assigned to the clock-in date (per billing_basics.md). Visit length 60–554 min. Status: verified 4989, rejected 50, manual_edit_pending 37.
- 8 patient/service/days have more than one verified visit; minutes are summed before unit conversion (billing_basics.md).

### 2b. Join match rates, raw vs cleaned

| file             | join                                                             | raw strings   | after cleaning   |
|:-----------------|:-----------------------------------------------------------------|:--------------|:-----------------|
| history          | auth_id exists in authorizations                                 | 97.8%         | 97.8%            |
| history          | authorization matches patient, payer, service and service date   | n/a           | 95.7%            |
| history          | any EVV visit on the same patient, service and service date      | 81.7%         | 97.3%            |
| history          | verified EVV visit on the same patient, service and service date | 79.9%         | 95.3%            |
| unsubmitted file | auth_id exists in authorizations                                 | 98.4%         | 98.4%            |
| unsubmitted file | authorization matches patient, payer, service and service date   | n/a           | 97.4%            |
| unsubmitted file | any EVV visit on the same patient, service and service date      | 78.4%         | 96.5%            |
| unsubmitted file | verified EVV visit on the same patient, service and service date | 77.8%         | 94.9%            |

![fig02_data_quality](figures/fig02_data_quality.png)

**Figure 2. The raw export needed cleaning before any rule could be checked.** Panel A counts each kind of messiness. Panel B shows one payer appearing under nine different names. Panel C compares how many claims match their authorization and visit records before and after cleaning. The biggest gain is the EVV match, which rises from about 80% to about 95%.

- The EVV join is the one that breaks without cleaning: trailing spaces in `service_code` and Month-first dates silently drop matches, which would turn valid claims into false D01s.

## 3. Deterministic rule coverage (.md rules vs reality)

Each `flag_Dxx` is the plain reading of the payer manual/bulletin rule for that code:

| flag | rule (source) |
|---|---|
| D01 | no **verified** EVV minutes for patient+service on service date (all payers) |
| D02 | units > auth units minus units of earlier **paid** claims on that auth, in submission order |
| D03 | days_to_submit > limit: PY01 30d, or 45d for service date ≥ 2026-08-01 (bulletin 2026-07); PY03 60d; PY02 none |
| D04 | PY02 T1019 needs U2; U3 instead on Sat/Sun for service date ≥ 2026-09-01 (bulletin 2026-08) |
| D05 | frequency 1 claim with same patient+service+service date+payer as an earlier-submitted claim |
| D06 | PY02 only: paid units that day across all services + this claim > 32 |
| D07 | auth_id blank |
| D08 | auth_id unknown, or auth for another patient/service/payer, or service date outside auth dates |
| D09 | units > EVV units: PY01 8-minute rule; PY02/PY03 whole 15-minute units only |
| D10 | **PY03 'contract amendment 3'**: units not a multiple of 4 (whole hours), service date ≥ 2026-07-01. **Not in any .md file**; recovered from denial remarks and dated from the data |

![fig03_rule_coverage](figures/fig03_rule_coverage.png)

**Figure 3. Each denial code is almost fully explained by its rule.** Each row is what the payer reported; the coloured cells show which rules fired on those claims. The boxed cell in each row is that code's own rule, and it fires on every claim in the row. Cells off the box appear when a second rule also fired, and the payer reported only one code. Panel B shows how often each rule catches its code (recall) and how often its flags are right (precision).

![fig04_timely_filing](figures/fig04_timely_filing.png)

**Figure 4. Late filing causes denials, and the cutoff is sharp.** Panels A to D show filing lag for each payer, with late denials in orange starting at the limit. Panel E lines all limits up at zero: about one claim in five is denied before the limit for other reasons, and nearly every claim is denied after it. PY02 has no limit and no late denials.

![fig05_evv_rules](figures/fig05_evv_rules.png)

**Figure 5. Billing more units than the visit supports gets denied, and the 8-minute rule explains the PY01 difference.** Panel A shows denial rising once billed units exceed EVV units. Panel B shows that a leftover of 8 or more minutes earns PY01's extra unit, which PY01 pays while PY02 and PY03 deny it. Panel C shows that only a verified visit avoids a missing-EVV denial. Panel D shows that denied claims sit above the line where billed equals verified units.

![fig06_contract_rule_d10](figures/fig06_contract_rule_d10.png)

**Figure 6. PY03 denies claims that are not billed in whole hours, starting July 2026, and that rule is absent from its manual.** Panel A shows that from 1 July, claims with units that are not a multiple of four are denied most of the time, while the rest are almost never denied. Panel B shows the same split only for PY03. Panel C shows 12 of the 47 denials carrying the 'amendment 3' note were exported as D99, so they were relabelled D10.

![fig07_stateful_and_modifier_rules](figures/fig07_stateful_and_modifier_rules.png)

**Figure 7. Two limits act across claims: PY02's daily cap and the authorization balance.** Panel A shows that PY02 denies claims once a member's day goes above 32 units. Panel B shows that claims asking for more units than the authorization has left are almost always denied. Panel C shows that checking both claim files together, and letting only claims predicted to be paid use up units, catches all 65 authorization denials with one paid claim wrongly flagged. Panel D shows that PY02 denies a claim billed with the wrong modifier, while claims billed correctly are not denied.

### 3a. Flag × actual outcome (history, full timeline)

| label   |   D01 |   D02 |   D03 |   D04 |   D05 |   D06 |   D07 |   D08 |   D09 |   D10 |    n | own flag fires   |
|:--------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|-----:|:-----------------|
| D01     |   181 |     3 |    13 |     2 |     0 |     5 |     4 |     4 |     0 |     3 |  181 | 100%             |
| D02     |     0 |    65 |    11 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |   65 | 100%             |
| D03     |     0 |     0 |   218 |     0 |     1 |     0 |     0 |     0 |     0 |     0 |  218 | 100%             |
| D04     |     0 |     0 |     0 |    37 |     0 |     4 |     0 |     0 |     0 |     0 |   37 | 100%             |
| D05     |     0 |     0 |     0 |     0 |    27 |     4 |     0 |     0 |     0 |     0 |   27 | 100%             |
| D06     |     0 |     2 |     0 |     0 |     0 |    79 |     0 |     0 |     0 |     0 |   79 | 100%             |
| D07     |     0 |     0 |     7 |     0 |     0 |     3 |    75 |     0 |     3 |     2 |   75 | 100%             |
| D08     |     0 |     0 |     6 |     0 |     0 |     1 |     0 |    70 |     2 |     0 |   70 | 100%             |
| D09     |     0 |     8 |    24 |     2 |     1 |    10 |     5 |     6 |   239 |     0 |  239 | 100%             |
| D10     |     0 |     2 |     0 |     0 |     1 |     0 |     0 |     0 |    16 |    47 |   47 | 100%             |
| D99     |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |   61 |                  |
| PAID    |     0 |     1 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 | 2731 |                  |

- **1038 of 1099 denials (94.4%) have their own rule flag firing.** Excluding D99, it's 100.0% (1038/1038).
- **Paid claims with any flag: 1 of 2731.** The rules almost never flag a claim the payer paid. The exception is C012372, flagged D02: an earlier unsubmitted claim on the same authorization passes every rule, so we count its units, yet the payer still paid this claim. That earlier claim was most likely denied for a reason the data doesn't show (as with D99).
- **D99 is the only unexplained code:** 61 claims, 61 with no flag at all. Remarks are only 'Denied - contact payer' / 'Under review - see payer correspondence'.
  D99 rate is flat at ~1.6% across payer / service / month (range 0.9%–2.0%), and EVV status, days to submit and units show no pattern. It looks like random manual review: **irreducible noise** that no model can predict from these columns.

![fig08_d99_noise](figures/fig08_d99_noise.png)

**Figure 8. D99 looks random: no payer, service, month, agency, filing lag or claim size predicts it.** No group stands out (every test gives p > 0.4), so these denials cannot be predicted from the columns we have. The dashed line marks the overall rate of about 1.6%.


See Figure 7C.

### 3b. Effect of treating the two claim files as one timeline

| code   | timeline                                            | recall (own code)   |   flags on PAID |
|:-------|:----------------------------------------------------|:--------------------|----------------:|
| D02    | history alone                                       | 53/65               |               0 |
| D02    | both files, one pass (all unsubmitted assumed paid) | 65/65               |               3 |
| D02    | both files, repeated passes (3)                     | 65/65               |               1 |
| D05    | history alone                                       | 27/27               |               0 |
| D05    | both files, one pass (all unsubmitted assumed paid) | 27/27               |               0 |
| D05    | both files, repeated passes (3)                     | 27/27               |               0 |
| D06    | history alone                                       | 79/79               |               0 |
| D06    | both files, one pass (all unsubmitted assumed paid) | 79/79               |               0 |
| D06    | both files, repeated passes (3)                     | 79/79               |               0 |

- 99% of 'unsubmitted' claims have a submitted_date before the last historical submission, and 96% share an authorization with history. Authorization balances and daily totals and duplicate checks must run over **both files merged in submitted_date order**.
- Unsubmitted claims have no outcome yet, so the first pass assumes they are all paid. That overcounts units: a claim the rules expect to be denied uses none. The repeated passes predict each unsubmitted claim, let only predicted-paid claims use units, and repeat until the predictions stop changing (3 passes). That removes 2 of the paid claims wrongly flagged D02.
- **Same-day ties.** Claims submitted on the same day are processed in claim-ID order. 125 same-day groups share an authorization (251 claims); none share a PY02 member-day. Reversing the claim-ID order changes 0 D02/D06 flags or predictions, so the results do not depend on how ties are broken.

## 4. Precedence order (claims breaking several rules)

![fig09_precedence](figures/fig09_precedence.png)

**Figure 9. When two rules break at once, the payer picks one code, and the choice depends on the payer.** Panel A shows which rules tend to fire together, and B shows which code the payer reported in each case. Panel C shows that for claims breaking both an authorization rule and the EVV-units rule, PY01 and PY02 report the EVV code, while PY03 reports the authorization code. Counts are small, 2 to 6 per bar.

142 denied claims fire 2+ flags. For each pair of flags that co-fire, which code did the payer report?

| A   | B   |   A reported |   B reported | winner   |
|:----|:----|-------------:|-------------:|:---------|
| D01 | D02 |            3 |            0 | D01      |
| D01 | D03 |           13 |            0 | D01      |
| D01 | D04 |            2 |            0 | D01      |
| D01 | D06 |            5 |            0 | D01      |
| D01 | D07 |            4 |            0 | D01      |
| D01 | D08 |            4 |            0 | D01      |
| D01 | D10 |            3 |            0 | D01      |
| D02 | D03 |           11 |            0 | D02      |
| D02 | D06 |            0 |            2 | D06      |
| D02 | D09 |            0 |            8 | D09      |
| D02 | D10 |            0 |            2 | D10      |
| D03 | D05 |            1 |            0 | D03      |
| D03 | D07 |            0 |            7 | D07      |
| D03 | D08 |            0 |            6 | D08      |
| D03 | D09 |            0 |           24 | D09      |
| D04 | D06 |            4 |            0 | D04      |
| D04 | D09 |            0 |            2 | D09      |
| D05 | D06 |            4 |            0 | D05      |
| D05 | D09 |            0 |            1 | D09      |
| D05 | D10 |            0 |            1 | D10      |
| D06 | D07 |            0 |            3 | D07      |
| D06 | D08 |            0 |            1 | D08      |
| D06 | D09 |            0 |           10 | D09      |
| D07 | D09 |            3 |            5 | D09      |
| D07 | D10 |            2 |            0 | D07      |
| D08 | D09 |            2 |            6 | D09      |
| D09 | D10 |            0 |           16 | D10      |

- Pairs with mixed winners: 2. D07 vs D09 (3:5); D08 vs D09 (2:6)
- A single global order is **cyclic** (D02 → D03 → D05 → D06 → D02), because some pairs flip by payer:

| pair       | payer   | reported            |
|:-----------|:--------|:--------------------|
| D07 vs D09 | PY01    | D09×3               |
| D07 vs D09 | PY02    | D09×2               |
| D07 vs D09 | PY03    | D07×3               |
| D08 vs D09 | PY01    | D09×6               |
| D08 vs D09 | PY03    | D08×2               |
| D03 vs D09 | PY01    | D09×20              |
| D03 vs D09 | PY03    | D09×4, D07×1        |
| D02 vs D03 | PY01    | D02×7, D09×1        |
| D02 vs D03 | PY03    | D02×4, D09×1, D01×1 |
| D09 vs D10 | PY03    | D10×16, D07×1       |

- **Priority order per payer** (codes ranked by head-to-head wins, then adjusted to match the most claims on that payer's multi-flag denials; codes a payer never applies are listed but can't fire):

  - **PY01:** D09 → D01 → D02 → D04 → D06 → D07 → D10 → D08 → D03 → D05  (60/60 multi-flag denials reproduced)
  - **PY02:** D09 → D01 → D05 → D03 → D04 → D08 → D10 → D07 → D06 → D02  (38/38 multi-flag denials reproduced)
  - **PY03:** D01 → D07 → D10 → D08 → D04 → D06 → D05 → D09 → D02 → D03  (44/44 multi-flag denials reproduced)

- Applying each payer's priority order to all history: **exact-code accuracy 98.4%** overall, 99.97% excluding D99. Paid/denied accuracy 98.4%.
- **Newest-20% test** (priority orders learned on the oldest 80% by submitted_date, scored on the newest 20%, n=763, submitted after 2026-10-13): exact-code accuracy 99.0%, 99.87% excluding D99. Caveat: some per-payer orderings rest on 2–6 examples (e.g. PY03 D07 vs D09), so treat them as hypotheses to confirm with the payer.

| actual   |   D01 |   D02 |   D03 |   D04 |   D05 |   D06 |   D07 |   D08 |   D09 |   D10 |   PAID |
|:---------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|-------:|
| D01      |   181 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |      0 |
| D02      |     0 |    65 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |      0 |
| D03      |     0 |     0 |   218 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |      0 |
| D04      |     0 |     0 |     0 |    37 |     0 |     0 |     0 |     0 |     0 |     0 |      0 |
| D05      |     0 |     0 |     0 |     0 |    27 |     0 |     0 |     0 |     0 |     0 |      0 |
| D06      |     0 |     0 |     0 |     0 |     0 |    79 |     0 |     0 |     0 |     0 |      0 |
| D07      |     0 |     0 |     0 |     0 |     0 |     0 |    75 |     0 |     0 |     0 |      0 |
| D08      |     0 |     0 |     0 |     0 |     0 |     0 |     0 |    70 |     0 |     0 |      0 |
| D09      |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |   239 |     0 |      0 |
| D10      |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |    47 |      0 |
| D99      |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     61 |
| PAID     |     0 |     1 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |   2730 |

![fig10_rule_engine_evaluation](figures/fig10_rule_engine_evaluation.png)

**Figure 10. The rules reproduce the payer's exact code on 98% of history.** Panel A is the full comparison of predicted against actual codes. Panel B shows recall and precision per code, and D99 is never predicted. Panel C shows that the rules fit the newest 20% of claims almost as well as the older ones, so they are not overfitted. Nearly all the remaining misses are D99. The y-axis starts at 90%.

- Common to all payers: no EVV (D01) is checked early and units > EVV (D09) beats timely filing (D03). PY03 checks authorization (D07/D08) and its contract rule (D10) before EVV units; PY01/PY02 check EVV units before authorization.
- Apart from D99, the rules miss 1 claim: C012372 (actual PAID, predicted D02), explained in section 3a.

## 5. Train vs unsubmitted distribution shift

|                                       | history                 | unsubmitted file        |
|:--------------------------------------|:------------------------|:------------------------|
| date_of_service                       | 2026-06-01 → 2026-10-20 | 2026-08-06 → 2026-11-10 |
| submitted_date                        | 2026-06-02 → 2027-01-31 | 2026-08-24 → 2027-02-17 |
| frequency_code = 7 (corrected claims) | 0                       | 14                      |
| has modifier                          | 21.7%                   | 19.8%                   |

| payer   |   history % |   unsubmitted file % |
|:--------|------------:|---------------------:|
| PY01    |        36.8 |                 34.8 |
| PY02    |        36.2 |                 36.4 |
| PY03    |        27   |                 28.8 |

| service_code   |   history % |   unsubmitted file % |
|:---------------|------------:|---------------------:|
| T1005          |        34.4 |                 35.9 |
| T1019          |        33.6 |                 31.5 |
| S5125          |        32   |                 32.6 |

Claims by service month:

| date_of_service   |   history |   unsubmitted file |
|:------------------|----------:|-------------------:|
| 2026-06           |       788 |                  0 |
| 2026-07           |       824 |                  0 |
| 2026-08           |       887 |                  7 |
| 2026-09           |       801 |                234 |
| 2026-10           |       530 |                233 |
| 2026-11           |         0 |                 72 |

| file             | PY01 under 45-day bulletin   |   PY02 weekend T1019 (U3 rule) | PY03 under amendment 3   |
|:-----------------|:-----------------------------|-------------------------------:|:-------------------------|
| history          | 21.4%                        |                             41 | 21.9%                    |
| unsubmitted file | 34.8%                        |                             16 | 28.8%                    |

![fig11_distribution_shift](figures/fig11_distribution_shift.png)

**Figure 11. The unsubmitted claims look like history, except for the rules that changed.** Timing and payer and service mix match history (panels A to C and E). The difference is in the rules: more of the new claims fall under the 45-day bulletin, PY03's amendment and the corrected-claim code, which history never contains (panel D). The rule engine also flags duplicates (D05) on about 5% of the new claims, against 0.7% of history, which is worth checking (panel F).

- New categories in unsubmitted file: payers none, service codes none, agencies none, patients 0 unseen.
- **Corrected claims (frequency 7) appear only in unsubmitted file (14); history has zero.** The model has never seen one; the rule (not a duplicate; process in its own right) comes only from billing_basics.md.
  All 14 reference an original in history; originals' codes: D07×7, D10×4, D04×3.
- unsubmitted file service date runs to 2026-11-10; submissions run to 2027-02-17, past every auth end date (2026-11-30) – which matters only for service date, not submission.

Rule-engine prediction for the unsubmitted claims (3 repeated passes; claims predicted denied use no units):

|        |   PAID |   D01 |   D05 |   D03 |   D09 |   D06 |   D10 |   D02 |   D07 |   D08 |   D04 |
|:-------|-------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| claims |    377 |    28 |    28 |    25 |    24 |    18 |    17 |    13 |     9 |     5 |     2 |

Predicted denial rate 31.0% vs 28.7% in history (history excluding D99: 27.1%).

## 6. What this means for the architecture

1. **Rules first, machine learning second.** The manual rules + one data-mined contract rule reproduce the payer's exact code on 98.4% of history and 99.97% once D99 is excluded. Every non-D99 code is deterministic. A 90/10 rules-versus-machine-learning split is if anything generous to ML.
2. **No oversampling and no two-stage machine-learning model for the codes.** Classes aren't rare (min 27) and they're fully explained by rules, so oversampling would only teach a model to imitate the rule engine badly. If machine learning is used, use it for (a) a D99 / 'manual review risk' score, which these columns can't predict today (flat ~1.6%), so report it as a base rate, and (b) a residual monitor that alerts when the rule engine starts disagreeing with payer outcomes (new rule drift, like amendment 3).
3. **Waterfall order is empirical and payer-specific** (section 4): store one ordered list per payer next to its compiled rules, not one global hierarchy.
4. **The rule engine must track running totals on one merged timeline** (history + unsubmitted file sorted by submitted_date) for D02, D05 and D06. Scoring the unsubmitted claims on their own misses the units already used by claims submitted in between. Unsubmitted claims the engine predicts as denied must not use up authorization or daily units, so scoring repeats until predictions stop changing (3 passes here; `timeline.score_timeline`).
5. **The rule compiler needs a 'learned rules' channel** next to the .md parser: PY03 amendment 3 lives only in remarks (manual 9.5 just says contract terms may apply). Mining denial remarks for unexplained clusters is how future undocumented payer rules will be caught, with a human approving each one before it goes live.
6. **Cleaning is required, and small:** 9 payer aliases → 3 IDs, strip/upper codes and modifiers, two explicit date formats, drop 32 export-duplicate rows, relabel 12 D99 → D10 using remarks. Never feed `remark`, `status`, `paid_amount` into features.
7. **Validation:** temporal split by submitted_date is still right for any learned component, but for the rule engine the main test is 'exact code on all history', with per-code precision and recall and a confusion matrix like the one in section 4. Corrected (frequency 7) claims need hand-written tests since history has none.
