# Agency worklist: unsubmitted claims

546 unsubmitted claims scored; 169 are expected to be denied as they stand, and 1 clean claim would be denied if other fixes go ahead. Each one is listed in `agency_worklist.csv`, sorted by the money a fix would recover.

| Tier | What it means | Claims | Billed | Recoverable |
|---|---|---:|---:|---:|
| CLEAN | Expected to be paid as is | 377 | $36,277.50 | $0.00 |
| AUTO_FIX | Safe edit, no money lost | 11 | $948.80 | $948.80 |
| APPROVAL_REQUIRED | Edit that bills less, or a choice to make | 69 | $7,711.50 | $6,227.40 |
| WORKFLOW_HOLD | Needs an EVV fix or a new authorization first | 30 | $3,237.00 | $0.00 |
| HARD_STOP | Cannot be billed as is | 59 | $5,890.00 | $0.00 |
| Total | Gross recoverable | 546 | $54,064.80 | $7,176.20 |
| Batch collision loss (C019010) | Clean claim denied once another claim is fixed | 1 | | −$32.40 |
| **Net recoverable** | | | | **$7,143.80** |

Gross recoverable $7,176.20 = $948.80 (AUTO_FIX) + $6,227.40 (APPROVAL_REQUIRED). Net recoverable subtracts the clean claims that other fixes would push into denial, assuming the biller takes no further action.

**Recoverable** counts only claims whose edits pass all ten rules on their own and still pass when every edit is applied together.

**Batch check:** 2 claims are pushed into D02 or D06 when all fixes are applied together.
Fixing the claims in the last column uses up units these claims need. The fixes that cause this need approval, and the affected claims are excluded from recoverable money.

| Claim | Payer | Tier | Before | After all fixes | Units taken by |
|---|---|---|---|---|---|
| C019010 | PY02 | CLEAN | PAID | D02 | C019627 (30u) |
| C021224 | PY02 | APPROVAL_REQUIRED | D07 | D02 | C021287 (11u) |

## By predicted denial code

| predicted_payer_code   |   APPROVAL_REQUIRED |   AUTO_FIX |   HARD_STOP |   WORKFLOW_HOLD |
|:-----------------------|--------------------:|-----------:|------------:|----------------:|
| D01                    |                   0 |          0 |           0 |              28 |
| D02                    |                  10 |          0 |           2 |               1 |
| D03                    |                   0 |          0 |          25 |               0 |
| D04                    |                   0 |          2 |           0 |               0 |
| D05                    |                   2 |          0 |          26 |               0 |
| D06                    |                  18 |          0 |           0 |               0 |
| D07                    |                   2 |          6 |           1 |               0 |
| D08                    |                   2 |          3 |           0 |               0 |
| D09                    |                  22 |          0 |           2 |               0 |
| D10                    |                  13 |          0 |           3 |               1 |

