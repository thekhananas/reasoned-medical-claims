"""Step 3: when a claim breaks several rules, decide which single code the payer reports.

Upstream: rule flags from rule_features.py, and the codes payers really reported in history.
Downstream: timeline.py learns and applies the orders; fix_engine.py reuses them.
Key invariant: the order is learned per payer. One shared order cannot exist:
PY01 and PY02 report units-over-EVV (D09) before an authorization problem, and
PY03 does the reverse (reports/eda_report.md, section 4). Some pairs rest on
only 2 to 6 historical claims, so treat the order as well supported, not certain.
"""

from __future__ import annotations

import itertools

import pandas as pd

CODES = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"]
FLAGS = [f"flag_{c}" for c in CODES]
PAYERS = ["PY01", "PY02", "PY03"]


def waterfall(row, order) -> str:
    """The first broken rule in the payer's order is the code the payer reports."""
    for c in order:
        if row[f"flag_{c}"]:
            return c
    return "PAID"


def order_hits(df: pd.DataFrame, order) -> int:
    """How many claims in `df` this order labels with exactly the right code."""
    return int((df.apply(waterfall, axis=1, order=order) == df.label).sum())


def derive_order(df: pd.DataFrame):
    """Learn one payer's order from its claims that broke two or more rules.

    First rank each code by how often the payer reported it over another rule
    that also broke. Then try moving each code to every other position, and keep
    any move that labels more claims correctly, until no move helps.
    Codes that never broke together in history have no evidence either way, so
    their relative order is a guess; it only matters if they break together later.
    Returns (order, claims labelled correctly, claims used).
    """
    sub = df[(df[FLAGS].sum(axis=1) >= 2) & df.label.isin(CODES)]
    net = {c: 0 for c in CODES}
    for r in sub.itertuples():
        fired = [c for c in CODES if getattr(r, f"flag_{c}")]
        if r.label in fired:
            for c in fired:
                if c != r.label:
                    net[r.label] += 1
                    net[c] -= 1
    order = sorted(CODES, key=lambda c: -net[c])
    best = order_hits(sub, order)
    improved = True
    while improved:
        improved = False
        for i, j in itertools.permutations(range(len(order)), 2):
            cand = order.copy()
            cand.insert(j, cand.pop(i))
            sc = order_hits(sub, cand)
            if sc > best:
                order, best, improved = cand, sc, True
    return order, best, len(sub)


def derive_orders(df: pd.DataFrame) -> dict[str, list[str]]:
    return {p: derive_order(df[df.payer == p])[0] for p in PAYERS}


def predict(df: pd.DataFrame, orders: dict[str, list[str]]) -> pd.Series:
    return pd.Series([waterfall(r, orders[r.payer]) for _, r in df.iterrows()], index=df.index)
