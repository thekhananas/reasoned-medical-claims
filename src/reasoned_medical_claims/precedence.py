"""Empirical per-payer precedence (waterfall) for rule flags.

When a claim breaks several rules the payer reports one code. The order is
learned from historical multi-flag denials (see reports/eda_report.md, §4).
"""

from __future__ import annotations

import itertools

import pandas as pd

CODES = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"]
FLAGS = [f"flag_{c}" for c in CODES]
PAYERS = ["PY01", "PY02", "PY03"]


def waterfall(row, order) -> str:
    for c in order:
        if row[f"flag_{c}"]:
            return c
    return "PAID"


def order_hits(df: pd.DataFrame, order) -> int:
    return int((df.apply(waterfall, axis=1, order=order) == df.label).sum())


def derive_order(df: pd.DataFrame):
    """Net pairwise wins (Copeland), then hill-climb over moves to maximise
    exact-code matches on the multi-flag denials in `df`.
    Returns (order, hits, n_multi_flag_denials)."""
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
