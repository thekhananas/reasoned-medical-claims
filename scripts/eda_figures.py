"""Publication-style figures for reports/eda_report.md.

Conventions (scientific-visualization skill): multi-panel figures with bold
panel letters and no editorial titles (the message lives in the caption);
axis labels in sentence case with units; n stated; proportions shown with
Wilson 95% confidence intervals; chi-square tests where the claim is "no
association"; Okabe-Ito colorblind-safe palette with hatching/markers as a
redundant channel; vector PDF + 300-dpi PNG.

Run after scripts/eda_checks.py (it reads data/processed/*):

    uv run python scripts/eda_checks.py && uv run python scripts/eda_figures.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency

from reasoned_medical_claims.cleaning import DATA_DIR, load_all
from reasoned_medical_claims.precedence import CODES, FLAGS, PAYERS, derive_orders, predict
from reasoned_medical_claims.rule_features import build_features

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for old in FIG.glob("0*_*.png"):  # previous (non-scientific) figure set
    old.unlink()

# --------------------------------------------------------------------- style
plt.rcParams.update({
    "figure.dpi": 100, "figure.facecolor": "white", "figure.constrained_layout.use": True,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "normal",
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.axisbelow": True,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 2,
    "legend.fontsize": 7, "legend.frameon": False, "hatch.linewidth": 0.5,
    "image.cmap": "viridis", "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})
# Okabe-Ito
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", black="#000000")
GREY = "#B0B0B0"
C_PAID, C_FOCAL, C_OTHER = OI["blue"], OI["vermillion"], GREY
C_HIST, C_TC = OI["blue"], OI["orange"]
C_PAYER = {"PY01": OI["purple"], "PY02": OI["green"], "PY03": OI["orange"]}
M_PAYER = {"PY01": "o", "PY02": "s", "PY03": "^"}
H_PAYER = {"PY01": None, "PY02": "////", "PY03": "...."}
W2 = 7.2  # double-column width (in)


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z**2 / n
        c = (p + z**2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, np.minimum(c - h, p), np.maximum(c + h, p)


def rate(df, hit, by):
    g = df.assign(_h=np.asarray(hit).astype(int)).groupby(by, observed=True)["_h"].agg(["sum", "count"])
    g.columns = ["k", "n"]
    g["p"], g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


def errbar(ax, x, g, color, marker="o", label=None, mfc=None, **kw):
    ax.errorbar(x, g.p * 100, yerr=[(g.p - g.lo) * 100, (g.hi - g.p) * 100], fmt=marker, color=color,
                mfc=mfc or color, mec=color if mfc else "white", mew=0.6, ms=4.5, elinewidth=0.8,
                label=label, **kw)


def plabel(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-24, 7),
                textcoords="offset points", fontsize=10, fontweight="bold", ha="left", va="bottom")


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def heat(ax, M, rows, cols, annot=None, vmax=None, cbar_label="", fmt="{:d}"):
    M = np.asarray(M, float)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("white")
    top = vmax or max(M.max(), 1)
    im = ax.imshow(np.ma.masked_where(M == 0, M), cmap=cm, vmin=0, vmax=top, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=90)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="#E5E5E5", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    annot = M.astype(int) if annot is None else np.asarray(annot)
    for i, j in itertools.product(range(M.shape[0]), range(M.shape[1])):
        if M[i, j]:
            txt = fmt.format(int(annot[i, j]))
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.8 if len(txt) < 4 else 4.4,
                    color="white" if M[i, j] / top < 0.6 else "black")
    cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02, aspect=25)
    cb.set_label(cbar_label, fontsize=7)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6, width=0.5)


def bar_ci(ax, x, k, n, **kw):
    p, lo, hi = wilson(k, n)
    p, lo, hi = np.atleast_1d(p), np.atleast_1d(lo), np.atleast_1d(hi)
    ax.bar(x, p * 100, edgecolor="black", lw=0.4, yerr=[(p - lo) * 100, (hi - p) * 100],
           error_kw=dict(elinewidth=0.7, capsize=1.5), **kw)
    return p, lo, hi


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


# ---------------------------------------------------------------------- data
H = pd.read_csv(PROC / "claims_history_features.csv", parse_dates=["date_of_service", "submitted_date"])
T = pd.read_csv(PROC / "claims_to_check_features.csv", parse_dates=["date_of_service", "submitted_date"])
for df in (H, T):
    df[FLAGS] = df[FLAGS].astype(bool)
    df["n_flags"] = df[FLAGS].sum(axis=1)
d = load_all()
A_, E_ = d["auth"], d["evv"]
raw_h = pd.read_csv(DATA_DIR / "claims_history.csv", dtype=str, keep_default_na=False)
raw_t = pd.read_csv(DATA_DIR / "claims_to_check.csv", dtype=str, keep_default_na=False)
H["denied"] = H.label != "PAID"
H["is99"] = H.label == "D99"
DEN = H[H.denied]
ALL_CODES = CODES + ["D99"]
N_H, N_T = len(H), len(T)

# ======================================================================= Fig 1
fig = plt.figure(figsize=(W2, 5.2))
gs = fig.add_gridspec(2, 3, width_ratios=[0.55, 1.35, 1.6])
ax = fig.add_subplot(gs[0, 0])
vals = [int((~H.denied).sum()), int(H.denied.sum())]
ax.bar([0, 1], vals, color=[C_PAID, C_FOCAL], hatch=[None, "////"], width=0.6, edgecolor="black", lw=0.5)
for x, v in enumerate(vals):
    ax.text(x, v + 40, f"{v:,}\n({v / N_H:.1%})", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks([0, 1], ["Paid", "Denied"])
ax.set_ylabel("Claims (n)")
ax.set_ylim(0, max(vals) * 1.28)
ax.set_xlim(-0.6, 1.6)
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
canon = DEN.label.value_counts().reindex(ALL_CODES, fill_value=0).sort_values()
rawc = DEN.denial_code_raw.value_counts().reindex(canon.index, fill_value=0)
y = np.arange(len(canon))
ax.barh(y, canon.values, height=0.65, color=[C_OTHER if c == "D99" else C_FOCAL for c in canon.index],
        hatch=["...." if c == "D99" else None for c in canon.index], edgecolor="black", lw=0.4)
diff = [c for c in canon.index if canon[c] != rawc[c]]
ax.barh([list(canon.index).index(c) for c in diff], rawc[diff].values, height=0.65, fill=False,
        edgecolor="black", linestyle="--", lw=0.8)
for yi, c in zip(y, canon.index):
    ax.text(max(canon[c], rawc[c]) + 4, yi, f"{canon[c]}", va="center", fontsize=6.5)
ax.set_yticks(y, canon.index)
ax.set_xlabel("Denied claims (n)")
ax.axvline(50, color="black", linestyle=":", lw=0.7)
ax.text(52, -0.75, "n = 50", fontsize=6, va="center")
ax.set_ylim(-1.1, len(canon) - 0.4)
ax.legend(handles=[Patch(facecolor=C_FOCAL, edgecolor="black", lw=0.4, label="Rule-explained code"),
                   Patch(facecolor=C_OTHER, hatch="....", edgecolor="black", lw=0.4, label="D99 (no rule)"),
                   Patch(fill=False, edgecolor="black", ls="--", label="Raw export count")],
          loc="lower right", fontsize=6.5)
ax.set_xlim(0, canon.max() * 1.15)
plabel(ax, "B")

ax = fig.add_subplot(gs[0, 2])
pc = pd.crosstab(DEN.payer, DEN.label).reindex(index=PAYERS, columns=ALL_CODES, fill_value=0)
heat(ax, pc.values, PAYERS, ALL_CODES, cbar_label="Denied claims (n)")
ax.set_xlabel("Denial code")
ax.set_ylabel("Payer")
plabel(ax, "C")

ax = fig.add_subplot(gs[1, :])
months = pd.period_range("2026-06", "2026-10", freq="M")
for k, p in enumerate(PAYERS):
    sub = H[H.payer == p]
    g = rate(sub, sub.denied, sub.date_of_service.dt.to_period("M")).reindex(months)
    errbar(ax, np.arange(len(months)) + (k - 1) * 0.1, g, C_PAYER[p], M_PAYER[p],
           label=f"{p} (n = {len(sub):,})", ls="-", lw=0.8)
g = rate(H, H.denied, H.date_of_service.dt.to_period("M")).reindex(months)
ax.plot(np.arange(len(months)), g.p * 100, color="black", lw=0.8, ls="--", label=f"All payers (n = {N_H:,})")
ax.set_xticks(range(len(months)), [m.strftime("%b %Y") for m in months])
ax.set_xlabel("Month of service")
ax.set_ylabel("Denial rate (%, 95% CI)")
ax.set_ylim(0, 48)
ax.legend(ncol=4, loc="upper left")
plabel(ax, "D")
save(fig, "fig01_outcomes")

# ======================================================================= Fig 2
fig = plt.figure(figsize=(W2, 5.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])


def issues(df):
    m = df.modifier[df.modifier != ""]
    return pd.Series({
        "Month-first date of service": df.date_of_service.str.contains("/").sum(),
        "Month-first submitted date": df.submitted_date.str.contains("/").sum(),
        "Payer name instead of ID": (~df.payer.isin(PAYERS)).sum(),
        "Trailing space, service code": (df.service_code != df.service_code.str.strip()).sum(),
        "Modifier space or lowercase": ((m != m.str.strip()) | (m != m.str.upper())).sum(),
        "Blank auth_id": (df.auth_id == "").sum(),
        "Exact duplicate row": df.duplicated().sum(),
    })


cnt = pd.DataFrame({"History": issues(raw_h), "To check": issues(raw_t)})
ax = fig.add_subplot(gs[0, 0])
y = np.arange(len(cnt))[::-1]
for k, (col, nn, c, h) in enumerate([("History", len(raw_h), C_HIST, None), ("To check", len(raw_t), C_TC, "////")]):
    yy = y + (0.2 - 0.4 * k)
    ax.barh(yy, cnt[col] / nn * 100, height=0.38, color=c, hatch=h, edgecolor="black", lw=0.4,
            label=f"{col} (n = {nn:,})")
    for yi, v in zip(yy, cnt[col]):
        ax.text(v / nn * 100 + 0.3, yi, f"{v}", va="center", fontsize=5.8)
ax.set_yticks(y, cnt.index)
ax.set_xlabel("Rows affected (%; label = n)")
ax.legend(loc="lower right")
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
alias = {"PY01": "PY01", "NORTHWIND HP": "PY01", "Northwind Health Plan": "PY01", "PY02": "PY02",
         "Harbor Medicaid": "PY02", "Harbor Medicaid Plan": "PY02", "PY03": "PY03", "SUMMIT CARE": "PY03",
         "Summit Care Partners": "PY03"}
vc = pd.concat([raw_h.payer, raw_t.payer]).value_counts()
order = sorted(vc.index, key=lambda s: (alias[s], s not in PAYERS, -vc[s]))[::-1]
ax.barh(range(len(order)), [vc[s] for s in order], color=[C_PAYER[alias[s]] for s in order],
        hatch=[None if s in PAYERS else "////" for s in order], edgecolor="black", lw=0.4, height=0.65)
ax.set_yticks(range(len(order)), [f"'{s}'" for s in order], fontsize=6.5)
ax.set_xlabel("Claims, both files (n)")
ax.legend(handles=[Patch(facecolor=C_PAYER[p], edgecolor="black", lw=0.4, label=f"→ {p}") for p in PAYERS]
          + [Patch(facecolor="white", hatch="////", edgecolor="black", lw=0.4, label="Name variant")],
          loc="lower right", fontsize=6.5)
ax.set_xlim(0, vc.max() * 1.6)
plabel(ax, "B")

ax = fig.add_subplot(gs[1, :])
evv_any = set(zip(E_.patient_id, E_.service_code, E_.visit_date.dt.strftime("%Y-%m-%d")))
ev = E_[E_.verification_status == "verified"]
evv_ver = set(zip(ev.patient_id, ev.service_code, ev.visit_date.dt.strftime("%Y-%m-%d")))
rows = []
for name, rdf, cdf, feats in [("History", raw_h, d["history"], H), ("To check", raw_t, d["to_check"], T)]:
    rk = list(zip(rdf.patient_id, rdf.service_code, rdf.date_of_service))
    ck = list(zip(cdf.patient_id, cdf.service_code, cdf.date_of_service.dt.strftime("%Y-%m-%d")))
    rows += [
        (name, "auth_id found in authorizations", rdf.auth_id.isin(A_.auth_id).sum(), len(rdf), cdf.auth_id.isin(A_.auth_id).sum(), len(cdf)),
        (name, "Authorization valid for patient, payer, service and date", np.nan, np.nan, int((feats.auth_found & ~feats.flag_D08).sum()), len(feats)),
        (name, "Any EVV visit, same patient, service and date", sum(k in evv_any for k in rk), len(rdf), sum(k in evv_any for k in ck), len(cdf)),
        (name, "Verified EVV visit, same patient, service and date", sum(k in evv_ver for k in rk), len(rdf), sum(k in evv_ver for k in ck), len(cdf)),
    ]
jr = pd.DataFrame(rows, columns=["file", "join", "k_raw", "n_raw", "k_clean", "n_clean"])
yl = []
for i, r in jr.iterrows():
    yy = len(jr) - 1 - i
    yl.append(f"{r.join} ({r.file.lower()})")
    pc_, lc, hc = wilson(r.k_clean, r.n_clean)
    if not np.isnan(r.k_raw):
        pr, lr, hr = wilson(r.k_raw, r.n_raw)
        if abs(pc_ - pr) > 0.004:
            ax.annotate("", xy=(pc_ * 100, yy), xytext=(pr * 100, yy),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.6, shrinkA=4, shrinkB=4))
        ax.errorbar(pr * 100, yy, xerr=[[(pr - lr) * 100], [(hr - pr) * 100]], fmt="o", mfc="white",
                    mec="black", color="black", ms=5, elinewidth=0.8)
    ax.errorbar(pc_ * 100, yy, xerr=[[(pc_ - lc) * 100], [(hc - pc_) * 100]], fmt="o",
                color=C_HIST if r.file == "History" else C_TC, mec="black", mew=0.5, ms=5, elinewidth=0.8)
ax.set_yticks(range(len(jr))[::-1], yl)
ax.axhline(3.5, color="#CCCCCC", lw=0.5)
ax.set_xlabel("Claims matched (%, 95% CI)")
ax.set_xlim(72, 100.5)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="Raw strings"),
                   Line2D([], [], marker="o", ls="", color=C_HIST, mec="black", label="Cleaned (history)"),
                   Line2D([], [], marker="o", ls="", color=C_TC, mec="black", label="Cleaned (to check)")],
          loc="upper left")
plabel(ax, "C")
save(fig, "fig02_data_quality")

# ======================================================================= Fig 3
fig = plt.figure(figsize=(W2, 4.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0, 0])
labs = ALL_CODES + ["PAID"]
cntm = H.groupby("label")[FLAGS].sum().reindex(labs).fillna(0).astype(int)
nrow = H.label.value_counts().reindex(labs)
heat(ax, cntm.values / nrow.values[:, None] * 100, [f"{l} ({n:,})" for l, n in zip(labs, nrow)], CODES,
     annot=cntm.values, vmax=100, cbar_label="Claims with flag firing (% of row)")
for i in range(len(CODES)):
    ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=OI["vermillion"], lw=1.2))
ax.set_xlabel("Rule, as written in the payer manual")
ax.set_ylabel("Payer-reported outcome (n)")
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
y = np.arange(len(CODES))[::-1]
mets = [("Rule catches the code (recall)", lambda c: (H.label == c, H[f"flag_{c}"]), C_PAID, "o", None),
        ("Denied when the rule fires", lambda c: (H[f"flag_{c}"], H.denied), C_FOCAL, "s", None),
        ("Code reported when the rule fires", lambda c: (H[f"flag_{c}"], H.label == c), "black", "^", "white")]
for k, (name, fn, c, m, mf) in enumerate(mets):
    ks, ns = zip(*[(int((cond & hit).sum()), int(cond.sum())) for cond, hit in (fn(code) for code in CODES)])
    p, lo, hi = wilson(ks, ns)
    ax.errorbar(p * 100, y + (k - 1) * 0.24, xerr=[(p - lo) * 100, (hi - p) * 100], fmt=m, color=c,
                mfc=mf or c, mec=c, ms=4, elinewidth=0.8, label=name)
ax.set_yticks(y, CODES)
ax.set_xlabel("Proportion (%, 95% CI)")
ax.set_xlim(None, 102)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=1)
plabel(ax, "B")
save(fig, "fig03_rule_coverage")

# ======================================================================= Fig 4
fig = plt.figure(figsize=(W2, 4.8))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
regimes = [
    ("PY01, service before 1 Aug (30-day limit)", (H.payer == "PY01") & (H.date_of_service < "2026-08-01"), 30),
    ("PY01, service from 1 Aug (45-day limit)", (H.payer == "PY01") & (H.date_of_service >= "2026-08-01"), 45),
    ("PY02 (no limit)", H.payer == "PY02", None),
    ("PY03 (60 d)", H.payer == "PY03", 60),
]
bins = np.arange(0.5, H.days_to_submit.max() + 4, 3)
grp_style = [("PAID", C_PAID, None, "Paid"), ("D03", C_FOCAL, "////", "Denied, D03"),
             ("other", C_OTHER, "....", "Denied, other code")]
for k, (name, mask, lim) in enumerate(regimes):
    ax = fig.add_subplot(gs[k // 2, k % 2])
    dd = H[mask]
    sel = [dd.label == "PAID", dd.label == "D03", ~dd.label.isin(["PAID", "D03"])]
    _, _, patches = ax.hist([dd.days_to_submit[s] for s in sel], bins=bins, stacked=True,
                            color=[c for _, c, _, _ in grp_style], edgecolor="black", linewidth=0.25)
    for (_, _, h, _), pset in zip(grp_style, patches):
        for pt in pset:
            pt.set_hatch(h)
    if lim:
        ax.axvline(lim + 0.5, color="black", ls="--", lw=0.8)
    ax.set_title(f"{name}, n = {len(dd):,}", loc="right", fontsize=7)
    ax.set_xlim(0, 112)
    if k // 2 == 1:
        ax.set_xlabel("Filing lag (days)")
    if k % 2 == 0:
        ax.set_ylabel("Claims (n; 3-day bins)")
    plabel(ax, "ABCD"[k])
    if k == 0:
        ax.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="black", lw=0.3, label=l) for _, c, h, l in grp_style],
                  loc="upper right", fontsize=6.5)
ax = fig.add_subplot(gs[:, 2])
rel_bins = np.arange(-30, 67, 6)
for name, mask, lim, c, m, mf in [("PY01, 30 d", regimes[0][1], 30, C_PAYER["PY01"], "o", None),
                                  ("PY01, 45 d", regimes[1][1], 45, C_PAYER["PY01"], "D", "white"),
                                  ("PY03, 60 d", regimes[3][1], 60, C_PAYER["PY03"], "^", None)]:
    dd = H[mask]
    g = rate(dd, dd.denied, pd.cut(dd.days_to_submit - lim, rel_bins, right=True))
    g = g[g.n >= 5]
    errbar(ax, np.array([iv.mid for iv in g.index]), g, c, m, label=name, mfc=mf, ls="-", lw=0.7)
pp = H[H.payer == "PY02"]
ax.axvline(0, color="black", ls="--", lw=0.8)
ax.set_xlabel("Filing lag − payer limit (days; 6-day bins)")
ax.set_ylabel("P(denied, any code) (%, 95% CI)")
ax.set_ylim(-3, 103)
ax.legend(loc="lower right", bbox_to_anchor=(1, 0.14), title="Payer, limit", title_fontsize=7)
ax.text(0.97, 0.03, f"PY02: {(pp.label == 'D03').sum()}/{len(pp):,} denied D03\n(lag up to {pp.days_to_submit.max()} d)",
        transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5)
plabel(ax, "E")
save(fig, "fig04_timely_filing")

# ======================================================================= Fig 5
fig = plt.figure(figsize=(W2, 5.2))
gs = fig.add_gridspec(2, 2)
V = H[H.evv_min_verified.notna()].copy()
V["excess"] = V.units - V.evv_units_allowed
ax = fig.add_subplot(gs[0, 0])
for k, p in enumerate(PAYERS):
    sub = V[V.payer == p]
    g = rate(sub, sub.denied, sub.excess.clip(upper=6))
    g = g[g.n >= 3]
    errbar(ax, g.index.values + (k - 1) * 0.15, g, C_PAYER[p], M_PAYER[p], label=f"{p} (n = {len(sub):,})", ls="-", lw=0.7)
ax.axvline(0.5, color="black", ls="--", lw=0.8)
ax.set_xticks(range(0, 7), [str(i) for i in range(0, 6)] + ["≥6"])
ax.set_xlim(-0.5, 6.5)
ax.set_xlabel("Billed units − EVV-supported units (never < 0)")
ax.set_ylabel("P(denied, any code) (%, 95% CI)")
ax.set_ylim(-3, 103)
ax.legend(loc="lower right")
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
V["fl"] = (V.evv_min_verified // 15).astype(int)
V["rem"] = (V.evv_min_verified % 15).astype(int)
conds = [("Whole 15-min\nblocks only", V.units == V.fl),
         ("+1 unit,\nremainder ≥ 8 min", (V.units == V.fl + 1) & (V.rem >= 8)),
         ("+1 unit,\nremainder < 8 min", (V.units == V.fl + 1) & (V.rem < 8))]
for k, p in enumerate(PAYERS):
    for j, (_, cm_) in enumerate(conds):
        sub = V[cm_ & (V.payer == p)]
        if len(sub):
            _, _, hi = bar_ci(ax, [j + (k - 1) * 0.27], int(sub.denied.sum()), len(sub), width=0.25,
                              color=C_PAYER[p], hatch=H_PAYER[p], label=p if j == 0 else None)
            ax.text(j + (k - 1) * 0.27, hi[0] * 100 + 2, f"{len(sub)}", ha="center", fontsize=5.5)
ax.set_xticks(range(3), [c[0] for c in conds], fontsize=6.5)
ax.set_ylabel("P(denied, any code) (%, 95% CI)")
ax.set_ylim(0, 132)
ax.set_yticks(range(0, 101, 20))
ax.legend(loc="upper left", ncol=3)
plabel(ax, "B")

ax = fig.add_subplot(gs[1, 0])
st = pd.Series(np.select([H.evv_min_verified.notna(), H.evv_min_manual_edit_pending.notna(), H.evv_min_rejected.notna()],
                         ["V", "P", "R"], "N"), index=H.index)
cats = ["V", "P", "R", "N"]
g = rate(H, H.label == "D01", st).reindex(cats)
bar_ci(ax, range(4), g.k.values, g.n.values, color=[C_PAID, C_FOCAL, C_FOCAL, C_FOCAL],
       hatch=[None, "////", "////", "////"], width=0.6)
for i, (kk, nn) in enumerate(zip(g.k, g.n)):
    ax.text(i, g.hi.iloc[i] * 100 + 2, f"{kk}/{nn:,}", ha="center", fontsize=6)
ax.set_xticks(range(4), ["Verified\nvisit", "Manual edit\npending only", "Rejected\nonly", "No EVV\nrecord"])
ax.set_xlabel("EVV status for the same patient, service and service date")
ax.set_ylabel("P(denied D01) (%, 95% CI)")
ax.set_ylim(0, 115)
plabel(ax, "C")

ax = fig.add_subplot(gs[1, 1])
rng = np.random.default_rng(7)
for sel, c, z, nm, m in [(~V.label.isin(["PAID", "D09"]), C_OTHER, 1, "Denied, other code", "s"),
                         (V.label == "PAID", C_PAID, 2, "Paid", "o"), (V.label == "D09", C_FOCAL, 3, "Denied, D09", "^")]:
    ax.scatter(V.evv_units_allowed[sel] + rng.uniform(-.3, .3, sel.sum()), V.units[sel] + rng.uniform(-.3, .3, sel.sum()),
               s=5, color=c, alpha=0.75, lw=0, marker=m, label=f"{nm} (n = {sel.sum():,})", zorder=z)
mx = V[["units", "evv_units_allowed"]].max().max() + 2
ax.plot([0, mx], [0, mx], color="black", lw=0.7, ls="--")
ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.set_xlabel("EVV-supported units (payer rounding)")
ax.set_ylabel("Billed units")
ax.legend(loc="upper left", markerscale=1.8, handletextpad=0.2, fontsize=6.5)
plabel(ax, "D")
save(fig, "fig05_evv_rules")

# ======================================================================= Fig 6
fig = plt.figure(figsize=(W2, 2.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.15, 0.65])
ax = fig.add_subplot(gs[0, 0])
P3 = H[H.payer == "PY03"].copy()
P3["hourly"] = P3.units % 4 == 0
edges = pd.date_range("2026-06-01", "2026-11-01", freq="14D")
P3["bin"] = pd.cut(P3.date_of_service, edges, right=False)
for hourly, c, m, nm in [(False, C_FOCAL, "o", "Units not a multiple of 4"), (True, C_PAID, "s", "Units a multiple of 4")]:
    sub = P3[P3.hourly == hourly]
    g = rate(sub, sub.label == "D10", sub.bin)
    g = g[g.n > 0]
    errbar(ax, [iv.left + (iv.right - iv.left) / 2 for iv in g.index], g, c, m,
           label=f"{nm} (n = {len(sub):,})", ls="-", lw=0.7)
ax.axvline(pd.Timestamp("2026-07-01"), color="black", ls="--", lw=0.8)
ax.text(pd.Timestamp("2026-06-28"), 55, "1 Jul 2026", fontsize=6.5, rotation=90, va="bottom", ha="right")
ax.set_xlabel("Date of service, PY03 (14-day bins)")
ax.set_ylabel("P(denied D10) (%, 95% CI)")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_ylim(-3, 125)
ax.set_yticks(range(0, 101, 20))
ax.legend(loc="upper left", fontsize=6.5, ncol=1)
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
post = H[H.date_of_service >= "2026-07-01"]
for k, p in enumerate(PAYERS):
    sub = post[post.payer == p]
    g = rate(sub, sub.label == "D10", sub.units % 4).reindex(range(4))
    bar_ci(ax, np.arange(4) + (k - 1) * 0.27, g.k.values, g.n.values, width=0.25, color=C_PAYER[p],
           hatch=H_PAYER[p], label=p)
ax.set_xticks(range(4), ["0", "1", "2", "3"])
ax.set_xlabel("Billed units, remainder after dividing by 4 (service from 1 Jul 2026)")
ax.set_ylabel("P(denied D10) (%, 95% CI)")
ax.set_ylim(0, 112)
ax.legend(loc="upper left", ncol=3, fontsize=6.5)
plabel(ax, "B")

ax = fig.add_subplot(gs[0, 2])
am = H[H.remark.fillna("").str.contains("amendment 3", case=False)]
rc = am.denial_code_raw.value_counts().reindex(["D10", "D99"], fill_value=0)
ax.bar([0], [rc["D10"]], color=C_FOCAL, edgecolor="black", lw=0.4, width=0.55, label="Exported D10")
ax.bar([0], [rc["D99"]], bottom=[rc["D10"]], color=C_OTHER, hatch="....", edgecolor="black", lw=0.4, width=0.55,
       label="Exported D99")
ax.text(0, rc["D10"] / 2, f"{rc['D10']}", ha="center", va="center", color="white", fontsize=7)
ax.text(0, rc["D10"] + rc["D99"] / 2, f"{rc['D99']}", ha="center", va="center", fontsize=7,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.set_xticks([0], ["'Amendment 3'\nremark"])
ax.set_ylabel("Denied claims (n)")
ax.set_xlim(-0.6, 0.6)
ax.set_ylim(0, len(am) * 1.5)
ax.legend(loc="upper center", fontsize=6.5)
plabel(ax, "C")
save(fig, "fig06_contract_rule_d10")

# ======================================================================= Fig 7
fig = plt.figure(figsize=(W2, 5.2))
gs = fig.add_gridspec(2, 2)
ax = fig.add_subplot(gs[0, 0])
H["day_total"] = H.day_paid_units_before + H.units
dbins = [0, 24, 28, 32, 36, 40, 48, 200]
dlabels = ["≤24", "25–28", "29–32", "33–36", "37–40", "41–48", ">48"]
for k, p in enumerate(PAYERS):
    sub = H[H.payer == p]
    g = rate(sub, sub.denied, pd.cut(sub.day_total, dbins, labels=dlabels)).reindex(dlabels)
    errbar(ax, np.arange(len(dlabels)) + (k - 1) * 0.15, g, C_PAYER[p], M_PAYER[p], label=p, ls="-", lw=0.7)
ax.axvline(2.5, color="black", ls="--", lw=0.8)
ax.text(2.4, 50, "32-unit daily cap\n(PY02 manual)", fontsize=6.5, ha="right")
ax.set_xticks(range(len(dlabels)), dlabels)
ax.set_xlabel("Member's paid units that day incl. this claim")
ax.set_ylabel("P(denied, any code) (%, 95% CI)")
ax.set_ylim(-3, 103)
ax.legend(loc="upper left")
plabel(ax, "A")

ax = fig.add_subplot(gs[0, 1])
Aw = H[H.auth_remaining_before.notna() & ~H.flag_D08].copy()
Aw["margin"] = Aw.units - Aw.auth_remaining_before
mbins = [-1000, -40, -20, -10, -5, 0, 5, 10, 20, 1000]
mlabels = ["≤−40", "−39 to −20", "−19 to −10", "−9 to −5", "−4 to 0", "1 to 5", "6 to 10", "11 to 20", ">20"]
g = rate(Aw, Aw.denied, pd.cut(Aw.margin, mbins, labels=mlabels)).reindex(mlabels)
errbar(ax, np.arange(len(mlabels)), g, C_FOCAL, "o", ls="-", lw=0.7)
for i, nn in enumerate(g.n):
    ax.text(i, 88 if i < 5 else 10, f"n={int(nn)}", ha="center", fontsize=5.5, color="#444444", rotation=90)
ax.axvline(4.5, color="black", ls="--", lw=0.8)
ax.set_xticks(range(len(mlabels)), mlabels, rotation=35, ha="right")
ax.set_xlabel("Billed units − units remaining on authorization")
ax.set_ylabel("P(denied, any code) (%, 95% CI)")
ax.set_ylim(-3, 103)
plabel(ax, "B")

ax = fig.add_subplot(gs[1, 0])
F_iso = build_features(d["history"], A_, E_)
res = []
for c in ["D02", "D05", "D06"]:
    for nm, ff in [("History only", F_iso), ("History + to-check", H)]:
        pos = ff.label == c
        res.append((c, nm, int((ff[f"flag_{c}"] & pos).sum()), int(pos.sum()),
                    int((ff[f"flag_{c}"] & (ff.label == "PAID")).sum())))
res = pd.DataFrame(res, columns=["code", "timeline", "k", "n", "fp"])
for k, (nm, c, h) in enumerate([("History only", OI["sky"], "////"), ("History + to-check", C_HIST, None)]):
    sub = res[res.timeline == nm]
    xs = np.arange(3) + (k - 0.5) * 0.36
    bar_ci(ax, xs, sub.k.values, sub.n.values, width=0.34, color=c, hatch=h, label=f"Timeline: {nm.lower()}")
    for x, kk, nn, fp in zip(xs, sub.k, sub.n, sub.fp):
        ax.text(x, 4, f"{kk}/{nn}\n{fp} false\nalarm{'' if fp == 1 else 's'}", ha="center", va="bottom", fontsize=5.5,
                color="white" if c == C_HIST else "black",
                bbox=None if c == C_HIST else dict(facecolor="white", edgecolor="none", pad=0.4))
ax.set_xticks(range(3), ["D02 (auth\nremaining)", "D05\n(duplicate)", "D06\n(daily max)"])
ax.set_ylabel("Recall of rule flag (%, 95% CI)")
ax.set_ylim(0, 120)
ax.legend(loc="upper center", ncol=2, fontsize=6.5)
plabel(ax, "C")

ax = fig.add_subplot(gs[1, 1])
Q = H[(H.payer == "PY02") & (H.service_code == "T1019")].copy()
Q["case"] = Q.required_modifier + " required, " + Q.modifier.fillna("none") + " billed"
cases = sorted(Q.case.unique(), key=lambda s: (s[:2], s.split(", ")[1][:2] != s[:2], s))
g = rate(Q, Q.label == "D04", Q.case).reindex(cases)
ok = [c.split(", ")[1][:2] == c[:2] for c in cases]
yy = np.arange(len(cases))[::-1]
ax.barh(yy, g.p * 100, color=[C_PAID if o else C_FOCAL for o in ok], hatch=[None if o else "////" for o in ok],
        edgecolor="black", lw=0.4, height=0.65, xerr=[(g.p - g.lo) * 100, (g.hi - g.p) * 100],
        error_kw=dict(elinewidth=0.7, capsize=1.5))
for yi, kk, nn in zip(yy, g.k, g.n):
    ax.text(104, yi, f"{kk}/{nn}", va="center", fontsize=6)
ax.set_yticks(yy, cases, fontsize=6.5)
ax.set_xlabel("P(denied D04) (%, 95% CI)")
ax.set_xlim(0, 120)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_title("PY02 personal care (T1019): weekend U3 required from 1 Sep 2026", loc="left", fontsize=7)
plabel(ax, "D")
save(fig, "fig07_stateful_and_modifier_rules")

# ======================================================================= Fig 8
fig, axes = plt.subplots(2, 3, figsize=(W2, 4.4), sharey=True)
base = H.is99.mean() * 100
facets = [
    ("Payer", H.payer, None),
    ("Service code", H.service_code, None),
    ("Month of service (2026)", H.date_of_service.dt.strftime("%b"), ["Jun", "Jul", "Aug", "Sep", "Oct"]),
    ("Agency code (AG01 to AG12)", H.agency_id.str.replace("AG0", "", regex=False), None),
    ("Filing-lag quartile", pd.qcut(H.days_to_submit, 4, labels=["Q1", "Q2", "Q3", "Q4"]), None),
    ("Billed-units quartile", pd.qcut(H.units.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]), None),
]
for k, (ax, (nm, by, order_)) in enumerate(zip(axes.flat, facets)):
    g = rate(H, H.is99, by)
    if order_:
        g = g.reindex(order_)
    x = np.arange(len(g))
    errbar(ax, x, g, "black", "o")
    ax.axhline(base, color=C_FOCAL, ls="--", lw=0.8)
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(by, H.is99))
    ax.set_title(f"Chi-square ({dof} df) = {chi2:.1f}, {pfmt(p)}", loc="left", fontsize=7)
    ax.set_xticks(x, g.index.astype(str), fontsize=6.5)
    ax.set_xlabel(nm)
    if k % 3 == 0:
        ax.set_ylabel("P(D99) (%, 95% CI)")
    plabel(ax, "ABCDEF"[k])
axes[0, 0].legend(handles=[Line2D([], [], color=C_FOCAL, ls="--", lw=0.8, label=f"Overall {base:.1f}% (n = {N_H:,})")],
                  loc="upper right", fontsize=6.5)
save(fig, "fig08_d99_noise")

# ======================================================================= Fig 9
fig = plt.figure(figsize=(W2, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.85])
den = H[H.label.isin(CODES)]
fl = den[FLAGS].astype(int).values
co = np.tril(fl.T @ fl, k=-1)
wins = np.zeros((10, 10), int)
for lab, row in zip(den.label, fl):
    fired = np.flatnonzero(row)
    if len(fired) >= 2:
        for j in fired:
            if j != CODES.index(lab):
                wins[CODES.index(lab), j] += 1
ax = fig.add_subplot(gs[0, 0])
heat(ax, co, CODES, CODES, cbar_label="Denied claims (n)")
ax.set_xlabel("Rule flag"); ax.set_ylabel("Rule flag")
plabel(ax, "A")
ax = fig.add_subplot(gs[0, 1])
heat(ax, wins, CODES, CODES, cbar_label="Denied claims (n)")
ax.set_xlabel("Other rule that also fired"); ax.set_ylabel("Code reported by payer")
plabel(ax, "B")
ax = fig.add_subplot(gs[0, 2])
xt, xl, x = [], [], 0
for a in ["D07", "D08"]:
    both = den[den[f"flag_{a}"] & den.flag_D09]
    for p in PAYERS:
        sub = both[both.payer == p]
        if not len(sub):
            continue
        ka, k9 = int((sub.label == a).sum()), int((sub.label == "D09").sum())
        ax.bar(x, ka, color=OI["green"], edgecolor="black", lw=0.4, width=0.7)
        ax.bar(x, k9, bottom=ka, color=C_FOCAL, hatch="////", edgecolor="black", lw=0.4, width=0.7)
        ax.bar(x, len(sub) - ka - k9, bottom=ka + k9, color=C_OTHER, edgecolor="black", lw=0.4, width=0.7)
        xt.append(x); xl.append(p)
        x += 1
    ax.text(x - 2 + (0.5 if a == "D08" else 0), -1.25, f"{a} + D09", ha="center", fontsize=6.5)
    x += 0.6
ax.set_xticks(xt, xl, fontsize=6, rotation=0)
ax.set_ylabel("Claims with both flags (n)")
ax.set_ylim(0, 9)
ax.legend(handles=[Patch(facecolor=OI["green"], edgecolor="black", lw=0.4, label="Auth code reported"),
                   Patch(facecolor=C_FOCAL, hatch="////", edgecolor="black", lw=0.4, label="D09 reported"),
                   Patch(facecolor=C_OTHER, edgecolor="black", lw=0.4, label="Other code")],
          loc="upper left", fontsize=6)
plabel(ax, "C")
save(fig, "fig09_precedence")

# ======================================================================= Fig 10
fig = plt.figure(figsize=(W2, 3.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1, 0.8])
labs = ALL_CODES + ["PAID"]
cm = pd.crosstab(H.label, H.rule_pred).reindex(index=labs, columns=labs, fill_value=0)
rown = cm.sum(axis=1).values
ax = fig.add_subplot(gs[0, 0])
heat(ax, cm.values / rown[:, None] * 100, [f"{l} ({n:,})" for l, n in zip(labs, rown)], labs,
     annot=cm.values, vmax=100, cbar_label="Share of actual class (%)")
ax.set_xlabel("Rule-engine prediction"); ax.set_ylabel("Payer outcome (n)")
plabel(ax, "A")
ax = fig.add_subplot(gs[0, 1])
y = np.arange(len(labs))[::-1]
hit = H.label == H.rule_pred
for k, (nm, c, m, denom) in enumerate([("Recall (cases caught)", C_PAID, "o", "label"), ("Precision (flags that are right)", C_FOCAL, "s", "rule_pred")]):
    ks = [int((hit & (H.label == l)).sum()) for l in labs]
    ns = [int((H[denom] == l).sum()) for l in labs]
    p, lo, hi = wilson(ks, ns)
    ax.errorbar(p * 100, y + (k - 0.5) * 0.3, xerr=[(p - lo) * 100, (hi - p) * 100], fmt=m, color=c,
                ms=4, elinewidth=0.8, label=nm)
ax.set_yticks(y, labs)
ax.set_xlabel("Per-class metric (%, 95% CI)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)
ax.text(7, y[labs.index("D99")], "never predicted", fontsize=6, va="center")
ax.set_xlim(0, 103)
plabel(ax, "B")
ax = fig.add_subplot(gs[0, 2])
cut = H.submitted_date.quantile(0.8)
tr, te = H[H.submitted_date <= cut], H[H.submitted_date > cut]
te_pred = predict(te, derive_orders(tr))
evals = [("In-sample", H, H.rule_pred), ("Newest\n20%", te, te_pred)]
for k, (sc, c, h) in enumerate([("All classes", C_HIST, None), ("Excl. D99", OI["sky"], "////")]):
    for j, (nm, df_, pr) in enumerate(evals):
        m_ = (df_.label != "D99") if sc == "Excl. D99" else pd.Series(True, index=df_.index)
        kk, nn = int((pr[m_] == df_.label[m_]).sum()), int(m_.sum())
        bar_ci(ax, [j + (k - 0.5) * 0.36], kk, nn, width=0.34, color=c, hatch=h, label=sc if j == 0 else None)
        ax.text(j + (k - 0.5) * 0.36, 90.3, f"n = {nn:,}", rotation=90, ha="center", va="bottom", fontsize=5.5,
                color="white" if c == C_HIST else "black",
                bbox=None if c == C_HIST else dict(facecolor="white", edgecolor="none", pad=0.3))
ceil = (1 - H.is99.mean()) * 100
ax.axhline(ceil, color=C_FOCAL, ls="--", lw=0.8)
ax.text(0.5, ceil + 0.12, "ceiling", fontsize=5.5, ha="center", va="bottom", color=C_FOCAL)
ax.set_xticks([0, 1], [e[0] for e in evals])
ax.set_ylim(90, 100.9)
ax.set_ylabel("Exact-code accuracy (%, 95% CI)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=6)
plabel(ax, "C")
save(fig, "fig10_rule_engine_evaluation")

# ======================================================================= Fig 11
fig = plt.figure(figsize=(W2, 5.4))
gs = fig.add_gridspec(2, 3)
months = pd.period_range("2026-06", "2027-02", freq="M")
for k, (col, nm) in enumerate([("date_of_service", "Month of service"), ("submitted_date", "Month of submission")]):
    ax = fig.add_subplot(gs[0, k])
    for j, (df_, c, h, lab) in enumerate([(H, C_HIST, None, f"History (n = {N_H:,})"), (T, C_TC, "////", f"To check (n = {N_T:,})")]):
        v = df_[col].dt.to_period("M").value_counts().reindex(months, fill_value=0) / len(df_) * 100
        ax.bar(np.arange(len(months)) + (j - 0.5) * 0.4, v.values, width=0.38, color=c, hatch=h, edgecolor="black", lw=0.4, label=lab)
    ax.set_xticks(range(len(months)), [m.strftime("%b\n%Y") if m.month in (6, 1) else m.strftime("%b") for m in months], fontsize=6.5)
    ax.set_xlabel(nm)
    ax.set_ylabel("Claims (% of file)")
    ax.set_ylim(0, 56)
    if k == 0:
        ax.legend(loc="upper right", fontsize=6.5)
    plabel(ax, "AB"[k])
ax = fig.add_subplot(gs[0, 2])
for df_, c, ls, lab in [(H, C_HIST, "-", "History"), (T, C_TC, "--", "To check")]:
    s = np.sort(df_.submitted_date.values)
    ax.step(s, np.arange(1, len(s) + 1) / len(s) * 100, where="post", color=c, ls=ls, lw=1.1, label=lab)
hmax = H.submitted_date.max()
frac = (T.submitted_date < hmax).mean() * 100
ax.axvline(hmax, color="black", ls=":", lw=0.8)
ax.text(hmax - pd.Timedelta(days=3), 5, f"last history\nsubmission;\n{frac:.0f}% of to-check\nsubmitted earlier",
        fontsize=5.8, ha="right")
ax.set_xlabel("Submission date")
ax.set_ylabel("Cumulative claims (%)")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[6, 8, 10, 12, 2]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.legend(loc="upper left", fontsize=6.5)
plabel(ax, "C")

ax = fig.add_subplot(gs[1, 0])
reg = [("PY01\n45-day\nbulletin", lambda df: (df.payer == "PY01") & (df.date_of_service >= "2026-08-01")),
       ("PY03\namend-\nment 3", lambda df: (df.payer == "PY03") & (df.date_of_service >= "2026-07-01")),
       ("PY02\nweekend\npersonal care", lambda df: (df.payer == "PY02") & (df.service_code == "T1019") & (df.date_of_service >= "2026-09-01") & (df.dos_weekday >= 5)),
       ("Corrected\nclaim\n(code 7)", lambda df: df.frequency_code == 7)]
for i, (nm, fn) in enumerate(reg):
    kh, kt = int(fn(H).sum()), int(fn(T).sum())
    tops = []
    for j, (kk, nn, c, h) in enumerate([(kh, N_H, C_HIST, None), (kt, N_T, C_TC, "////")]):
        _, _, hi = bar_ci(ax, [i + (j - 0.5) * 0.38], kk, nn, width=0.36, color=c, hatch=h)
        tops.append(hi[0] * 100)
    _, pv, _, _ = chi2_contingency([[kh, N_H - kh], [kt, N_T - kt]])
    ax.text(i, max(tops) + 1.5, stars(pv), ha="center", fontsize=7)
ax.set_xticks(range(len(reg)), [r[0] for r in reg], fontsize=6)
ax.set_ylabel("Claims in rule regime (%, 95% CI)")
ax.set_ylim(0, 45)
plabel(ax, "D")

ax = fig.add_subplot(gs[1, 1])
cats = [("payer", p) for p in PAYERS] + [("service_code", s) for s in ["T1005", "T1019", "S5125"]]
for j, (df_, c, h) in enumerate([(H, C_HIST, None), (T, C_TC, "////")]):
    ax.bar(np.arange(6) + (j - 0.5) * 0.38, [(df_[col] == v).mean() * 100 for col, v in cats], width=0.36,
           color=c, hatch=h, edgecolor="black", lw=0.4)
src = np.r_[np.zeros(N_H), np.ones(N_T)]
_, pp_, _, _ = chi2_contingency(pd.crosstab(pd.concat([H.payer, T.payer]).values, src))
_, ps_, _, _ = chi2_contingency(pd.crosstab(pd.concat([H.service_code, T.service_code]).values, src))
ax.set_xticks(range(6), [v for _, v in cats], fontsize=6.5)
ax.axvline(2.5, color="black", lw=0.5)
ax.text(1, 46, f"Chi-square {pfmt(pp_)}", ha="center", fontsize=6)
ax.text(4, 46, f"Chi-square {pfmt(ps_)}", ha="center", fontsize=6)
ax.set_ylim(0, 50)
ax.set_ylabel("Claims (% of file)")
ax.set_xlabel("Payer  |  service code")
plabel(ax, "E")

ax = fig.add_subplot(gs[1, 2])
y = np.arange(len(ALL_CODES))[::-1]
for j, (ser, nn, c, h, lab) in enumerate([(H.label, N_H, C_HIST, None, "History, actual"),
                                           (T.rule_pred, N_T, C_TC, "////", "To check, rule-predicted")]):
    kk = ser.value_counts().reindex(ALL_CODES, fill_value=0).values
    p, lo, hi = wilson(kk, nn)
    ax.barh(y + (0.5 - j) * 0.38, p * 100, height=0.36, color=c, hatch=h, edgecolor="black", lw=0.4,
            xerr=[(p - lo) * 100, (hi - p) * 100], error_kw=dict(elinewidth=0.6, capsize=1.2), label=lab)
ax.set_yticks(y, ALL_CODES)
ax.set_xlabel("Claims with code (%, 95% CI)")
ax.set_xlim(0, 11)
ax.legend(loc="lower right", fontsize=6)
plabel(ax, "F")
save(fig, "fig11_distribution_shift")
