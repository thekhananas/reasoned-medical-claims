"""Generate publication-grade Excalidraw (.excalidraw), 300-DPI PNG, and vector PDF diagrams.

Produces two compact, high-readability landscape diagrams under reports/diagrams/:
1. system_architecture.{excalidraw,png,pdf}
   End-to-end architecture showing how raw home-care billing exports are cleaned,
   evaluated on a causal multi-pass timeline, monitored for undocumented rules,
   and converted into verified pre-submission fixes.
2. claim_decision_flowchart.{excalidraw,png,pdf}
   Three-band card-based decision flowchart showing the step-by-step path for all
   546 unsubmitted home-care claims through rule checks, hard-stop/hold screening,
   two-stage counterfactual verification, and final billing tiers.

Run:
    uv run python scripts/generate_diagrams.py
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "diagrams"

# --------------------------------------------------------------------- palette
BG_CANVAS = "#F7F8FA"
INK_PRIMARY = "#102A3A"
INK_MUTED = "#526675"
SHADOW_COLOR = "#CFD9E2"

STYLES: dict[str, dict[str, str | float]] = {
    "core": {
        "fill": "#FFFFFF",
        "stroke": "#102A3A",
        "badge_fill": "#E8EEF3",
        "badge_ink": "#102A3A",
        "title_ink": "#102A3A",
        "body_ink": "#203645",
        "stroke_style": "solid",
        "stroke_width": 1.9,
    },
    "input": {
        "fill": "#FFFFFF",
        "stroke": "#526675",
        "badge_fill": "#EDF1F5",
        "badge_ink": "#3B5263",
        "title_ink": "#102A3A",
        "body_ink": "#243B4A",
        "stroke_style": "solid",
        "stroke_width": 1.7,
    },
    "decision": {
        "fill": "#EEF3F7",
        "stroke": "#102A3A",
        "badge_fill": "#102A3A",
        "badge_ink": "#FFFFFF",
        "title_ink": "#102A3A",
        "body_ink": "#203645",
        "stroke_style": "solid",
        "stroke_width": 2.2,
    },
    "accent": {
        "fill": "#EBF5F3",
        "stroke": "#0F6B5D",
        "badge_fill": "#D2ECE7",
        "badge_ink": "#0A4F45",
        "title_ink": "#0A4F45",
        "body_ink": "#123A34",
        "stroke_style": "solid",
        "stroke_width": 2.1,
    },
    "hold": {
        "fill": "#FEF8EC",
        "stroke": "#9A5B00",
        "badge_fill": "#FCE9C5",
        "badge_ink": "#7A4600",
        "title_ink": "#7A4600",
        "body_ink": "#4A310B",
        "stroke_style": "solid",
        "stroke_width": 2.1,
    },
    "denied": {
        "fill": "#FEF3F2",
        "stroke": "#B42318",
        "badge_fill": "#FADCD9",
        "badge_ink": "#8E1B12",
        "title_ink": "#8E1B12",
        "body_ink": "#4D1B17",
        "stroke_style": "solid",
        "stroke_width": 2.1,
    },
    "ml": {
        "fill": "#EFF3F6",
        "stroke": "#3B5B76",
        "badge_fill": "#DCE6EF",
        "badge_ink": "#264259",
        "title_ink": "#1E3A52",
        "body_ink": "#243C4F",
        "stroke_style": "dashed",
        "stroke_width": 1.9,
    },
    "summary": {
        "fill": "#102A3A",
        "stroke": "#102A3A",
        "badge_fill": "#22465C",
        "badge_ink": "#EBF2F7",
        "title_ink": "#FFFFFF",
        "body_ink": "#E4EEF5",
        "stroke_style": "solid",
        "stroke_width": 2.0,
    },
}

LABEL_STYLES: dict[str, tuple[str, str, str]] = {
    # (fill, border, text_color)
    "neutral": ("#FFFFFF", "#526675", "#102A3A"),
    "accent": ("#EBF5F3", "#0F6B5D", "#0A4F45"),
    "hold": ("#FEF8EC", "#9A5B00", "#7A4600"),
    "denied": ("#FEF3F2", "#B42318", "#8E1B12"),
    "ml": ("#EFF3F6", "#3B5B76", "#1E3A52"),
}


# ----------------------------------------------------------------- data model
@dataclass(frozen=True)
class NodeSpec:
    id: str
    kind: Literal["rect"]
    x: float
    y: float
    w: float
    h: float
    style: str
    title: str
    body: str = ""
    badge: str = ""
    code_tag: str = ""
    wrap_chars: int = 50
    title_wrap_chars: int = 40
    body_fontsize: float = 12.4
    title_fontsize: float = 14.4


@dataclass(frozen=True)
class EdgeSpec:
    id: str
    src: str
    dst: str
    points: list[tuple[float, float]]
    label: str = ""
    label_pos: tuple[float, float] | None = None
    label_style: str = "neutral"
    label_wrap: int = 36
    stroke: str = INK_PRIMARY
    dashed: bool = False


@dataclass(frozen=True)
class GroupSpec:
    id: str
    label: str
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class LegendItem:
    label: str
    style: str


@dataclass(frozen=True)
class DiagramSpec:
    name: str
    title: str
    subtitle: str
    width: float
    height: float
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    groups: list[GroupSpec] = field(default_factory=list)
    legend: list[LegendItem] = field(default_factory=list)


# ------------------------------------------------------------------ utilities
def _seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


def _wrap(text: str, width: int) -> str:
    if not text:
        return ""
    lines: list[str] = []
    for para in text.split("\n"):
        lines.extend(textwrap.wrap(para, width=width, break_long_words=False, break_on_hyphens=False))
    return "\n".join(lines)


def _rounded_polyline_path(points: list[tuple[float, float]], radius: float = 11.0) -> MplPath:
    """Build a smooth orthogonal/polyline matplotlib Path with rounded bends."""
    if len(points) <= 2:
        return MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))

    verts: list[tuple[float, float]] = [points[0]]
    codes: list[int] = [MplPath.MOVETO]

    for i in range(1, len(points) - 1):
        p0 = points[i - 1]
        p1 = points[i]
        p2 = points[i + 1]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        d1 = (v1[0] ** 2 + v1[1] ** 2) ** 0.5
        d2 = (v2[0] ** 2 + v2[1] ** 2) ** 0.5
        if d1 < 1e-6 or d2 < 1e-6:
            verts.append(p1)
            codes.append(MplPath.LINETO)
            continue
        r = min(radius, d1 * 0.45, d2 * 0.45)
        a = (p1[0] - v1[0] / d1 * r, p1[1] - v1[1] / d1 * r)
        b = (p1[0] + v2[0] / d2 * r, p1[1] + v2[1] / d2 * r)
        verts.append(a)
        codes.append(MplPath.LINETO)
        verts.append(p1)
        codes.append(MplPath.CURVE3)
        verts.append(b)
        codes.append(MplPath.CURVE3)

    verts.append(points[-1])
    codes.append(MplPath.LINETO)
    return MplPath(verts, codes)


# ------------------------------------------------------------ Excalidraw v2 I/O
def _base_element(
    el_id: str,
    el_type: str,
    x: float,
    y: float,
    w: float,
    h: float,
    stroke: str,
    bg: str = "transparent",
    stroke_width: float = 2.0,
    stroke_style: str = "solid",
    roughness: int = 1,
    roundness: dict | None = None,
    bound_elements: list[dict] | None = None,
) -> dict:
    return {
        "id": el_id,
        "type": el_type,
        "x": round(x, 2),
        "y": round(y, 2),
        "width": round(w, 2),
        "height": round(h, 2),
        "angle": 0,
        "strokeColor": stroke,
        "backgroundColor": bg,
        "fillStyle": "solid",
        "strokeWidth": stroke_width,
        "strokeStyle": stroke_style,
        "roughness": roughness,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "roundness": roundness,
        "seed": _seed(el_id),
        "version": 1,
        "versionNonce": _seed(el_id + "_nonce"),
        "isDeleted": False,
        "boundElements": bound_elements if bound_elements is not None else [],
        "updated": 1732684800000,
        "link": None,
        "locked": False,
    }


def _text_element(
    el_id: str,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    color: str,
    font_size: float = 16,
    text_align: str = "left",
    vertical_align: str = "top",
    container_id: str | None = None,
) -> dict:
    el = _base_element(
        el_id=el_id,
        el_type="text",
        x=x,
        y=y,
        w=w,
        h=h,
        stroke=color,
        bg="transparent",
        stroke_width=1,
        roughness=0,
        roundness=None,
        bound_elements=None,
    )
    el.update(
        {
            "text": text,
            "fontSize": font_size,
            "fontFamily": 2,
            "textAlign": text_align,
            "verticalAlign": vertical_align,
            "containerId": container_id,
            "originalText": text,
            "autoResize": True,
            "lineHeight": 1.25,
        }
    )
    return el


def export_excalidraw(spec: DiagramSpec, out_path: Path) -> None:
    """Write a valid Excalidraw v2 JSON file corresponding to DiagramSpec."""
    elements: list[dict] = []

    elements.append(
        _text_element(
            el_id=f"{spec.name}_title",
            text=spec.title,
            x=44,
            y=20,
            w=spec.width - 88,
            h=40,
            color=INK_PRIMARY,
            font_size=28,
            text_align="left",
        )
    )
    elements.append(
        _text_element(
            el_id=f"{spec.name}_subtitle",
            text=spec.subtitle,
            x=44,
            y=60,
            w=spec.width - 88,
            h=26,
            color=INK_MUTED,
            font_size=17,
            text_align="left",
        )
    )

    for g in spec.groups:
        elements.append(
            _base_element(
                el_id=g.id,
                el_type="rectangle",
                x=g.x,
                y=g.y,
                w=g.w,
                h=g.h,
                stroke="#B8C7D4",
                bg="#EFF3F7",
                stroke_width=1.2,
                stroke_style="dashed",
                roughness=0,
                roundness={"type": 3},
            )
        )
        elements.append(
            _text_element(
                el_id=f"{g.id}_label",
                text=g.label,
                x=g.x + 16,
                y=g.y + 8,
                w=g.w - 32,
                h=22,
                color=INK_MUTED,
                font_size=14,
                text_align="left",
            )
        )

    node_arrows: dict[str, list[dict]] = {n.id: [] for n in spec.nodes}
    for e in spec.edges:
        if e.src in node_arrows:
            node_arrows[e.src].append({"id": e.id, "type": "arrow"})
        if e.dst in node_arrows:
            node_arrows[e.dst].append({"id": e.id, "type": "arrow"})

    for n in spec.nodes:
        st = STYLES[n.style]
        text_id = f"{n.id}_text"
        bound = [{"id": text_id, "type": "text"}] + node_arrows[n.id]
        elements.append(
            _base_element(
                el_id=n.id,
                el_type="rectangle",
                x=n.x,
                y=n.y,
                w=n.w,
                h=n.h,
                stroke=str(st["stroke"]),
                bg=str(st["fill"]),
                stroke_width=float(st["stroke_width"]),
                stroke_style=str(st["stroke_style"]),
                roughness=1,
                roundness={"type": 3},
                bound_elements=bound,
            )
        )

        parts: list[str] = []
        if n.badge:
            parts.append(f"[{n.badge}]")
        header = f"{n.title} ({n.code_tag})" if n.code_tag else n.title
        parts.append(_wrap(header, n.title_wrap_chars))
        if n.body:
            parts.append(_wrap(n.body, n.wrap_chars))
        combined = "\n".join(parts)

        elements.append(
            _text_element(
                el_id=text_id,
                text=combined,
                x=n.x + 16,
                y=n.y + 12,
                w=n.w - 32,
                h=n.h - 24,
                color=str(st["title_ink"]) if n.style == "summary" else str(st["body_ink"]),
                font_size=15,
                text_align="left",
                vertical_align="middle",
                container_id=n.id,
            )
        )

    for e in spec.edges:
        x0, y0 = e.points[0]
        rel_pts = [[round(px - x0, 2), round(py - y0, 2)] for px, py in e.points]
        xs = [p[0] for p in rel_pts]
        ys = [p[1] for p in rel_pts]
        arrow = _base_element(
            el_id=e.id,
            el_type="arrow",
            x=x0,
            y=y0,
            w=max(xs) - min(xs),
            h=max(ys) - min(ys),
            stroke=e.stroke,
            bg="transparent",
            stroke_width=2.0,
            stroke_style="dashed" if e.dashed else "solid",
            roughness=1,
            roundness={"type": 2},
            bound_elements=[],
        )
        arrow.update(
            {
                "points": rel_pts,
                "lastCommittedPoint": None,
                "startBinding": {"elementId": e.src, "focus": 0, "gap": 4},
                "endBinding": {"elementId": e.dst, "focus": 0, "gap": 4},
                "startArrowhead": None,
                "endArrowhead": "arrow",
            }
        )
        elements.append(arrow)

        if e.label:
            lx, ly = e.label_pos if e.label_pos else e.points[len(e.points) // 2]
            wrapped = _wrap(e.label, e.label_wrap)
            n_lines = wrapped.count("\n") + 1
            max_chars = max(len(line) for line in wrapped.splitlines())
            lw = max(48, max_chars * 8.6 + 18)
            lh = max(26, n_lines * 19 + 8)
            lfill, lstroke, link = LABEL_STYLES[e.label_style]
            lbl_box_id = f"{e.id}_lbl_box"
            lbl_txt_id = f"{e.id}_lbl_txt"
            elements.append(
                _base_element(
                    el_id=lbl_box_id,
                    el_type="rectangle",
                    x=lx - lw / 2,
                    y=ly - lh / 2,
                    w=lw,
                    h=lh,
                    stroke=lstroke,
                    bg=lfill,
                    stroke_width=1.3,
                    roughness=0,
                    roundness={"type": 3},
                    bound_elements=[{"id": lbl_txt_id, "type": "text"}],
                )
            )
            elements.append(
                _text_element(
                    el_id=lbl_txt_id,
                    text=wrapped,
                    x=lx - lw / 2 + 6,
                    y=ly - lh / 2 + 4,
                    w=lw - 12,
                    h=lh - 8,
                    color=link,
                    font_size=13,
                    text_align="center",
                    vertical_align="middle",
                    container_id=lbl_box_id,
                )
            )

    doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": elements,
        "appState": {
            "gridSize": 20,
            "viewBackgroundColor": BG_CANVAS,
        },
        "files": {},
    }

    ids = [el["id"] for el in elements]
    assert len(ids) == len(set(ids)), f"Duplicate Excalidraw IDs in {spec.name}"
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


# -------------------------------------------------------- matplotlib renderer
def render_diagram(spec: DiagramSpec, png_path: Path, pdf_path: Path) -> None:
    """Render DiagramSpec into high-readability 300-DPI PNG and vector PDF with fit audit."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.parse_math": False,
        }
    )

    fig_w = spec.width / 100.0
    fig_h = spec.height / 100.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)
    ax.set_xlim(0, spec.width)
    ax.set_ylim(spec.height, 0)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Header block
    ax.text(
        44,
        22,
        spec.title,
        fontsize=23.0,
        fontweight="bold",
        color=INK_PRIMARY,
        ha="left",
        va="top",
        zorder=5,
    )
    ax.text(
        44,
        60,
        spec.subtitle,
        fontsize=13.5,
        color=INK_MUTED,
        ha="left",
        va="top",
        zorder=5,
    )
    ax.plot([44, spec.width - 44], [91, 91], color="#D6DFE8", lw=1.3, zorder=1)

    # Background group frames
    for g in spec.groups:
        ax.add_patch(
            FancyBboxPatch(
                (g.x, g.y),
                g.w,
                g.h,
                boxstyle="round,pad=0,rounding_size=14",
                facecolor="#EEF2F6",
                edgecolor="#BFCEDB",
                linewidth=1.2,
                linestyle=(0, (5, 4)),
                zorder=1,
            )
        )
        ax.text(
            g.x + 16,
            g.y + 10,
            g.label,
            fontsize=11.0,
            fontweight="bold",
            color=INK_MUTED,
            ha="left",
            va="top",
            zorder=2,
        )

    text_checks: list[tuple[NodeSpec, list[plt.Text]]] = []

    # Draw cards
    for n in spec.nodes:
        st = STYLES[n.style]
        ls = (0, (5, 3.5)) if st["stroke_style"] == "dashed" else "solid"
        lw = float(st["stroke_width"])
        node_texts: list[plt.Text] = []

        # Shadow
        ax.add_patch(
            FancyBboxPatch(
                (n.x + 3, n.y + 4),
                n.w,
                n.h,
                boxstyle="round,pad=0,rounding_size=12",
                facecolor=SHADOW_COLOR,
                edgecolor="none",
                alpha=0.45,
                zorder=2,
            )
        )
        # Card rectangle
        ax.add_patch(
            FancyBboxPatch(
                (n.x, n.y),
                n.w,
                n.h,
                boxstyle="round,pad=0,rounding_size=12",
                facecolor=str(st["fill"]),
                edgecolor=str(st["stroke"]),
                linewidth=lw,
                linestyle=ls,
                zorder=3,
            )
        )

        pad_x = 17
        cur_y = n.y + 14

        if n.badge:
            b_txt = ax.text(
                n.x + pad_x,
                cur_y,
                n.badge,
                fontsize=9.6,
                fontweight="bold",
                color=str(st["badge_ink"]),
                ha="left",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.26,rounding_size=0.35",
                    "facecolor": str(st["badge_fill"]),
                    "edgecolor": "none",
                },
                zorder=5,
            )
            node_texts.append(b_txt)
            if n.code_tag:
                c_txt = ax.text(
                    n.x + n.w - pad_x,
                    cur_y + 1,
                    n.code_tag,
                    fontsize=9.6,
                    family="monospace",
                    color=INK_MUTED if n.style != "summary" else "#C9DAE6",
                    ha="right",
                    va="top",
                    zorder=5,
                )
                node_texts.append(c_txt)
            cur_y += 28
        elif n.code_tag:
            c_txt = ax.text(
                n.x + n.w - pad_x,
                cur_y,
                n.code_tag,
                fontsize=9.6,
                family="monospace",
                color=INK_MUTED,
                ha="right",
                va="top",
                zorder=5,
            )
            node_texts.append(c_txt)

        wrapped_title = _wrap(n.title, n.title_wrap_chars)
        title_lines = wrapped_title.count("\n") + 1
        t_txt = ax.text(
            n.x + pad_x,
            cur_y,
            wrapped_title,
            fontsize=n.title_fontsize,
            fontweight="bold",
            color=str(st["title_ink"]),
            ha="left",
            va="top",
            linespacing=1.18,
            zorder=5,
        )
        node_texts.append(t_txt)
        cur_y += title_lines * (n.title_fontsize * 1.46) + 7

        if n.body:
            wrapped_body = _wrap(n.body, n.wrap_chars)
            body_txt = ax.text(
                n.x + pad_x,
                cur_y,
                wrapped_body,
                fontsize=n.body_fontsize,
                color=str(st["body_ink"]),
                ha="left",
                va="top",
                linespacing=1.28,
                zorder=5,
            )
            node_texts.append(body_txt)

        text_checks.append((n, node_texts))

    # Draw edges
    for e in spec.edges:
        ls = (0, (5, 3.5)) if e.dashed else "solid"
        pts = e.points
        p_prev = pts[-2]
        p_end = pts[-1]
        dx = p_end[0] - p_prev[0]
        dy = p_end[1] - p_prev[1]
        seg_len = (dx * dx + dy * dy) ** 0.5
        if seg_len > 10:
            trim = 7.0
            body_pts = pts[:-1] + [(p_end[0] - dx / seg_len * trim, p_end[1] - dy / seg_len * trim)]
            tip_start = (p_end[0] - dx / seg_len * min(seg_len, 18.0), p_end[1] - dy / seg_len * min(seg_len, 18.0))
        else:
            body_pts = pts
            tip_start = p_prev

        path = _rounded_polyline_path(body_pts, radius=11.0)
        ax.add_patch(
            PathPatch(
                path,
                facecolor="none",
                edgecolor=e.stroke,
                linewidth=2.1,
                linestyle=ls,
                capstyle="round",
                joinstyle="round",
                zorder=4,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                tip_start,
                p_end,
                arrowstyle="-|>,head_length=8.5,head_width=5.4",
                color=e.stroke,
                linewidth=1.8,
                linestyle="solid",
                mutation_scale=1.0,
                zorder=4,
            )
        )

        if e.label:
            lx, ly = e.label_pos if e.label_pos else pts[len(pts) // 2]
            lfill, lstroke, link = LABEL_STYLES[e.label_style]
            wrapped_lbl = _wrap(e.label, e.label_wrap)
            ax.text(
                lx,
                ly,
                wrapped_lbl,
                fontsize=10.8,
                fontweight="bold",
                color=link,
                ha="center",
                va="center",
                linespacing=1.18,
                bbox={
                    "boxstyle": "round,pad=0.30,rounding_size=0.35",
                    "facecolor": lfill,
                    "edgecolor": lstroke,
                    "linewidth": 1.25,
                },
                zorder=6,
            )

    # Legend bar at bottom
    if spec.legend:
        leg_y = spec.height - 28
        ax.plot([44, spec.width - 44], [leg_y - 20, leg_y - 20], color="#D6DFE8", lw=1.1, zorder=1)
        ax.text(
            44,
            leg_y,
            "LEGEND:",
            fontsize=10.8,
            fontweight="bold",
            color=INK_MUTED,
            ha="left",
            va="center",
            zorder=5,
        )
        cur_x = 136.0
        for item in spec.legend:
            st = STYLES[item.style]
            ls = (0, (3, 2)) if st["stroke_style"] == "dashed" else "solid"
            ax.add_patch(
                FancyBboxPatch(
                    (cur_x, leg_y - 9),
                    24,
                    18,
                    boxstyle="round,pad=0,rounding_size=4",
                    facecolor=str(st["fill"]),
                    edgecolor=str(st["stroke"]),
                    linewidth=1.7,
                    linestyle=ls,
                    zorder=5,
                )
            )
            ax.text(
                cur_x + 32,
                leg_y,
                item.label,
                fontsize=11.0,
                color=INK_PRIMARY,
                ha="left",
                va="center",
                zorder=5,
            )
            cur_x += 32 + len(item.label) * 7.8 + 34

    # Automated bounding-box fit audit
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    violations: list[str] = []

    for n, texts in text_checks:
        for txt in texts:
            bb_disp = txt.get_window_extent(renderer=renderer)
            pts_data = inv.transform([[bb_disp.x0, bb_disp.y0], [bb_disp.x1, bb_disp.y1]])
            x0 = min(pts_data[0][0], pts_data[1][0])
            x1 = max(pts_data[0][0], pts_data[1][0])
            y0 = min(pts_data[0][1], pts_data[1][1])
            y1 = max(pts_data[0][1], pts_data[1][1])
            margin = 7.0
            if x0 < n.x + margin or x1 > n.x + n.w - margin or y0 < n.y + margin or y1 > n.y + n.h - margin:
                violations.append(
                    f"[{spec.name}] Box overflow in '{n.id}': "
                    f"text=({x0:.1f},{y0:.1f})-({x1:.1f},{y1:.1f}) vs box=({n.x:.1f},{n.y:.1f})-({n.x+n.w:.1f},{n.y+n.h:.1f})"
                )

    fig.savefig(png_path, dpi=300, facecolor=BG_CANVAS)
    fig.savefig(pdf_path, facecolor=BG_CANVAS)
    plt.close(fig)

    if violations:
        print(f"WARNING — Text-fit audit found {len(violations)} issue(s) in {spec.name}:")
        for v in violations:
            print("  -", v)
    else:
        print(f"OK — Text-fit audit passed with 0 overflows for {spec.name}.")


# --------------------------------------------------------- Diagram 1 builder
def build_system_architecture() -> DiagramSpec:
    W, H = 1640.0, 1215.0

    groups = [
        GroupSpec(
            id="grp_inputs",
            label="RAW DATA & PAYER POLICY INPUTS",
            x=34,
            y=102,
            w=1572,
            h=202,
        ),
        GroupSpec(
            id="grp_pipeline",
            label="DETERMINISTIC PIPELINE & ML DRIFT MONITOR",
            x=34,
            y=364,
            w=1572,
            h=534,
        ),
        GroupSpec(
            id="grp_outputs",
            label="HUMAN-IN-THE-LOOP OUTPUTS & BILLING WORKFLOWS",
            x=34,
            y=958,
            w=1572,
            h=196,
        ),
    ]

    nodes = [
        # --- Band 1: Inputs (y = 136..292, h = 156) ---
        NodeSpec(
            id="in_claims",
            kind="rect",
            x=50,
            y=136,
            w=494,
            h=156,
            style="input",
            badge="INPUT 1 · CLAIMS",
            title="Claims Exports",
            body=(
                "3,830 historical claims with payer outcomes (claims_history.csv) "
                "and 546 unsubmitted claims waiting to be billed (claims_to_check.csv)."
            ),
            wrap_chars=50,
            title_wrap_chars=38,
            body_fontsize=12.4,
            title_fontsize=14.6,
        ),
        NodeSpec(
            id="in_ops",
            kind="rect",
            x=573,
            y=136,
            w=494,
            h=156,
            style="input",
            badge="INPUT 2 · OPERATIONS",
            title="Operational Care Records",
            body=(
                "780 approved payer authorization budgets (authorizations.csv) "
                "and 5,076 caregiver clock-in/clock-out visit logs (evv_visits.csv)."
            ),
            wrap_chars=50,
            title_wrap_chars=38,
            body_fontsize=12.4,
            title_fontsize=14.6,
        ),
        NodeSpec(
            id="in_manuals",
            kind="rect",
            x=1096,
            y=136,
            w=494,
            h=156,
            style="input",
            badge="INPUT 3 · POLICIES",
            title="Payer Manuals & Bulletins",
            body=(
                "Billing rules for Northwind (PY01), Harbor Medicaid (PY02), "
                "and Summit Care (PY03), plus one contract rule uncovered from denial remarks."
            ),
            wrap_chars=50,
            title_wrap_chars=38,
            body_fontsize=12.4,
            title_fontsize=14.6,
        ),
        # --- Band 2A: Step 1 & Step 2 (y = 398..604, h = 206) ---
        NodeSpec(
            id="step1_cleaning",
            kind="rect",
            x=50,
            y=398,
            w=620,
            h=206,
            style="core",
            badge="STEP 1 · CLEANING",
            code_tag="cleaning.py",
            title="Canonical Data Cleaning",
            body=(
                "Normalizes nine payer name spellings into three canonical IDs, "
                "parses mixed ISO and US dates explicitly, drops 32 exact export "
                "duplicates, assigns overnight visits to clock-in dates, and "
                "relabels 12 misclassified Amendment 3 remarks."
            ),
            wrap_chars=62,
            title_wrap_chars=44,
            body_fontsize=12.5,
            title_fontsize=14.8,
        ),
        NodeSpec(
            id="step2_engine",
            kind="rect",
            x=778,
            y=398,
            w=812,
            h=206,
            style="core",
            badge="STEP 2 · RULE ENGINE & TIMELINE",
            code_tag="rule_features · precedence · timeline",
            title="Deterministic Rule Engine & Multi-Pass Timeline",
            body=(
                "Evaluates all 10 payer rules strictly in submission-date order so no claim "
                "peeks into the future. Merges historical and unsubmitted claims on one timeline, "
                "repeats scoring across 3 passes so predicted denials free shared units, and applies "
                "each payer's learned denial priority (98.4% exact-code accuracy; 99.97% excluding "
                "random D99 reviews)."
            ),
            wrap_chars=82,
            title_wrap_chars=56,
            body_fontsize=12.4,
            title_fontsize=14.8,
        ),
        # --- Band 2B: Side Channel & Step 3 (y = 706..886, h = 180) ---
        NodeSpec(
            id="side_ml",
            kind="rect",
            x=50,
            y=706,
            w=620,
            h=180,
            style="ml",
            badge="SIDE CHANNEL · DRIFT MONITOR",
            code_tag="d10_discovery_experiment.py",
            title="Residual Drift & Rule Discovery",
            body=(
                "A shallow depth-3 decision tree monitors claims that pass every written rule "
                "yet are still denied by payers. It rediscovered Summit Care's undocumented "
                "whole-hour rule (Amendment 3) at 100% precision and recall for human review."
            ),
            wrap_chars=62,
            title_wrap_chars=44,
            body_fontsize=12.5,
            title_fontsize=14.8,
        ),
        NodeSpec(
            id="step3_fixes",
            kind="rect",
            x=778,
            y=706,
            w=812,
            h=180,
            style="core",
            badge="STEP 3 · COUNTERFACTUAL FIXES",
            code_tag="fix_engine.py",
            title="Two-Stage Counterfactual Fix Engine",
            body=(
                "Assigns every flagged claim an action tier and proposes concrete edits. "
                "First re-checks each edited claim alone against all 10 rules, then re-scores "
                "the entire batch together to catch shared-authorization tradeoffs before "
                "counting dollars as recoverable."
            ),
            wrap_chars=82,
            title_wrap_chars=56,
            body_fontsize=12.5,
            title_fontsize=14.8,
        ),
        # --- Band 3: Outputs (y = 992..1142, h = 150) ---
        NodeSpec(
            id="out_workbench",
            kind="rect",
            x=50,
            y=992,
            w=756,
            h=150,
            style="accent",
            badge="OUTPUT 1 · LIVE WORKBENCH",
            code_tag="app.py",
            title="Live Agency Billing Workbench",
            body=(
                "Billing managers triage 170 claims needing review, test or apply edits "
                "in one click, inspect shared-authorization tradeoffs, and recover "
                "$7,143.80 net before submission."
            ),
            wrap_chars=76,
            title_wrap_chars=52,
            body_fontsize=12.5,
            title_fontsize=14.8,
        ),
        NodeSpec(
            id="out_batch",
            kind="rect",
            x=834,
            y=992,
            w=756,
            h=150,
            style="accent",
            badge="OUTPUT 2 · BATCH DELIVERABLES",
            code_tag="predictions.csv · reports/worklist/",
            title="Batch Deliverables & Prioritized Worklist",
            body=(
                "Ready-to-submit payer predictions for all 546 claims plus a prioritized "
                "CSV worklist and summary report sorted by recoverable revenue."
            ),
            wrap_chars=76,
            title_wrap_chars=52,
            body_fontsize=12.5,
            title_fontsize=14.8,
        ),
    ]

    edges = [
        # Input 1 -> Step 1 (x = 468 clears Group 2 header cleanly)
        EdgeSpec(
            id="e_claims_to_clean",
            src="in_claims",
            dst="step1_cleaning",
            points=[(468, 292), (468, 398)],
            label="Historical & pending claims",
            label_pos=(468, 333),
            label_wrap=32,
        ),
        # Input 2 -> Step 1
        EdgeSpec(
            id="e_ops_to_clean",
            src="in_ops",
            dst="step1_cleaning",
            points=[(820, 292), (820, 333), (600, 333), (600, 398)],
            label="Auth budgets & EVV logs",
            label_pos=(740, 333),
            label_wrap=30,
        ),
        # Input 3 -> Step 2
        EdgeSpec(
            id="e_manuals_to_engine",
            src="in_manuals",
            dst="step2_engine",
            points=[(1343, 292), (1343, 398)],
            label="Encoded payer rules & amendment",
            label_pos=(1343, 333),
            label_wrap=38,
        ),
        # Step 1 -> Step 2
        EdgeSpec(
            id="e_clean_to_engine",
            src="step1_cleaning",
            dst="step2_engine",
            points=[(670, 501), (778, 501)],
            label="Cleaned\ntables",
            label_pos=(724, 460),
            label_wrap=14,
        ),
        # Step 2 -> Side Channel
        EdgeSpec(
            id="e_engine_to_ml",
            src="step2_engine",
            dst="side_ml",
            points=[(835, 604), (835, 634), (215, 634), (215, 706)],
            label="Claims passing written rules yet denied by payers",
            label_pos=(500, 634),
            label_style="ml",
            label_wrap=54,
            stroke="#3B5B76",
        ),
        # Side Channel -> Step 2 (dashed feedback)
        EdgeSpec(
            id="e_ml_to_engine",
            src="side_ml",
            dst="step2_engine",
            points=[(550, 706), (550, 676), (975, 676), (975, 604)],
            label="Human-reviewed rule added to engine",
            label_pos=(770, 676),
            label_style="ml",
            label_wrap=42,
            stroke="#3B5B76",
            dashed=True,
        ),
        # Step 2 -> Step 3
        EdgeSpec(
            id="e_engine_to_fix",
            src="step2_engine",
            dst="step3_fixes",
            points=[(1335, 604), (1335, 706)],
            label="Predicted denials, rule flags & timeline",
            label_pos=(1335, 655),
            label_wrap=40,
        ),
        # Step 3 -> Workbench
        EdgeSpec(
            id="e_fix_to_app",
            src="step3_fixes",
            dst="out_workbench",
            points=[(1035, 886), (1035, 926), (535, 926), (535, 992)],
            label="Verified edits, tiers & shared-balance alerts",
            label_pos=(780, 926),
            label_style="accent",
            label_wrap=50,
            stroke="#0F6B5D",
        ),
        # Step 3 -> Batch Deliverables
        EdgeSpec(
            id="e_fix_to_batch",
            src="step3_fixes",
            dst="out_batch",
            points=[(1335, 886), (1335, 992)],
            label="546 predictions & prioritized CSV worklist",
            label_pos=(1335, 926),
            label_style="accent",
            label_wrap=44,
            stroke="#0F6B5D",
        ),
    ]

    legend = [
        LegendItem("Raw Data & Policy Inputs", "input"),
        LegendItem("Deterministic Core Pipeline", "core"),
        LegendItem("ML Residual Drift Side-Channel", "ml"),
        LegendItem("Human-in-the-Loop Outputs & Recovery", "accent"),
    ]

    return DiagramSpec(
        name="system_architecture",
        title="Pre-Submission Medical Claim System Architecture",
        subtitle=(
            "How raw home-care billing exports are cleaned, verified against payer policies, "
            "and converted into safe fixes before submission."
        ),
        width=W,
        height=H,
        nodes=nodes,
        edges=edges,
        groups=groups,
        legend=legend,
    )


# --------------------------------------------------------- Diagram 2 builder
def build_claim_decision_flowchart() -> DiagramSpec:
    W, H = 1720.0, 1230.0

    groups = [
        GroupSpec(
            id="grp_b1",
            label="1. SCREEN & TRIAGE ALL 546 UNSUBMITTED CLAIMS",
            x=34,
            y=102,
            w=1652,
            h=228,
        ),
        GroupSpec(
            id="grp_b2",
            label="2. FILTER UNFIXABLE CLAIMS & OPERATIONAL HOLDS",
            x=34,
            y=384,
            w=1652,
            h=258,
        ),
        GroupSpec(
            id="grp_b3",
            label="3. PROPOSE EDIT, VERIFY TWICE & ROUTE",
            x=34,
            y=700,
            w=1652,
            h=468,
        ),
    ]

    nodes = [
        # ================= BAND 1 (y = 136..316, h = 180) =================
        # Center-out: Ready to Send (Left) <- No <- Decision 1 (Center) -> Yes -> Predict Denial (Right)
        NodeSpec(
            id="out_ready_send",
            kind="rect",
            x=50,
            y=136,
            w=476,
            h=180,
            style="accent",
            badge="CLEAN · 377 CLAIMS · $36,277.50",
            title="Ready to Send",
            body=(
                "Submit directly to the payer. One clean claim (C019010, $32.40) "
                "is still flagged for review if fixing an earlier claim uses its "
                "shared authorization units."
            ),
            wrap_chars=48,
            title_wrap_chars=36,
            body_fontsize=12.2,
            title_fontsize=14.4,
        ),
        NodeSpec(
            id="dec1_rules",
            kind="rect",
            x=602,
            y=136,
            w=516,
            h=180,
            style="decision",
            badge="START · DECISION 1 · 546 CLAIMS",
            title="Does the claim break any of the 10 payer rules?",
            body=(
                "Evaluates each unsubmitted claim on the merged submission timeline "
                "against EVV visits, unit caps, authorizations, modifiers, filing "
                "deadlines, and duplicates."
            ),
            wrap_chars=52,
            title_wrap_chars=42,
            body_fontsize=12.2,
            title_fontsize=14.2,
        ),
        NodeSpec(
            id="proc1_waterfall",
            kind="rect",
            x=1194,
            y=136,
            w=476,
            h=180,
            style="core",
            badge="STEP · PAYER WATERFALL",
            title="Predict Primary Denial & Keep Broken Rules",
            body=(
                "Applies each payer's learned priority order (Northwind, Harbor, or "
                "Summit) to predict the denial code, while retaining every broken "
                "rule for fix generation."
            ),
            wrap_chars=48,
            title_wrap_chars=38,
            body_fontsize=12.2,
            title_fontsize=14.2,
        ),
        # ================= BAND 2 (y = 418..628, h = 210) =================
        # Hard Stop (Col 1) <- Yes <- Decision 2 (Col 2) -> No -> Decision 3 (Col 3) -> Yes -> Hold (Col 4)
        NodeSpec(
            id="out_hard_stop",
            kind="rect",
            x=50,
            y=418,
            w=346,
            h=210,
            style="denied",
            badge="HARD STOP · 59 CLAIMS · $5,890",
            title="Do Not Bill — Hard Stop",
            body=(
                "Block submission immediately. No edit on the claim can make it "
                "payable, so fix advice is withheld."
            ),
            wrap_chars=34,
            title_wrap_chars=28,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="dec2_unfixable",
            kind="rect",
            x=462,
            y=418,
            w=368,
            h=210,
            style="decision",
            badge="DECISION 2 · HARD-STOP CHECK",
            title="Is the denial unfixable on the claim?",
            body=(
                "Checks for missed timely filing deadline, duplicate of a paid or "
                "unsubmitted claim, or zero billable units remaining."
            ),
            wrap_chars=36,
            title_wrap_chars=30,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="dec3_ops_hold",
            kind="rect",
            x=896,
            y=418,
            w=368,
            h=210,
            style="decision",
            badge="DECISION 3 · OPS-HOLD CHECK",
            title="Needs EVV or authorization work first?",
            body=(
                "Checks whether clearing the claim requires an unverified EVV visit "
                "confirmation, a missing active authorization, or zero balance."
            ),
            wrap_chars=36,
            title_wrap_chars=30,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="out_hold",
            kind="rect",
            x=1330,
            y=418,
            w=340,
            h=210,
            style="hold",
            badge="HOLD · 30 CLAIMS · $3,237",
            title="Needs EVV or Auth — Hold",
            body=(
                "Hold billing until care coordinators verify the caregiver visit "
                "in EVV or obtain a valid or extended payer authorization."
            ),
            wrap_chars=34,
            title_wrap_chars=28,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        # ================= BAND 3 (y = 736..1154) =================
        # Row 3 Top (y = 736..936, h = 200): Propose & Gate 1 (Left), Gate 2 (Center), Auto-Fix (Top-Right)
        NodeSpec(
            id="proc2_gate1",
            kind="rect",
            x=50,
            y=736,
            w=440,
            h=200,
            style="core",
            badge="GATE 1 · SINGLE-CLAIM CHECK",
            title="Propose Edit & Re-Check Claim Alone",
            body=(
                "Builds the deterministic edit (attach auth, set modifier, mark "
                "corrected code 7, or cap units) and re-runs all 10 rules; "
                "failures escalate to manual hold."
            ),
            wrap_chars=44,
            title_wrap_chars=36,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="gate2_batch",
            kind="rect",
            x=570,
            y=736,
            w=458,
            h=200,
            style="decision",
            badge="GATE 2 · FULL-BATCH CHECK",
            title="Does fixing this claim drain shared units needed later?",
            body=(
                "Applies all proposed edits together and re-scores the shared "
                "timeline to detect cross-claim authorization balance tradeoffs "
                "before counting revenue."
            ),
            wrap_chars=46,
            title_wrap_chars=38,
            body_fontsize=12.2,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="out_autofix",
            kind="rect",
            x=1162,
            y=736,
            w=508,
            h=186,
            style="accent",
            badge="AUTO-FIX · 11 CLAIMS · $948.80",
            title="Ready to Fix — Auto-Fix",
            body=(
                "Safe automatic edit (required Harbor modifier or unique valid "
                "authorization) preserving the full billed amount with zero "
                "revenue lost or tradeoffs."
            ),
            wrap_chars=51,
            title_wrap_chars=38,
            body_fontsize=12.2,
            title_fontsize=14.2,
        ),
        # Row 3 Bottom (y = 950..1154): Summary Accounting (Bottom-Left), Tradeoff (Bottom-Center), Needs Approval (Bottom-Right)
        NodeSpec(
            id="box_summary",
            kind="rect",
            x=50,
            y=980,
            w=390,
            h=174,
            style="summary",
            badge="PORTFOLIO TOTAL · 546 CLAIMS",
            title="$7,143.80 Net Recoverable",
            body=(
                "377 clean ($36,277.50) + 59 hard stop + 30 hold + 80 fixable "
                "(11 auto-fix $948.80 + 69 approval $6,227.40 minus $32.40 "
                "harmed clean claim)."
            ),
            wrap_chars=38,
            title_wrap_chars=30,
            body_fontsize=12.0,
            title_fontsize=14.2,
        ),
        NodeSpec(
            id="out_tradeoff",
            kind="rect",
            x=470,
            y=980,
            w=558,
            h=174,
            style="hold",
            badge="TRADEOFF · 2 CONFLICTS CAUGHT",
            title="Escalate Shared-Balance Tradeoff",
            body=(
                "Example: fixing C019627 drains units needed by C019010. Require "
                "approval on the causing fix, subtract $32.40 from net recovery, "
                "and prompt an auth extension or choice."
            ),
            wrap_chars=57,
            title_wrap_chars=42,
            body_fontsize=12.1,
            title_fontsize=14.0,
        ),
        NodeSpec(
            id="out_approval",
            kind="rect",
            x=1162,
            y=952,
            w=508,
            h=202,
            style="hold",
            badge="APPROVAL · 69 CLAIMS · $6,227.40",
            title="Needs Approval",
            body=(
                "Billing manager reviews and approves unit write-downs, corrected "
                "resubmissions, or authorization choices (including escalated "
                "tradeoffs). Total net recoverable across all fixes: $7,143.80."
            ),
            wrap_chars=51,
            title_wrap_chars=38,
            body_fontsize=12.2,
            title_fontsize=14.2,
        ),
    ]

    edges = [
        # Decision 1 -> No -> Ready to Send (left)
        EdgeSpec(
            id="f_d1_no",
            src="dec1_rules",
            dst="out_ready_send",
            points=[(602, 226), (526, 226)],
            label="No\n(377)",
            label_pos=(564, 226),
            label_style="accent",
            label_wrap=10,
            stroke="#0F6B5D",
        ),
        # Decision 1 -> Yes -> Predict Denial (right)
        EdgeSpec(
            id="f_d1_yes",
            src="dec1_rules",
            dst="proc1_waterfall",
            points=[(1118, 226), (1194, 226)],
            label="Yes\n(169)",
            label_pos=(1156, 226),
            label_style="neutral",
            label_wrap=10,
        ),
        # Predict Denial (Band 1 Right) -> Decision 2 (Band 2 Col 2)
        EdgeSpec(
            id="f_p1_d2",
            src="proc1_waterfall",
            dst="dec2_unfixable",
            points=[(1432, 316), (1432, 356), (646, 356), (646, 418)],
            label="169 flagged claims with predicted denial codes & broken rules",
            label_pos=(1040, 356),
            label_wrap=64,
        ),
        # Decision 2 -> Yes -> Hard Stop (left)
        EdgeSpec(
            id="f_d2_yes",
            src="dec2_unfixable",
            dst="out_hard_stop",
            points=[(462, 523), (396, 523)],
            label="Yes\n(59)",
            label_pos=(429, 523),
            label_style="denied",
            label_wrap=10,
            stroke="#B42318",
        ),
        # Decision 2 -> No -> Decision 3 (right)
        EdgeSpec(
            id="f_d2_no",
            src="dec2_unfixable",
            dst="dec3_ops_hold",
            points=[(830, 523), (896, 523)],
            label="No\n(110)",
            label_pos=(863, 523),
            label_style="neutral",
            label_wrap=10,
        ),
        # Decision 3 -> Yes -> Hold (right)
        EdgeSpec(
            id="f_d3_yes",
            src="dec3_ops_hold",
            dst="out_hold",
            points=[(1264, 523), (1330, 523)],
            label="Yes\n(30)",
            label_pos=(1297, 523),
            label_style="hold",
            label_wrap=10,
            stroke="#9A5B00",
        ),
        # Decision 3 (Band 2 Col 3) -> Propose & Gate 1 (Band 3 Left; x = 462 clears Band 3 header cleanly)
        EdgeSpec(
            id="f_d3_p2",
            src="dec3_ops_hold",
            dst="proc2_gate1",
            points=[(1080, 628), (1080, 670), (462, 670), (462, 736)],
            label="No — 80 claims eligible for automated or reviewed edits",
            label_pos=(790, 670),
            label_style="accent",
            label_wrap=60,
            stroke="#0F6B5D",
        ),
        # Propose & Gate 1 -> Gate 2 (right)
        EdgeSpec(
            id="f_g1_g2",
            src="proc2_gate1",
            dst="gate2_batch",
            points=[(490, 836), (570, 836)],
            label="Passes\n10 rules",
            label_pos=(530, 836),
            label_style="accent",
            label_wrap=12,
            stroke="#0F6B5D",
        ),
        # Gate 2 -> Yes -> Shared-Balance Tradeoff (down)
        EdgeSpec(
            id="f_g2_yes",
            src="gate2_batch",
            dst="out_tradeoff",
            points=[(799, 936), (799, 980)],
            label="Yes (2 conflicts)",
            label_pos=(799, 956),
            label_style="hold",
            label_wrap=20,
            stroke="#9A5B00",
        ),
        # Gate 2 -> No (Full revenue) -> Auto-Fix (top-right)
        EdgeSpec(
            id="f_g2_auto",
            src="gate2_batch",
            dst="out_autofix",
            points=[(1028, 814), (1162, 814)],
            label="No · Full\nrevenue",
            label_pos=(1095, 814),
            label_style="accent",
            label_wrap=14,
            stroke="#0F6B5D",
        ),
        # Gate 2 -> No (Write-down / choice) -> Needs Approval (bottom-right)
        EdgeSpec(
            id="f_g2_appr",
            src="gate2_batch",
            dst="out_approval",
            points=[(1028, 896), (1095, 896), (1095, 1006), (1162, 1006)],
            label="No · Write-down\nor choice",
            label_pos=(1095, 954),
            label_style="hold",
            label_wrap=18,
            stroke="#9A5B00",
        ),
        # Shared-Balance Tradeoff -> Needs Approval (dashed escalation)
        EdgeSpec(
            id="f_tr_appr",
            src="out_tradeoff",
            dst="out_approval",
            points=[(1028, 1094), (1162, 1094)],
            label="Escalated\nto review",
            label_pos=(1095, 1094),
            label_style="hold",
            label_wrap=14,
            stroke="#9A5B00",
            dashed=True,
        ),
    ]

    legend = [
        LegendItem("Decision / Verification Gate", "decision"),
        LegendItem("Processing Step", "core"),
        LegendItem("Clean / Safe Auto-Fix (Full Revenue)", "accent"),
        LegendItem("Hold / Tradeoff / Manager Approval", "hold"),
        LegendItem("Hard Stop — Do Not Bill", "denied"),
    ]

    return DiagramSpec(
        name="claim_decision_flowchart",
        title="Claim Review & Counterfactual Fix Decision Flowchart",
        subtitle=(
            "Step-by-step decision path for each of the 546 unsubmitted home-care claims "
            "before it is sent to the payer."
        ),
        width=W,
        height=H,
        nodes=nodes,
        edges=edges,
        groups=groups,
        legend=legend,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [build_system_architecture(), build_claim_decision_flowchart()]
    for spec in specs:
        exc_path = OUT_DIR / f"{spec.name}.excalidraw"
        png_path = OUT_DIR / f"{spec.name}.png"
        pdf_path = OUT_DIR / f"{spec.name}.pdf"
        export_excalidraw(spec, exc_path)
        render_diagram(spec, png_path, pdf_path)
        print(f"Wrote: {exc_path.relative_to(ROOT)}, {png_path.relative_to(ROOT)}, {pdf_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
