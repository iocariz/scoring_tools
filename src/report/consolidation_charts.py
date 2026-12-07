"""Matplotlib renderings embedded in the consolidated Excel workbook.

Used by the "How We Got Here" sheet (src/report/consolidation.py): a production bridge
waterfall (Actual → swap-out → swap-in → Proposed), the same moves by segment, and
per-segment efficient-frontier small multiples with today's and the proposed point. Rendering is best-effort — callers
treat a None return as "skip the image, keep the sheet" (trust-layer rule: a missing
artifact shows a note, never crashes the workbook).

Colors reuse the workbook's design tokens. The red/green delta pair and the amber
chosen-point marker are kept in separate figures (amber vs red-coral fails the
normal-vision separation floor side-by-side), and every mark carries a direct text
label so identity never rides on color alone.
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from loguru import logger  # noqa: E402

# Workbook design tokens (see src/consolidation.py) on a white chart surface
_NAVY = "#1B2A4A"  # portfolio states (Actual / Proposed), frontier line
_RED = "#EC7063"  # production removed (swap-out)
_GREEN = "#58D68D"  # production added (swap-in)
_AMBER = "#F39C12"  # chosen point marker (never in the same figure as _RED)
_GREY = "#AEB6BF"  # connectors, grid, secondary text
_TEXT = "#2C3E50"

_M = 1e6


def _fmt_eur_m(v: float) -> str:
    return f"€{v / _M:,.1f}M"


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GREY)
    ax.tick_params(colors=_TEXT, labelsize=9)
    ax.yaxis.grid(True, color="#E8EAED", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def render_production_bridge(totals: dict, out_path: Path) -> Path | None:
    """Waterfall: Actual production → − swap-out → + swap-in → Proposed, with the
    portfolio risk % annotated under the two end states.

    ``totals`` needs actual/swap_out/swap_in/optimum production plus
    actual_risk_pct / optimum_risk_pct (the consolidated TOTAL row's fields).
    """
    try:
        actual = float(totals["actual_production"])
        out = float(totals["swap_out_production"])
        add = float(totals["swap_in_production"])
        proposed = float(totals["optimum_production"])
        risk_a = totals.get("actual_risk_pct")
        risk_p = totals.get("optimum_risk_pct")
    except (KeyError, TypeError, ValueError):
        logger.warning("Production bridge: TOTAL row lacks the required fields — skipping chart")
        return None

    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=150)
    fig.patch.set_facecolor("white")

    xs = [0, 1, 2, 3]
    kept = actual - out
    bars = [
        (0, 0.0, actual, _NAVY, _fmt_eur_m(actual)),
        (1, kept, out, _RED, f"− {_fmt_eur_m(out)}"),
        (2, kept, add, _GREEN, f"+ {_fmt_eur_m(add)}"),
        (3, 0.0, proposed, _NAVY, _fmt_eur_m(proposed)),
    ]
    for x, bottom, height, color, label in bars:
        ax.bar(x, height, bottom=bottom, width=0.58, color=color, zorder=3)
        ax.annotate(
            label,
            (x, bottom + height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=_TEXT,
        )
    # dashed connectors carry the running level across bars
    ax.hlines(actual, 0.29, 1 - 0.29, color=_GREY, linestyle=(0, (3, 2)), linewidth=1, zorder=2)
    ax.hlines(kept, 1 - 0.29, 2 - 0.29, color=_GREY, linestyle=(0, (3, 2)), linewidth=1, zorder=2)
    ax.hlines(kept + add, 2 + 0.29, 3 + 0.29, color=_GREY, linestyle=(0, (3, 2)), linewidth=1, zorder=2)

    def _state(label: str, risk) -> str:
        return f"{label}\nrisk {risk:.2f}%" if pd.notna(risk) else label

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [
            _state("Today's portfolio", risk_a),
            "Stop lending here\n(high-risk cells)",
            "Newly approved\n(safe cells)",
            _state("Proposed portfolio", risk_p),
        ],
        fontsize=9.5,
        color=_TEXT,
    )
    ax.set_ylabel("Production (€)", fontsize=9.5, color=_TEXT)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / _M:,.0f}M")
    ax.set_ylim(0, max(actual, kept + add, proposed) * 1.16)
    _style_axes(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def _is_number(value) -> bool:
    return value is not None and not isinstance(value, str) and pd.notna(value)


def render_segment_bridge(rows: list[dict], out_path: Path) -> Path | None:
    """One bar pair per segment: production removed (left, red) and added (right, green), with the
    net change written beside it — the total bridge split into who it comes from.

    Each row: {name, actual, swap_out, swap_in} in €. Segments are ordered by net change, the
    largest reduction on top; a segment where nothing moves reads "kept as today".
    """
    rows = [r for r in rows if _is_number(r.get("swap_out")) and _is_number(r.get("swap_in"))]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: r["swap_in"] - r["swap_out"], reverse=True)  # barh draws bottom-up

    fig, ax = plt.subplots(figsize=(8.8, 1.3 + 0.46 * len(rows)), dpi=150)
    fig.patch.set_facecolor("white")
    left, right = bridge_limits(rows)
    for y, row in enumerate(rows):
        out, add = row["swap_out"] / _M, row["swap_in"] / _M
        net = add - out
        ax.barh(y, -out, height=0.6, color=_RED, zorder=3)
        ax.barh(y, add, height=0.6, color=_GREEN, zorder=3)
        if out > 0:
            ax.annotate(f"− {_fmt_eur_m(row['swap_out'])}", (-out, y), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=_TEXT)  # fmt: skip
        if add > 0:
            ax.annotate(f"+ {_fmt_eur_m(row['swap_in'])}", (add, y), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.5, color=_TEXT)  # fmt: skip
        if row.get("unchanged", out == 0 and add == 0):
            summary = "kept as today"
        else:
            actual = row.get("actual")
            pct = 100 * net * _M / actual if _is_number(actual) and actual > 0 else None
            share = f" ({'+' if pct >= 0 else '−'}{abs(pct):.1f}%)" if pct is not None else ""
            summary = f"net {'+' if net >= 0 else '−'} €{abs(net):,.1f}M{share}"
        ax.text(1.02, y, summary, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=_TEXT)  # fmt: skip
    ax.axvline(0, color=_GREY, linewidth=1, zorder=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=9, color=_TEXT)
    ax.set_xlim(-left, right)
    decimals = 0 if max(left, right) >= 5 else 1  # small moves would all read "0M"
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):,.{decimals}f}M")
    ax.set_xlabel("production removed (left)  ·  production added (right), €", fontsize=8.5, color=_GREY)
    _style_axes(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color="#E8EAED", linewidth=0.8, zorder=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


_BRIDGE_LABEL_ROOM = 1.35  # each side of the bridge leaves room for the figure beside its longest bar
_BRIDGE_MIN_SIDE = 0.25  # ...and a side with little or nothing on it keeps a quarter of the other's width


def bridge_limits(rows: list[dict]) -> tuple[float, float]:
    """Width (in €M) of the removed (left) and added (right) sides of the per-segment bridge.

    Each side is sized on its own longest bar: sizing both on the largest removal clipped the
    bar — and lost the figure — of a segment that adds more than 0.75x that amount.
    """
    removed = max((abs(r["swap_out"]) for r in rows), default=0.0) / _M
    added = max((abs(r["swap_in"]) for r in rows), default=0.0) / _M
    floor = _BRIDGE_MIN_SIDE * max(removed, added) * _BRIDGE_LABEL_ROOM or 1.0
    return max(removed * _BRIDGE_LABEL_ROOM, floor), max(added * _BRIDGE_LABEL_ROOM, floor)


_WINDOW_FACTOR = 1.5  # the panel shows the frontier up to 1.5x the furthest point of interest
_WINDOW_MARGIN = 1.05  # ...and never cuts a point of interest that lies beyond the frontier's end


def frontier_window(xs: list[float], decision: list, today=None) -> float:
    """Right edge of a frontier panel: close to the decision instead of the whole curve.

    A frontier runs to several times the risk target (10% for a 1.2% target), which squeezes the
    region where the decision is taken into the panel's left edge. The panel shows the curve up to
    1.5x the *decision* risks (target, proposed) and always keeps *today*'s risk in view, even
    beyond the frontier's end; with nothing to anchor on, the whole curve is shown.
    """
    decision = [float(a) for a in decision if _is_number(a)]
    edges = [min(max(xs), _WINDOW_FACTOR * max(decision))] if decision else []
    edges += [_WINDOW_MARGIN * float(a) for a in [*decision, today] if _is_number(a)]
    return max(edges) if edges else max(xs)


def _point_text(symbol: str, label: str, production, risk) -> str:
    return f"{symbol} {label} {_fmt_eur_m(production)} @ {risk:.2f}%"


def render_frontier_small_multiples(specs: list[dict], out_path: Path, ncols: int = 3) -> Path | None:
    """One panel per segment: the efficient frontier (risk % vs production €M) as a navy curve, the
    risk target as a dashed vertical, today's portfolio as a hollow circle and the proposed policy
    as an amber star — "from where we are to the most production left of the target".

    Each spec: {name, risk (sequence, %), production (sequence, €), chosen_risk, chosen_production,
    target (optional), actual_risk / actual_production (optional: today's portfolio)}. The figures
    of both points go in a line under the title — beside the marks they collided with the curve.
    """
    specs = [s for s in specs if len(s.get("risk", [])) >= 2]
    if not specs:
        return None
    nrows = (len(specs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.2 * nrows), dpi=150, squeeze=False)
    fig.patch.set_facecolor("white")

    for i, spec in enumerate(specs):
        ax = axes[i // ncols][i % ncols]
        target = spec.get("target")
        cr, cp = spec.get("chosen_risk"), spec.get("chosen_production")
        ar, ap = spec.get("actual_risk"), spec.get("actual_production")
        has_chosen, has_actual = _is_number(cr) and _is_number(cp), _is_number(ar) and _is_number(ap)

        pts = sorted(zip(spec["risk"], spec["production"], strict=True))
        x_hi = frontier_window([p[0] for p in pts], [target, cr if has_chosen else None], ar if has_actual else None)
        visible = [p for p in pts if p[0] <= x_hi]
        pts = visible if len(visible) >= 2 else pts
        xs = [p[0] for p in pts]
        ys = [p[1] / _M for p in pts]
        ax.plot(xs, ys, color=_NAVY, linewidth=2, zorder=3)

        if _is_number(target):
            t = float(target)
            ax.axvline(t, color=_GREY, linestyle=(0, (4, 3)), linewidth=1.4, zorder=2)
            on_right_half = t > (xs[0] + x_hi) / 2  # the label goes on the side with room
            ax.text(t, 0.97, f"target {t:.2g}% " if on_right_half else f" target {t:.2g}%",
                    transform=ax.get_xaxis_transform(), ha="right" if on_right_half else "left", va="top",
                    fontsize=8, color=_GREY)  # fmt: skip
        summary = []
        if has_actual:
            ax.plot([ar], [ap / _M], marker="o", markersize=8, markerfacecolor="white", markeredgecolor=_NAVY,
                    markeredgewidth=1.8, linestyle="none", zorder=4)  # fmt: skip
            summary.append(_point_text("○", "today", ap, ar))
        if has_chosen:
            ax.plot([cr], [cp / _M], marker="*", markersize=15, color=_AMBER, markeredgecolor="white", zorder=5)
            summary.append(_point_text("★", "proposed", cp, cr))
        ax.set_title(spec["name"], fontsize=9.5, color=_TEXT, fontweight="bold", pad=20)
        ax.text(0.5, 1.035, "   →   ".join(summary), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, color=_TEXT)  # fmt: skip
        ax.set_xlabel("risk b2_ever_h6 (%)", fontsize=8, color=_GREY)
        ax.set_ylabel("production (€M)", fontsize=8, color=_GREY)
        _style_axes(ax)

    for j in range(len(specs), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path
