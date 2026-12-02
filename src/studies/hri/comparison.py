"""What changes in the cutoff decision if HRI replaces b2_ever_h6 as the risk indicator.

Reads three completed pipeline runs on the SAME population (the experiment of 2026-12-02 on the
pooled PL known no-premium segments):

- ``b2``: optimised on b2 at its comfort-zone target;
- ``hri``: optimised on HRI at its comfort-zone target;
- ``hri_equal``: optimised on HRI with a fine risk step, whose frontier gives the HRI-optimal
  decision at the level of exigency of the b2 decision.

Every decision is evaluated on ONE surface, the cell summary of the ``hri`` run: it is the only
one where both indicators are shrunk (``booked_risk_shrinkage_strength``) and the rejected
demand carries a modelled HRI. A b2-optimised run reports its own HRI with raw booked cells and
no HRI on the swap-in, so its HRI column is not comparable and is never used here.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

B2_MULTIPLIER = 7.0
#: How far above the b2 decision's HRI a frontier point may sit and still count as "the same
#: level of exigency". The frontier is a set of discrete points, not a curve.
EQUAL_LEVEL_TOLERANCE = 0.002


@dataclass(frozen=True)
class Decision:
    """A set of accepted cells valued on the common surface and on the out-of-time cohort."""

    name: str
    cells: int
    production: float
    swap_in: float
    b2_pct: float
    hri_pct: float
    mr_b2_pct: float = float("nan")
    mr_hri_pct: float = float("nan")
    mr_production: float = float("nan")


def _rate(num: float, den: float, scale: float) -> float:
    return float(scale * num / den) if den > 0 else float("nan")


def value_cells(cells: pd.DataFrame, name: str = "") -> Decision:
    """Production and both indicators of a set of cells (booked + reject-inferred sums)."""
    return Decision(
        name=name,
        cells=len(cells),
        production=float(cells["oa_amt_h0"].sum()),
        swap_in=float(cells["oa_amt_h0_rep"].sum()) if "oa_amt_h0_rep" in cells else float("nan"),
        b2_pct=_rate(cells["todu_30ever_h6"].sum(), cells["todu_amt_pile_h6"].sum(), 100 * B2_MULTIPLIER),
        hri_pct=_rate(cells["h_num_h6"].sum(), cells["h_den_h6"].sum(), 100),
    )


def accepted_flags(cells: pd.DataFrame, accepted: pd.DataFrame, variables: list[str]) -> np.ndarray:
    return cells.set_index(variables).index.isin(accepted.set_index(variables).index)


def _with_out_of_time(decision: Decision, mr_cells: pd.DataFrame) -> Decision:
    """Add the realised (booked, raw) indicators of the same cells on the MR cohort."""
    return Decision(
        **{
            **decision.__dict__,
            "mr_b2_pct": _rate(
                mr_cells["todu_30ever_h6_boo"].sum(), mr_cells["todu_amt_pile_h6_boo"].sum(), 100 * B2_MULTIPLIER
            ),
            "mr_hri_pct": _rate(mr_cells["h_num_h6_boo"].sum(), mr_cells["h_den_h6_boo"].sum(), 100),
            "mr_production": float(mr_cells["oa_amt_h0_boo"].sum()),
        }
    )


def equal_level_point(frontier: pd.DataFrame, hri_level: float) -> pd.Series | None:
    """The most productive HRI-frontier point at (within tolerance of) *hri_level*."""
    reachable = frontier[frontier["hri_h6"] <= hri_level * (1 + EQUAL_LEVEL_TOLERANCE)]
    return None if reachable.empty else reachable.loc[reachable["oa_amt_h0"].idxmax()]


def compare(runs_dir: Path, segment: str, b2: str = "A", hri: str = "B", hri_equal: str = "C2") -> dict:
    """Everything the deck quotes, computed from the three run directories."""

    def data(run: str) -> Path:
        return runs_dir / run / segment / "data"

    accepted_b2 = pd.read_csv(data(b2) / "accepted_cells_base.csv")
    accepted_hri = pd.read_csv(data(hri) / "accepted_cells_base.csv")
    variables = list(accepted_b2.columns)
    surface = pd.read_csv(data(hri) / "data_summary_desagregado_base.csv")
    mr = pd.read_csv(data(hri) / "data_summary_desagregado_mr_base.csv")
    in_b2, in_hri = accepted_flags(surface, accepted_b2, variables), accepted_flags(surface, accepted_hri, variables)

    d_b2 = _with_out_of_time(value_cells(surface[in_b2], "b2"), mr[accepted_flags(mr, accepted_b2, variables)])
    d_hri = _with_out_of_time(value_cells(surface[in_hri], "hri"), mr[accepted_flags(mr, accepted_hri, variables)])
    point = equal_level_point(pd.read_csv(data(hri_equal) / "efficient_frontier_base.csv"), d_b2.hri_pct)

    def target(run: str, key: str) -> float:
        config = tomllib.loads((runs_dir / run / segment / "config_segment.toml").read_text(encoding="utf-8"))
        return float(config.get("preprocessing", config)[key])

    booked = surface[(surface["todu_amt_pile_h6_boo"] > 0) & (surface["h_den_h6_boo"] > 0)]
    cell_b2 = booked["todu_30ever_h6_boo"] / booked["todu_amt_pile_h6_boo"]
    cell_hri = booked["h_num_h6_boo"] / booked["h_den_h6_boo"]
    return {
        "variables": variables,
        "surface": surface.assign(in_b2=in_b2, in_hri=in_hri),
        "population": value_cells(surface.assign(oa_amt_h0=surface["oa_amt_h0_boo"]), "population"),
        "actual_b2_pct": _rate(booked["todu_30ever_h6_boo"].sum(), booked["todu_amt_pile_h6_boo"].sum(), 700),
        "actual_hri_pct": _rate(booked["h_num_h6_boo"].sum(), booked["h_den_h6_boo"].sum(), 100),
        "actual_production": float(surface["oa_amt_h0_boo"].sum()),
        "b2": d_b2,
        "hri": d_hri,
        "equal": None
        if point is None
        else {
            "production": float(point["oa_amt_h0"]),
            "b2_pct": float(point["b2_ever_h6"]),
            "hri_pct": float(point["hri_h6"]),
        },
        "target_b2": target(b2, "optimum_risk"),
        "target_hri": target(hri, "optimum_hri"),
        "groups": {
            "both": value_cells(surface[in_b2 & in_hri], "both"),
            "only_b2": value_cells(surface[in_b2 & ~in_hri], "only_b2"),
            "only_hri": value_cells(surface[~in_b2 & in_hri], "only_hri"),
        },
        "rank_correlation": float(cell_b2.corr(cell_hri, method="spearman")),
        "booked_cells": len(booked),
        "mr_actual_hri_pct": _rate(mr["h_num_h6_boo"].sum(), mr["h_den_h6_boo"].sum(), 100),
        "mr_actual_b2_pct": _rate(mr["todu_30ever_h6_boo"].sum(), mr["todu_amt_pile_h6_boo"].sum(), 700),
    }
