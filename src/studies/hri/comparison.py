"""What changes in the cutoff decision if HRI replaces b2_ever_h6 as the risk indicator.

Reads two completed pipeline runs on the SAME population (the experiment of 2026-12-02 on the
pooled PL known no-premium segments):

- ``b2``: optimised on b2 at its comfort-zone target;
- ``hri``: optimised on HRI at its comfort-zone target.

A third decision isolates the effect of the indicator from the effect of its target: the
HRI-optimal decision at EXACTLY the HRI of the b2 decision. It is solved here with the
pipeline's MILP on the common surface. Reading it off a third run's saved frontier does not
work: that frontier is thinned to a few hundred points and skipped the level needed (the
nearest saved point was 0.001 pp looser and overstated the effect).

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


def descending_variables(config: dict, variables: list[str]) -> list[str] | None:
    """Variables whose higher bin is safer, from the run's explicit ``directions``.

    ``None`` when a direction is not explicit: the pipeline then infers it from the data, and
    the monotonicity of the run cannot be rebuilt from its config alone.
    """
    directions = config.get("directions", {})
    if any(directions.get(v) not in (-1, 1) for v in variables):
        return None
    return [v for v in variables if directions[v] == -1]


def solve_hri_at_level(
    surface: pd.DataFrame, variables: list[str], inv_vars: list[str], hri_level: float
) -> np.ndarray | None:
    """Accepted flags (aligned with *surface*) of the HRI-optimal decision with HRI <= *hri_level*."""
    from src.optimize.optimization_utils import CellGrid, milp_solve_cutoffs

    grid = CellGrid.from_summary(surface, variables)
    mask = milp_solve_cutoffs(grid, hri_level, inv_vars, 1.0, risk_num_col="h_num_h6", risk_den_col="h_den_h6")
    if mask is None:
        return None
    accepted = grid.cell_data.loc[np.asarray(mask) == 1, variables]
    return accepted_flags(surface, accepted, variables)


def compare(runs_dir: Path, segment: str, b2: str = "A", hri: str = "B") -> dict:
    """Everything the deck quotes, computed from the two run directories."""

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

    def config(run: str) -> dict:
        raw = tomllib.loads((runs_dir / run / segment / "config_segment.toml").read_text(encoding="utf-8"))
        return raw.get("preprocessing", raw)

    # Same exigency as the b2 decision, chosen with HRI: the indicator's effect on its own.
    inv_vars = descending_variables(config(hri), variables)
    in_equal = None if inv_vars is None else solve_hri_at_level(surface, variables, inv_vars, d_b2.hri_pct)
    d_equal = None
    if in_equal is not None:
        mr_equal = mr[accepted_flags(mr, surface.loc[in_equal, variables], variables)]
        d_equal = _with_out_of_time(value_cells(surface[in_equal], "hri_equal"), mr_equal)

    def target(run: str, key: str) -> float:
        return float(config(run)[key])

    booked = surface[(surface["todu_amt_pile_h6_boo"] > 0) & (surface["h_den_h6_boo"] > 0)]
    cell_b2 = booked["todu_30ever_h6_boo"] / booked["todu_amt_pile_h6_boo"]
    cell_hri = booked["h_num_h6_boo"] / booked["h_den_h6_boo"]
    return {
        "variables": variables,
        "surface": surface.assign(in_b2=in_b2, in_hri=in_hri, in_equal=False if in_equal is None else in_equal),
        "population": value_cells(surface.assign(oa_amt_h0=surface["oa_amt_h0_boo"]), "population"),
        "actual_b2_pct": _rate(booked["todu_30ever_h6_boo"].sum(), booked["todu_amt_pile_h6_boo"].sum(), 700),
        "actual_hri_pct": _rate(booked["h_num_h6_boo"].sum(), booked["h_den_h6_boo"].sum(), 100),
        "actual_production": float(surface["oa_amt_h0_boo"].sum()),
        "b2": d_b2,
        "hri": d_hri,
        "equal": d_equal,
        "target_b2": target(b2, "optimum_risk"),
        "target_hri": target(hri, "optimum_hri"),
        "groups": {
            "both": value_cells(surface[in_b2 & in_hri], "both"),
            "only_b2": value_cells(surface[in_b2 & ~in_hri], "only_b2"),
            "only_hri": value_cells(surface[~in_b2 & in_hri], "only_hri"),
        },
        # Against the equal-exigency decision: the cells the indicator alone moves.
        "groups_equal": None
        if in_equal is None
        else {
            "both": value_cells(surface[in_b2 & in_equal], "both"),
            "only_b2": value_cells(surface[in_b2 & ~in_equal], "only_b2"),
            "only_hri": value_cells(surface[~in_b2 & in_equal], "only_hri"),
        },
        "higher_is_safer": set(inv_vars or []),
        "rank_correlation": float(cell_b2.corr(cell_hri, method="spearman")),
        "booked_cells": len(booked),
        "mr_actual_hri_pct": _rate(mr["h_num_h6_boo"].sum(), mr["h_den_h6_boo"].sum(), 100),
        "mr_actual_b2_pct": _rate(mr["todu_30ever_h6_boo"].sum(), mr["todu_amt_pile_h6_boo"].sum(), 700),
        "hri_ci": hri_interval(data(hri)),
    }


def hri_interval(run_data: Path) -> tuple[float, float] | None:
    """The 95% interval of the HRI of a run's own decision (in %), or ``None`` for a run made
    before the pipeline computed it."""
    path = run_data / "risk_production_summary_table_base.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    optimum = table[table["Metric"] == "Optimum selected"]
    if optimum.empty or not {"hri_ci_lower", "hri_ci_upper"} <= set(table.columns):
        return None
    lower, upper = float(optimum["hri_ci_lower"].iloc[0]), float(optimum["hri_ci_upper"].iloc[0])
    return None if pd.isna(lower) or pd.isna(upper) else (lower, upper)


def segment_equivalences(b2_dir: Path, hri_dir: Path) -> pd.DataFrame:
    """For every optimised segment, the HRI of the decision its b2 target gives today.

    *b2_dir* and *hri_dir* are two batch runs of the same segments, one optimised on b2 and one
    on HRI. The b2 decision of each segment is valued on the HRI run's surface (see the module
    docstring). That HRI is the target that keeps today's exigency: the two indicators are not
    in a fixed proportion, so one conversion factor for every segment does not exist.
    Baseline segments (no optimisation) and segments missing from either run are skipped.
    """
    rows = []
    for seg_dir in sorted(p for p in b2_dir.iterdir() if (p / "config_segment.toml").exists()):
        config = tomllib.loads((seg_dir / "config_segment.toml").read_text(encoding="utf-8"))
        config = config.get("preprocessing", config)
        accepted_path = seg_dir / "data" / "accepted_cells_base.csv"
        surface_path = hri_dir / seg_dir.name / "data" / "data_summary_desagregado_base.csv"
        if config.get("baseline_mode") or not accepted_path.exists() or not surface_path.exists():
            continue
        accepted, surface = pd.read_csv(accepted_path), pd.read_csv(surface_path)
        decision = value_cells(surface[accepted_flags(surface, accepted, list(accepted.columns))], seg_dir.name)
        booked_b2 = _rate(
            surface["todu_30ever_h6_boo"].sum(), surface["todu_amt_pile_h6_boo"].sum(), 100 * B2_MULTIPLIER
        )
        booked_hri = _rate(surface["h_num_h6_boo"].sum(), surface["h_den_h6_boo"].sum(), 100)
        rows.append(
            {
                "segment": seg_dir.name,
                "target_b2": float(config["optimum_risk"]),
                "production": decision.production,
                "b2_pct": decision.b2_pct,
                "hri_pct": decision.hri_pct,
                "ratio": decision.hri_pct / decision.b2_pct,
                "booked_ratio": booked_hri / booked_b2,
            }
        )
    return pd.DataFrame(rows)
