"""Does ordering the cells by HRI hold on the later cohort? (check of 2026-12-12)

At equal in-sample exigency the HRI ordering buys production over the b2 one. Whether that is
real is read on the loans booked after the study period (MR cohort, matured HRI outcomes only):

* the cells each ordering alone accepts, before and after;
* the paired difference in realised HRI between the two decisions (same loans resampled);
* a ladder of decisions per ordering, each valued on the later cohort, giving the production
  each ordering reaches for the SAME realised HRI — the like-for-like comparison, since two
  decisions with equal in-sample HRI need not have equal HRI afterwards.

Needs the loan-level artifacts a full run saves (``data_clean.parquet`` / ``data_booked.parquet``);
without them the check is skipped.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.constants import StatusName
from src.studies.hri.comparison import B2_MULTIPLIER, accepted_flags

NUM, DEN = "h_num_h6", "h_den_h6"
LEVEL_STEP = 0.05
#: Ladder around each target, in steps of ``LEVEL_STEP``.
B2_STEPS = range(-6, 7)
HRI_STEPS = range(-5, 7)
#: Realised-HRI ceilings the two orderings are compared at: the HRI target and the steps above it.
CAP_STEPS = range(0, 6)
N_BOOTSTRAP = 2000
SEED = 42


@dataclass(frozen=True)
class CellGroup:
    """A set of cells read on booked loans with a matured HRI outcome."""

    loans: int
    events: int
    hri_pct: float


def _matured(loans: pd.DataFrame) -> pd.DataFrame:
    """Booked loans with HRI exposure; the numerator is sparse (missing = no event)."""
    booked = loans[(loans["status_name"] == StatusName.BOOKED.value) & (loans[DEN].fillna(0) > 0)]
    return booked.assign(**{NUM: booked[NUM].fillna(0.0)})


def load_cohorts(run_dir: Path, variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(study-period loans, later-cohort loans) with a matured HRI, or ``None`` without the artifacts."""
    data = run_dir / "data"
    paths = (data / "data_booked.parquet", data / "data_clean.parquet", run_dir / "config_segment.toml")
    if not all(p.exists() for p in paths):
        return None
    raw = tomllib.loads(paths[2].read_text(encoding="utf-8"))
    config = raw.get("preprocessing", raw)
    if "date_ini_book_obs_mr" not in config or "date_fin_book_obs_mr" not in config:
        return None
    columns = [*variables, "mis_date", "status_name", NUM, DEN]
    later = pd.read_parquet(paths[1], columns=columns)
    dates = pd.to_datetime(later["mis_date"])
    window = (dates >= pd.Timestamp(config["date_ini_book_obs_mr"])) & (
        dates <= pd.Timestamp(config["date_fin_book_obs_mr"])
    )
    study = pd.read_parquet(paths[0], columns=[c for c in columns if c != "mis_date"])
    return _matured(study), _matured(later[window])


def read_group(loans: pd.DataFrame, cells: pd.DataFrame, variables: list[str]) -> CellGroup:
    inside = loans[accepted_flags(loans, cells, variables)] if len(cells) else loans.iloc[:0]
    exposure = float(inside[DEN].sum())
    return CellGroup(
        loans=len(inside),
        events=int((inside[NUM] > 0).sum()),
        hri_pct=float(100 * inside[NUM].sum() / exposure) if exposure > 0 else float("nan"),
    )


def paired_difference(loans: pd.DataFrame, in_a: np.ndarray, in_b: np.ndarray) -> dict | None:
    """Bootstrap of HRI(b) − HRI(a) on the same resampled loans (the decisions share most of them)."""
    if not in_a.any() or not in_b.any():
        return None
    rng = np.random.default_rng(SEED)
    num, den = loans[NUM].to_numpy(), loans[DEN].to_numpy()
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(loans), len(loans))
        n, d, a, b = num[idx], den[idx], in_a[idx], in_b[idx]
        if d[a].sum() > 0 and d[b].sum() > 0:
            diffs.append(100 * (n[b].sum() / d[b].sum() - n[a].sum() / d[a].sum()))
    if not diffs:
        return None
    values = np.asarray(diffs)
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {"lower": float(lower), "upper": float(upper), "share_b_worse": float((values > 0).mean())}


def _solve(surface: pd.DataFrame, variables: list[str], inv_vars: list[str], level: float, order: str):
    from src.optimize.optimization_utils import CellGrid, milp_solve_cutoffs

    grid = CellGrid.from_summary(surface, variables)
    if order == "hri":
        mask = milp_solve_cutoffs(grid, level, inv_vars, 1.0, risk_num_col=NUM, risk_den_col=DEN)
    else:
        mask = milp_solve_cutoffs(grid, level, inv_vars, B2_MULTIPLIER)
    if mask is None:
        return None
    return accepted_flags(surface, grid.cell_data.loc[np.asarray(mask) == 1, variables], variables)


def ordering_ladder(
    surface: pd.DataFrame,
    variables: list[str],
    inv_vars: list[str],
    later: pd.DataFrame,
    levels: dict[str, list[float]],
) -> pd.DataFrame:
    """One row per (ordering, in-sample level): production in sample and realised HRI afterwards."""
    rows = []
    for order, order_levels in levels.items():
        for level in order_levels:
            accepted = _solve(surface, variables, inv_vars, level, order)
            if accepted is None or not accepted.any():
                continue
            after = read_group(later, surface.loc[accepted, variables], variables)
            rows.append(
                {
                    "order": order,
                    "level": level,
                    "cells": int(accepted.sum()),
                    "production": float(surface.loc[accepted, "oa_amt_h0"].sum()),
                    "after_hri_pct": after.hri_pct,
                    "after_events": after.events,
                }
            )
    return pd.DataFrame(rows, columns=["order", "level", "cells", "production", "after_hri_pct", "after_events"])


def production_at_realised(ladder: pd.DataFrame, caps: list[float]) -> pd.DataFrame:
    """Largest in-sample production each ordering reaches with a realised HRI at or under each cap."""
    rows = []
    for cap in caps:
        within = ladder[ladder["after_hri_pct"] <= cap]
        best = within.groupby("order")["production"].max()
        rows.append({"cap": cap, "b2": best.get("b2", float("nan")), "hri": best.get("hri", float("nan"))})
    return pd.DataFrame(rows, columns=["cap", "b2", "hri"])


def ordering_check(run_dir: Path, r: dict) -> dict | None:
    """The out-of-time check of the ordering gain for a :func:`comparison.compare` result *r*.

    *run_dir* is the HRI-optimised run of the segment (the common surface). ``None`` when the
    equal-exigency decision or the loan-level artifacts are missing.
    """
    if r.get("equal") is None:
        return None
    variables, surface = r["variables"], r["surface"]
    cohorts = load_cohorts(run_dir, variables)
    if cohorts is None or cohorts[1].empty:
        return None
    study, later = cohorts
    in_b2, in_equal = surface["in_b2"].to_numpy(bool), surface["in_equal"].to_numpy(bool)

    def cells(flags: np.ndarray) -> pd.DataFrame:
        return surface.loc[flags, variables]

    def before_after(flags: np.ndarray) -> dict:
        return {
            "cells": int(flags.sum()),
            "production": float(surface.loc[flags, "oa_amt_h0"].sum()),
            "before": read_group(study, cells(flags), variables),
            "after": read_group(later, cells(flags), variables),
        }

    def levels(target: float, steps: range) -> list[float]:
        return [round(target + LEVEL_STEP * k, 4) for k in steps if target + LEVEL_STEP * k > 0]

    ladder = ordering_ladder(
        surface,
        variables,
        sorted(r["higher_is_safer"]),
        later,
        {"b2": levels(r["target_b2"], B2_STEPS), "hri": levels(r["target_hri"], HRI_STEPS)},
    )
    return {
        "later_loans": len(later),
        "later_events": int((later[NUM] > 0).sum()),
        "only_b2": before_after(in_b2 & ~in_equal),
        "only_hri": before_after(~in_b2 & in_equal),
        "difference": paired_difference(
            later, accepted_flags(later, cells(in_b2), variables), accepted_flags(later, cells(in_equal), variables)
        ),
        "ladder": ladder,
        "at_realised": production_at_realised(ladder, levels(r["target_hri"], CAP_STEPS)),
        "level_step": LEVEL_STEP,
    }
