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
#: Each ladder starts this many steps under its target and climbs until its realised HRI has been
#: above the largest cap ``STEPS_ABOVE`` times (so no cap is answered by a ladder that stops short).
FIRST_STEP = -6
MAX_STEPS = 40
STEPS_ABOVE = 2
#: Share of bootstrap replicates in which both orderings must reach a cap for its interval to be shown.
MIN_VALID_SHARE = 0.9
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
    try:
        later = pd.read_parquet(paths[1], columns=columns)
        study = pd.read_parquet(paths[0], columns=[c for c in columns if c != "mis_date"])
    except (ValueError, KeyError):  # a run without the HRI columns
        return None
    dates = pd.to_datetime(later["mis_date"])
    window = (dates >= pd.Timestamp(config["date_ini_book_obs_mr"])) & (
        dates <= pd.Timestamp(config["date_fin_book_obs_mr"])
    )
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
    gap = 100 * (num[in_b].sum() / den[in_b].sum() - num[in_a].sum() / den[in_a].sum())
    return {
        "gap": float(gap),
        "lower": float(lower),
        "upper": float(upper),
        "share_b_worse": float((values > 0).mean()),
    }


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
    targets: dict[str, float],
    max_cap: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per (ordering, in-sample level): production in sample and realised HRI afterwards.

    Both orderings are solved on the SAME surface. Also returns, per row, which later loans the
    decision accepts (rows x loans), so the ladder can be re-valued on resampled loans.
    """
    rows, members = [], []
    for order, target in targets.items():
        above = 0
        for k in range(FIRST_STEP, FIRST_STEP + MAX_STEPS):
            level = round(target + LEVEL_STEP * k, 4)
            if level <= 0:
                continue
            accepted = _solve(surface, variables, inv_vars, level, order)
            if accepted is None or not accepted.any():
                continue
            inside = accepted_flags(later, surface.loc[accepted, variables], variables)
            exposure = float(later.loc[inside, DEN].sum())
            after = float(100 * later.loc[inside, NUM].sum() / exposure) if exposure > 0 else float("nan")
            rows.append(
                {
                    "order": order,
                    "level": level,
                    "cells": int(accepted.sum()),
                    "production": float(surface.loc[accepted, "oa_amt_h0"].sum()),
                    "after_hri_pct": after,
                    "after_events": int((later.loc[inside, NUM] > 0).sum()),
                }
            )
            members.append(inside)
            above += after > max_cap
            if above >= STEPS_ABOVE or accepted.all():
                break
    frame = pd.DataFrame(rows, columns=["order", "level", "cells", "production", "after_hri_pct", "after_events"])
    return frame, np.asarray(members, dtype=bool).reshape(len(rows), len(later))


def _best_under(after: np.ndarray, production: np.ndarray, cap: float) -> float:
    """Largest production among the points whose realised HRI is at or under *cap* (NaN if none)."""
    within = after <= cap
    return float(production[within].max()) if within.any() else float("nan")


def production_at_realised(ladder: pd.DataFrame, caps: list[float]) -> pd.DataFrame:
    """Largest in-sample production each ordering reaches with a realised HRI at or under each cap."""
    by_order = {
        order: (
            ladder.loc[ladder["order"] == order, "after_hri_pct"].to_numpy(float),
            ladder.loc[ladder["order"] == order, "production"].to_numpy(float),
        )
        for order in ("b2", "hri")
    }
    rows = [{"cap": cap, **{order: _best_under(*by_order[order], cap) for order in by_order}} for cap in caps]
    return pd.DataFrame(rows, columns=["cap", "b2", "hri"])


def difference_intervals(
    ladder: pd.DataFrame, members: np.ndarray, later: pd.DataFrame, caps: list[float]
) -> pd.DataFrame:
    """95% interval of the production difference (HRI ordering vs b2, %) at each cap.

    The decisions of the ladder are held fixed and the later loans resampled: each replicate
    re-values every decision and repeats the cap lookup, so the interval carries the noise of
    choosing a ladder point on a realised rate with few events. NaN when the two orderings do
    not both reach the cap in ``MIN_VALID_SHARE`` of the replicates.
    """
    rng = np.random.default_rng(SEED)
    num, den = later[NUM].to_numpy(float), later[DEN].to_numpy(float)
    inside = members.astype(float)
    production = ladder["production"].to_numpy(float)
    is_hri = (ladder["order"] == "hri").to_numpy()
    diffs = np.full((N_BOOTSTRAP, len(caps)), np.nan)
    for i in range(N_BOOTSTRAP):
        weights = rng.multinomial(len(later), np.full(len(later), 1 / len(later))) if len(later) else np.array([])
        exposure = inside @ (weights * den)
        after = np.divide(
            100 * (inside @ (weights * num)), exposure, out=np.full(len(ladder), np.nan), where=exposure > 0
        )
        for j, cap in enumerate(caps):
            b2 = _best_under(after[~is_hri], production[~is_hri], cap)
            hri = _best_under(after[is_hri], production[is_hri], cap)
            diffs[i, j] = 100 * (hri / b2 - 1) if b2 > 0 else np.nan
    rows = []
    for j, cap in enumerate(caps):
        valid = diffs[:, j][~np.isnan(diffs[:, j])]
        enough = len(valid) >= MIN_VALID_SHARE * N_BOOTSTRAP
        lower, upper = np.percentile(valid, [2.5, 97.5]) if enough else (np.nan, np.nan)
        rows.append({"cap": cap, "diff_lower": float(lower), "diff_upper": float(upper)})
    return pd.DataFrame(rows, columns=["cap", "diff_lower", "diff_upper"])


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

    caps = [round(r["target_hri"] + LEVEL_STEP * k, 4) for k in CAP_STEPS]
    ladder, members = ordering_ladder(
        surface,
        variables,
        sorted(r["higher_is_safer"]),
        later,
        {"b2": r["target_b2"], "hri": r["target_hri"]},
        max(caps),
    )
    at_realised = production_at_realised(ladder, caps).merge(
        difference_intervals(ladder, members, later, caps), on="cap"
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
        "at_realised": at_realised,
        "level_step": LEVEL_STEP,
    }
