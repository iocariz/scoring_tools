"""Shrinkage of booked cell risk toward the calibrated risk-model surface.

The optimiser reads each booked cell's observed risk as it is. On a thin segment a cell
without defaults is mostly a cell with few loans, and a policy built on those cells reports a
risk it will not realise (direct-pl-new, 2026-12 extract: 0.00% in sample on the kept cells,
1.13% out of time; the calibrated model surface says 1.29%).

With ``booked_risk_shrinkage_strength = k`` each cell's rate becomes

    w * observed + (1 - w) * prior,     w = n / (n + k)

where ``n`` is the cell's booked loans with a realised outcome and ``prior`` is the fitted risk
model's rate for the cell, rescaled so the model reproduces the segment's observed defaults.
The result is rescaled once more so the segment's total numerator is unchanged: defaults are
redistributed between cells, never created or removed, and exposures are not touched.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger

from src.core.constants import Columns, StatusName, Suffixes

RISK_NUM = "todu_30ever_h6"
RISK_DEN = "todu_amt_pile_h6"


def shrunk_numerators(
    num: np.ndarray, den: np.ndarray, loans: np.ndarray, model_rate: np.ndarray, prior_strength: float
) -> tuple[np.ndarray, dict] | None:
    """Per-cell risk numerators shrunk toward the calibrated model, or ``None`` when there is
    nothing to shrink (no observed default, or no usable model rate).

    All arrays are aligned cell by cell. Cells without exposure or without a model rate keep
    their numerator. The total over the eligible cells is preserved exactly.
    """
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    loans = np.nan_to_num(np.asarray(loans, dtype=float), nan=0.0)
    model = np.asarray(model_rate, dtype=float)
    eligible = np.isfinite(num) & np.isfinite(den) & (den > 0) & np.isfinite(model) & (model >= 0)

    observed_total = float(num[eligible].sum())
    model_total = float((model * den)[eligible].sum())
    if observed_total <= 0 or model_total <= 0:
        return None

    safe_den = np.where(eligible, den, 1.0)
    observed = np.where(eligible, num / safe_den, 0.0)
    calibration = observed_total / model_total
    prior = np.where(eligible, model * calibration, 0.0)
    weight = loans / (loans + prior_strength)
    shrunk = (weight * observed + (1.0 - weight) * prior) * den
    renormalisation = observed_total / float(shrunk[eligible].sum())
    info = {
        "eligible": eligible,
        "weight": weight,
        "calibration": calibration,
        "renormalisation": renormalisation,
        "observed_total": observed_total,
    }
    return np.where(eligible, shrunk * renormalisation, num), info


def shrink_booked_cell_risk(
    booked_summary: pd.DataFrame,
    cell_counts: pd.Series,
    model_rate: pd.Series,
    prior_strength: float,
    num_col: str = RISK_NUM + Suffixes.BOOKED,
    den_col: str = RISK_DEN + Suffixes.BOOKED,
) -> pd.DataFrame:
    """Return *booked_summary* with the risk numerator shrunk toward the calibrated model.

    *cell_counts* and *model_rate* are aligned with the rows of *booked_summary*. The model
    rate may be in any unit: only its shape across cells is used. Cells without exposure or
    without a model rate are left as they are. Nothing changes when the strength is zero, when
    the segment has no observed default, or when the model gives no usable rate.
    """
    if prior_strength <= 0:
        return booked_summary
    num = booked_summary[num_col].to_numpy(dtype=float)
    loans = np.nan_to_num(np.asarray(cell_counts, dtype=float), nan=0.0)
    shrunk = shrunk_numerators(num, booked_summary[den_col].to_numpy(dtype=float), loans, model_rate, prior_strength)
    if shrunk is None:
        logger.warning("Booked risk shrinkage skipped: no observed default in the segment or no usable model rate.")
        return booked_summary
    new_num, info = shrunk
    eligible, weight = info["eligible"], info["weight"]

    result = booked_summary.copy()
    result[num_col] = new_num
    logger.info(
        f"Booked risk shrinkage (k={prior_strength:g}): {int(eligible.sum())} cells, median {np.median(loans[eligible]):.0f} "
        f"loans/cell, median own weight {np.median(weight[eligible]):.0%}; model calibration x{info['calibration']:.2f}, "
        f"renormalisation x{info['renormalisation']:.3f}; {int((eligible & (num == 0)).sum())} cell(s) had no observed default."
    )
    return result


@dataclass(frozen=True)
class CellShrinkage:
    """The shrinkage of a run, ready to be re-applied to resampled cell sums.

    ``model_rate`` is aligned with a grid's flat cell index. The bootstraps use it so that their
    replicates are on the same basis as the headline they decorate: a replicate re-estimates the
    shrunk surface from its own resampled loans (the calibration to the segment's defaults
    included), instead of reading raw outcomes the optimiser never saw.
    """

    model_rate: np.ndarray
    prior_strength: float

    def apply(self, num: np.ndarray, den: np.ndarray, loans: np.ndarray) -> np.ndarray:
        """Shrunk numerators for per-cell (numerator, exposure, loan count); *num* when nothing to shrink."""
        shrunk = shrunk_numerators(num, den, loans, self.model_rate, self.prior_strength)
        return np.asarray(num, dtype=float) if shrunk is None else shrunk[0]


def _model_rates(cells: pd.DataFrame, risk_inference: dict, variables: list[str]) -> np.ndarray:
    from src.model.models import calculate_B2

    model_variables = risk_inference.get("model_variables") or variables
    scored = calculate_B2(
        cells[variables].copy(),
        risk_inference["best_model_info"]["model"],
        model_variables,
        1.0,
        risk_inference["features"],
    )
    return scored["b2_ever_h6"].to_numpy(dtype=float)


def build_cell_shrinkage(grid, risk_inference: dict, prior_strength: float) -> CellShrinkage | None:
    """The run's shrinkage over every cell of *grid* (``None`` when it is off)."""
    if prior_strength <= 0 or grid is None:
        return None
    return CellShrinkage(_model_rates(grid.cell_data, risk_inference, list(grid.variables)), prior_strength)


def shrink_booked_summary(
    booked_summary: pd.DataFrame,
    data_booked: pd.DataFrame,
    risk_inference: dict,
    variables: list[str],
    prior_strength: float,
) -> pd.DataFrame:
    """Apply :func:`shrink_booked_cell_risk` with loan counts and model rates taken from the run."""
    if prior_strength <= 0 or booked_summary.empty:
        return booked_summary
    from src.core.utils import mask_incomplete_outcome_pairs

    booked = data_booked[data_booked[Columns.STATUS_NAME] == StatusName.BOOKED.value]
    booked, _ = mask_incomplete_outcome_pairs(booked)
    counts = booked[booked[RISK_DEN].notna()].groupby(variables).size().rename("_loans").reset_index()
    cells = booked_summary[variables].merge(counts, on=variables, how="left", validate="one_to_one")

    eligible_without_count = cells["_loans"].isna() & (booked_summary[RISK_DEN + Suffixes.BOOKED].to_numpy() > 0)
    if eligible_without_count.any():
        # A cell with exposure has loans: a missing count means the keys did not join, and the
        # cell would silently take the pure prior.
        raise ValueError(
            f"Booked risk shrinkage: {int(eligible_without_count.sum())} cell(s) with exposure have no loan count "
            "(grid keys of the booked summary and the booked loans do not match)."
        )

    model_variables = risk_inference.get("model_variables") or variables
    blind_to = [v for v in variables if v not in model_variables]
    if blind_to:
        logger.warning(
            f"Booked risk shrinkage: the risk model does not use {blind_to}, so the prior is the same across "
            "those bins and thin cells lose part of that structure."
        )
    model_rate = _model_rates(booked_summary, risk_inference, variables)
    return shrink_booked_cell_risk(booked_summary, cells["_loans"], model_rate, prior_strength)
