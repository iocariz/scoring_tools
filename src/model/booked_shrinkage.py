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

import numpy as np
import pandas as pd
from loguru import logger

from src.core.constants import Columns, StatusName, Suffixes

RISK_NUM = "todu_30ever_h6"
RISK_DEN = "todu_amt_pile_h6"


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
    den = booked_summary[den_col].to_numpy(dtype=float)
    loans = np.nan_to_num(np.asarray(cell_counts, dtype=float), nan=0.0)
    model = np.asarray(model_rate, dtype=float)
    eligible = np.isfinite(num) & np.isfinite(den) & (den > 0) & np.isfinite(model) & (model >= 0)

    observed_total = float(num[eligible].sum())
    model_total = float((model * den)[eligible].sum())
    if observed_total <= 0 or model_total <= 0:
        logger.warning(
            "Booked risk shrinkage skipped: "
            + ("no observed default in the segment." if observed_total <= 0 else "the risk model gives no usable rate.")
        )
        return booked_summary

    safe_den = np.where(eligible, den, 1.0)
    observed = np.where(eligible, num / safe_den, 0.0)
    calibration = observed_total / model_total
    prior = np.where(eligible, model * calibration, 0.0)
    weight = loans / (loans + prior_strength)
    shrunk_num = (weight * observed + (1.0 - weight) * prior) * den
    renormalisation = observed_total / float(shrunk_num[eligible].sum())

    result = booked_summary.copy()
    result[num_col] = np.where(eligible, shrunk_num * renormalisation, num)

    zero_before = int((eligible & (num == 0)).sum())
    logger.info(
        f"Booked risk shrinkage (k={prior_strength:g}): {int(eligible.sum())} cells, median {np.median(loans[eligible]):.0f} "
        f"loans/cell, median own weight {np.median(weight[eligible]):.0%}; model calibration x{calibration:.2f}, "
        f"renormalisation x{renormalisation:.3f}; {zero_before} cell(s) had no observed default."
    )
    return result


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
    from src.model.models import calculate_B2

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
    scored = calculate_B2(
        booked_summary[variables].copy(),
        risk_inference["best_model_info"]["model"],
        model_variables,
        1.0,
        risk_inference["features"],
    )
    return shrink_booked_cell_risk(booked_summary, cells["_loans"], scored["b2_ever_h6"], prior_strength)
