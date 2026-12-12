"""
Marginal Risk (MR) pipeline for credit risk analysis and optimization.

This module orchestrates the marginal risk analysis workflow:
- Calculating risk metrics from optimal cut points
- Processing MR periods with demand and production data
- Generating risk production summary tables
- Running optimization pipelines for portfolio management

Key functions:
- calculate_metrics_from_cuts: Apply optimal cuts to aggregated data
- process_mr_period: Execute full MR analysis for a time period
"""

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger

from src.analysis.mr_extrapolation import extrapolate_h3_to_h6
from src.analysis.stability import compare_main_vs_mr
from src.core.config import OutputPaths
from src.core.constants import DEFAULT_RISK_MULTIPLIER, PSI_UNSTABLE_THRESHOLD, StatusName
from src.core.utils import calculate_b2_ever_h6, calculate_todu_30ever_from_b2
from src.data.preprocess_improved import filter_by_date
from src.model.inference_optimized import run_optimization_pipeline
from src.model.models import calculate_B2
from src.report import styles

if TYPE_CHECKING:
    from src.core.config import PreprocessingSettings


RISK_DRIFT_THRESHOLD_PCT = 20.0


def _log_zero_risk_diagnostic(df: pd.DataFrame, variables: list[str]) -> None:
    """Why the booked risk of a period is zero or undefined: one warning with the totals, the bins at DEBUG.

    A segment without defaults (a small new-customer one) is the usual cause and is correct; it
    used to print one WARNING per grid cell (1,023 lines for one segment in a nine-segment batch).
    """
    columns = ("todu_30ever_h6_boo", "todu_amt_pile_h6_boo")
    missing = [col for col in columns if col not in df.columns]
    num, den = (df.get(col, pd.Series(dtype=float)) for col in columns)
    cause = f" Missing columns: {', '.join(missing)}." if missing else ""
    logger.warning(
        f"Booked risk is zero or undefined over {len(df)} bins: {int((den > 0).sum())} with booked exposure, "
        f"{int((num > 0).sum())} with defaults (sum todu_30ever_h6_boo={num.sum():.4f}, "
        f"todu_amt_pile_h6_boo={den.sum():.4f}).{cause} Per-bin values at DEBUG."
    )
    for _, row in df.iterrows():
        keys_str = ", ".join(f"{k}={row[k]}" for k in variables)
        logger.debug(
            f"  {keys_str}: todu_30ever_h6_boo={row.get('todu_30ever_h6_boo', 'MISSING')}, "
            f"todu_amt_pile_h6_boo={row.get('todu_amt_pile_h6_boo', 'MISSING')}, "
            f"passes_cut={row.get('passes_cut', 'MISSING')}"
        )


def _log_risk_drift(comparison_df: pd.DataFrame, merge_keys: list[str]) -> None:
    """Bins whose MR risk deviates from main: one warning naming the worst, every bin at DEBUG."""
    deviation = comparison_df["b2_delta_pct"]
    large_dev = comparison_df.loc[deviation.notna() & (deviation.abs() > RISK_DRIFT_THRESHOLD_PCT)]
    if large_dev.empty:
        return

    def describe(row: pd.Series) -> str:
        keys_str = ", ".join(f"{k}={row[k]}" for k in merge_keys)
        return (
            f"{keys_str}: main={row['b2_main']:.4f}, mr={row['b2_mr']:.4f}, "
            f"delta={row['b2_delta_pct']:+.1f}%, source={row['risk_source']}"
        )

    worst = large_dev.iloc[int(large_dev["b2_delta_pct"].abs().to_numpy().argmax())]
    logger.warning(
        f"RISK DRIFT: {len(large_dev)} bins show >{RISK_DRIFT_THRESHOLD_PCT:.0f}% deviation between main and MR risk "
        f"(largest: {describe(worst)}). Per-bin values at DEBUG."
    )
    for _, row in large_dev.iterrows():
        logger.debug(f"  {describe(row)}")


def calculate_metrics_from_cuts(
    data_summary_desagregado: pd.DataFrame,
    optimal_solution_df: pd.DataFrame | None,
    variables: list[str],
    inv_vars: list[str] | None = None,
    mask: np.ndarray | None = None,
    grid: object | None = None,
    multiplier_h3: float | None = None,
    multiplier: float = DEFAULT_RISK_MULTIPLIER,
    total_demand: float = 0.0,
) -> pd.DataFrame | None:
    """
    Generates the Risk Production Summary Table by applying optimal cuts to aggregated data.

    For N>2 variables (when mask/grid are provided), uses classify_by_mask instead of
    the 2-variable cut_map approach.
    """
    try:
        # Verify we have the optimal solution
        if optimal_solution_df is None or optimal_solution_df.empty:
            logger.warning("optimal_solution_df is missing or empty. Cannot calculate summary table.")
            return None

        df = data_summary_desagregado.copy()

        from src.optimize.optimization_utils import CutoffSpec

        spec = CutoffSpec.from_optimal_solution(
            optimal_solution_df,
            variables,
            data_summary=data_summary_desagregado,
            mask=mask,
            grid=grid,
            inv_vars=inv_vars,
        )
        df["passes_cut"] = spec.classify(df)

        summary_data = []

        # Check if h3 columns are available
        has_h3 = multiplier_h3 is not None and "todu_30ever_h3_boo" in df.columns

        # Harmonized Risk Indicator availability (no multiplier; optional columns)
        from src.core.risk_indicators import hri_available, hri_h3_available

        has_hri = hri_available(df, "_boo")
        has_hri_h3 = hri_h3_available(df, "_boo")

        def calc_hri(subset, suffix):
            """HRI sums + rates for a subset; {} when the columns aren't in this run."""
            out = {}
            for gate, num_base, den_base, rate_key in (
                (has_hri, "h_num_h6", "h_den_h6", "HRI (%)"),
                (has_hri_h3, "h_num_h3", "h_den_h3", "HRI H3 (%)"),
            ):
                if not gate:
                    continue
                num_col, den_col = f"{num_base}{suffix}", f"{den_base}{suffix}"
                n = subset[num_col].sum() if num_col in subset.columns else 0.0
                d = subset[den_col].sum() if den_col in subset.columns else 0.0
                r = calculate_b2_ever_h6(n, d, multiplier=1.0, as_percentage=True)
                out[num_base], out[den_base], out[rate_key] = n, d, (float(r) if pd.notna(r) else None)
            return out

        # Helper to calc metrics from a filtered subset
        def calc_metrics(subset, suffix):
            prod = subset[f"oa_amt_h0{suffix}"].sum()
            risk_num = subset[f"todu_30ever_h6{suffix}"].sum()
            risk_den = subset[f"todu_amt_pile_h6{suffix}"].sum()
            b2_ever_raw = calculate_b2_ever_h6(risk_num, risk_den, multiplier=multiplier, as_percentage=True)
            b2_ever = float(b2_ever_raw) if pd.notna(b2_ever_raw) else None
            # H3 metrics
            h3_rn, h3_rd, h3_risk = 0.0, 0.0, None
            if has_h3:
                h3_col_num = f"todu_30ever_h3{suffix}"
                h3_col_den = f"todu_amt_pile_h3{suffix}"
                if h3_col_num in subset.columns and h3_col_den in subset.columns:
                    h3_rn = subset[h3_col_num].sum()
                    h3_rd = subset[h3_col_den].sum()
                    h3_raw = calculate_b2_ever_h6(h3_rn, h3_rd, multiplier=multiplier_h3, as_percentage=True)
                    h3_risk = float(h3_raw) if pd.notna(h3_raw) else None
            return prod, b2_ever, risk_num, risk_den, h3_risk, h3_rn, h3_rd

        # Actual (All Booked)
        actual_prod, actual_risk, actual_rn, actual_rd, actual_h3, actual_h3_rn, actual_h3_rd = calc_metrics(df, "_boo")

        logger.debug(
            f"MR summary diagnostics: n_bins={len(df)}, passes_cut={df['passes_cut'].sum()}/{len(df)}, "
            f"actual: todu_30ever_h6_boo={actual_rn:.4f}, todu_amt_pile_h6_boo={actual_rd:.4f}, "
            f"risk={actual_risk}%"
        )
        if actual_risk is None or (isinstance(actual_risk, (int, float)) and abs(actual_risk) < 1e-6):
            _log_zero_risk_diagnostic(df, variables)

        # Pre-reconcile demand basis (booked + rejected, no canceled). The audit
        # reconcile recomputes demand + rejection rates on the through-the-door
        # basis with explicit rejected-only numerators; these survive only when
        # no MR audit table is available.
        if total_demand > 0:
            _total_demand = total_demand
        else:
            # Backward compat fallback: booked + repesca
            total_rep_prod = df["oa_amt_h0_rep"].sum() if "oa_amt_h0_rep" in df.columns else 0.0
            _total_demand = actual_prod + total_rep_prod

        row_actual = {
            "Metric": "Actual",
            "Risk (%)": actual_risk,
            "Production (€)": actual_prod,
            "Production (%)": 100.0,  # true percent (% of Actual), matching the "0.00" format
            "todu_30ever_h6": actual_rn,
            "todu_amt_pile_h6": actual_rd,
            "Rejection Rate (%)": (1 - actual_prod / _total_demand) * 100 if _total_demand > 0 else 0.0,
            "System Rejection Rate (%)": None,  # filled by reconcile from the MR audit (se_decision_id)
            "Total Demand (€)": _total_demand,
        }
        if has_h3:
            row_actual["Risk H3 (%)"] = actual_h3
            row_actual["todu_30ever_h3"] = actual_h3_rn
            row_actual["todu_amt_pile_h3"] = actual_h3_rd
        hri_actual = calc_hri(df, "_boo")
        row_actual.update(hri_actual)
        summary_data.append(row_actual)

        # Swap-in (Repesca that passes)
        swap_in_df = df[df["passes_cut"]]
        si_prod, si_risk, si_rn, si_rd, si_h3, si_h3_rn, si_h3_rd = calc_metrics(swap_in_df, "_rep")
        row_si = {
            "Metric": "Swap-in",
            "Risk (%)": si_risk,
            "Production (€)": si_prod,
            "Production (%)": 100.0 * si_prod / actual_prod if actual_prod else 0,
            "todu_30ever_h6": si_rn,
            "todu_amt_pile_h6": si_rd,
            "Rejection Rate (%)": None,
            "System Rejection Rate (%)": None,
        }
        if has_h3:
            row_si["Risk H3 (%)"] = si_h3
            row_si["todu_30ever_h3"] = si_h3_rn
            row_si["todu_amt_pile_h3"] = si_h3_rd
        hri_si = calc_hri(swap_in_df, "_rep")
        row_si.update(hri_si)
        summary_data.append(row_si)

        # Swap-out (Booked that fails)
        swap_out_df = df[~df["passes_cut"]]
        so_prod, so_risk, so_rn, so_rd, so_h3, so_h3_rn, so_h3_rd = calc_metrics(swap_out_df, "_boo")
        row_so = {
            "Metric": "Swap-out",
            "Risk (%)": so_risk,
            "Production (€)": so_prod,
            "Production (%)": 100.0 * so_prod / actual_prod if actual_prod else 0,
            "todu_30ever_h6": so_rn,
            "todu_amt_pile_h6": so_rd,
            "Rejection Rate (%)": None,
            "System Rejection Rate (%)": None,
        }
        if has_h3:
            row_so["Risk H3 (%)"] = so_h3
            row_so["todu_30ever_h3"] = so_h3_rn
            row_so["todu_amt_pile_h3"] = so_h3_rd
        hri_so = calc_hri(swap_out_df, "_boo")
        row_so.update(hri_so)
        summary_data.append(row_so)

        # Optimum
        opt_prod = (actual_prod - so_prod) + si_prod
        opt_rn = (actual_rn - so_rn) + si_rn
        opt_rd = (actual_rd - so_rd) + si_rd
        opt_risk_raw = calculate_b2_ever_h6(opt_rn, opt_rd, multiplier=multiplier, as_percentage=True)
        opt_risk = float(opt_risk_raw) if pd.notna(opt_risk_raw) else None

        # --- Optimum decomposition diagnostic ---
        kept_rn = actual_rn - so_rn
        kept_rd = actual_rd - so_rd
        kept_risk = (
            float(calculate_b2_ever_h6(kept_rn, kept_rd, multiplier=multiplier, as_percentage=True))
            if kept_rd > 0
            else 0.0
        )
        kept_prod = actual_prod - so_prod
        logger.debug("OPTIMUM DECOMPOSITION:")
        logger.debug(
            f"  Actual:   risk={actual_risk}%  prod={actual_prod:,.0f}  rn={actual_rn:.2f}  rd={actual_rd:.2f}"
        )
        logger.debug(
            f"  Swap-out: risk={so_risk}%  prod={so_prod:,.0f} ({so_prod / actual_prod * 100:.1f}% of actual)  "
            f"rn={so_rn:.2f}  rd={so_rd:.2f}"
        )
        logger.debug(f"  Kept:     risk={kept_risk:.2f}%  prod={kept_prod:,.0f}  rn={kept_rn:.2f}  rd={kept_rd:.2f}")
        logger.debug(
            f"  Swap-in:  risk={si_risk}%  prod={si_prod:,.0f} ({si_prod / actual_prod * 100:.1f}% of actual)  "
            f"rn={si_rn:.2f}  rd={si_rd:.2f}"
        )
        logger.debug(f"  Optimum:  risk={opt_risk}%  prod={opt_prod:,.0f}")
        if so_risk is not None and actual_risk is not None and so_risk < actual_risk:
            logger.warning(
                f"  RISK INVERSION: swap-out risk ({so_risk:.2f}%) < actual risk ({actual_risk:.2f}%). "
                f"Main-period cutoffs are rejecting LOW-risk MR bins — the risk ordering "
                f"has shifted between periods."
            )

        row_opt = {
            "Metric": "Optimum selected",
            "Risk (%)": opt_risk,
            "Production (€)": opt_prod,
            "Production (%)": 100.0 * opt_prod / actual_prod if actual_prod else 0,
            "todu_30ever_h6": opt_rn,
            "todu_amt_pile_h6": opt_rd,
            "Rejection Rate (%)": (1 - opt_prod / _total_demand) * 100 if _total_demand > 0 else 0.0,
            "System Rejection Rate (%)": None,  # filled by reconcile from the MR audit (se_decision_id)
        }
        if has_h3:
            opt_h3_rn = (actual_h3_rn - so_h3_rn) + si_h3_rn
            opt_h3_rd = (actual_h3_rd - so_h3_rd) + si_h3_rd
            opt_h3_risk_raw = calculate_b2_ever_h6(opt_h3_rn, opt_h3_rd, multiplier=multiplier_h3, as_percentage=True)
            opt_h3_risk = float(opt_h3_risk_raw) if pd.notna(opt_h3_risk_raw) else None
            row_opt["Risk H3 (%)"] = opt_h3_risk
            row_opt["todu_30ever_h3"] = opt_h3_rn
            row_opt["todu_amt_pile_h3"] = opt_h3_rd
        # HRI optimum: same additive num/den algebra (multiplier-independent)
        for num_k, den_k, rate_k in (("h_num_h6", "h_den_h6", "HRI (%)"), ("h_num_h3", "h_den_h3", "HRI H3 (%)")):
            if num_k in hri_actual:
                opt_hn = (hri_actual[num_k] - hri_so.get(num_k, 0.0)) + hri_si.get(num_k, 0.0)
                opt_hd = (hri_actual[den_k] - hri_so.get(den_k, 0.0)) + hri_si.get(den_k, 0.0)
                opt_hri_raw = calculate_b2_ever_h6(opt_hn, opt_hd, multiplier=1.0, as_percentage=True)
                row_opt[num_k] = opt_hn
                row_opt[den_k] = opt_hd
                row_opt[rate_k] = float(opt_hri_raw) if pd.notna(opt_hri_raw) else None
        summary_data.append(row_opt)

        # --- H3 floor enforcement on summary rows ---
        # H6 risk must always be >= H3 risk (defaults accumulate over longer horizon).
        if has_h3:
            for row in summary_data:
                h6_val = row.get("Risk (%)")
                h3_val = row.get("Risk H3 (%)")
                if h6_val is not None and h3_val is not None and h6_val < h3_val:
                    logger.warning(
                        f"H3 floor (summary): {row['Metric']} H6 risk ({h6_val:.2f}%) "
                        f"< H3 risk ({h3_val:.2f}%). Clamping H6 to H3 value."
                    )
                    row["Risk (%)"] = h3_val
                    # Keep the persisted H6 numerator consistent with the clamped rate.
                    # Otherwise a CSV consumer recomputing multiplier*num/den reproduces the
                    # OLD un-floored (lower) risk, disagreeing with the displayed Risk (%).
                    den = row.get("todu_amt_pile_h6")
                    if den is not None and pd.notna(den) and multiplier:
                        row["todu_30ever_h6"] = (h3_val / 100.0) * den / multiplier

        return pd.DataFrame(summary_data)

    except (KeyError, IndexError, ValueError) as e:
        logger.opt(exception=True).error(f"Error calculating metrics from cuts: {e}")
        return None


def _mr_outcomes_available(data_demand_mr: pd.DataFrame) -> bool:
    """Check if MR-period outcome columns exist and have non-null data."""
    required = ["todu_30ever_h6", "todu_amt_pile_h6"]
    return all(col in data_demand_mr.columns and data_demand_mr[col].notna().any() for col in required)


def _compute_account_maturity(mis_date: pd.Series, reference_date: pd.Timestamp | None = None) -> pd.Series:
    """Compute per-account maturity in months from ``mis_date``.

    Parameters
    ----------
    mis_date : pd.Series
        Booking date per account (datetime64).
    reference_date : pd.Timestamp, optional
        Reference date to compute maturity against.  Defaults to ``max(mis_date)``.

    Returns
    -------
    pd.Series
        Integer maturity in months.  NaN for missing ``mis_date``.
    """
    if reference_date is None:
        reference_date = mis_date.max()
    reference_date = pd.to_datetime(reference_date)
    months = (reference_date.year - mis_date.dt.year) * 12 + (reference_date.month - mis_date.dt.month)
    # #52: day-of-month correction — a loan booked on the 31st is not "6 months"
    # mature until the reference day-of-month reaches the 31st. The bare
    # (year, month) diff overstates maturity by up to a month, so loans a few
    # weeks short of maturity pass the ``>= mr_maturity_months`` filter and
    # dilute b2_mr with immature (still-zero) outcomes. This makes complete-month
    # maturity day-precise, matching the M4 backtest's ``DateOffset(months=...)``.
    months = months - (reference_date.day < mis_date.dt.day).astype(int)
    return months


def _robust_ratio_clip_band(ratio_vals: np.ndarray) -> tuple[float, float]:
    """Robust [1st, 99th]-percentile clip band for per-bin H6/H3 ratios.

    #51: the previous inline guard reset ONLY ``upper_q`` to 5.0 when the band
    was degenerate/inverted (all observed ratios ~equal). If ``lower_q`` then sat
    at an observed ratio > 5, ``np.clip(x, lower_q, 5.0)`` with ``min > max``
    collapses EVERY ratio to 5.0 — silently understating extrapolated MR risk
    whenever the true ratio exceeds 5. Here a degenerate band is widened to
    bracket the observed ratios, so the clip is a no-op on them.
    """
    finite = ratio_vals[np.isfinite(ratio_vals)]
    if finite.size == 0:
        return 0.5, 5.0
    lower_q = float(np.nanpercentile(finite, 1.0))
    upper_q = float(np.nanpercentile(finite, 99.0))
    if not np.isfinite(lower_q) or lower_q <= 0:
        lower_q = 0.5
    if not np.isfinite(upper_q) or upper_q <= lower_q:
        lower_q = min(0.5, float(np.nanmin(finite)))
        upper_q = max(5.0, float(np.nanmax(finite)))
    return lower_q, upper_q


def _grouped_b2(
    df: pd.DataFrame,
    keys: list[str],
    num_col: str,
    den_col: str,
    multiplier: float,
    out_col: str,
    count_col: str | None = None,
    decimals: int = 6,
) -> pd.DataFrame:
    """Per-group Σnum / Σden risk rate (``calculate_b2_ever_h6``), optionally with a row count.

    NaN (zero exposure) is preserved: it means "no usable data", not zero risk.
    """
    agg = df.groupby(keys)[[num_col, den_col]].sum().reset_index()
    agg[out_col] = calculate_b2_ever_h6(agg[num_col], agg[den_col], multiplier=multiplier, decimals=decimals)
    if count_col is not None:
        agg = agg.merge(df.groupby(keys).size().reset_index(name=count_col), on=keys, how="left")
    return agg


def _filter_mature_h6(
    mr_h6_valid: pd.DataFrame, mr_maturity_months: int, maturity_reference_date: pd.Timestamp | None
) -> pd.DataFrame:
    """Keep only MR accounts seasoned >= ``mr_maturity_months`` (immature H6 zeros would dilute b2_mr)."""
    # Filter for mature H6 observations: maturity = reference_date - mis_date,
    # where reference_date is the observation horizon (booking-window end).
    # Only accounts with at least mr_maturity_months of seasoning are included
    # in b2_mr to avoid diluting risk with immature zeros.
    if mr_maturity_months > 0 and "mis_date" in mr_h6_valid.columns:
        if maturity_reference_date is None:
            reference_date = mr_h6_valid["mis_date"].max()
        else:
            reference_date = pd.to_datetime(maturity_reference_date)
        # #52: single day-precise maturity implementation (was a duplicated
        # (year, month) diff that overstated maturity by up to a month).
        maturity = _compute_account_maturity(mr_h6_valid["mis_date"], reference_date)
        mature_mask = maturity >= mr_maturity_months
        n_total = len(mr_h6_valid)
        n_mature = mature_mask.sum()
        if n_mature > 0:
            cutoff_date = reference_date - pd.DateOffset(months=mr_maturity_months)
            logger.info(
                f"H6 maturity filter: {n_mature:,}/{n_total:,} accounts with >={mr_maturity_months}mo "
                f"maturity (booked on or before {cutoff_date.date()}, reference_date={reference_date.date()})"
            )
            mr_h6_valid = mr_h6_valid[mature_mask]
        else:
            logger.error(
                f"No accounts with >={mr_maturity_months}mo H6 maturity (reference_date={reference_date.date()}). "
                f"Falling back to main-period or H3 extrapolation for ALL bins. "
                f"Consider lowering mr_maturity_months or extending the MR window."
            )
            mr_h6_valid = mr_h6_valid.iloc[:0]  # empty DataFrame, forces fallback
    elif mr_maturity_months > 0:
        # mis_date is absent -> the requested maturity filter cannot run. Don't fail open silently:
        # immature H6 zeros (todu_30ever_h6==0 only because the loan hasn't seasoned) then pass the
        # .notna() gate and dilute b2_mr, which feeds the MR optimization mask (audit #2b).
        logger.error(
            f"H6 maturity filter requested (mr_maturity_months={mr_maturity_months}) but 'mis_date' is "
            f"unavailable — immature H6 zeros are NOT excluded and may understate the MR-period risk (b2_mr) "
            f"that drives the optimization mask. Ensure 'mis_date' is present."
        )
    else:
        # mr_maturity_months == 0: maturity filtering explicitly disabled (audit #2b).
        logger.info(
            "H6 maturity filter disabled (mr_maturity_months=0): immature H6 zeros are NOT excluded from "
            "b2_mr. Only use 0 when the MR booking window is fully mature."
        )
    return mr_h6_valid


def _log_h6_h3_ratio_trend(
    data_booked: pd.DataFrame, multiplier: float, multiplier_h3: float | None, has_h3: bool
) -> None:
    """Debug diagnostic: monthly H6/H3 ratio in the main period and its trend (warns on a >20% drift)."""
    # --- Diagnostic: monthly H6/H3 ratio trend in main period ---
    if has_h3 and "mis_date" in data_booked.columns:
        h3_cols_trend = ["todu_30ever_h3", "todu_amt_pile_h3"]
        h6_cols_trend = ["todu_30ever_h6", "todu_amt_pile_h6"]
        if all(c in data_booked.columns for c in h3_cols_trend + h6_cols_trend):
            booked_main = data_booked.copy()
            booked_main["_month"] = booked_main["mis_date"].dt.to_period("M")
            monthly = booked_main.groupby("_month")[h6_cols_trend + h3_cols_trend].sum()
            # Compute unrounded ratios to avoid losing precision on small monthly values
            safe_pile_h6 = monthly["todu_amt_pile_h6"].replace(0, np.nan)
            safe_pile_h3 = monthly["todu_amt_pile_h3"].replace(0, np.nan)
            monthly["b2_h6"] = multiplier * monthly["todu_30ever_h6"] / safe_pile_h6
            monthly["b2_h3"] = multiplier_h3 * monthly["todu_30ever_h3"] / safe_pile_h3
            monthly["h6_h3_ratio"] = np.where(
                monthly["b2_h3"].notna() & (monthly["b2_h3"].abs() > 1e-6),
                monthly["b2_h6"] / monthly["b2_h3"],
                np.nan,
            )
            valid_months = monthly["h6_h3_ratio"].dropna()

            logger.debug(
                f"H6/H3 ratio trend: {len(monthly)} months in main period, {len(valid_months)} with valid ratio"
            )
            if len(valid_months) >= 3:
                logger.debug("H6/H3 RATIO TREND (main period, monthly):")
                for period, row in monthly.iterrows():
                    ratio_str = f"{row['h6_h3_ratio']:.2f}" if pd.notna(row["h6_h3_ratio"]) else "—"
                    logger.debug(
                        f"  {period}:  H6={row['b2_h6'] * 100:.2f}%  H3={row['b2_h3'] * 100:.2f}%  ratio={ratio_str}"
                    )

                # Overall ratio from raw numerators/denominators (not sum of rates)
                valid_months_mask = monthly["h6_h3_ratio"].notna()
                raw_h6 = multiplier * monthly.loc[valid_months_mask, "todu_30ever_h6"].sum()
                raw_h3_den = monthly.loc[valid_months_mask, "todu_amt_pile_h6"].sum()
                raw_h3_num = multiplier_h3 * monthly.loc[valid_months_mask, "todu_30ever_h3"].sum()
                raw_h3_den_h3 = monthly.loc[valid_months_mask, "todu_amt_pile_h3"].sum()
                overall_b2_h6 = raw_h6 / raw_h3_den if raw_h3_den > 0 else np.nan
                overall_b2_h3 = raw_h3_num / raw_h3_den_h3 if raw_h3_den_h3 > 0 else np.nan
                ratios_arr = valid_months.values
                if pd.notna(overall_b2_h6) and pd.notna(overall_b2_h3) and overall_b2_h3 > 0:
                    overall_ratio = overall_b2_h6 / overall_b2_h3
                    logger.debug(
                        f"  Overall ratio (Σh6/Σh3): {overall_ratio:.2f}  |  "
                        f"Mean of monthly ratios: {np.mean(ratios_arr):.2f}  |  "
                        f"Median of monthly ratios: {np.median(ratios_arr):.2f}"
                    )

                # Simple linear trend
                x = np.arange(len(valid_months), dtype=float)
                y = valid_months.values
                if len(x) >= 3:
                    slope, intercept = np.polyfit(x, y, 1)
                    pct_change = slope * len(x) / np.mean(y) * 100 if np.mean(y) > 0 else 0.0
                    logger.debug(
                        f"  Trend: slope={slope:.4f}/month, total change={pct_change:+.1f}% "
                        f"over {len(x)} months (mean monthly ratio={np.mean(y):.2f})"
                    )
                    if abs(pct_change) > 20:
                        logger.warning(
                            f"  H6/H3 ratio shows significant trend ({pct_change:+.1f}%). "
                            f"Static ratio extrapolation may be inaccurate for the MR period."
                        )
            else:
                logger.warning(
                    f"H6/H3 ratio trend: only {len(valid_months)} valid months (need ≥3). Skipping trend analysis."
                )
        else:
            missing = [c for c in h3_cols_trend + h6_cols_trend if c not in data_booked.columns]
            logger.debug(f"H6/H3 ratio trend: skipped — missing columns in data_booked: {missing}")
    elif has_h3:
        logger.debug("H6/H3 ratio trend: skipped — mis_date not in data_booked")
    else:
        logger.debug("H6/H3 ratio trend: skipped — no H3 data configured")


def _log_per_bin_risk_diagnostic(combined: pd.DataFrame, merge_keys: list[str]) -> None:
    """Debug table of the chosen risk source per bin + production-weighted summaries; warns on a suspiciously low MR risk."""
    # --- Per-bin diagnostic: risk source, contribution, and weighted average ---
    prod_col = "mr_production"
    total_prod = combined[prod_col].sum() if prod_col in combined.columns else 0.0

    # All b2_* values are decimals (e.g. 0.0092 = 0.92%). Convert to % for display.
    def _pct(v):
        return f"{v * 100:.2f}%" if pd.notna(v) else "—"

    logger.debug("=" * 110)
    logger.debug("PER-BIN MR RISK DIAGNOSTIC  (all risk values shown as percentages)")
    logger.debug("-" * 110)
    header_keys = "  ".join(f"{k:>12}" for k in merge_keys)
    has_ratio_col = "h6_h3_ratio" in combined.columns
    logger.debug(
        f"{header_keys}  {'source':>16}  {'b2_h6_tmp':>10}  {'b2_mr':>10}  "
        f"{'b2_mr_h3':>10}  {'h6/h3':>7}  {'b2_main':>10}  {'prod':>12}  {'wt_contrib':>10}"
    )
    logger.debug("-" * 110)

    for _, row in combined.sort_values(merge_keys).iterrows():
        keys_str = "  ".join(f"{row[k]:>12.1f}" if isinstance(row[k], float) else f"{row[k]:>12}" for k in merge_keys)
        prod = row.get(prod_col, 0.0) or 0.0
        risk_tmp = row["b2_ever_h6_tmp"]
        wt_contrib = risk_tmp * 100 * prod / total_prod if total_prod > 0 and pd.notna(risk_tmp) else 0.0
        ratio_val = f"{row['h6_h3_ratio']:.2f}" if has_ratio_col and pd.notna(row.get("h6_h3_ratio")) else "—"
        logger.debug(
            f"{keys_str}  {row['risk_source']:>16}  {_pct(risk_tmp):>10}  {_pct(row.get('b2_mr')):>10}  "
            f"{_pct(row.get('b2_mr_h3')):>10}  {ratio_val:>7}  {_pct(row.get('b2_main')):>10}  "
            f"{prod:>12,.0f}  {wt_contrib:>9.4f}%"
        )
    logger.debug("-" * 110)

    # Weighted average risk per source and overall
    if total_prod > 0:
        for src in ["mr_observed", "h3_extrapolated", "main_imputed", "model_fallback"]:
            src_mask = combined["risk_source"] == src
            if src_mask.any():
                src_prod = combined.loc[src_mask, prod_col].sum()
                src_risk_avg = (
                    (combined.loc[src_mask, "b2_ever_h6_tmp"] * combined.loc[src_mask, prod_col]).sum() / src_prod * 100
                    if src_prod > 0
                    else 0.0
                )
                logger.debug(
                    f"  {src:>16}: weighted_risk={src_risk_avg:.2f}%  "
                    f"production={src_prod:,.0f} ({src_prod / total_prod * 100:.1f}%)  "
                    f"bins={src_mask.sum()}"
                )

        # Exclude model_fallback bins (NaN risk) from weighted average
        has_risk = combined["b2_ever_h6_tmp"].notna()
        prod_with_risk = combined.loc[has_risk, prod_col].sum()
        overall_risk_prod = (
            (combined.loc[has_risk, "b2_ever_h6_tmp"] * combined.loc[has_risk, prod_col]).sum() / prod_with_risk * 100
            if prod_with_risk > 0
            else 0.0
        )
        logger.debug(
            f"  {'OVERALL':>16}: weighted_risk={overall_risk_prod:.2f}% (production-weighted)  "
            f"production={total_prod:,.0f}"
        )
        logger.debug("")
        logger.debug(
            "  NOTE: The summary table uses multiplier × Σ(todu_30ever_h6) / Σ(todu_amt_pile_h6), "
            "which is exposure-weighted — it will differ from the production-weighted average above."
        )
    logger.debug("=" * 110)

    # --- Diagnostic: warn if MR-observed risk is suspiciously low ---
    mr_source_summary = combined["risk_source"].value_counts()
    n_mr_observed = int(mr_source_summary.get("mr_observed", 0))
    n_total_bins = len(combined)
    if n_mr_observed > 0:
        avg_b2_mr = combined.loc[combined["risk_source"] == "mr_observed", "b2_mr"].mean()
        avg_b2_main = combined.loc[combined["risk_source"] == "mr_observed", "b2_main"].mean()
        if avg_b2_main > 0 and avg_b2_mr / avg_b2_main < 0.1:
            logger.warning(
                f"LOW MR RISK: {n_mr_observed}/{n_total_bins} bins use MR-observed H6 risk, "
                f"but avg MR risk ({avg_b2_mr:.4f}) is <10% of main-period ({avg_b2_main:.4f}). "
                f"This may indicate immature loans diluting H6 outcomes. "
                f"Consider increasing mr_maturity_months or mr_min_obs_per_bin."
            )


def _compute_hybrid_mr_risk(
    data_booked: pd.DataFrame,
    data_demand_mr: pd.DataFrame,
    merge_keys: list[str],
    min_obs: int,
    multiplier: float = DEFAULT_RISK_MULTIPLIER,
    multiplier_h3: float | None = None,
    mr_extrapolation_method: str = "linear",
    mr_extrapolation_curvature: float = 1.0,
    mr_maturity_months: int = 6,
    maturity_reference_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-bin ``b2_ever_h6_tmp`` using MR outcomes when sufficient, else main-period.

    Parameters
    ----------
    mr_maturity_months : int
        Minimum number of months since booking for an account to be
        considered mature for H6 outcomes.  Accounts booked too recently
        are excluded from the ``n_obs_mr`` count and the ``b2_mr``
        calculation to avoid diluting risk with immature zeros.  Set to 0
        to disable maturity filtering (original behavior).

    Returns
    -------
    merge_df : DataFrame
        ``merge_keys`` + ``b2_ever_h6_tmp`` ready for merging into ``data_demand_mr``.
    comparison_df : DataFrame
        Per-bin diagnostic table with columns:
        ``merge_keys``, ``b2_main``, ``b2_mr``, ``n_obs_main``, ``n_obs_mr``,
        ``b2_ever_h6_tmp``, ``risk_source``, ``b2_delta``, ``b2_delta_pct``, ``mr_production``.
    """
    # --- Main-period aggregation (existing logic) ---
    main_agg = _grouped_b2(
        data_booked, merge_keys, "todu_30ever_h6", "todu_amt_pile_h6", multiplier, "b2_main", "n_obs_main"
    )[merge_keys + ["b2_main", "n_obs_main"]]

    # --- MR-period aggregation ---
    mr_booked = data_demand_mr[data_demand_mr["status_name"] == StatusName.BOOKED.value]
    mr_h6_valid = mr_booked[mr_booked["todu_30ever_h6"].notna() & mr_booked["todu_amt_pile_h6"].notna()]

    mr_h6_valid = _filter_mature_h6(mr_h6_valid, mr_maturity_months, maturity_reference_date)

    mr_agg = _grouped_b2(mr_h6_valid, merge_keys, "todu_30ever_h6", "todu_amt_pile_h6", multiplier, "b2_mr", "n_obs_mr")

    # MR production per bin
    if "oa_amt_h0" in mr_booked.columns:
        mr_prod = mr_booked.groupby(merge_keys)["oa_amt_h0"].sum().reset_index()
        mr_prod = mr_prod.rename(columns={"oa_amt_h0": "mr_production"})
        n_before = len(mr_agg)
        if mr_agg.duplicated(subset=merge_keys).any():
            logger.warning("Duplicate merge keys detected in mr_agg before outer merge with mr_prod.")
        if mr_prod.duplicated(subset=merge_keys).any():
            logger.warning("Duplicate merge keys detected in mr_prod before outer merge with mr_agg.")
        mr_agg = mr_agg.merge(mr_prod, on=merge_keys, how="outer")
        if len(mr_agg) > max(n_before, len(mr_prod)):
            logger.info(f"MR outer merge: {n_before} + {len(mr_prod)} → {len(mr_agg)} (keys not fully overlapping).")
    else:
        mr_agg["mr_production"] = 0.0

    mr_agg["mr_production"] = mr_agg["mr_production"].fillna(0.0)
    mr_agg = mr_agg[merge_keys + ["b2_mr", "n_obs_mr", "mr_production"]]

    # --- Outer join ---
    n_main = len(main_agg)
    n_mr = len(mr_agg)
    if main_agg.duplicated(subset=merge_keys).any():
        logger.warning("Duplicate merge keys detected in main_agg before outer merge with mr_agg.")
    if mr_agg.duplicated(subset=merge_keys).any():
        logger.warning("Duplicate merge keys detected in mr_agg before outer merge with main_agg.")
    combined = main_agg.merge(mr_agg, on=merge_keys, how="outer")
    if len(combined) > max(n_main, n_mr):
        logger.info(f"Main/MR outer merge: {n_main} + {n_mr} → {len(combined)} (keys not fully overlapping).")

    # --- H3 aggregation (needed before risk source selection for extrapolation) ---
    has_h3 = multiplier_h3 is not None and "todu_30ever_h3" in data_booked.columns
    if has_h3:
        h3_cols = ["todu_30ever_h3", "todu_amt_pile_h3"]

        # Main-period H3
        if all(c in data_booked.columns for c in h3_cols):
            main_h3_agg = _grouped_b2(data_booked, merge_keys, *h3_cols, multiplier_h3, "b2_main_h3")
            combined = combined.merge(main_h3_agg[merge_keys + ["b2_main_h3"]], on=merge_keys, how="left")
        else:
            combined["b2_main_h3"] = np.nan

        # MR-period H3 — only accounts with mature H3 (maturity >= 3 months)
        if all(c in mr_booked.columns for c in h3_cols):
            mr_h3_valid = mr_booked[mr_booked["todu_30ever_h3"].notna() & mr_booked["todu_amt_pile_h3"].notna()]
            # Filter for H3 maturity (>= 3 months of seasoning).  Anchor to the
            # observation horizon (maturity_reference_date, i.e. the booking-window
            # end) for consistency with the H6 maturity filter — not max(mis_date),
            # which drifts earlier when the latest cohorts are sparse and over-excludes.
            h3_maturity_months = 3
            if "mis_date" in mr_h3_valid.columns and len(mr_h3_valid) > 0:
                h3_ref_date = (
                    pd.to_datetime(maturity_reference_date)
                    if maturity_reference_date is not None
                    else mr_h3_valid["mis_date"].max()
                )
                h3_maturity = _compute_account_maturity(mr_h3_valid["mis_date"], h3_ref_date)
                h3_mature_mask = h3_maturity >= h3_maturity_months
                n_h3_total = len(mr_h3_valid)
                n_h3_mature = h3_mature_mask.sum()
                if n_h3_mature > 0:
                    logger.info(
                        f"H3 maturity filter: {n_h3_mature:,}/{n_h3_total:,} accounts with "
                        f">={h3_maturity_months}mo maturity (ref_date={h3_ref_date.date()})"
                    )
                    mr_h3_valid = mr_h3_valid[h3_mature_mask]
                else:
                    logger.warning(
                        f"No accounts with >={h3_maturity_months}mo H3 maturity. "
                        f"H3 extrapolation will not be available."
                    )
                    mr_h3_valid = mr_h3_valid.iloc[:0]
            mr_h3_agg = _grouped_b2(mr_h3_valid, merge_keys, *h3_cols, multiplier_h3, "b2_mr_h3", "n_obs_mr_h3")
            # Do NOT fillna(0.0) — NaN means "no usable H3 data" and should
            # trigger fallback to main-period.  A genuine 0.0 (zero todu_30ever_h3)
            # is preserved and handled below via the can_extrapolate guard.
            combined = combined.merge(mr_h3_agg[merge_keys + ["b2_mr_h3", "n_obs_mr_h3"]], on=merge_keys, how="left")
        else:
            combined["b2_mr_h3"] = np.nan
            combined["n_obs_mr_h3"] = 0

    # --- Auto-calibrate extrapolation curvature ---
    if mr_extrapolation_method == "auto" and has_h3:
        from src.analysis.mr_extrapolation import fit_h3_extrapolation_curve

        valid_fit = combined["b2_main_h3"].notna() & combined["b2_main"].notna()
        if valid_fit.sum() >= 4:
            method_auto, curvature_auto, fit_diag = fit_h3_extrapolation_curve(
                combined.loc[valid_fit, "b2_main_h3"].values,
                combined.loc[valid_fit, "b2_main"].values,
                weights=combined.loc[valid_fit, "n_obs_main"].values,
            )
            mr_extrapolation_method = method_auto
            mr_extrapolation_curvature = curvature_auto
            logger.debug(
                f"Auto-calibrated H3→H6 extrapolation: method={method_auto}, "
                f"curvature={curvature_auto:.3f} (alpha={fit_diag['alpha']:.3f}, "
                f"SE={fit_diag['se']:.3f}, R²={fit_diag['r_squared']:.3f}, "
                f"n_bins={fit_diag['n_bins']})"
            )

            # --- Ecological-transfer validation (log-only) ---
            # The alpha above is a CROSS-BIN slope but is applied as a WITHIN-BIN TEMPORAL maturation
            # exponent. When the main period spans ≥2 months we can estimate the maturation slope
            # directly (per bin: H3 vs H6 across months, bin fixed effects removed) and warn when it
            # diverges materially — signalling the cross-bin curvature is a weak proxy for maturation.
            if "mis_date" in data_booked.columns:
                try:
                    from src.analysis.mr_extrapolation import fit_h3_curvature_within_bin_temporal

                    _h3c = ["todu_30ever_h3", "todu_amt_pile_h3"]
                    _h6c = ["todu_30ever_h6", "todu_amt_pile_h6"]
                    if all(c in data_booked.columns for c in _h3c + _h6c):
                        _bt = data_booked[merge_keys + _h3c + _h6c + ["mis_date"]].copy()
                        _bt["_period"] = pd.to_datetime(_bt["mis_date"]).dt.to_period("M").astype(str)
                        _grp = _bt.groupby(merge_keys + ["_period"])
                        _cell = _grp[_h3c + _h6c].sum()
                        _cell["_n"] = _grp.size()
                        _cell = _cell.reset_index()
                        _cell["_b2_h3"] = calculate_b2_ever_h6(
                            _cell["todu_30ever_h3"], _cell["todu_amt_pile_h3"], multiplier=multiplier_h3, decimals=6
                        )
                        _cell["_b2_h6"] = calculate_b2_ever_h6(
                            _cell["todu_30ever_h6"], _cell["todu_amt_pile_h6"], multiplier=multiplier, decimals=6
                        )
                        _bin_id = _cell[merge_keys].astype(str).agg("|".join, axis=1).to_numpy()
                        alpha_within, wdiag = fit_h3_curvature_within_bin_temporal(
                            _bin_id,
                            _cell["_b2_h3"].to_numpy(),
                            _cell["_b2_h6"].to_numpy(),
                            weights=_cell["_n"].to_numpy(),
                        )
                        if np.isfinite(alpha_within):
                            gap = abs(alpha_within - fit_diag["alpha"])
                            combined_se = float(np.hypot(fit_diag.get("se", np.nan), wdiag.get("se", np.nan)))
                            margin = max(2.0 * combined_se, 0.5) if np.isfinite(combined_se) else 0.5
                            base = (
                                f"H3→H6 ecological-transfer check: cross-bin alpha={fit_diag['alpha']:.3f} "
                                f"vs within-bin temporal alpha={alpha_within:.3f} "
                                f"(bins={wdiag['n_bins']}, pairs={wdiag['n_pairs']}, gap={gap:.3f}, margin={margin:.3f})"
                            )
                            if gap > margin:
                                logger.warning(
                                    base + " — MATERIAL DIVERGENCE: the cross-bin curvature is a weak "
                                    "proxy for temporal maturation; treat extrapolated MR risk with caution."
                                )
                            else:
                                logger.info(base + " — consistent.")
                        else:
                            logger.debug(f"H3→H6 ecological-transfer check skipped: {wdiag.get('note')}")
                except (ValueError, KeyError) as _e:
                    logger.debug(f"H3→H6 ecological-transfer check skipped: {_e}")
        else:
            mr_extrapolation_method = "linear"
            mr_extrapolation_curvature = 1.0
            logger.warning("Auto-calibration: insufficient bins for fitting, falling back to linear.")
    elif mr_extrapolation_method == "auto":
        mr_extrapolation_method = "linear"
        mr_extrapolation_curvature = 1.0
        logger.warning("Auto-calibration requires H3 data (multiplier_h3). Falling back to linear.")

    _log_h6_h3_ratio_trend(data_booked, multiplier, multiplier_h3, has_h3)

    # --- Choose risk source per bin ---
    # Mature H6 observed data (may be empty if MR window < mr_maturity_months). Require BOTH
    # enough observations AND a usable (non-NaN) b2_mr: a bin can clear min_obs yet still have
    # b2_mr = NaN (e.g. zero H6 exposure/pile so calculate_b2_ever_h6 is undefined). Without the
    # notna() guard such a bin was labeled "mr_observed" with a NaN risk; now it falls through to
    # H3 extrapolation / main-imputation / model-fallback like any other bin with no usable MR risk.
    use_mr = (combined["n_obs_mr"].fillna(0) >= min_obs) & combined["b2_mr"].notna()

    if has_h3:
        # H3→H6 ratio from main-period (fully mature) data
        # Guard: both b2_main and b2_main_h3 must be valid and > threshold for
        # a meaningful ratio.  Threshold is relative to the segment's median H3
        # rate (10% of median, floored at 0.001) so low-risk portfolios don't
        # lose most bins to the filter (#12).
        h3_vals = combined["b2_main_h3"].dropna()
        h3_vals_pos = h3_vals[h3_vals > 0]
        if len(h3_vals_pos) > 0:
            h3_ratio_threshold = max(float(h3_vals_pos.median()) * 0.1, 0.001)
        else:
            h3_ratio_threshold = 0.001
        logger.debug(f"H3 ratio threshold: {h3_ratio_threshold:.4f} (10% of median H3 rate)")
        ratio_valid = (
            combined["b2_main"].notna()
            & (combined["b2_main"] > 0)
            & combined["b2_main_h3"].notna()
            & (combined["b2_main_h3"].abs() > h3_ratio_threshold)
            & (combined["n_obs_main"].fillna(0) >= min_obs)
        )
        h6_h3_ratio_raw = np.where(ratio_valid, combined["b2_main"] / combined["b2_main_h3"], np.nan)

        # Compute a global (median) ratio for bins with unreliable per-bin estimates
        valid_ratios = h6_h3_ratio_raw[np.isfinite(h6_h3_ratio_raw)]
        global_h6_h3_ratio = float(np.median(valid_ratios)) if len(valid_ratios) > 0 else np.nan

        # --- Reconciliation: compare per-bin vs global ratio computations ---
        if len(valid_ratios) > 0:
            # Per-bin ratios (what we use for extrapolation)
            per_bin_mean = float(np.mean(valid_ratios))
            per_bin_median = float(np.median(valid_ratios))

            # Global ratio from raw numerators/denominators (not sum of rates)
            # Recompute from data_booked directly (main_agg may have dropped raw columns)
            valid_mask = ratio_valid
            valid_keys = combined.loc[valid_mask, merge_keys]
            if len(valid_keys) > 0:
                booked_valid = data_booked.merge(valid_keys, on=merge_keys, how="inner")
                h6_cols_raw = ["todu_30ever_h6", "todu_amt_pile_h6"]
                h3_cols_raw = ["todu_30ever_h3", "todu_amt_pile_h3"]
                if all(c in booked_valid.columns for c in h6_cols_raw):
                    global_h6_rate = calculate_b2_ever_h6(
                        booked_valid["todu_30ever_h6"].sum(),
                        booked_valid["todu_amt_pile_h6"].sum(),
                        multiplier=multiplier,
                        decimals=6,
                    )
                else:
                    global_h6_rate = np.nan
                if all(c in booked_valid.columns for c in h3_cols_raw):
                    global_h3_rate = calculate_b2_ever_h6(
                        booked_valid["todu_30ever_h3"].sum(),
                        booked_valid["todu_amt_pile_h3"].sum(),
                        multiplier=multiplier_h3,
                        decimals=6,
                    )
                else:
                    global_h3_rate = np.nan
                ratio_of_sums = (
                    float(global_h6_rate / global_h3_rate)
                    if pd.notna(global_h6_rate) and pd.notna(global_h3_rate) and global_h3_rate > 0
                    else np.nan
                )
            else:
                ratio_of_sums = np.nan

            # Weighted ratio (by n_obs)
            weights = combined.loc[ratio_valid, "n_obs_main"].values
            wt_ratio = float(np.average(valid_ratios, weights=weights)) if weights.sum() > 0 else np.nan

            logger.debug("H6/H3 RATIO RECONCILIATION (main period):")
            logger.debug("  Per-bin (used for extrapolation):")
            logger.debug(f"    median={per_bin_median:.3f}  mean={per_bin_mean:.3f}  n_bins={len(valid_ratios)}")
            logger.debug(f"    obs-weighted mean={wt_ratio:.3f}")
            logger.debug("  Per-bin individual ratios:")
            valid_positions = np.where(ratio_valid)[0]
            for i, (_idx, row) in enumerate(combined[ratio_valid].iterrows()):
                keys_str = ", ".join(f"{k}={row[k]}" for k in merge_keys)
                pos = valid_positions[i]  # position in the full DataFrame
                logger.debug(
                    f"    {keys_str}: b2_main={row['b2_main'] * 100:.2f}%  "
                    f"b2_main_h3={row['b2_main_h3'] * 100:.2f}%  "
                    f"ratio={h6_h3_ratio_raw[pos]:.3f}  n_obs={int(row['n_obs_main'])}"
                )
            logger.debug(f"  Global (Σb2_main / Σb2_main_h3): {ratio_of_sums:.3f}")
            logger.debug(
                f"  NOTE: extrapolation uses per-bin median ({per_bin_median:.3f}). "
                f"Monthly trend mean ({np.mean(valid_ratios):.3f}) differs due to "
                f"aggregation axis (bins vs months) and statistic (median vs mean)."
            )

        # Use per-bin ratio where reliable, fall back to global median
        h6_h3_ratio = np.where(np.isfinite(h6_h3_ratio_raw), h6_h3_ratio_raw, global_h6_h3_ratio)

        # Robust clipping to prevent extreme ratios from dominating extrapolation.
        # Fixed [0.5, 5.0] can bias results when the ratio distribution drifts,
        # so we clip to percentiles of the raw per-bin ratios (degenerate-band
        # safe — see _robust_ratio_clip_band, #51).
        lower_q, upper_q = _robust_ratio_clip_band(h6_h3_ratio_raw)

        n_clipped_low = int((h6_h3_ratio < lower_q).sum())
        n_clipped_high = int((h6_h3_ratio > upper_q).sum())
        if n_clipped_low > 0 or n_clipped_high > 0:
            logger.warning(
                f"H6/H3 ratio clipping: {n_clipped_low} bin(s) below {lower_q:.3f}, "
                f"{n_clipped_high} bin(s) above {upper_q:.3f} "
                f"(range before clip: [{np.nanmin(h6_h3_ratio):.2f}, {np.nanmax(h6_h3_ratio):.2f}])."
            )

        h6_h3_ratio = np.clip(h6_h3_ratio, lower_q, upper_q)

        # H3 extrapolation: MR H3 risk × calibrated H6/H3 scaling
        # Use a lower threshold for H3 obs — we only have ~half the MR window
        # with mature H3, so requiring the full min_obs is too strict
        h3_min_obs = max(min_obs // 2, 10)
        has_h3_obs = (
            combined["b2_mr_h3"].notna()
            # Zero H3 risk with enough observations IS valid — it means genuinely low risk.
            # Only NaN (no data) should trigger fallback. We keep b2_mr_h3 >= 0 to exclude
            # negative artifacts while accepting genuine zeros.
            & (combined["b2_mr_h3"] >= 0)
            & (combined["n_obs_mr_h3"].fillna(0) >= h3_min_obs)
        )

        can_extrapolate = has_h3_obs & np.isfinite(h6_h3_ratio)
        h6_from_h3 = extrapolate_h3_to_h6(
            combined["b2_mr_h3"],
            h6_h3_ratio,
            method=mr_extrapolation_method,
            curvature=mr_extrapolation_curvature,
            b2_h3_main=combined.get("b2_main_h3"),
        )

        # Bins only in MR (no main data) with insufficient H6 AND no H3 extrapolation:
        # leave NaN for model fallback.  Must be computed AFTER can_extrapolate to avoid
        # blocking valid H3 extrapolation for MR-only bins.
        only_mr_sparse = combined["b2_main"].isna() & ~use_mr & ~can_extrapolate

        # Priority (highest to lowest):
        #   1. MR H6 observed — direct MR risk when maturity and sample size are sufficient
        #   2. H3 extrapolation — MR H3 scaled by main-period H6/H3 ratio
        #   3. Main-period imputation — fallback when no MR signal available
        #   4. Model fallback — bins that only exist in MR with no main data and no H3
        conditions = [only_mr_sparse, use_mr, can_extrapolate]
        risk_choices = [np.nan, combined["b2_mr"], h6_from_h3]
        source_choices = ["model_fallback", "mr_observed", "h3_extrapolated"]

        combined["b2_ever_h6_tmp"] = np.select(conditions, risk_choices, default=combined["b2_main"])
        combined["risk_source"] = np.select(conditions, source_choices, default="main_imputed")

        combined["h6_h3_ratio"] = h6_h3_ratio

        # --- H3 floor enforcement ---
        # H6 risk must always be >= H3 risk: defaults can only accumulate over
        # a longer horizon.  Use best available H3 (MR if any data, else main).
        # Unlike extrapolation (which needs min_obs for reliability), the floor
        # is valid with any non-NaN H3 observation.
        # Gate MR H3 usage by the same reliability criterion used for can_extrapolate.
        # This prevents unreliable MR H3 bins (low n_obs_mr_h3) from overriding the
        # intended reliability hierarchy.
        if "b2_main_h3" in combined.columns:
            b2_main_h3 = combined["b2_main_h3"]
        else:
            b2_main_h3 = pd.Series(np.nan, index=combined.index)
        h3_floor = combined["b2_mr_h3"].where(has_h3_obs, b2_main_h3)
        floored_mask = combined["b2_ever_h6_tmp"].notna() & h3_floor.notna() & (combined["b2_ever_h6_tmp"] < h3_floor)
        n_floored = int(floored_mask.sum())
        if n_floored > 0:
            shortfall = (h3_floor[floored_mask] - combined.loc[floored_mask, "b2_ever_h6_tmp"]) * 100
            logger.warning(
                f"H3 floor: {n_floored} bin(s) had simulated H6 < observed H3. "
                f"Clamped to H3 value (avg shortfall: {shortfall.mean():.3f}pp)."
            )
            combined.loc[floored_mask, "b2_ever_h6_tmp"] = h3_floor[floored_mask]

        n_extrapolated = (combined["risk_source"] == "h3_extrapolated").sum()
        n_main = (combined["risk_source"] == "main_imputed").sum()
        n_mr_obs = (combined["risk_source"] == "mr_observed").sum()
        logger.info(
            f"Risk sources: h3_extrapolated={n_extrapolated}, mr_observed={n_mr_obs}, "
            f"main_imputed={n_main}, model_fallback={(combined['risk_source'] == 'model_fallback').sum()} "
            f"(global H6/H3 ratio={global_h6_h3_ratio:.3f}, h3_min_obs={h3_min_obs})"
        )
    else:
        # No H3 columns — use H6 observed or main-period only
        only_mr_sparse = combined["b2_main"].isna() & ~use_mr
        conditions = [only_mr_sparse, use_mr]
        risk_choices = [np.nan, combined["b2_mr"]]
        source_choices = ["model_fallback", "mr_observed"]

        combined["b2_ever_h6_tmp"] = np.select(conditions, risk_choices, default=combined["b2_main"])
        combined["risk_source"] = np.select(conditions, source_choices, default="main_imputed")

    _log_per_bin_risk_diagnostic(combined, merge_keys)

    # --- Comparison diagnostics ---
    combined["b2_delta"] = combined["b2_mr"] - combined["b2_main"]
    combined["b2_delta_pct"] = np.where(
        combined["b2_main"].abs() > 1e-9,
        combined["b2_delta"] / combined["b2_main"] * 100,
        np.nan,
    )

    comparison_cols = merge_keys + [
        "b2_main",
        "b2_mr",
        "n_obs_main",
        "n_obs_mr",
        "b2_ever_h6_tmp",
        "risk_source",
        "b2_delta",
        "b2_delta_pct",
        "mr_production",
    ]

    # --- H3 comparison diagnostics ---
    if has_h3:
        combined["b2_delta_h3"] = combined["b2_mr_h3"] - combined["b2_main_h3"]
        combined["b2_delta_pct_h3"] = np.where(
            combined["b2_main_h3"].abs() > 1e-9,
            combined["b2_delta_h3"] / combined["b2_main_h3"] * 100,
            np.nan,
        )
        comparison_cols += ["b2_main_h3", "b2_mr_h3", "n_obs_mr_h3", "b2_delta_h3", "b2_delta_pct_h3", "h6_h3_ratio"]

    comparison_df = combined[comparison_cols].copy()

    # Record resolved extrapolation settings (useful when auto was used)
    comparison_df["fitted_method"] = mr_extrapolation_method
    comparison_df["fitted_curvature"] = mr_extrapolation_curvature

    merge_df = combined[merge_keys + ["b2_ever_h6_tmp"]].copy()
    if merge_df.duplicated(merge_keys).any():
        # Safety: outer merges should not expand rows when merge_keys are unique.
        # If duplicates appear (upstream merge key non-uniqueness), collapse them
        # deterministically to keep downstream merges row-preserving.
        logger.warning(
            "MR hybrid merge: merge_df has non-unique merge_keys; collapsing duplicates "
            f"(keys duplicated={int(merge_df.duplicated(merge_keys).sum())})."
        )
        merge_df = merge_df.groupby(merge_keys, as_index=False)["b2_ever_h6_tmp"].mean()
    return merge_df, comparison_df


def _restore_tier1_actuals(data_demand_mr: pd.DataFrame) -> int:
    """Restore ACTUAL H6 numerator/denominator for Tier-1 (mature) accounts (audit #30).

    ``process_mr_period`` wipes and refills ``todu_amt_pile_h6`` (model-predicted,
    pro-rated by ``oa_amt``) and ``todu_30ever_h6`` (= ``b2_tmp × pile / mult``)
    for ALL booked accounts — which silently overwrote the Tier-1 actuals that
    ``_assign_tiered_risk`` had restored. For a mature account the per-account
    actual rate ``b2_i = mult·num_i/pile_i`` then got multiplied by a DIFFERENT
    denominator, so the reconstructed numerator was ``num_i·(pred_pile/actual_pile)``
    and the bin aggregate became a predicted-exposure-weighted mean of per-account
    ratios instead of the actual ratio-of-sums. This puts the actual numerator AND
    denominator back, making Tier-1 bins aggregate to Σnum_actual/Σpile_actual.

    Returns the number of restored accounts.
    """
    if "_mr_tier" not in data_demand_mr.columns:
        return 0
    tier1 = (
        (data_demand_mr["_mr_tier"] == 1)
        & data_demand_mr.get("_actual_todu_30ever_h6", pd.Series(dtype=float)).notna()
        & data_demand_mr.get("_actual_todu_amt_pile_h6", pd.Series(dtype=float)).notna()
    )
    n = int(tier1.sum())
    if n:
        data_demand_mr.loc[tier1, "todu_amt_pile_h6"] = data_demand_mr.loc[tier1, "_actual_todu_amt_pile_h6"]
        data_demand_mr.loc[tier1, "todu_30ever_h6"] = data_demand_mr.loc[tier1, "_actual_todu_30ever_h6"]
        logger.info(
            f"Tier-1 (mature) accounts: restored ACTUAL H6 outcomes for {n:,} account(s) "
            "(model-predicted exposure applies to immature tiers only — audit #30)."
        )
    return n


def _assign_tiered_risk(
    data_demand_mr: pd.DataFrame,
    merge_df: pd.DataFrame,
    comparison_df: pd.DataFrame | None,
    merge_keys: list[str],
    multiplier: float = DEFAULT_RISK_MULTIPLIER,
    multiplier_h3: float | None = None,
    mr_extrapolation_method: str = "linear",
    mr_extrapolation_curvature: float = 1.0,
    mr_maturity_months: int = 6,
    min_obs_per_bin: int = 30,
    maturity_reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Assign per-account tiered MR risk based on maturity.

    Tier 1: >=mr_maturity_months months maturity — use actual H6 outcomes.
    Tier 2: >=3 months and, when mr_maturity_months > 0, <mr_maturity_months — the bin forecast
        max(curve(H3_bin), H3_bin) allocated to accounts in proportion to their H3, normalised so the
        oa-weighted (= H6-exposure-weighted) bin rate equals the forecast (when the bin H3 is reliable).
    Tier 3: otherwise for remaining booked accounts — use whatever per-bin risk was
        provided in ``merge_df`` (bin-level main / MR observed / etc.).
    Tier 4: unfilled (no merge match) — handled by model_fallback downstream.

    Parameters
    ----------
    data_demand_mr : DataFrame
        MR demand data.  Must already have ``_actual_todu_30ever_h6`` and
        ``_actual_todu_amt_pile_h6`` preserved before H6 columns were dropped.
        Also needs ``b2_ever_h6_tmp`` from merge_df for tier 3/4.
    merge_df : DataFrame
        Per-bin ``b2_ever_h6_tmp`` from ``_compute_hybrid_mr_risk``.
    comparison_df : DataFrame or None
        Per-bin diagnostic table; must contain ``h6_h3_ratio`` column when
        Tier 2 is enabled.
    merge_keys : list[str]
        Bin variables for merging.
    multiplier : float
        Risk multiplier for H6 (default 7).
    multiplier_h3 : float or None
        Risk multiplier for H3.  If None, Tier 2 is disabled.
    mr_extrapolation_method : str
        Extrapolation method for ``extrapolate_h3_to_h6``.
    mr_extrapolation_curvature : float
        Curvature parameter for extrapolation.

    Returns
    -------
    DataFrame
        ``data_demand_mr`` with ``b2_ever_h6_tmp``, ``_mr_tier``, and
        reconstructed ``todu_30ever_h6`` / ``todu_amt_pile_h6`` for Tier 1.
    """
    booked_mask = data_demand_mr["status_name"] == StatusName.BOOKED.value

    # --- Compute maturity ---
    data_demand_mr["_mr_tier"] = 0  # default: not assigned
    if "mis_date" in data_demand_mr.columns:
        # Anchor maturity to the observation horizon (booking-window end) for
        # consistency with the H6/H3 maturity filters, not max(mis_date).
        maturity = _compute_account_maturity(data_demand_mr["mis_date"], maturity_reference_date)
    else:
        maturity = pd.Series(np.nan, index=data_demand_mr.index)

    # --- Tier 1: actual H6 (maturity >= mr_maturity_months) ---
    has_actual_h6 = (
        booked_mask
        & data_demand_mr.get("_actual_todu_30ever_h6", pd.Series(dtype=float)).notna()
        & data_demand_mr.get("_actual_todu_amt_pile_h6", pd.Series(dtype=float)).notna()
        & (maturity >= mr_maturity_months)
    )
    if has_actual_h6.any():
        actual_b2 = calculate_b2_ever_h6(
            data_demand_mr.loc[has_actual_h6, "_actual_todu_30ever_h6"],
            data_demand_mr.loc[has_actual_h6, "_actual_todu_amt_pile_h6"],
            multiplier=multiplier,
            decimals=6,
        )
        tier1_idx = data_demand_mr.index[has_actual_h6]
        actual_b2_arr = np.asarray(actual_b2, dtype=float)
        finite_local = np.isfinite(actual_b2_arr)
        valid_tier1_idx = tier1_idx[finite_local]
        data_demand_mr.loc[valid_tier1_idx, "b2_ever_h6_tmp"] = actual_b2_arr[finite_local]
        data_demand_mr.loc[valid_tier1_idx, "todu_30ever_h6"] = data_demand_mr.loc[
            valid_tier1_idx, "_actual_todu_30ever_h6"
        ]
        data_demand_mr.loc[valid_tier1_idx, "todu_amt_pile_h6"] = data_demand_mr.loc[
            valid_tier1_idx, "_actual_todu_amt_pile_h6"
        ]
        data_demand_mr.loc[valid_tier1_idx, "_mr_tier"] = 1

    # --- Tier 2: account-level H3 × bin ratio ---
    has_h3_cols = (
        multiplier_h3 is not None
        and "todu_30ever_h3" in data_demand_mr.columns
        and "todu_amt_pile_h3" in data_demand_mr.columns
        and comparison_df is not None
        and "h6_h3_ratio" in comparison_df.columns
    )
    if has_h3_cols:
        # Mirror reliability threshold used during per-bin H3 extrapolation.
        h3_min_obs = max(min_obs_per_bin // 2, 10)

        tier2_maturity = maturity >= 3
        if mr_maturity_months > 0:
            tier2_maturity = tier2_maturity & (maturity < mr_maturity_months)

        h3_eligible = (
            booked_mask
            & (data_demand_mr["_mr_tier"] == 0)
            & tier2_maturity
            & data_demand_mr["todu_30ever_h3"].notna()
            & data_demand_mr["todu_amt_pile_h3"].notna()
        )
        if h3_eligible.any():
            # Account-level H3 risk
            acct_b2_h3 = calculate_b2_ever_h6(
                data_demand_mr.loc[h3_eligible, "todu_30ever_h3"],
                data_demand_mr.loc[h3_eligible, "todu_amt_pile_h3"],
                multiplier=multiplier_h3,
                decimals=6,
            )

            # Merge bin-level calibration ratio and (optionally) reliability indicators.
            ratio_cols = merge_keys + ["h6_h3_ratio"]
            if "n_obs_mr_h3" in comparison_df.columns:
                ratio_cols.append("n_obs_mr_h3")
            if "b2_mr_h3" in comparison_df.columns:
                ratio_cols.append("b2_mr_h3")
            ratio_df = comparison_df[ratio_cols].drop_duplicates(subset=merge_keys)
            acct_keys = data_demand_mr.loc[h3_eligible, merge_keys].copy()
            acct_keys = acct_keys.merge(ratio_df, on=merge_keys, how="left")
            bin_ratio = acct_keys["h6_h3_ratio"].values

            # Reliability gate: only enforce floor / extrapolate when H3 is reliable at the bin level.
            if "n_obs_mr_h3" in acct_keys.columns and "b2_mr_h3" in acct_keys.columns:
                bin_n_obs_mr_h3 = acct_keys["n_obs_mr_h3"].fillna(0).values.astype(float)
                bin_b2_mr_h3 = acct_keys["b2_mr_h3"].values.astype(float)
                can_extrapolate_bin = np.isfinite(bin_ratio) & (bin_b2_mr_h3 >= 0) & (bin_n_obs_mr_h3 >= h3_min_obs)
            else:
                # Backward compatibility for unit tests / partial diagnostic tables.
                can_extrapolate_bin = np.isfinite(bin_ratio)

            # Also get b2_main_h3 for power extrapolation
            b2_main_h3_vals = None
            if "b2_main_h3" in comparison_df.columns:
                main_h3_df = comparison_df[merge_keys + ["b2_main_h3"]].drop_duplicates(subset=merge_keys)
                acct_main_h3 = data_demand_mr.loc[h3_eligible, merge_keys].merge(main_h3_df, on=merge_keys, how="left")
                b2_main_h3_vals = acct_main_h3["b2_main_h3"].values

            # Extrapolate H3 → H6 at the BIN level, where the curve was fitted, then allocate to accounts
            # so the RECONSTRUCTED bin rate equals that forecast (audit 2026-10-31 F1 + follow-up).
            #  1. Forecast once per bin on the cohort's Σnum/Σden H3: t = max(curve(H3_bin), H3_bin) (H3 floor
            #     at the bin level). A nonlinear curve applied to each account's sparse H3 and averaged does
            #     not reproduce the curve at the bin's H3 (Jensen gap).
            #  2. Accounts get H3_account × m_bin with m_bin = t / (oa-weighted mean of account H3). The H6
            #     exposure of these accounts is later pro-rated by oa_amt within the bin, so this makes the
            #     reconstructed Σnum/Σden equal t whatever the mix of H3 and H6 exposures — the former
            #     per-account ratio (also for method="linear") drifted by the defaulters' oa/H3-pile mix.
            #     Without usable account H3 weight the bin forecast is assigned uniformly.
            # Weights = the H6 exposure the reconstruction will use (pro-rated by oa_amt); the H3 pile
            # stands in when oa_amt is unavailable (partial frames in unit tests).
            weight_col = "oa_amt" if "oa_amt" in data_demand_mr.columns else "todu_amt_pile_h3"
            cohort = data_demand_mr.loc[
                h3_eligible, list(dict.fromkeys(merge_keys + ["todu_30ever_h3", "todu_amt_pile_h3", weight_col]))
            ]
            cohort = cohort.assign(_acct_h3=acct_b2_h3.values, _w=cohort[weight_col].values)
            cohort_h3 = _grouped_b2(
                cohort, merge_keys, "todu_30ever_h3", "todu_amt_pile_h3", multiplier_h3, "_cohort_b2_h3"
            )[merge_keys + ["_cohort_b2_h3"]]
            usable = cohort["_acct_h3"].notna() & cohort["_w"].notna()
            weighted = (
                cohort[usable]
                .assign(_w_h3=lambda d: d["_acct_h3"] * d["_w"])
                .groupby(merge_keys)[["_w_h3", "_w"]]
                .sum()
                .reset_index()
            )
            weighted["_oa_mean_h3"] = weighted["_w_h3"] / weighted["_w"].replace(0, np.nan)
            per_acct = acct_keys[merge_keys].merge(cohort_h3, on=merge_keys, how="left")
            per_acct = per_acct.merge(weighted[merge_keys + ["_oa_mean_h3"]], on=merge_keys, how="left")
            bin_h3 = per_acct["_cohort_b2_h3"].values.astype(float)
            oa_mean_h3 = per_acct["_oa_mean_h3"].values.astype(float)
            bin_h6 = np.asarray(
                extrapolate_h3_to_h6(
                    bin_h3,
                    bin_ratio,
                    method=mr_extrapolation_method,
                    curvature=mr_extrapolation_curvature,
                    b2_h3_main=b2_main_h3_vals,
                ),
                dtype=float,
            )
            # H3 floor (H6 >= H3) at the bin level, only when the bin-level H3 is reliable.
            bin_h6 = np.where(can_extrapolate_bin, np.maximum(bin_h6, bin_h3), bin_h6)
            acct_h3_vals = acct_b2_h3.values.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                h6_extrapolated = np.where(
                    oa_mean_h3 > 0, acct_h3_vals * (bin_h6 / oa_mean_h3), np.where(bin_h6 == 0, 0.0, bin_h6)
                )
            h6_extrapolated = np.where(np.isfinite(acct_h3_vals), h6_extrapolated, np.nan)

            tier2_idx = data_demand_mr.index[h3_eligible]
            finite_extrapolated = can_extrapolate_bin & np.isfinite(h6_extrapolated)
            valid_idx = tier2_idx[finite_extrapolated]
            data_demand_mr.loc[valid_idx, "b2_ever_h6_tmp"] = h6_extrapolated[finite_extrapolated]
            data_demand_mr.loc[valid_idx, "_mr_tier"] = 2

    # --- Tier 3: bin-level main rate (remaining booked with a merge match) ---
    tier3_mask = booked_mask & (data_demand_mr["_mr_tier"] == 0) & data_demand_mr["b2_ever_h6_tmp"].notna()
    data_demand_mr.loc[tier3_mask, "_mr_tier"] = 3

    # --- Tier 4: unfilled (NaN b2_ever_h6_tmp) → model_fallback downstream ---
    tier4_mask = booked_mask & (data_demand_mr["_mr_tier"] == 0)
    data_demand_mr.loc[tier4_mask, "_mr_tier"] = 4

    # --- Log tier distribution ---
    tier_counts = data_demand_mr.loc[booked_mask, "_mr_tier"].value_counts().sort_index()
    total_booked = booked_mask.sum()
    logger.debug("TIERED MR RISK RECONSTRUCTION:")
    tier_labels = {1: "Actual H6", 2: "Account H3→H6", 3: "Bin-level main", 4: "Model fallback"}
    for tier, label in tier_labels.items():
        n = int(tier_counts.get(tier, 0))
        pct = n / max(total_booked, 1) * 100
        logger.debug(f"  Tier {tier} ({label}): {n:,} accounts ({pct:.1f}%)")

    # Safety net: warn if any booked accounts still have unresolved risk after all tiers
    booked_mask_final = data_demand_mr["status_name"] == StatusName.BOOKED.value
    unresolved = booked_mask_final & data_demand_mr["b2_ever_h6_tmp"].isna()
    n_unresolved = int(unresolved.sum())
    if n_unresolved > 0:
        logger.warning(
            f"TIERED RISK: {n_unresolved} booked accounts remain with NaN risk after all tiers. "
            f"These will be excluded from risk metrics but counted in production. "
            f"Consider lowering mr_min_obs_per_bin or checking bin coverage."
        )

    # NOTE: the _actual_todu_* columns are intentionally KEPT — process_mr_period
    # wipes/refills todu_* with model-predicted reconstructions for all booked
    # accounts and _restore_tier1_actuals needs the actuals afterwards (audit #30).
    # They are dropped there, right after the restore.

    return data_demand_mr


# =============================================================================
# Phase helpers extracted from process_mr_period (R2b-v todo #57)
# =============================================================================


def _write_mr_visualization(
    data_summary_desagregado_mr: pd.DataFrame,
    settings: "PreprocessingSettings",
    file_suffix: str,
    output: OutputPaths,
) -> None:
    """Write the MR-period b2_ever_h6 visualization to disk.

    Dispatches on ``len(settings.variables)``:
      - 1 variable → bar chart
      - 2 variables → 3D surface
      - 3+ variables → per-slice heatmap subplots (sliced by the 3rd var)

    Computes ``b2_ever_h6`` (and optionally ``b2_ever_h3``) from the
    aggregated MR summary DataFrame and writes the result to
    ``output.mr_b2_visualization_html(file_suffix)``. Pure writer —
    returns None; all state flows through parameters.
    """
    VARIABLES = settings.variables

    data_surf_mr = data_summary_desagregado_mr.copy()
    data_surf_mr["b2_ever_h6"] = calculate_b2_ever_h6(
        data_surf_mr["todu_30ever_h6"],
        data_surf_mr["todu_amt_pile_h6"],
        multiplier=settings.multiplier,
        as_percentage=True,
    )
    # Compute complementary H3 metric on MR surface when columns are available
    if "todu_30ever_h3" in data_surf_mr.columns and "todu_amt_pile_h3" in data_surf_mr.columns:
        data_surf_mr["b2_ever_h3"] = calculate_b2_ever_h6(
            data_surf_mr["todu_30ever_h3"],
            data_surf_mr["todu_amt_pile_h3"],
            multiplier=settings.multiplier_h3,
            as_percentage=True,
        )

    if len(VARIABLES) == 1:
        logger.info("Generating b2_ever_h6 bar chart for MR dataset (1-variable)...")
        var0 = VARIABLES[0]
        data_bar = data_surf_mr.sort_values(var0)

        fig_mr = go.Figure()
        fig_mr.add_trace(
            go.Bar(
                x=data_bar[var0].astype(str),
                y=data_bar["b2_ever_h6"],
                marker_color="indianred",
                text=data_bar["b2_ever_h6"].round(2),
                textposition="outside",
            )
        )
        styles.apply_plotly_style(
            fig_mr,
            title=f"B2 Ever H6 by {var0} (MR Period){file_suffix}",
            width=900,
            height=500,
        )
        fig_mr.update_layout(xaxis_title=var0, yaxis_title="b2_ever_h6 (%)")

        output_plot_path_mr = output.mr_b2_visualization_html(file_suffix)
        fig_mr.write_html(output_plot_path_mr)
        logger.info(f"MR 1D visualization saved to {output_plot_path_mr}")

    elif len(VARIABLES) == 2:
        logger.info("Generating b2_ever_h6 visualization for MR dataset...")

        fig_mr = go.Figure()

        data_surf_pivot_mr = data_surf_mr.pivot(index=VARIABLES[1], columns=VARIABLES[0], values="b2_ever_h6")

        fig_mr.add_trace(
            go.Surface(
                x=data_surf_pivot_mr.columns,
                y=data_surf_pivot_mr.index,
                z=data_surf_pivot_mr.values,
                colorscale="turbo",
            )
        )

        styles.apply_plotly_style(
            fig_mr,
            title=f"B2 Ever H6 vs. Octroi and Risk Score (MR Period - Aggregated){file_suffix}",
            width=1500,
            height=700,
        )

        fig_mr.update_layout(
            scene=dict(
                xaxis=dict(title=VARIABLES[0]),
                yaxis=dict(title=VARIABLES[1]),
                zaxis=dict(title="b2_ever_h6"),
                aspectratio=dict(x=1, y=1, z=1),
            )
        )

        output_plot_path_mr = output.mr_b2_visualization_html(file_suffix)
        fig_mr.write_html(output_plot_path_mr)
        logger.info(f"MR Visualization saved to {output_plot_path_mr}")
    elif len(VARIABLES) >= 3:
        logger.info(f"Generating per-slice MR heatmaps for {len(VARIABLES)}-variable grid...")
        from plotly.subplots import make_subplots

        var0, var1, var2 = VARIABLES[0], VARIABLES[1], VARIABLES[2]
        v2_vals = sorted(data_surf_mr[var2].unique())

        fig_mr = make_subplots(
            rows=1,
            cols=len(v2_vals),
            subplot_titles=[f"{var2} = {v}" for v in v2_vals],
        )

        for col_idx, v2 in enumerate(v2_vals, start=1):
            slice_df = data_surf_mr[data_surf_mr[var2] == v2]
            pivot = slice_df.pivot(index=var1, columns=var0, values="b2_ever_h6").sort_index(ascending=True)
            text_pivot = slice_df.copy()
            text_pivot["_text"] = text_pivot.apply(
                lambda r: f"{r.get('oa_amt_h0', 0) / 1e6:,.1f}M\n{r['b2_ever_h6']:.1f}%", axis=1
            )
            text_piv = text_pivot.pivot(index=var1, columns=var0, values="_text").sort_index(ascending=True)

            fig_mr.add_trace(
                go.Heatmap(
                    x=[str(c) for c in pivot.columns],
                    y=[str(r) for r in pivot.index],
                    z=pivot.values,
                    text=text_piv.values if not text_piv.empty else None,
                    texttemplate="%{text}",
                    colorscale=[(0, "rgba(255,255,255,1)"), (1, "rgba(157,13,20,1)")],
                    zmin=0,
                    showscale=col_idx == len(v2_vals),
                ),
                row=1,
                col=col_idx,
            )
            fig_mr.update_xaxes(title_text=var0, row=1, col=col_idx)
            if col_idx == 1:
                fig_mr.update_yaxes(title_text=var1, row=1, col=col_idx)

        styles.apply_plotly_style(
            fig_mr,
            title=f"B2 Ever H6 — MR Period (Aggregated){file_suffix}",
            width=max(500 * len(v2_vals), 800),
            height=500,
        )

        output_plot_path_mr = output.mr_b2_visualization_html(file_suffix)
        fig_mr.write_html(output_plot_path_mr)
        logger.info(f"MR per-slice visualization saved to {output_plot_path_mr}")


#: Below this many booked MR loans with a matured HRI the interval is not shown: a handful of
#: loans without an event resamples to [0, 0], which reads as certainty.
MR_HRI_MIN_MATURED_LOANS = 30


def mr_hri_interval(
    data_demand_mr: pd.DataFrame,
    rep_cells: pd.DataFrame,
    mask: np.ndarray | None,
    grid: object | None,
    variables: list[str],
    n_bootstraps: int | None = None,
    annual_coef: float = 1.0,
) -> dict:
    """Bootstrap interval of the HRI of the MR policy on the MR cohort: ``hri_ci_lower/upper/basis``.

    Same rule as the main period, on the later loans: the booked loans of the accepted cells are
    resampled (raw outcomes — the MR period is never shrunk), and the modelled HRI of the rejected
    demand enters only when *rep_cells* carries it (an HRI-optimised run). Empty when the cohort has
    no HRI, fewer than ``MR_HRI_MIN_MATURED_LOANS`` matured loans, a degenerate (zero-width)
    result or no policy to apply; a failure is logged and never stops the period — the interval
    decorates a figure, it decides nothing.

    It is a FIXED-MASK interval: the loans vary, the accepted cells do not. That is the whole
    uncertainty for a frozen policy (HRI mode, fixed cutoffs, ``mr_reoptimize_cutoffs = false``);
    when the MR mask was re-optimised on this same cohort it leaves the re-selection out and
    under-covers.
    """
    from src.analysis import bootstrap
    from src.core.constants import DEFAULT_N_BOOTSTRAPS, Columns, RejectReason
    from src.core.risk_indicators import HRI_H6, hri_available

    if mask is None or grid is None or Columns.STATUS_NAME not in data_demand_mr.columns:
        return {}
    booked = data_demand_mr[data_demand_mr[Columns.STATUS_NAME] == StatusName.BOOKED.value]
    if booked.empty or not hri_available(booked):
        return {}
    n_matured = int(booked[HRI_H6.den_col].notna().sum())
    if n_matured < MR_HRI_MIN_MATURED_LOANS:
        logger.debug(f"MR HRI CI skipped: {n_matured} booked loan(s) with a matured HRI.")
        return {}
    rejected = None
    if Columns.REJECT_REASON in data_demand_mr.columns:
        rejected = data_demand_mr[
            (data_demand_mr[Columns.STATUS_NAME] == StatusName.REJECTED.value)
            & (data_demand_mr[Columns.REJECT_REASON] == RejectReason.SCORE.value)
        ]
    rep_den = f"{HRI_H6.den_col}_rep"
    if (rejected is None or rejected.empty) and rep_den in rep_cells.columns and rep_cells[rep_den].sum() > 0:
        logger.warning(
            "MR HRI CI: the MR cells carry a modelled HRI for the rejected demand but the score-rejected loans "
            "cannot be identified (no reject_reason in keep_vars?) — the interval covers the booked loans only, "
            "the MR HRI it decorates includes the swap-in."
        )
    try:
        ci = bootstrap.calculate_bootstrap_intervals(
            data_booked=booked,
            variables=list(variables),
            multiplier=HRI_H6.multiplier(),
            n_bootstraps=n_bootstraps or DEFAULT_N_BOOTSTRAPS,
            annual_coef=annual_coef,
            mask=mask,
            grid=grid,
            rejected_loans=rejected,
            rep_cells=rep_cells,
            indicator=HRI_H6,
        )
    except Exception:
        logger.warning(
            "MR HRI confidence interval could not be computed — the MR HRI is shown without one.", exc_info=True
        )
        return {}
    if not ci["risk_ci_upper"] > ci["risk_ci_lower"]:  # no event among the accepted loans (or NaN)
        logger.debug("MR HRI CI skipped: zero-width interval (no HRI event among the accepted loans).")
        return {}
    return {
        "hri_ci_lower": ci["risk_ci_lower"],
        "hri_ci_upper": ci["risk_ci_upper"],
        "hri_ci_basis": ci["risk_ci_basis"],
    }


def _with_hri_interval(summary_table: pd.DataFrame, hri_ci: dict) -> pd.DataFrame:
    """*summary_table* with the HRI interval on its 'Optimum selected' row (a copy; unchanged
    without an interval, so a b2-only table keeps its layout)."""
    if not hri_ci:
        return summary_table
    out = summary_table.assign(hri_ci_lower=np.nan, hri_ci_upper=np.nan, hri_ci_basis=None)
    optimum = out["Metric"] == "Optimum selected"
    for column, value in hri_ci.items():
        out.loc[optimum, column] = value
    return out


def _write_mr_summary_table(
    *,
    data_demand_mr: pd.DataFrame,
    data_summary_desagregado_mr: pd.DataFrame,
    optimal_solution_df: pd.DataFrame | None,
    settings: "PreprocessingSettings",
    mask: np.ndarray | None,
    grid: object | None,
    audit_mr_df: pd.DataFrame | None,
    file_suffix: str,
    output: OutputPaths,
    annual_coef: float = 1.0,
) -> None:
    """Build and persist the MR Risk Production Summary Table + MR optimal-solution CSV.

    Steps:
      1. Compute total demand from ``data_demand_mr`` (excluding cancelled).
      2. Call :func:`calculate_metrics_from_cuts` with the current mask/grid.
      3. Reconcile against audit (unless baseline mode).
      4. Save the MR-period optimal-solution CSV so downstream consolidated
         per-income-bin tables use the correct re-optimized mask.
      5. Write the summary table CSV and log it.

    All state flows through explicit parameters — no closures over
    process_mr_period locals.
    """
    logger.info("Generating Risk Production Summary Table for MR period...")
    VARIABLES = settings.variables

    if "status_name" in data_demand_mr.columns and "oa_amt_h0" in data_demand_mr.columns:
        mr_total_demand = data_demand_mr.loc[data_demand_mr["status_name"] != "canceled", "oa_amt_h0"].sum()
    else:
        mr_total_demand = data_demand_mr["oa_amt_h0"].sum() if "oa_amt_h0" in data_demand_mr.columns else 0.0

    mr_summary_table = calculate_metrics_from_cuts(
        data_summary_desagregado_mr,
        optimal_solution_df,
        VARIABLES,
        settings.inv_vars,
        mask=mask,
        grid=grid,
        multiplier_h3=settings.multiplier_h3,
        multiplier=settings.multiplier,
        total_demand=mr_total_demand,
    )

    if mr_summary_table is not None and audit_mr_df is not None and not audit_mr_df.empty:
        from src.analysis.audit import (
            reconcile_risk_production_summary_with_audit,
            set_baseline_system_rejection_rate,
        )

        if not settings.baseline_mode:
            mr_summary_table = reconcile_risk_production_summary_with_audit(mr_summary_table, audit_mr_df)
        else:
            # Baseline skips the MR reconcile (accept-all mask would corrupt swap/production),
            # but the swap-invariant System Rejection Rate would otherwise stay N/A on the MR
            # side too — blanking the MR consolidated aggregate. Set it from the MR audit,
            # parallel to the main-period baseline fix in scenarios.py.
            mr_summary_table = set_baseline_system_rejection_rate(mr_summary_table, audit_mr_df)

    # Save MR-period optimal solution so consolidated per-income-bin tables
    # use the correct (possibly re-optimized) mask, not the main-period one.
    if mask is not None and grid is not None:
        from src.optimize.optimization_utils import CellGrid

        mr_opt_data: dict[str, Any] = {"sol_fac": 0}
        if isinstance(grid, CellGrid):
            mr_opt_data["acceptance_mask"] = ",".join(str(int(v)) for v in mask)
        mr_opt_df = pd.DataFrame([mr_opt_data])
        mr_opt_path = output.mr_optimal_solution_csv(file_suffix)
        mr_opt_df.to_csv(mr_opt_path, index=False)
        logger.debug(f"MR optimal solution saved to {mr_opt_path}")

    if mr_summary_table is not None:
        hri_ci = mr_hri_interval(
            data_demand_mr,
            data_summary_desagregado_mr,
            mask,
            grid,
            VARIABLES,
            n_bootstraps=getattr(settings, "n_bootstraps", None),
            annual_coef=annual_coef,
        )
        if hri_ci:
            logger.info(
                f"MR HRI CI: [{hri_ci['hri_ci_lower']:.4f}, {hri_ci['hri_ci_upper']:.4f}]% ({hri_ci['hri_ci_basis']})"
            )
        mr_summary_table = _with_hri_interval(mr_summary_table, hri_ci)
        mr_summary_path = output.mr_risk_production_summary_csv(file_suffix)
        mr_summary_table.to_csv(mr_summary_path, index=False)
        logger.info(f"MR Risk Production Summary Table saved to {mr_summary_path}")
        logger.info(f"MR Table:\n{mr_summary_table.to_string()}")


def _compute_mr_stability_metrics(
    data_demand_main: pd.DataFrame,
    data_demand_mr: pd.DataFrame,
    settings: "PreprocessingSettings",
    file_suffix: str,
    output: OutputPaths,
) -> None:
    """Compute and persist PSI/CSI stability metrics (Main vs MR).

    Computed on the **demand** (through-the-door, all-status) populations, not booked-only:
    PSI monitors applicant-population drift and must be cutoff-invariant. The MR mask
    re-optimizes by default, so a booked-only Main-vs-MR comparison conflates genuine
    population drift with the acceptance-policy change (cells moving in/out of the booked
    set) — inflating PSI and flagging "drift" that is just the new cutoff. The demand
    population is unaffected by the cutoff, so its PSI isolates real distributional shift.

    Picks up to 5 numeric columns shared between *data_demand_main* and *data_demand_mr*
    (prefers ``score_rf`` / ``risk_score_rf`` / ``oa_amt``), calls :func:`compare_main_vs_mr`,
    writes the HTML report + CSV, generates drift alerts JSON, and logs a warning if any
    variable exceeds ``PSI_UNSTABLE_THRESHOLD``.

    Errors downgrade to a warning — stability metrics are informational,
    never block the pipeline.
    """
    logger.info("Calculating PSI/CSI stability metrics (Main vs MR)...")
    VARIABLES = settings.variables
    try:
        # Prefer known score columns, fall back to any shared numeric columns
        requested_vars = ["score_rf", "risk_score_rf", "oa_amt"]
        stability_vars = [v for v in requested_vars if v in data_demand_main.columns and v in data_demand_mr.columns]
        if not stability_vars:
            # sorted() so the fallback picks a DETERMINISTIC set of monitored
            # variables (and score_var below) across runs — a bare set iterates in
            # hash-randomized order, making the reported PSI non-reproducible.
            shared_cols = sorted(set(data_demand_main.columns) & set(data_demand_mr.columns))
            stability_vars = [
                c for c in shared_cols if data_demand_main[c].dtype.kind in ("f", "i") and c not in VARIABLES
            ][:5]
            if stability_vars:
                logger.info(f"Stability: using fallback numeric columns: {stability_vars}")

        if stability_vars:
            # Determine main score variable for overall PSI
            score_var = "risk_score_rf" if "risk_score_rf" in stability_vars else stability_vars[0]

            stability_report = compare_main_vs_mr(
                main_df=data_demand_main,
                mr_df=data_demand_mr,
                variables=stability_vars,
                score_variable=score_var,
                output_path=output.stability_report_html(file_suffix),
                verbose=True,
            )

            # Save stability results to CSV
            stability_df = stability_report.to_dataframe()
            stability_csv_path = output.stability_psi_csv(file_suffix)
            stability_df.to_csv(stability_csv_path, index=False)
            logger.info(f"Stability metrics saved to {stability_csv_path}")

            # Generate structured drift alerts
            try:
                from src.analysis.alerts import generate_drift_alerts

                alert_report = generate_drift_alerts(
                    stability_report,
                    segment=settings.segment_filter,
                    period="MR",
                )
                alert_json_path = output.drift_alerts_json(file_suffix)
                alert_report.to_json(alert_json_path)
                logger.info(f"Drift alerts saved to {alert_json_path}")
            except (ImportError, ValueError) as e:
                logger.warning(f"Failed to generate drift alerts: {e}")

            # Log summary
            if stability_report.unstable_vars:
                logger.warning(
                    f"STABILITY WARNING: {len(stability_report.unstable_vars)} variables "
                    f"show significant drift (PSI >= {PSI_UNSTABLE_THRESHOLD}): "
                    f"{[r.variable for r in stability_report.unstable_vars]}"
                )
        else:
            logger.warning("No numeric variables found for stability analysis")

    except (ValueError, KeyError) as e:
        logger.opt(exception=True).warning(f"Error calculating stability metrics: {e}")


# -----------------------------------------------------------------------------
# MR repesca recalibration + consistency-fix helpers (R2b-vi, todo #57)
# -----------------------------------------------------------------------------


_MR_CAL_FACTOR_MIN, _MR_CAL_FACTOR_MAX = 0.1, 10.0


# Sources whose MR rate is evidence about the MR period. A ``main_imputed`` bin's MR rate is the
# main rate copied over and a ``model_fallback`` bin has none, so neither says anything about how
# the risk level moved between the two periods.
_MR_EVIDENCE_SOURCES = ("mr_observed", "h3_extrapolated")


def _pooled_recalibration_ratio(
    mr_rate: pd.Series, main_rate: pd.Series, exposure: pd.Series, evidence: pd.Series | None = None
) -> float | None:
    """Segment-level ``MR rate / main rate`` at the main-period exposure mix.

    ``sum(exposure * mr) / sum(exposure * main)`` over the bins that have both rates (and, when
    *evidence* is given, carry MR evidence). The bins with zero main risk stay in the pool —
    dropping them would overstate the main rate and understate the ratio. That includes the bins
    the ratio is then applied to: their MR risk raises the numerator against a zero in the
    denominator, which leans the ratio upward (conservative; bounded by the cap). Returns ``None``
    when there is nothing to pool or the pooled main rate is zero.
    """
    mr = pd.to_numeric(mr_rate, errors="coerce").astype(float)
    main = pd.to_numeric(main_rate, errors="coerce").astype(float)
    weight = pd.to_numeric(exposure, errors="coerce").astype(float)
    usable = mr.notna() & main.notna() & (weight > 0)
    if evidence is not None:
        usable &= evidence.fillna(False).astype(bool)
    pooled_main = float((weight[usable] * main[usable]).sum())
    if not usable.any() or pooled_main <= 0:
        return None
    return float((weight[usable] * mr[usable]).sum()) / pooled_main


def _risk_appeared_factor(pooled_ratio: float | None) -> float:
    """Factor for a bin with zero main-period risk and positive MR risk.

    The bin has no ratio of its own. It takes the segment's pooled ratio, floored at 1 (the bin's
    own evidence is that risk went up, so a pooled improvement must not reduce it) and capped like
    every other factor. Without a pooled ratio it falls back to the upper cap.
    """
    if pooled_ratio is None or not np.isfinite(pooled_ratio):
        return _MR_CAL_FACTOR_MAX
    return float(min(max(pooled_ratio, 1.0), _MR_CAL_FACTOR_MAX))


def _mr_recalibration_factor(
    mr_rate: pd.Series, main_rate: pd.Series, risk_appeared_factor: float = _MR_CAL_FACTOR_MAX
) -> pd.Series:
    """Per-bin repesca recalibration factor ``MR rate / main rate``, clipped to [0.1, 10].

    The ratio only exists where the main-period rate is positive. Where it is zero:

    * MR rate zero or undefined — no evidence of any change (typical of a ``main_imputed`` bin,
      whose MR rate is the main rate copied over): factor 1. ``mr / max(main, 1e-9)`` evaluated
      this as 0 and the clip turned it into 0.1, cutting that bin's swap-in risk by 90% on no
      evidence (audit 2026-11-27 A18).
    * MR rate positive — risk appeared where the main period had none; the bin's own ratio is
      unbounded, so it takes *risk_appeared_factor* (see ``_risk_appeared_factor``; the upper cap
      by default). A fixed x10 multiplied the model's prediction tenfold on a sampling zero.

    An undefined MR or main rate gives factor 1.
    """
    # Plain floats: with a nullable dtype `NA > 0` is NA and `mask` would read it as True.
    mr_rate = pd.to_numeric(mr_rate, errors="coerce").astype(float)
    main_rate = pd.to_numeric(main_rate, errors="coerce").astype(float)
    has_main = main_rate > 0
    ratio = (mr_rate / main_rate.where(has_main)).clip(lower=_MR_CAL_FACTOR_MIN, upper=_MR_CAL_FACTOR_MAX)
    risk_appeared = ~has_main & main_rate.notna() & (mr_rate > 0)
    return ratio.mask(risk_appeared, risk_appeared_factor).fillna(1.0)


def _log_risk_appeared(label: str, mr_rate: pd.Series, main_rate: pd.Series, pooled: float | None) -> None:
    n_appeared = int(((main_rate <= 0) & (mr_rate > 0)).sum())
    if not n_appeared:
        return
    factor = _risk_appeared_factor(pooled)
    basis = f"pooled MR/main ratio {pooled:.3f}" if pooled is not None else "no pooled ratio available"
    logger.info(
        f"MR {label} repesca recalibration: {n_appeared} bin(s) with zero main-period risk and positive MR "
        f"risk take factor {factor:.3f} ({basis}; floored at 1, capped at {_MR_CAL_FACTOR_MAX:g})."
    )


def _recalibrate_mr_repesca(
    data_summary_desagregado_mr: pd.DataFrame,
    data_booked: pd.DataFrame,
    merge_keys: list[str],
    comparison_df: pd.DataFrame | None,
    settings: "PreprocessingSettings",
) -> tuple[pd.DataFrame, bool]:
    """Recalibrate repesca risk to the MR risk level.

    The risk model predicts repesca risk at main-period calibration
    (~b2_main). MR booked risk uses hybrid rates (~b2_ever_h6_tmp),
    which may be lower if MR conditions improved.

    Fix: scale repesca todu_30ever_h6_rep per bin by (MR rate / main
    rate). Also recalibrates H3 repesca using an H3-specific factor
    (b2_mr_h3 / b2_main_h3) when available.

    Returns the (possibly updated) data_summary_desagregado_mr and a
    flag indicating whether recalibration was applied.
    """
    recalibration_applied = False
    # --- Recalibrate repesca risk to MR level ---
    # The risk model predicts repesca risk at main-period calibration (~b2_main).
    # But the MR booked risk uses hybrid rates (~b2_ever_h6_tmp), which may be
    # lower if MR conditions improved.  Without recalibration, swap-in brings
    # inflated risk and the optimum paradoxically shows HIGHER risk than actual.
    #
    # Fix: scale repesca todu_30ever_h6_rep per bin by (MR rate / main rate),
    # preserving the reject-inference multiplier and stressor proportionally.
    if comparison_df is not None and "b2_ever_h6_tmp" in comparison_df.columns:
        recalibration_applied = True
        main_bin_agg = _grouped_b2(
            data_booked, merge_keys, "todu_30ever_h6", "todu_amt_pile_h6", settings.multiplier, "_main_b2"
        )
        mr_bin_b2 = comparison_df[merge_keys + ["b2_ever_h6_tmp"]].rename(columns={"b2_ever_h6_tmp": "_mr_b2"})

        # Recompute calibration factor per *bin* and merge it back by merge_keys.
        # This avoids relying on row-order alignment assumptions (`cal_factor.values`).
        if main_bin_agg.duplicated(merge_keys).any():
            logger.warning("MR recalibration: main_bin_agg has non-unique merge_keys; results may be inconsistent.")
        if mr_bin_b2.duplicated(merge_keys).any():
            dup_count = int(mr_bin_b2.duplicated(merge_keys).sum())
            logger.warning(
                "MR recalibration: mr_bin_b2 has non-unique merge_keys; collapsing duplicates "
                f"(keys duplicated={dup_count})."
            )
            mr_bin_b2 = mr_bin_b2.groupby(merge_keys, as_index=False)["_mr_b2"].mean()

        main_exposure = main_bin_agg[merge_keys + ["todu_amt_pile_h6"]].rename(
            columns={"todu_amt_pile_h6": "_main_exposure"}
        )
        cal_factor_by_bin = main_bin_agg[merge_keys + ["_main_b2"]].merge(mr_bin_b2, on=merge_keys, how="left")
        cal_factor_by_bin = cal_factor_by_bin.merge(main_exposure, on=merge_keys, how="left")
        evidence = sources = None
        if "risk_source" in comparison_df.columns:
            sources = comparison_df[merge_keys + ["risk_source"]].drop_duplicates(subset=merge_keys)
            cal_factor_by_bin = cal_factor_by_bin.merge(sources, on=merge_keys, how="left")
            evidence = cal_factor_by_bin["risk_source"].isin(_MR_EVIDENCE_SOURCES)
        pooled_ratio = _pooled_recalibration_ratio(
            cal_factor_by_bin["_mr_b2"], cal_factor_by_bin["_main_b2"], cal_factor_by_bin["_main_exposure"], evidence
        )
        cal_factor_by_bin["_mr_cal_factor"] = _mr_recalibration_factor(
            cal_factor_by_bin["_mr_b2"], cal_factor_by_bin["_main_b2"], _risk_appeared_factor(pooled_ratio)
        )
        _log_risk_appeared("H6", cal_factor_by_bin["_mr_b2"], cal_factor_by_bin["_main_b2"], pooled_ratio)
        n_no_change = int(((cal_factor_by_bin["_main_b2"] <= 0) & ~(cal_factor_by_bin["_mr_b2"] > 0)).sum())
        if n_no_change:
            logger.info(
                f"MR repesca recalibration: {n_no_change} bin(s) with zero main-period risk and no MR risk "
                "keep factor 1 (no evidence of change)."
            )

        n_before_recal_merge = len(data_summary_desagregado_mr)
        data_summary_desagregado_mr = data_summary_desagregado_mr.merge(
            cal_factor_by_bin[merge_keys + ["_mr_cal_factor"]],
            on=merge_keys,
            how="left",
        )
        if len(data_summary_desagregado_mr) != n_before_recal_merge:
            logger.error(
                "MR recalibration merge: row expansion detected while merging _mr_cal_factor "
                f"(before={n_before_recal_merge}, after={len(data_summary_desagregado_mr)}). "
                "Collapsing calibration factors by merge_keys and re-merging."
            )
            cal_factor_by_bin = cal_factor_by_bin.groupby(merge_keys, as_index=False)["_mr_cal_factor"].mean()
            data_summary_desagregado_mr = data_summary_desagregado_mr.drop(columns=["_mr_cal_factor"], errors="ignore")
            data_summary_desagregado_mr = data_summary_desagregado_mr.merge(
                cal_factor_by_bin[merge_keys + ["_mr_cal_factor"]],
                on=merge_keys,
                how="left",
            )
        data_summary_desagregado_mr["_mr_cal_factor"] = data_summary_desagregado_mr["_mr_cal_factor"].fillna(1.0)

        rep_col = "todu_30ever_h6_rep"
        if rep_col in data_summary_desagregado_mr.columns:
            before_avg = calculate_b2_ever_h6(
                data_summary_desagregado_mr[rep_col].sum(),
                data_summary_desagregado_mr.get("todu_amt_pile_h6_rep", pd.Series([1])).sum(),
                multiplier=settings.multiplier,
                as_percentage=True,
            )
            data_summary_desagregado_mr[rep_col] = (
                data_summary_desagregado_mr[rep_col] * data_summary_desagregado_mr["_mr_cal_factor"]
            )
            after_avg = calculate_b2_ever_h6(
                data_summary_desagregado_mr[rep_col].sum(),
                data_summary_desagregado_mr.get("todu_amt_pile_h6_rep", pd.Series([1])).sum(),
                multiplier=settings.multiplier,
                as_percentage=True,
            )
            logger.info(
                f"MR repesca recalibration: avg factor={data_summary_desagregado_mr['_mr_cal_factor'].mean():.3f} "
                f"(range [{data_summary_desagregado_mr['_mr_cal_factor'].min():.3f}, {data_summary_desagregado_mr['_mr_cal_factor'].max():.3f}]). "
                f"Repesca risk: {before_avg:.2f}% → {after_avg:.2f}%"
            )

        # Also recalibrate H3 repesca if present — using an H3-specific
        # calibration factor (b2_mr_h3 / b2_main_h3) rather than the H6 one,
        # because H3 (early delinquency) and H6 (later defaults) can drift
        # differently between periods.
        rep_h3_col = "todu_30ever_h3_rep"
        if rep_h3_col in data_summary_desagregado_mr.columns:
            has_h3_cal = (
                comparison_df is not None
                and "b2_mr_h3" in comparison_df.columns
                and "b2_main_h3" in comparison_df.columns
            )
            if has_h3_cal:
                h3_cal = comparison_df[merge_keys + ["b2_mr_h3", "b2_main_h3"]].drop_duplicates(subset=merge_keys)
                # Same pool as H6: b2_mr_h3 exists for any bin with H3 data, however thin, and only
                # the evidence sources passed the minimum-observation gates. The weight is the
                # main-period H6 exposure — a mix proxy shared with the H6 ratio, not H3 exposure.
                h3_cal = h3_cal.merge(main_exposure, on=merge_keys, how="left")
                h3_evidence = None
                if sources is not None:
                    h3_cal = h3_cal.merge(sources, on=merge_keys, how="left")
                    h3_evidence = h3_cal["risk_source"].isin(_MR_EVIDENCE_SOURCES)
                pooled_h3 = _pooled_recalibration_ratio(
                    h3_cal["b2_mr_h3"], h3_cal["b2_main_h3"], h3_cal["_main_exposure"], h3_evidence
                )
                h3_cal["_mr_cal_factor_h3"] = _mr_recalibration_factor(
                    h3_cal["b2_mr_h3"], h3_cal["b2_main_h3"], _risk_appeared_factor(pooled_h3)
                )
                _log_risk_appeared("H3", h3_cal["b2_mr_h3"], h3_cal["b2_main_h3"], pooled_h3)
                data_summary_desagregado_mr = data_summary_desagregado_mr.merge(
                    h3_cal[merge_keys + ["_mr_cal_factor_h3"]],
                    on=merge_keys,
                    how="left",
                )
                data_summary_desagregado_mr["_mr_cal_factor_h3"] = data_summary_desagregado_mr[
                    "_mr_cal_factor_h3"
                ].fillna(1.0)
                data_summary_desagregado_mr[rep_h3_col] = (
                    data_summary_desagregado_mr[rep_h3_col] * data_summary_desagregado_mr["_mr_cal_factor_h3"]
                )
                logger.info(
                    f"MR H3 repesca recalibration: avg factor={data_summary_desagregado_mr['_mr_cal_factor_h3'].mean():.3f} "
                    f"(range [{data_summary_desagregado_mr['_mr_cal_factor_h3'].min():.3f}, "
                    f"{data_summary_desagregado_mr['_mr_cal_factor_h3'].max():.3f}])"
                )
                data_summary_desagregado_mr = data_summary_desagregado_mr.drop(
                    columns=["_mr_cal_factor_h3"], errors="ignore"
                )
            else:
                # Fall back to H6 factor when H3 calibration data unavailable
                data_summary_desagregado_mr[rep_h3_col] = (
                    data_summary_desagregado_mr[rep_h3_col] * data_summary_desagregado_mr["_mr_cal_factor"]
                )
                logger.info("MR H3 repesca recalibration: using H6 factor (H3-specific data unavailable)")

        # Drop helper calibration factor column
        data_summary_desagregado_mr = data_summary_desagregado_mr.drop(columns=["_mr_cal_factor"], errors="ignore")

        # Recompute merged total columns after recalibration
        for suffix_pair in [("todu_30ever_h6", "_boo", "_rep"), ("todu_30ever_h3", "_boo", "_rep")]:
            base, boo, rep = suffix_pair
            boo_col, rep_col_name = base + boo, base + rep
            if boo_col in data_summary_desagregado_mr.columns and rep_col_name in data_summary_desagregado_mr.columns:
                data_summary_desagregado_mr[base] = (
                    data_summary_desagregado_mr[boo_col] + data_summary_desagregado_mr[rep_col_name]
                )
    return data_summary_desagregado_mr, recalibration_applied


def _mr_fixed_cells(
    main_fixed_cells, main_grid, mr_grid, remap, num_col: str = "todu_30ever_h6", den_col: str = "todu_amt_pile_h6"
) -> dict[int, int]:
    """The main solve's pins on the MR grid, minus must-accept pins the MR data cannot support.

    The MILP refuses a must-accept cell without usable risk evidence (it returns no solution and
    the MR period would silently fall back to the main mask). A cell the MR cohort cannot measure
    is dropped from the pins with a warning; forced rejects always carry over.
    """
    if not main_fixed_cells or main_grid is None:
        return {}
    remapped, n_missing = remap(main_fixed_cells, main_grid, mr_grid)
    usable = mr_grid.usable_risk_mask(num_col, den_col)
    unsupported = [idx for idx, value in remapped.items() if value == 1 and not usable[idx]]
    for idx in unsupported:
        del remapped[idx]
    logger.info(
        f"MR re-optimisation: {len(remapped)} of {len(main_fixed_cells)} cell pin(s) from the main solve "
        f"carried over ({n_missing} not on the MR grid, {len(unsupported)} must-accept without MR risk evidence)."
    )
    if not remapped:
        logger.warning(
            f"MR re-optimisation: none of the {len(main_fixed_cells)} cell pin(s) of the main solve could be "
            "applied on the MR grid — the MR solve runs without them."
        )
    if unsupported:
        logger.warning(
            f"MR re-optimisation: {len(unsupported)} must-accept cell(s) have no usable risk in the MR cohort and "
            "are not forced — the MR mask may not contain the full floor of the main policy."
        )
    return remapped


def _rebase_mr_repesca_hri(data_summary_desagregado_mr: pd.DataFrame) -> pd.DataFrame:
    """Put the modelled HRI of the rejected demand on the booked MR loans' exposure basis.

    The booked HRI of the MR cohort is what has MATURED: its exposure per euro of production is a
    fraction of a full-horizon one. The exposure model gives the rejected demand a full-horizon
    exposure, so in the blended HRI — and in a re-optimisation on it — the modelled part weighed
    more against the booked part than it does in the main period (1.7x on the 2026-12 extract).
    Numerator and exposure of the rejected demand are scaled by the same factor: its HRI rate is
    unchanged, only its weight. Nothing is done when there is no modelled HRI (a b2 run) or the
    booked exposure per euro is not lower. Returns a copy.
    """
    cols = {"h_num_h6_boo", "h_den_h6_boo", "h_num_h6_rep", "h_den_h6_rep", "oa_amt_h0_boo", "oa_amt_h0_rep"}
    if not cols <= set(data_summary_desagregado_mr.columns):
        return data_summary_desagregado_mr
    total = data_summary_desagregado_mr[sorted(cols)].apply(pd.to_numeric, errors="coerce").fillna(0).sum()
    if min(total["h_den_h6_boo"], total["h_den_h6_rep"], total["oa_amt_h0_boo"], total["oa_amt_h0_rep"]) <= 0:
        return data_summary_desagregado_mr
    booked_per_euro = total["h_den_h6_boo"] / total["oa_amt_h0_boo"]
    modelled_per_euro = total["h_den_h6_rep"] / total["oa_amt_h0_rep"]
    factor = float(booked_per_euro / modelled_per_euro)
    if not np.isfinite(factor) or factor >= 1.0:
        return data_summary_desagregado_mr
    out = data_summary_desagregado_mr.copy()
    for name in ("h_num_h6", "h_den_h6"):
        out[f"{name}_rep"] = pd.to_numeric(out[f"{name}_rep"], errors="coerce") * factor
        if name in out.columns:
            out[name] = pd.to_numeric(out[f"{name}_boo"], errors="coerce").fillna(0) + out[f"{name}_rep"].fillna(0)
    logger.info(
        f"MR HRI: the modelled exposure of the rejected demand is scaled by {factor:.2f} to the matured basis of "
        "the booked MR loans (its HRI rate is unchanged)."
    )
    return out


def _mr_surface_carries(data_summary_desagregado_mr: pd.DataFrame, indicator) -> bool:
    """Whether the MR cell summary has exposure of *indicator* to solve on."""
    den = indicator.den_col
    if indicator.num_col not in data_summary_desagregado_mr.columns or den not in data_summary_desagregado_mr.columns:
        return False
    return float(pd.to_numeric(data_summary_desagregado_mr[den], errors="coerce").fillna(0).sum()) > 0


def _reoptimize_mr_mask_after_recalibration(
    data_summary_desagregado_mr: pd.DataFrame,
    settings: "PreprocessingSettings",
    optimal_solution_df: pd.DataFrame | None,
    mask: np.ndarray | None,
    grid: object | None,
    recalibration_applied: bool,
    main_fixed_cells: dict[int, int] | None = None,
) -> tuple[np.ndarray | None, object | None, pd.DataFrame | None]:
    """Re-optimize the MR acceptance mask after repesca recalibration.

    ``main_fixed_cells`` are the cells the MAIN solve pinned (nested-segment floor / ceiling,
    minimum accepted bin), keyed by flat index on the main *grid*. They are carried onto the MR
    grid by coordinate so the MR policy obeys the same constraints (audit 2026-11-27 A22).

    Decisions/mask were optimized on the pre-recalibrated MR risk
    surface but metrics are reported after scaling repesca risk to MR
    hybrid rates. Re-optimize so reported metrics are consistent with
    the cutoffs used. Non-blocking: on failure, keeps the passed
    mask/grid.
    """

    # ------------------------------------------------------------------
    # Freeze path: keep the main (frozen) acceptance mask in MR.
    # FIXED-CUTOFF segments ALWAYS freeze (a deliberately-fixed policy must
    # stay fixed); optimized segments freeze when mr_reoptimize_cutoffs=False.
    # classify_by_mask is coordinate-based, so the main mask/grid evaluate
    # correctly on the recalibrated MR surface without a re-solve or remap.
    # ------------------------------------------------------------------
    use_fixed = bool(settings.fixed_cutoffs)
    indicator = settings.selected_indicator
    on_b2 = indicator.key == "b2_ever_h6"
    reoptimize = settings.mr_reoptimize_cutoffs and not use_fixed
    if (
        reoptimize
        and not on_b2
        and not settings.baseline_mode
        and not _mr_surface_carries(data_summary_desagregado_mr, indicator)
    ):
        # Nothing to solve on: no matured outcome of the selected indicator in the MR cohort.
        logger.warning(
            f"risk_indicator='{indicator.key}': the MR cohort has no matured {indicator.key} exposure — the MR "
            "period keeps the frozen main mask (mr_reoptimize_cutoffs ignored)."
        )
        reoptimize = False
    # b2: the mask is re-solved because the repesca risk was just recalibrated to the MR level.
    # Another indicator: the MR surface of that indicator is what the cohort realised (matured
    # loans only — no H3→H6 extrapolation, no recalibration of the modelled repesca), and the main
    # mask was never solved on it, so the re-solve is due whenever re-optimisation is on.
    solve_due = (recalibration_applied or (not on_b2 and reoptimize)) and not settings.baseline_mode
    if solve_due and not reoptimize:
        reason = (
            "fixed_cutoffs"
            if use_fixed
            else ("mr_reoptimize_cutoffs=False" if not settings.mr_reoptimize_cutoffs else f"no MR {indicator.key}")
        )
        logger.info(
            f"MR cutoffs frozen ({reason}): keeping the main acceptance mask "
            "(no MR re-optimization); risk/production recomputed on the frozen cells."
        )
        return mask, grid, optimal_solution_df

    # ------------------------------------------------------------------
    # Re-optimize the mask on the MR surface of the SELECTED indicator, at the level the main
    # policy reached, so the reported MR metrics are consistent with the cutoffs used.
    # ------------------------------------------------------------------
    if solve_due:
        try:
            from src.optimize.optimization_utils import CellGrid, milp_solve_cutoffs, remap_fixed_cells

            target_risk = settings.selected_target
            if (
                optimal_solution_df is not None
                and not optimal_solution_df.empty
                and indicator.key in optimal_solution_df.columns
                and pd.notna(optimal_solution_df[indicator.key].iloc[0])
            ):
                target_risk = float(optimal_solution_df[indicator.key].iloc[0])

            mr_grid = CellGrid.from_summary(data_summary_desagregado_mr, settings.variables)
            mr_fixed_cells = _mr_fixed_cells(
                main_fixed_cells, grid, mr_grid, remap_fixed_cells, indicator.num_col, indicator.den_col
            )
            solve_kwargs = dict(
                target_risk=target_risk,
                inv_vars=settings.inv_vars,
                multiplier=indicator.multiplier(settings),
                risk_num_col=indicator.num_col,
                risk_den_col=indicator.den_col,
                swapin_risk_multiplier=settings.multiplier,  # max_swapin_risk is a b2-unit cap
                max_swapin_production_pct=settings.max_swapin_production_pct,
                max_swapin_risk=settings.max_swapin_risk,
                max_swapin_hri=settings.max_swapin_hri,
                time_limit=settings.milp_time_limit,
                monotonicity_relaxation_enabled=settings.monotonicity_relaxation_enabled,
                monotonicity_uncertainty_min_exposure=settings.monotonicity_uncertainty_min_exposure,
                monotonicity_uncertainty_z_threshold=settings.monotonicity_uncertainty_z_threshold,
            )
            new_mask = milp_solve_cutoffs(mr_grid, fixed_cells=mr_fixed_cells or None, **solve_kwargs)
            n_must_accept = sum(1 for value in mr_fixed_cells.values() if value == 1)
            if new_mask is None and n_must_accept:
                # The floor of the main policy alone can exceed the target on the MR surface.
                # Keeping the main mask for that reason would hide it: solve with the forced
                # rejects only and say the floor is not met.
                logger.warning(
                    f"MR re-optimisation is infeasible with the main policy's {n_must_accept} must-accept cell(s) "
                    f"at target {target_risk:.3f}%; retrying without them — the MR mask will NOT contain the full "
                    "floor of the main policy."
                )
                rejects_only = {idx: value for idx, value in mr_fixed_cells.items() if value == 0}
                new_mask = milp_solve_cutoffs(mr_grid, fixed_cells=rejects_only or None, **solve_kwargs)

            if new_mask is not None:
                logger.info(
                    f"MR consistency fix: re-optimized acceptance mask on the MR {indicator.key} surface "
                    f"(target={target_risk:.3f}%)."
                )
                mask = new_mask
                grid = mr_grid
                # calculate_metrics_from_cuts requires optimal_solution_df non-empty
                optimal_solution_df = pd.DataFrame({"sol_fac": [0]})
            else:
                logger.warning(
                    f"MR consistency fix: re-optimization on the MR {indicator.key} surface infeasible; "
                    "keeping passed mask/grid."
                )
        except Exception as e:
            logger.warning(f"MR consistency fix failed (non-blocking). Keeping passed mask/grid. Error: {e}")

    return mask, grid, optimal_solution_df


def _log_mr_risk_diagnostic(
    data_summary_desagregado_mr: pd.DataFrame,
    settings: "PreprocessingSettings",
) -> None:
    """Log booked-vs-repesca risk after all MR adjustments."""
    # --- Diagnostic: booked vs repesca risk after all adjustments ---
    dsm = data_summary_desagregado_mr
    if "todu_30ever_h6_boo" in dsm.columns and "todu_30ever_h6_rep" in dsm.columns:
        boo_b2 = calculate_b2_ever_h6(
            dsm["todu_30ever_h6_boo"].sum(),
            dsm["todu_amt_pile_h6_boo"].sum(),
            multiplier=settings.multiplier,
            as_percentage=True,
        )
        rep_b2 = calculate_b2_ever_h6(
            dsm["todu_30ever_h6_rep"].sum(),
            dsm.get("todu_amt_pile_h6_rep", pd.Series([0])).sum(),
            multiplier=settings.multiplier,
            as_percentage=True,
        )
        logger.info(
            f"MR risk diagnostic — booked (b2_boo): {boo_b2:.2f}%, "
            f"repesca (b2_rep after RI+recal): {rep_b2:.2f}%, "
            f"ratio rep/boo: {rep_b2 / boo_b2:.2f}x"
            if boo_b2 > 0
            else f"MR risk diagnostic — booked (b2_boo): {boo_b2:.2f}%, repesca: {rep_b2:.2f}%"
        )


# -----------------------------------------------------------------------------
# MR b2_ever_h6_tmp computation (R2b-vi step 2, todo #57)
# -----------------------------------------------------------------------------


def _compute_b2_ever_h6_tmp(
    data_demand_mr: pd.DataFrame,
    data_booked: pd.DataFrame,
    merge_keys: list[str],
    settings: "PreprocessingSettings",
    risk_inference: dict[str, Any],
    reg_todu_amt_pile: Any,
    stress_factor: float,
    file_suffix: str,
    output: OutputPaths,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Compute the per-record b2_ever_h6_tmp risk value for the MR period.

    Three-way dispatch:
      1. Hybrid (use_mr_outcomes=True and MR outcomes available):
         Use MR observed risk where n_obs >= mr_min_obs_per_bin,
         fall back to main-period for sparse bins.  Also saves an
         MR-vs-main risk comparison CSV.
      2. Default (main-period columns available):
         Aggregate main-period b2 by merge_keys and merge into data_demand_mr.
         Applies tiered-risk assignment for robustness.
      3. Else: log warning, skip.

    Returns the updated *data_demand_mr* (with a ``b2_ever_h6_tmp`` column
    when computable) and the hybrid-mode ``comparison_df`` (or None).
    """
    # --- Calculate b2_ever_h6_tmp ---
    required_agg_cols = merge_keys + ["todu_30ever_h6", "todu_amt_pile_h6"]

    comparison_df = None  # set in hybrid path; used by recalibration below

    if settings.use_mr_outcomes and _mr_outcomes_available(data_demand_mr):
        # Hybrid mode: use MR observed risk where sufficient, else main-period
        logger.info(
            f"Hybrid MR risk: using MR outcomes where n_obs >= {settings.mr_min_obs_per_bin}, "
            f"falling back to main-period for sparse bins."
        )
        merge_df, comparison_df = _compute_hybrid_mr_risk(
            data_booked,
            data_demand_mr,
            merge_keys,
            settings.mr_min_obs_per_bin,
            multiplier=settings.multiplier,
            multiplier_h3=settings.multiplier_h3,
            mr_extrapolation_method=settings.mr_extrapolation_method,
            mr_extrapolation_curvature=settings.mr_extrapolation_curvature,
            mr_maturity_months=settings.mr_maturity_months,
            maturity_reference_date=settings.get_date("date_fin_book_obs_mr"),
        )

        # Save comparison CSV
        comp_path = output.mr_risk_comparison_csv(file_suffix)
        comparison_df.to_csv(comp_path, index=False)
        logger.info(f"MR risk comparison saved to {comp_path}")

        _log_risk_drift(comparison_df, merge_keys)

        mr_source_counts = comparison_df["risk_source"].value_counts().to_dict()
        logger.info(f"Hybrid risk sources: {mr_source_counts}")

        logger.info("Merging b2_ever_h6_tmp into data_demand_mr...")
        # Save actual H6 before dropping so Tier 1 (mature accounts) can use them
        if "todu_30ever_h6" in data_demand_mr.columns:
            data_demand_mr["_actual_todu_30ever_h6"] = data_demand_mr["todu_30ever_h6"]
        if "todu_amt_pile_h6" in data_demand_mr.columns:
            data_demand_mr["_actual_todu_amt_pile_h6"] = data_demand_mr["todu_amt_pile_h6"]
        n_before_merge = len(data_demand_mr)

        # Drop MR outcome columns — todu_amt_pile_h6 is near-zero for immature
        # accounts (MR period < 6 months) and todu_30ever_h6 must be
        # reconstructed using mature-only risk rates.  The exposure model
        # predicts what full-horizon exposure WOULD be based on oa_amt.
        data_demand_mr = data_demand_mr.drop(columns=["todu_30ever_h6", "todu_amt_pile_h6"], errors="ignore")
        data_demand_mr = pd.merge(data_demand_mr, merge_df, on=merge_keys, how="left")
        if len(data_demand_mr) != n_before_merge:
            # High severity guard: if merge_df had non-unique keys, left-merge can
            # expand rows and silently corrupt downstream counts.
            logger.error(
                "MR hybrid merge: row expansion detected while merging b2_ever_h6_tmp "
                f"into data_demand_mr (before={n_before_merge}, after={len(data_demand_mr)}). "
                "Collapsing merge_df by merge_keys and re-merging."
            )
            merge_df = merge_df.groupby(merge_keys, as_index=False)["b2_ever_h6_tmp"].mean()
            data_demand_mr = pd.merge(
                data_demand_mr.drop(columns=["b2_ever_h6_tmp"], errors="ignore"),
                merge_df,
                on=merge_keys,
                how="left",
            )

        # Keep variable only for booked accounts
        non_booked_mask = data_demand_mr["status_name"] != StatusName.BOOKED.value
        data_demand_mr.loc[non_booked_mask, "b2_ever_h6_tmp"] = np.nan

        # --- Tiered account-level risk reconstruction ---
        # Use resolved method/curvature from comparison_df (auto → concrete)
        resolved_method = comparison_df["fitted_method"].iloc[0] if len(comparison_df) > 0 else "linear"
        resolved_curvature = comparison_df["fitted_curvature"].iloc[0] if len(comparison_df) > 0 else 1.0
        data_demand_mr = _assign_tiered_risk(
            data_demand_mr,
            merge_df,
            comparison_df,
            merge_keys,
            multiplier=settings.multiplier,
            multiplier_h3=settings.multiplier_h3,
            mr_extrapolation_method=resolved_method,
            mr_extrapolation_curvature=resolved_curvature,
            mr_maturity_months=settings.mr_maturity_months,
            min_obs_per_bin=settings.mr_min_obs_per_bin,
            maturity_reference_date=settings.get_date("date_fin_book_obs_mr"),
        )

        # --- Infer risk for model_fallback bins using trained model ---
        booked_mask = data_demand_mr["status_name"] == StatusName.BOOKED.value
        null_b2_mask = booked_mask & data_demand_mr["b2_ever_h6_tmp"].isna()
        null_count = null_b2_mask.sum()

        if null_count > 0:
            missing_bins = data_demand_mr.loc[null_b2_mask, merge_keys].drop_duplicates()
            logger.warning(
                f"Hybrid MR: {null_count:,} booked accounts in {len(missing_bins)} model_fallback bins "
                f"have no risk estimate. Inferring b2_ever_h6 using the risk model..."
            )
            for bin_combo in missing_bins.itertuples(index=False):
                logger.debug(f"  model_fallback bin: {bin_combo._asdict()}")

            try:
                best_model_info = risk_inference.get("best_model_info")
                if best_model_info is None:
                    raise KeyError("'best_model_info' not found in risk_inference")
                final_model = best_model_info.get("model")
                if final_model is None:
                    raise KeyError("'model' not found in risk_inference['best_model_info']")
                final_features = risk_inference.get("features")
                if final_features is None:
                    raise KeyError("'features' not found in risk_inference")

                model_vars = risk_inference.get("model_variables", merge_keys)
                missing_bins_df = missing_bins.copy()
                missing_bins_df = calculate_B2(missing_bins_df, final_model, model_vars, stress_factor, final_features)

                # Clip inferred risk using observed risk range from comparison_df
                observed_risk = comparison_df.loc[
                    comparison_df["risk_source"] != "model_fallback", "b2_ever_h6_tmp"
                ].dropna()
                if len(observed_risk) > 0:
                    risk_floor = float(observed_risk.min())
                    risk_ceil_base = float(observed_risk.max())
                    risk_ceil_scaled = risk_ceil_base * settings.mr_extrapolation_risk_multiplier
                    risk_ceil = min(risk_ceil_scaled, settings.mr_extrapolation_hard_cap)
                    missing_bins_df["b2_ever_h6"] = missing_bins_df["b2_ever_h6"].clip(
                        lower=risk_floor, upper=risk_ceil
                    )
                    logger.info(
                        f"  Clipped model-imputed risk to [{risk_floor:.4f}, {risk_ceil:.4f}] "
                        f"(base max={risk_ceil_base:.4f}, mult={settings.mr_extrapolation_risk_multiplier}, "
                        f"cap={settings.mr_extrapolation_hard_cap})"
                    )

                inferred_b2 = missing_bins_df[merge_keys + ["b2_ever_h6"]].rename(
                    columns={"b2_ever_h6": "b2_ever_h6_inferred"}
                )
                data_demand_mr = pd.merge(data_demand_mr, inferred_b2, on=merge_keys, how="left")

                fill_mask = data_demand_mr["b2_ever_h6_tmp"].isna() & data_demand_mr["b2_ever_h6_inferred"].notna()
                data_demand_mr.loc[fill_mask, "b2_ever_h6_tmp"] = data_demand_mr.loc[fill_mask, "b2_ever_h6_inferred"]
                data_demand_mr = data_demand_mr.drop(columns=["b2_ever_h6_inferred"], errors="ignore")

                booked_mask = data_demand_mr["status_name"] == StatusName.BOOKED.value
                remaining_nulls = (booked_mask & data_demand_mr["b2_ever_h6_tmp"].isna()).sum()
                if remaining_nulls > 0:
                    logger.error(
                        f"Still have {remaining_nulls:,} booked accounts with null b2_ever_h6_tmp "
                        f"after model_fallback inference"
                    )

                logger.info(
                    f"Successfully inferred b2_ever_h6 for {null_count:,} booked accounts "
                    f"across {len(missing_bins)} model_fallback bins using risk model"
                )

            except (ValueError, KeyError, RuntimeError) as e:
                logger.error(f"Error inferring b2_ever_h6 for model_fallback bins: {e}")
                logger.warning(
                    "model_fallback bins will have NaN risk — they will be excluded "
                    "from weighted risk calculations but may affect production totals."
                )

    elif all(col in data_booked.columns for col in required_agg_cols):
        # Default mode: use main-period risk for all bins
        logger.info(f"Calculating b2_ever_h6_tmp aggregated by {merge_keys} from initial period...")
        # NaN b2_ever_h6_tmp (zero exposure) is filled downstream by model_fallback via the inference model.
        agg_data = _grouped_b2(
            data_booked, merge_keys, "todu_30ever_h6", "todu_amt_pile_h6", settings.multiplier, "b2_ever_h6_tmp"
        )

        merge_df = agg_data[merge_keys + ["b2_ever_h6_tmp"]]

        logger.info("Merging b2_ever_h6_tmp into data_demand_mr...")
        data_demand_mr = pd.merge(data_demand_mr, merge_df, on=merge_keys, how="left")

        # Keep variable only for booked accounts
        non_booked_mask = data_demand_mr["status_name"] != StatusName.BOOKED.value
        data_demand_mr.loc[non_booked_mask, "b2_ever_h6_tmp"] = np.nan

        # Check for booked accounts with null b2_ever_h6_tmp
        booked_mask = data_demand_mr["status_name"] == StatusName.BOOKED.value
        null_b2_mask = booked_mask & data_demand_mr["b2_ever_h6_tmp"].isna()
        null_count = null_b2_mask.sum()

        if null_count > 0:
            # Get the missing bin combinations for logging
            missing_bins = data_demand_mr.loc[null_b2_mask, merge_keys].drop_duplicates()
            logger.warning(
                f"Found {null_count:,} booked accounts with null b2_ever_h6_tmp. "
                f"These bin combinations exist in MR period but not in initial period. "
                f"Inferring b2_ever_h6 using the risk model..."
            )
            for bin_combo in missing_bins.itertuples(index=False):
                logger.warning(f"  Missing bin: {bin_combo._asdict()}")

            # Use inference model to predict b2_ever_h6 for missing bins
            try:
                best_model_info = risk_inference.get("best_model_info")
                if best_model_info is None:
                    raise KeyError("'best_model_info' not found in risk_inference")
                final_model = best_model_info.get("model")
                if final_model is None:
                    raise KeyError("'model' not found in risk_inference['best_model_info']")
                final_features = risk_inference.get("features")
                if final_features is None:
                    raise KeyError("'features' not found in risk_inference")

                # Use the model's actual training variables (inference_variables),
                # not merge_keys (settings.variables) which may include extra
                # dimensions the model was not trained on.
                model_vars = risk_inference.get("model_variables", merge_keys)

                # Create a DataFrame with missing bin combinations for prediction
                missing_bins_df = missing_bins.copy()

                # Apply calculate_B2 to predict b2_ever_h6 for missing bins
                missing_bins_df = calculate_B2(missing_bins_df, final_model, model_vars, stress_factor, final_features)

                # Clip inferred risk to prevent unbounded extrapolation
                observed_risk = agg_data["b2_ever_h6_tmp"].dropna()
                if len(observed_risk) > 0:
                    risk_floor = float(observed_risk.min())
                    risk_ceil_base = float(observed_risk.max())

                    risk_ceil_scaled = risk_ceil_base * settings.mr_extrapolation_risk_multiplier
                    risk_ceil = min(risk_ceil_scaled, settings.mr_extrapolation_hard_cap)

                    missing_bins_df["b2_ever_h6"] = missing_bins_df["b2_ever_h6"].clip(
                        lower=risk_floor, upper=risk_ceil
                    )
                    logger.info(
                        f"  Clipped model-imputed risk to [{risk_floor:.4f}, {risk_ceil:.4f}] "
                        f"(base max={risk_ceil_base:.4f}, mult={settings.mr_extrapolation_risk_multiplier}, "
                        f"cap={settings.mr_extrapolation_hard_cap})"
                    )

                # Merge clipped inferred values into data_demand_mr
                inferred_b2 = missing_bins_df[merge_keys + ["b2_ever_h6"]].rename(
                    columns={"b2_ever_h6": "b2_ever_h6_inferred"}
                )
                data_demand_mr = pd.merge(data_demand_mr, inferred_b2, on=merge_keys, how="left")

                # Fill missing b2_ever_h6_tmp with inferred values
                fill_mask = data_demand_mr["b2_ever_h6_tmp"].isna() & data_demand_mr["b2_ever_h6_inferred"].notna()
                data_demand_mr.loc[fill_mask, "b2_ever_h6_tmp"] = data_demand_mr.loc[fill_mask, "b2_ever_h6_inferred"]
                # Track which rows were imputed (for diagnostics below)
                imputed_mask = fill_mask.copy()

                # Drop the helper column
                data_demand_mr = data_demand_mr.drop(columns=["b2_ever_h6_inferred"], errors="ignore")

                # Recompute booked_mask after merge to avoid stale index alignment
                booked_mask = data_demand_mr["status_name"] == StatusName.BOOKED.value

                # Verify all booked accounts now have values
                remaining_nulls = (booked_mask & data_demand_mr["b2_ever_h6_tmp"].isna()).sum()
                if remaining_nulls > 0:
                    logger.error(
                        f"Still have {remaining_nulls:,} booked accounts with null b2_ever_h6_tmp after inference"
                    )
                    raise ValueError("Inference failed to fill all missing b2_ever_h6_tmp values")

                logger.info(
                    f"Successfully inferred b2_ever_h6 for {null_count:,} booked accounts "
                    f"across {len(missing_bins)} bin combinations using risk model"
                )

                # Diagnostic: fraction of MR production from imputed cells
                total_booked = booked_mask.sum()
                imputed_pct = null_count / max(total_booked, 1) * 100
                imputed_prod = (
                    data_demand_mr.loc[imputed_mask, "oa_amt_h0"].sum() if "oa_amt_h0" in data_demand_mr.columns else 0
                )
                total_prod = (
                    data_demand_mr.loc[booked_mask, "oa_amt_h0"].sum() if "oa_amt_h0" in data_demand_mr.columns else 0
                )
                prod_pct = imputed_prod / max(total_prod, 1) * 100
                logger.info(
                    f"  Imputed accounts: {null_count:,}/{total_booked:,} ({imputed_pct:.1f}%) "
                    f"| Imputed production: {prod_pct:.1f}% of MR total"
                )
                if prod_pct > 20:
                    logger.warning(
                        f"HIGH IMPUTATION RATIO: {prod_pct:.1f}% of MR production comes from "
                        f"imputed cells ({len(missing_bins)} missing bin combinations). "
                        f"MR results may be unreliable — consider coarser binning or validating "
                        f"imputed risk values against out-of-sample benchmarks."
                    )

            except (ValueError, KeyError, RuntimeError) as e:
                logger.error(f"Error inferring b2_ever_h6 for missing bins: {e}")
                raise ValueError(
                    f"Data integrity error: {null_count:,} booked accounts in MR period "
                    f"have no matching b2_ever_h6 from initial period, and inference failed: {e}"
                ) from e
        else:
            logger.info(f"Validation passed: all {booked_mask.sum():,} booked accounts have b2_ever_h6_tmp values")

    else:
        logger.warning(
            f"Missing columns for aggregation. Required: {required_agg_cols}. Skipping b2_ever_h6_tmp calculation."
        )

    return data_demand_mr, comparison_df


def _write_mr_cutoff_drift_overlay(
    main_mask: np.ndarray | None,
    main_grid: object | None,
    mr_mask: np.ndarray | None,
    mr_grid: object | None,
    settings: "PreprocessingSettings",
    file_suffix: str,
    output: OutputPaths,
) -> None:
    """Plot how the MR-reoptimized cutoff drifted from the main (frozen) cutoff.

    Renders one 2-D acceptance grid coloured by audit category per cell:
      - **Kept**: accepted by both main and MR
      - **Tightened** (dropped by MR): accepted by main only
      - **Loosened** (added by MR): accepted by MR only
      - **Rejected**: rejected by both

    Only meaningful in re-optimize mode (in freeze mode the two masks are
    identical by construction, so the caller skips it). 2-variable only — for
    N≠2 it logs a note and returns. Non-blocking: any failure is swallowed so
    it never aborts the MR pipeline.
    """
    try:
        if main_mask is None or main_grid is None or mr_mask is None or mr_grid is None:
            return
        if len(settings.variables) != 2:
            logger.info(
                f"MR cutoff-drift overlay skipped: only 2-variable grids are supported "
                f"(got {len(settings.variables)} variables)."
            )
            return

        var0, var1 = settings.variables[0], settings.variables[1]

        def _norm(coord: tuple) -> tuple:
            return tuple(float(v) for v in coord)

        main_accepted = {_norm(c) for c, idx in main_grid.cell_index.items() if main_mask[idx] == 1}
        mr_accepted = {_norm(c) for c, idx in mr_grid.cell_index.items() if mr_mask[idx] == 1}

        # Union of axis values across both cohorts so cells present in only one
        # period still appear on the grid.
        v0_vals = sorted({c[0] for c in main_grid.cell_index} | {c[0] for c in mr_grid.cell_index}, key=float)
        v1_vals = sorted({c[1] for c in main_grid.cell_index} | {c[1] for c in mr_grid.cell_index}, key=float)

        # Category codes: 0 rejected-both, 1 tightened (main-only),
        # 2 loosened (MR-only), 3 kept (both). Rows = var1, cols = var0.
        labels = {0: "·", 1: "−", 2: "+", 3: "K"}
        n_kept = n_tight = n_loose = 0
        z, text = [], []
        for v1 in v1_vals:
            zrow, trow = [], []
            for v0 in v0_vals:
                coord = (float(v0), float(v1))
                in_main, in_mr = coord in main_accepted, coord in mr_accepted
                cat = 3 if (in_main and in_mr) else 1 if in_main else 2 if in_mr else 0
                if cat == 3:
                    n_kept += 1
                elif cat == 1:
                    n_tight += 1
                elif cat == 2:
                    n_loose += 1
                zrow.append(cat)
                trow.append(labels[cat])
            z.append(zrow)
            text.append(trow)

        # Discrete 4-band colorscale (zmin=-0.5, zmax=3.5 → value v maps to (v+0.5)/4).
        c0, c1, c2, c3 = "#e8e8e8", "#d9534f", "#5bc0de", "#5cb85c"
        colorscale = [
            [0.0, c0],
            [0.25, c0],
            [0.25, c1],
            [0.5, c1],
            [0.5, c2],
            [0.75, c2],
            [0.75, c3],
            [1.0, c3],
        ]

        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=[str(v) for v in v0_vals],
                y=[str(v) for v in v1_vals],
                text=text,
                texttemplate="%{text}",
                colorscale=colorscale,
                zmin=-0.5,
                zmax=3.5,
                showscale=False,
                xgap=1,
                ygap=1,
            )
        )
        styles.apply_plotly_style(
            fig,
            title=(
                f"MR Cutoff Drift vs Main{file_suffix}  —  K kept={n_kept}, − tightened={n_tight}, + loosened={n_loose}"
            ),
            width=900,
            height=600,
        )
        fig.update_layout(
            xaxis_title=var0,
            yaxis_title=var1,
            annotations=[
                dict(
                    x=0.0,
                    y=1.07,
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    align="left",
                    text=(
                        "<span style='color:#5cb85c'>■</span> kept (both)   "
                        "<span style='color:#d9534f'>■</span> tightened (main only)   "
                        "<span style='color:#5bc0de'>■</span> loosened (MR only)   "
                        "<span style='color:#bbbbbb'>■</span> rejected (both)"
                    ),
                )
            ],
        )
        # Full-bundle write (matches the other MR plots) so the report's
        # extract_plotly_div can strip the bundled plotly.js and embed the div.
        fig.write_html(output.mr_cutoff_drift_html(file_suffix))
        logger.info(
            f"MR cutoff-drift overlay written ({n_tight} tightened, {n_loose} loosened vs main) "
            f"to {output.mr_cutoff_drift_html(file_suffix)}"
        )
    except Exception as e:  # noqa: BLE001 — visualization must never abort MR
        logger.warning(f"MR cutoff-drift overlay failed (non-blocking): {e}")


def process_mr_period(
    data_clean: pd.DataFrame,
    data_booked: pd.DataFrame,
    settings: "PreprocessingSettings",
    risk_inference: dict[str, Any],
    reg_todu_amt_pile: Any,
    stress_factor: float,
    tasa_fin: float,
    annual_coef: float,
    optimal_solution_df: pd.DataFrame | None = None,
    file_suffix: str = "",
    output: OutputPaths | None = None,
    mask: np.ndarray | None = None,
    grid: object | None = None,
    per_bin_stress: pd.DataFrame | None = None,
    per_bin_tasa_fin: pd.DataFrame | None = None,
    audit_mr_df: pd.DataFrame | None = None,
    fixed_cells: dict[int, int] | None = None,
) -> None:
    """
    Process the MR period data: filtering, inference, aggregation, visualization, and summary table.

    ``fixed_cells`` are the main solve's cell pins (flat indices on *grid*); an MR
    re-optimisation applies them too.
    """
    if output is None:
        output = OutputPaths()

    logger.info(f"Processing MR period data (suffix: '{file_suffix}')...")

    if not (settings.date_ini_book_obs_mr and settings.date_fin_book_obs_mr):
        logger.warning("MR dates not configured. Skipping MR period processing.")
        return

    try:
        indicators_mr = ["acct_booked_h0", "oa_amt", "oa_amt_h0"]
        if settings.use_mr_outcomes:
            indicators_mr += ["todu_30ever_h6", "todu_amt_pile_h6"]
            # HRI H6 outcomes need the same maturity as todu H6 (realized-only basis)
            if "h_num_h6" in settings.indicators:
                indicators_mr += ["h_num_h6", "h_den_h6"]
        # Include h3 columns for complementary monitoring when configured
        if "todu_30ever_h3" in settings.indicators:
            indicators_mr += ["todu_30ever_h3", "todu_amt_pile_h3"]
        if "h_num_h3" in settings.indicators:
            indicators_mr += ["h_num_h3", "h_den_h3"]
        # Ensure merge keys (variables) are included.
        # Cap at 2 variables for MR bin-level comparison to avoid sparse bins
        # when N>2 (e.g., 3D grid splits observations too thinly for reliable
        # per-bin MR risk estimation).  The coarser 2D aggregation gives denser
        # bins; the merge back assigns the same risk to all values of the
        # additional variable(s) within each 2D cell.
        merge_keys = settings.variables[: min(len(settings.variables), 2)]
        if len(merge_keys) < len(settings.variables):
            logger.info(
                f"MR analysis using {len(merge_keys)} merge keys {merge_keys} "
                f"(capped from {len(settings.variables)} optimization variables for denser bins)"
            )
        mr_cols = settings.keep_vars + indicators_mr + settings.variables

        # Create data_demand_mr (filter by date and select columns)
        data_mr_period = filter_by_date(
            data_clean, "mis_date", settings.date_ini_book_obs_mr, settings.date_fin_book_obs_mr
        )

        available_mr_cols = [c for c in mr_cols if c in data_mr_period.columns]
        available_mr_cols = list(dict.fromkeys(available_mr_cols))

        data_demand_mr = data_mr_period[available_mr_cols].copy()

        # --- Calculate b2_ever_h6_tmp ---
        data_demand_mr, comparison_df = _compute_b2_ever_h6_tmp(
            data_demand_mr,
            data_booked,
            merge_keys,
            settings,
            risk_inference,
            reg_todu_amt_pile,
            stress_factor,
            file_suffix,
            output,
        )

        # --- Calculate todu_amt_pile_h6 using inference model ---
        # Always use the model for MR exposure prediction.  Actual MR
        # todu_amt_pile_h6 is near-zero for immature accounts (MR window
        # < 6 months).  The model predicts what full-horizon exposure
        # WOULD be based on oa_amt.
        logger.info("Calculating todu_amt_pile_h6 for booked accounts in MR period (bin-aggregated)...")

        data_demand_mr["todu_amt_pile_h6"] = np.nan
        booked_mask = (data_demand_mr["status_name"] == StatusName.BOOKED.value) & (data_demand_mr["oa_amt"].notna())

        if booked_mask.any():
            try:
                # The inference model (reg_todu_amt_pile) was trained on SUMMED bins.
                # Predict on the sum of oa_amt per bin and pro-rate the result.
                bin_sums = data_demand_mr.loc[booked_mask].groupby(merge_keys)["oa_amt"].sum().reset_index()

                raw_preds = reg_todu_amt_pile.predict(bin_sums[["oa_amt"]])
                n_negative = (raw_preds < 0).sum()
                if n_negative > 0:
                    logger.warning(
                        f"reg_todu_amt_pile predicted {n_negative}/{len(raw_preds)} negative "
                        f"todu_amt_pile_h6 values (min={raw_preds.min():.2f}). Clipping to 0."
                    )
                bin_sums["todu_amt_pile_h6_bin"] = np.clip(raw_preds, 0, None)

                bin_sums_idx = bin_sums.set_index(merge_keys)
                merged = data_demand_mr.loc[booked_mask, merge_keys + ["oa_amt"]].join(
                    bin_sums_idx, on=merge_keys, rsuffix="_sum"
                )

                zero_prod_bins = bin_sums.loc[bin_sums["oa_amt"] == 0, merge_keys]
                if len(zero_prod_bins) > 0:
                    logger.warning(
                        f"Found {len(zero_prod_bins)} bin(s) with zero total oa_amt — "
                        f"todu_amt_pile_h6 cannot be pro-rated for these bins and will be set to 0."
                    )
                divisor = merged["oa_amt_sum"].replace(0, np.nan)
                preds = merged["todu_amt_pile_h6_bin"] * (merged["oa_amt"] / divisor)

                # Preserve NaN for accounts where exposure prediction failed — downstream
                # calc_mask (line ~1447) correctly excludes NaN from risk calculation.
                # Using 0.0 would cause division-by-zero in risk and silently drop accounts.
                n_na = int(preds.isna().sum())
                if n_na > 0:
                    logger.warning(
                        f"{n_na} booked accounts have NaN todu_amt_pile_h6 prediction "
                        f"(zero bin production or missing data). These will be excluded from MR risk."
                    )
                data_demand_mr.loc[booked_mask, "todu_amt_pile_h6"] = preds
            except (ValueError, KeyError) as e:
                logger.error(f"Error predicting todu_amt_pile_h6: {e}")
        else:
            logger.warning("No booked accounts with valid oa_amt found for prediction.")

        # --- Calculate todu_30ever_h6 ---
        logger.info("Calculating todu_30ever_h6 for booked accounts in MR period...")
        data_demand_mr["todu_30ever_h6"] = np.nan

        calc_mask = data_demand_mr["todu_amt_pile_h6"].notna() & data_demand_mr["b2_ever_h6_tmp"].notna()

        if calc_mask.any():
            data_demand_mr.loc[calc_mask, "todu_30ever_h6"] = calculate_todu_30ever_from_b2(
                data_demand_mr.loc[calc_mask, "b2_ever_h6_tmp"],
                data_demand_mr.loc[calc_mask, "todu_amt_pile_h6"],
                multiplier=settings.multiplier,
            )

        # Tier-1 (mature) accounts keep their ACTUAL H6 numerator/denominator —
        # the refill above is for accounts whose H6 is not yet observable (audit #30).
        _restore_tier1_actuals(data_demand_mr)
        data_demand_mr = data_demand_mr.drop(
            columns=["_actual_todu_30ever_h6", "_actual_todu_amt_pile_h6"], errors="ignore"
        )

        # Create data_booked_mr
        data_booked_mr = data_demand_mr[data_demand_mr["status_name"] == StatusName.BOOKED.value].copy()

        # --- Apply Full Optimization Pipeline to MR Dataset ---
        # Use neutral stressor (1.0) and no per_bin_stress for MR.
        # The MR booked risk (_boo) comes from hybrid reconstruction which
        # already reflects MR conditions.  Applying the main-period stressor
        # to repesca (_rep) creates an asymmetry where swap-in risk is inflated
        # relative to booked risk, causing the optimum to paradoxically show
        # higher risk than actual.
        logger.info("Applying full optimization pipeline to MR dataset (stressor=1.0)...")

        data_summary_desagregado_mr = run_optimization_pipeline(
            data_booked=data_booked_mr,
            data_demand=data_demand_mr,
            risk_inference=risk_inference,
            reg_todu_amt_pile=reg_todu_amt_pile,
            stressor=1.0,
            tasa_fin=tasa_fin,
            indicators=settings.indicators,
            variables=settings.variables,
            annual_coef=annual_coef,
            reject_inference_method=settings.reject_inference_method,
            reject_uplift_factor=settings.reject_uplift_factor,
            reject_max_risk_multiplier=settings.reject_max_risk_multiplier,
            reject_parceling_method=settings.reject_parceling_method,
            reject_bayesian_smoothing=settings.reject_bayesian_smoothing,
            reject_bayesian_prior_strength=settings.reject_bayesian_prior_strength,
            reject_enforce_monotonicity=settings.reject_enforce_monotonicity,
            reject_include_all_rejections=settings.reject_include_all_rejections,
            reject_acceptance_recent_months=settings.reject_acceptance_recent_months,
            reject_acceptance_decay_half_life_months=settings.reject_acceptance_decay_half_life_months,
            reject_acceptance_date_col=settings.reject_acceptance_date_col,
            reject_apply_h3_multiplier=settings.reject_apply_h3_multiplier,
            # Same reject-inference settings as the main period. Without `inv_vars` the isotonic
            # step ordered the multipliers as if risk ROSE with every bin, whatever `directions` says.
            reject_no_demand_anchor_percentile=settings.reject_no_demand_anchor_percentile,
            reject_confidence_scale=settings.reject_confidence_scale,
            multiplier=settings.multiplier,
            inv_vars=settings.inv_vars,
            per_bin_stress=None,
            per_bin_tasa_fin=per_bin_tasa_fin,
        )

        data_summary_desagregado_mr = _rebase_mr_repesca_hri(data_summary_desagregado_mr)

        # --- Recalibrate repesca risk + re-optimize mask + log diagnostic ---
        data_summary_desagregado_mr, recalibration_applied = _recalibrate_mr_repesca(
            data_summary_desagregado_mr,
            data_booked,
            merge_keys,
            comparison_df,
            settings,
        )
        main_mask_pre_reopt, main_grid_pre_reopt = mask, grid
        mask, grid, optimal_solution_df = _reoptimize_mr_mask_after_recalibration(
            data_summary_desagregado_mr,
            settings,
            optimal_solution_df,
            mask,
            grid,
            recalibration_applied,
            main_fixed_cells=fixed_cells,
        )
        # Cutoff-drift overlay: only when the MR mask actually re-optimized
        # (in freeze mode the same mask object is returned → masks identical).
        if mask is not main_mask_pre_reopt:
            _write_mr_cutoff_drift_overlay(
                main_mask_pre_reopt, main_grid_pre_reopt, mask, grid, settings, file_suffix, output
            )
            # Regenerate the MR audit on the RE-OPTIMIZED mask. The audit passed in
            # was built on the MAIN mask; `_write_mr_summary_table`'s production
            # reconcile overwrites Production (€/%) from it, so without this the MR
            # summary would report risk on the re-optimized mask but production on
            # the main mask (mismatched cutoffs). Non-blocking: keep the passed
            # audit on failure.
            if audit_mr_df is not None and not audit_mr_df.empty:
                try:
                    from src.analysis.audit import generate_audit_table

                    n_months_mr = None
                    if settings.date_ini_book_obs_mr and settings.date_fin_book_obs_mr:
                        _di = pd.to_datetime(settings.date_ini_book_obs_mr)
                        _dfin = pd.to_datetime(settings.date_fin_book_obs_mr)
                        from src.core.utils import effective_months

                        n_months_mr = effective_months(_di, _dfin, settings.seasonal_index_in_use())
                    audit_mr_df = generate_audit_table(
                        data=data_mr_period,
                        optimal_solution_df=(
                            optimal_solution_df
                            if optimal_solution_df is not None and not optimal_solution_df.empty
                            else pd.DataFrame({"sol_fac": [0]})
                        ),
                        variables=settings.variables,
                        financing_rate=tasa_fin,
                        inv_var1=(settings.variables[1] in settings.inv_vars if len(settings.variables) > 1 else False),
                        n_months=n_months_mr,
                        mask=mask,
                        grid=grid,
                        per_bin_tasa_fin=per_bin_tasa_fin,
                    )
                    # Re-save over the stale main-mask audit on disk (written by
                    # save_audit_tables before re-optimization) so the persisted MR
                    # audit — and everything that consumes it (risk surfaces,
                    # per-income tables) — is mask-consistent with the grid + summary.
                    scen = file_suffix.lstrip("_") or "base"
                    audit_mr_df.to_csv(output.data_dir / f"audit_{scen}_mr.csv", index=False)
                    logger.info(
                        "MR audit regenerated + re-saved on the re-optimized mask (production reconciles to it)."
                    )
                except Exception as e:  # noqa: BLE001 — keep the passed (main-mask) audit on failure
                    logger.warning(f"MR audit regen on re-optimized mask failed (non-blocking): {e}")
        # MR acceptance grid: cell-level summary of the MR mask (re-optimized or
        # frozen) so the report can show the MR-period grid alongside the main one.
        if grid is not None and mask is not None:
            try:
                from src.optimize.cutoff_summary import generate_cutoff_summary

                mr_cut = generate_cutoff_summary(
                    optimal_solution_df=(
                        optimal_solution_df
                        if optimal_solution_df is not None and not optimal_solution_df.empty
                        else pd.DataFrame({"sol_fac": [0]})
                    ),
                    variables=settings.variables,
                    segment_name=str(settings.segment_filter),
                    scenario_name=(file_suffix.lstrip("_") or "base"),
                    mask=mask,
                    grid=grid,
                )
                mr_cut.to_csv(output.mr_cutoff_summary_wide_csv(file_suffix), index=False)
            except Exception as e:  # noqa: BLE001 — reporting aid must never abort MR
                logger.warning(f"MR cutoff summary failed (non-blocking): {e}")
        _log_mr_risk_diagnostic(data_summary_desagregado_mr, settings)

        # Save MR summary
        summary_path = output.mr_summary_csv(file_suffix)
        data_summary_desagregado_mr.to_csv(summary_path, index=False)
        logger.info(f"MR summary data saved to {summary_path}")

        # --- Visualize b2_ever_h6 for MR ---
        _write_mr_visualization(data_summary_desagregado_mr, settings, file_suffix, output)

        # --- Cleanup ---
        if "b2_ever_h6_tmp" in data_demand_mr.columns:
            logger.info("Dropping b2_ever_h6_tmp from data_demand_mr and data_booked_mr...")
            data_demand_mr = data_demand_mr.drop(columns=["b2_ever_h6_tmp"], errors="ignore")
            data_booked_mr = data_booked_mr.drop(columns=["b2_ever_h6_tmp"], errors="ignore")

        # --- Baseline mode: zero repesca, accept-all mask, skip swap-in/out ---
        if settings.baseline_mode:
            logger.info("MR baseline mode: zeroing swap-in columns and using accept-all mask (Optimum = Actual)")
            for col in data_summary_desagregado_mr.columns:
                if col.endswith("_rep"):
                    data_summary_desagregado_mr[col] = 0
            # Recompute totals (base = _boo only)
            for ind in settings.indicators:
                boo_col = f"{ind}_boo"
                if boo_col in data_summary_desagregado_mr.columns:
                    data_summary_desagregado_mr[ind] = data_summary_desagregado_mr[boo_col]
            # Override mask/grid with accept-all on MR grid so no cells are cut
            from src.optimize.optimization_utils import CellGrid

            mr_grid = CellGrid.from_summary(data_summary_desagregado_mr, settings.variables)
            mask = np.ones(len(mr_grid.cell_data), dtype=int)
            grid = mr_grid

        # --- Generate Risk Production Summary Table for MR ---
        _write_mr_summary_table(
            data_demand_mr=data_demand_mr,
            data_summary_desagregado_mr=data_summary_desagregado_mr,
            optimal_solution_df=optimal_solution_df,
            settings=settings,
            mask=mask,
            grid=grid,
            audit_mr_df=audit_mr_df,
            file_suffix=file_suffix,
            output=output,
            annual_coef=annual_coef,
        )

        # --- Calculate PSI/CSI Stability Metrics (demand basis) ---
        # PSI must be computed on the through-the-door (demand) populations, not booked-only:
        # the MR mask re-optimizes by default, so booked-only Main-vs-MR PSI conflates genuine
        # population drift with the cutoff change (cells moving in/out of the booked set). Main
        # demand is the main-window slice of data_clean (all statuses); data_demand_mr is already
        # the MR demand (all statuses).
        data_demand_main = filter_by_date(
            data_clean, "mis_date", settings.date_ini_book_obs, settings.date_fin_book_obs
        )
        _compute_mr_stability_metrics(data_demand_main, data_demand_mr, settings, file_suffix, output)

    except (ValueError, KeyError, RuntimeError) as e:
        logger.opt(exception=True).error(f"Error processing MR period: {e}")
