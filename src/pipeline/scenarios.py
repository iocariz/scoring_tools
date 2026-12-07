"""Scenario-analysis phase: iterates pessimistic/base/optimistic risk targets over the pre-computed Pareto frontier, producing per-scenario RP summary tables, bootstrap CIs, MR validation, audits, and cutoff summaries.

Extracted from ``src/pipeline/optimization.py`` in R2b-iv (todo #63). Exposes :func:`run_scenario_analysis`, :func:`build_scenario_list`, :func:`compute_mr_annual_coef`, :func:`save_cutoff_summaries`.
"""

import os
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.analysis.audit import (
    generate_audit_table,
    recenter_production_ci,
    reconcile_risk_production_summary_with_audit,
    save_audit_tables,
    set_baseline_system_rejection_rate,
    validate_audit_against_summary,
)
from src.analysis.bootstrap import calculate_bootstrap_intervals
from src.analysis.mr_pipeline import process_mr_period
from src.core.config import OutputPaths, PreprocessingSettings
from src.core.constants import Columns, RejectReason, StatusName
from src.core.risk_indicators import HRI_H6, hri_available
from src.core.utils import calculate_annual_coef, effective_months
from src.data.preprocess_improved import filter_by_date
from src.optimize.cutoff_summary import (
    consolidate_cutoff_summaries,
    format_cutoff_summary_table,
    generate_cutoff_summary,
)
from src.optimize.optimization_utils import (
    CellGrid,
    CutoffSpec,
)
from src.report.plots import RiskProductionVisualizer


def _select_target(scenario_risk: float) -> float:
    """Normalize a scenario risk target for SELECTION (audit #38).

    The old ``round(scenario_risk, 1)`` quantized the *selection* target with banker's rounding:
    a directly-configured ``optimum_risk=1.25`` selected at ≤1.2%, and a sub-0.1 ``risk_step``
    collapsed pessimistic/base/optimistic onto one 1-decimal target (e.g. 1.15/1.2/1.25 → all 1.2).
    Rounding to 6 decimals instead cleans the binary-float noise from the ``base ± step`` derivation
    (``1.2 - 0.1 == 1.0999999999999999`` → 1.1, so it stays byte-identical to the old behavior on
    1-decimal configs) while preserving genuinely sub-decimal targets. Display stays 1-decimal via
    the log format strings — this only governs which frontier points qualify (risk ≤ target)."""
    return float(round(scenario_risk, 6))


def _mirror_mr_artifacts(output: OutputPaths, src_suffix: str, dst_suffix: str) -> None:
    """Copy the base scenario's MR artifacts from *src_suffix* to *dst_suffix* so the scenario-named
    ("_base") and default-named ("") MR files are byte-identical.

    The base scenario needs its MR artifacts under both suffixes ("_base" for scenario-aware
    consumers, "" for backward-compat). Previously ``process_mr_period`` was called twice (once per
    suffix), recomputing the whole MR pipeline — including a time-limited re-optimization MILP whose
    incumbent can differ between wall-clock-timed runs — so the two artifact sets could silently
    diverge. We now run it once and mirror the files. Best-effort: a copy failure never aborts.

    (``audit_<scen>_mr.csv`` is intentionally excluded: it is named by scenario — ``base`` for both
    ``""`` and ``"_base"`` — so it is single-named and written once by the surviving run.)
    """
    mr_path_fns = (
        output.mr_summary_csv,
        output.mr_optimal_solution_csv,
        output.mr_risk_production_summary_csv,
        output.mr_cutoff_summary_wide_csv,
        output.mr_risk_comparison_csv,
        output.stability_psi_csv,
        output.drift_alerts_json,
        output.mr_cutoff_drift_html,
        output.stability_report_html,
    )
    for path_fn in mr_path_fns:
        src = path_fn(src_suffix)
        dst = path_fn(dst_suffix)
        if src != dst and os.path.exists(src):
            try:
                shutil.copyfile(src, dst)
            except OSError as e:
                logger.warning(f"MR artifact mirror {src} -> {dst} failed (non-blocking): {e}")


def _hri_interval(data_booked: pd.DataFrame, shrinkage: object | None, bootstrap_kwargs: dict) -> dict:
    """Bootstrap interval of the proposed policy's HRI as ``hri_ci_lower/upper/basis``.

    Empty when the data carries no HRI. A failure here is logged and never stops the segment:
    the interval decorates a figure, it does not decide anything.
    """
    if data_booked.empty or not hri_available(data_booked):
        return {}  # nothing to resample: no interval, rather than the bootstrap's 0-0 placeholder
    try:
        ci = calculate_bootstrap_intervals(
            data_booked=data_booked,
            multiplier=HRI_H6.multiplier(),
            shrinkage=shrinkage,
            indicator=HRI_H6,
            **bootstrap_kwargs,
        )
    except Exception:
        logger.warning("HRI confidence interval could not be computed — the HRI is shown without one.", exc_info=True)
        return {}
    return {
        "hri_ci_lower": ci["risk_ci_lower"],
        "hri_ci_upper": ci["risk_ci_upper"],
        "hri_ci_basis": ci["risk_ci_basis"],
    }


def _selection_bootstrap_basis(settings, b2_shrinkage, hri_shrinkage) -> tuple:
    """(indicator, multiplier, shrinkage) the selection-aware bootstrap must run on: the run's SELECTED
    indicator, so its re-selection, its interval and the ``ci_upper`` rule describe the selection that
    was made. An HRI-optimised run re-selects on the HRI pair with the HRI shrinkage and no multiplier."""
    indicator = settings.selected_indicator
    is_b2 = settings.risk_indicator == "b2_ever_h6"
    return indicator, float(indicator.multiplier(settings)), b2_shrinkage if is_b2 else hri_shrinkage


def _resolve_selection(
    selection_risk_basis: str, sel_boot, current_risk: float, segment: str
) -> tuple[int | None, str, bool | None]:
    """Resolve the scenario's selection rule -> ``(target_sol_fac, basis_applied, ci_upper_feasible)``.

    ``"point"`` (default): the visualizer picks the max-production frontier point with point risk <= target
    (``target_sol_fac=None``). ``"ci_upper"`` (audit #28 Phase C, Expert): the candidate's bootstrap risk
    CI upper bound must be <= target; when no candidate qualifies (or the bootstrap is unavailable) it
    falls back LOUDLY to the point rule. The applied basis and CI feasibility are returned so the summary
    row records that the requested margin was not met (audit 2026-10-31 F6).
    """
    if selection_risk_basis != "ci_upper":
        return None, "point", None
    if sel_boot is None:
        logger.warning(
            f"[{segment}] selection_risk_basis='ci_upper' requested but the selection-aware "
            "bootstrap is unavailable (no frontier masks/grid) — falling back to the point rule."
        )
        return None, "point", False
    from src.analysis.selection_uncertainty import select_with_ci_margin

    j = select_with_ci_margin(sel_boot, current_risk)
    if j is None:
        logger.warning(
            f"[{segment}] ci_upper selection: NO candidate has risk CI-upper <= "
            f"{current_risk:.2f}% — falling back to the point rule (loud: the noise margin "
            "is unattainable at this target)."
        )
        return None, "point", False
    logger.info(
        f"[{segment}] ci_upper selection: candidate sol_fac={j} chosen "
        f"(risk {sel_boot.candidate_risk_orig[j]:.4f}%, "
        f"ci_upper {sel_boot.candidate_risk_ci_upper[j]:.4f}% <= {current_risk:.2f}%)"
    )
    return j, "ci_upper", True


def _optimum_production(summary_table: pd.DataFrame) -> float | None:
    """``Production (€)`` of the "Optimum selected" row, or None when the table has none."""
    if "Metric" not in summary_table.columns or "Production (€)" not in summary_table.columns:
        return None
    rows = summary_table.loc[summary_table["Metric"] == "Optimum selected", "Production (€)"]
    return float(rows.iloc[0]) if len(rows) and pd.notna(rows.iloc[0]) else None


def run_scenario_analysis(
    scenario_risk: float,
    scenario_name: str,
    *,
    data_summary: pd.DataFrame,
    data_summary_desagregado: pd.DataFrame,
    data_summary_sample_no_opt: pd.DataFrame,
    data_clean: pd.DataFrame,
    data_booked: pd.DataFrame,
    settings: PreprocessingSettings,
    risk_inference: dict,
    reg_todu_amt_pile: Any,
    stress_factor: float,
    tasa_fin: float,
    annual_coef_mr: float,
    values_per_var: dict[str, list],
    grid: CellGrid | None = None,
    pareto_masks: list | None = None,
    output: OutputPaths | None = None,
    total_demand: float = 0.0,
    per_bin_stress: pd.DataFrame | None = None,
    per_bin_tasa_fin: pd.DataFrame | None = None,
    fixed_cells: dict[int, int] | None = None,
) -> pd.DataFrame:
    """Run scenario analysis for a single risk threshold: visualization, MR processing, audit.

    Args:
        scenario_risk: Risk threshold for this scenario
        scenario_name: Name of the scenario (e.g., "base", "pessimistic", "optimistic")
        data_summary: Pareto-optimal solutions DataFrame
        data_summary_desagregado: Disaggregated summary DataFrame
        data_summary_sample_no_opt: Sample of non-optimal solutions for visualization
        data_clean: Cleaned data DataFrame
        data_booked: Booked applications DataFrame
        settings: Configuration settings object
        risk_inference: Risk inference results dictionary
        reg_todu_amt_pile: Trained todu regression model
        stress_factor: Calculated stress factor
        tasa_fin: Financing/transformation rate
        annual_coef_mr: Annual coefficient for the MR period
        values_per_var: Dict mapping variable names to sorted unique bin values
        grid: CellGrid from MILP optimization (None for legacy/fixed-cutoff paths)
        pareto_masks: List of binary masks from Pareto frontier (None for legacy)

    Returns:
        Cutoff summary DataFrame for this scenario
    """
    if output is None:
        output = OutputPaths()

    t0 = time.perf_counter()
    segment = settings.segment_filter
    current_risk = _select_target(scenario_risk)  # exact target for selection, not banker's round(.,1) (#38)

    # Calculate main annual coef for production scaling
    date_ini_main = settings.get_date("date_ini_book_obs")
    date_fin_main = settings.get_date("date_fin_book_obs")
    n_months_main_calc = effective_months(date_ini_main, date_fin_main, settings.seasonal_index_in_use())
    annual_coef_main = calculate_annual_coef(date_ini_main, date_fin_main, settings.seasonal_index_in_use())

    # Score-rejected loans of the main period: lets the bootstraps resample the
    # reject-inferred component so the risk CI matches the blended headline
    # basis instead of bracketing booked-only realized risk (audit #28).
    rejected_loans_main = pd.DataFrame()
    if "oa_amt_h0_rep" in data_summary_desagregado.columns:
        rejected_loans_main = filter_by_date(
            data_clean,
            "mis_date",
            settings.date_ini_book_obs,
            settings.date_fin_book_obs,
        )
        rejected_loans_main = rejected_loans_main[
            (rejected_loans_main[Columns.STATUS_NAME] == StatusName.REJECTED.value)
            & (rejected_loans_main[Columns.REJECT_REASON] == RejectReason.SCORE.value)
        ]

    # Selection-aware uncertainty (audit #28 Phase B): re-run the SELECTION
    # inside each bootstrap replicate over the frozen frontier, quantifying the
    # winner's curse the fixed-mask CI cannot see. Diagnostic — and, when
    # selection_risk_basis="ci_upper" (Phase C), the source of the
    # per-candidate CI the noise-margin selection rule consumes.
    from src.model.booked_shrinkage import build_cell_shrinkage, build_hri_cell_shrinkage
    from src.pipeline.cutoff_optimization import _booked_shrinkage_strength

    shrinkage = build_cell_shrinkage(grid, risk_inference, _booked_shrinkage_strength(settings, quiet=True))

    hri_shrinkage = build_hri_cell_shrinkage(grid, risk_inference, _booked_shrinkage_strength(settings, quiet=True))
    # Re-selection runs on the indicator the optimiser targeted (b2 or HRI), in its units.
    sel_indicator, sel_multiplier, sel_shrinkage = _selection_bootstrap_basis(settings, shrinkage, hri_shrinkage)

    sel_boot = None
    if grid is not None and pareto_masks:
        from src.analysis.selection_uncertainty import selection_aware_bootstrap

        sel_boot = selection_aware_bootstrap(
            data_booked=data_booked,
            grid=grid,
            pareto_masks=pareto_masks,
            variables=settings.variables,
            threshold=current_risk,
            multiplier=sel_multiplier,
            annual_coef=annual_coef_main,
            rejected_loans=rejected_loans_main if not rejected_loans_main.empty else None,
            rep_cells=data_summary_desagregado,
            n_bootstraps=settings.n_bootstraps,
            shrinkage=sel_shrinkage,
            indicator=sel_indicator,
        )
        if sel_boot is not None:
            logger.info(
                f"[{segment}] Scenario {scenario_name} selection-aware CI ({sel_indicator.key}): "
                f"risk [{sel_boot.risk_ci_sel_lower:.4f}, {sel_boot.risk_ci_sel_upper:.4f}]% | "
                f"winner's-curse optimism {sel_boot.selection_optimism_pp:+.4f}pp | "
                f"re-selection in {sel_boot.reselect_pct:.0f}% of replicates"
            )

    target_sol_fac, selection_basis_applied, ci_upper_feasible = _resolve_selection(
        settings.selection_risk_basis, sel_boot, current_risk, segment
    )

    visualizer = RiskProductionVisualizer(
        data_summary=data_summary,
        data_summary_disaggregated=data_summary_desagregado,
        data_summary_sample_no_opt=data_summary_sample_no_opt,
        variables=settings.variables,
        optimum_risk=current_risk,
        tasa_fin=tasa_fin,
        values_per_var=values_per_var,
        directions=settings.directions,
        pareto_masks=pareto_masks,
        grid=grid,
        multiplier=settings.multiplier,
        total_demand=total_demand,
        target_sol_fac=target_sol_fac,
        risk_col=settings.selected_indicator.output_col,
    )

    suffix = f"_{scenario_name}"

    # Extract optimal solution for CI calculation
    opt_sol = visualizer.get_selected_solution()
    if opt_sol.empty:
        logger.warning(
            f"[{segment}] Scenario {scenario_name} | risk_threshold={current_risk:.2f}% | "
            "no feasible solution found on Pareto frontier"
        )
        return pd.DataFrame()
    selected_b2 = opt_sol.iloc[0].get("b2_ever_h6", float("nan"))
    selected_prod = opt_sol.iloc[0].get("oa_amt_h0", float("nan"))
    _target_note = ""
    if settings.risk_indicator != "b2_ever_h6":
        _sel_target = opt_sol.iloc[0].get(settings.selected_indicator.output_col, float("nan"))
        _target_note = f" | selected {settings.risk_indicator}={_sel_target:.2f}%"
    logger.info(
        f"[{segment}] Scenario {scenario_name} | risk_threshold={current_risk:.2f}% | "
        f"selected b2={selected_b2:.2f}% | production={selected_prod:,.0f}" + _target_note
    )

    inv_var1 = settings.variables[1] in settings.inv_vars if len(settings.variables) > 1 else False
    is_nd = len(settings.variables) != 2

    # Resolve the selected mask from the Pareto frontier (for N-d classify_by_mask usage)
    selected_mask = None
    if grid is not None and pareto_masks:
        # Match the selected solution's sol_fac back to its mask index
        selected_sol_fac = int(opt_sol.iloc[0].get("sol_fac", 0))
        if 0 <= selected_sol_fac < len(pareto_masks):
            selected_mask = pareto_masks[selected_sol_fac]

    # Build unified CutoffSpec (mask for N-d, cut_map for 2-var).
    spec: CutoffSpec | None = None
    if is_nd and selected_mask is not None and grid is not None:
        spec = CutoffSpec.from_mask(selected_mask, grid)
    elif not is_nd:
        spec = CutoffSpec.from_optimal_solution(
            opt_sol,
            settings.variables,
            data_summary=data_summary_desagregado,
            inv_vars=settings.inv_vars,
        )
    cut_map: dict[float, float] = (spec.as_2d_cut_map() or {}) if spec is not None else {}

    # Calculate repesca_production from data_summary_desagregado
    repesca_production = 0.0
    if "oa_amt_h0_rep" in data_summary_desagregado.columns and spec is not None:
        passes = spec.classify(data_summary_desagregado)
        repesca_production = data_summary_desagregado.loc[passes, "oa_amt_h0_rep"].sum()

    bootstrap_kwargs = {
        "cut_map": cut_map,
        "variables": settings.variables,
        "n_bootstraps": settings.n_bootstraps,
        "inv_var1": inv_var1,
        "annual_coef": annual_coef_main,
        "repesca_production": repesca_production,
        "mask": selected_mask,
        "grid": grid,
        "rejected_loans": rejected_loans_main,
        "rep_cells": data_summary_desagregado,
    }
    ci_data = calculate_bootstrap_intervals(
        data_booked=data_booked,
        multiplier=settings.multiplier,
        shrinkage=shrinkage,
        **bootstrap_kwargs,
    )
    logger.debug(f"[{segment}] Scenario {scenario_name} CI: {ci_data}")
    # The same policy's HRI, on the HRI headline's own basis (shrunk and blended with the modelled
    # HRI of the rejected demand only when this run trained the HRI model pair).
    hri_ci = _hri_interval(data_booked, hri_shrinkage, bootstrap_kwargs)
    if hri_ci:
        logger.info(
            f"[{segment}] Scenario {scenario_name} HRI CI: [{hri_ci['hri_ci_lower']:.4f}, "
            f"{hri_ci['hri_ci_upper']:.4f}]% ({hri_ci['hri_ci_basis']})"
        )

    summary_table = visualizer.get_summary_table()

    # Feasibility of a risk TARGET only applies when we optimized against it. Baseline mode
    # (shows the current book as-is) and fixed_cutoffs (a deliberately pre-committed policy) are
    # not target-optimizations, so never flag them "infeasible".
    if "Feasible" in summary_table.columns and (settings.baseline_mode or settings.fixed_cutoffs):
        summary_table["Feasible"] = True

    # Loan-level audit totals are canonical for production (€): reconcile summary before save
    data_main_period = filter_by_date(
        data_clean,
        "mis_date",
        settings.date_ini_book_obs,
        settings.date_fin_book_obs,
    )
    if settings.date_ini_book_obs_mr is not None and settings.date_fin_book_obs_mr is not None:
        data_mr_period = filter_by_date(
            data_clean,
            "mis_date",
            settings.date_ini_book_obs_mr,
            settings.date_fin_book_obs_mr,
        )
    else:
        data_mr_period = pd.DataFrame(columns=data_clean.columns)

    n_months_main = n_months_main_calc
    if settings.date_ini_book_obs_mr is not None and settings.date_fin_book_obs_mr is not None:
        date_ini_mr = settings.get_date("date_ini_book_obs_mr")
        date_fin_mr = settings.get_date("date_fin_book_obs_mr")
        n_months_mr = effective_months(date_ini_mr, date_fin_mr, settings.seasonal_index_in_use())
    else:
        n_months_mr = None

    audit_main = generate_audit_table(
        data=data_main_period,
        optimal_solution_df=opt_sol,
        variables=settings.variables,
        financing_rate=tasa_fin,
        inv_var1=inv_var1,
        n_months=n_months_main,
        mask=selected_mask,
        grid=grid,
        per_bin_tasa_fin=per_bin_tasa_fin,
    )
    if len(data_mr_period) > 0:
        audit_mr = generate_audit_table(
            data=data_mr_period,
            optimal_solution_df=opt_sol,
            variables=settings.variables,
            financing_rate=tasa_fin,
            inv_var1=inv_var1,
            n_months=n_months_mr,
            mask=selected_mask,
            grid=grid,
            per_bin_tasa_fin=per_bin_tasa_fin,
        )
    else:
        audit_mr = pd.DataFrame()

    # Save audit tables BEFORE MR processing: process_mr_period re-saves the MR
    # audit on the (possibly re-optimized) MR mask, so it must be the final write
    # to audit_*_mr.csv. Saving here (main-mask) and again afterwards would clobber
    # the re-optimized MR audit and desync it from the MR grid/summary.
    try:
        save_audit_tables(
            data_main=data_main_period,
            data_mr=data_mr_period,
            optimal_solution_df=opt_sol,
            variables=settings.variables,
            scenario_name=scenario_name,
            output_dir=str(output.data_dir),
            inv_var1=inv_var1,
            financing_rate=tasa_fin,
            n_months_main=n_months_main,
            n_months_mr=n_months_mr,
            mask=selected_mask,
            grid=grid,
            audit_main=audit_main,
            audit_mr=audit_mr if len(audit_mr) else None,
            per_bin_tasa_fin=per_bin_tasa_fin,
        )
    except Exception as e:
        logger.error(f"[{segment}] Audit table generation failed for {scenario_name} (non-blocking): {e}")

    # In baseline mode the accept-all mask makes every rejected applicant look like
    # swap-in, producing misleading audit classifications.  Skip reconciliation so
    # the summary table keeps the correct Optimum = Actual / zero-swap values.
    grid_optimum_production = _optimum_production(summary_table)
    if not settings.baseline_mode:
        summary_table = reconcile_risk_production_summary_with_audit(summary_table, audit_main)
        validate_audit_against_summary(audit_main, summary_table)
    else:
        # Baseline skips the full reconcile (accept-all mask would corrupt swap/production),
        # but the swap-invariant System Rejection Rate would otherwise stay N/A and blank the
        # consolidated aggregate + TOTAL — set it from the audit here.
        summary_table = set_baseline_system_rejection_rate(summary_table, audit_main)

    # Add CI columns to summary table (only for Optimum selected row; others stay NaN).
    # risk_ci_* is on the blended booked+RI basis (matching the headline) when the
    # repesca context was available; risk_ci_basis records which basis was used and
    # risk_booked_ci_* always carries the booked-only realized CI (audit #28).
    summary_table["production_ci_lower"] = np.nan
    summary_table["production_ci_upper"] = np.nan
    summary_table["production_ci_basis"] = None
    summary_table["risk_ci_lower"] = np.nan
    summary_table["risk_ci_upper"] = np.nan
    summary_table["risk_ci_basis"] = None
    summary_table["risk_booked_ci_lower"] = np.nan
    summary_table["risk_booked_ci_upper"] = np.nan

    if ci_data:
        # The bootstrap is on the grid basis; the production point above was just reconciled to
        # the audit. Move the interval with it so it brackets the number it decorates — once,
        # for every consumer of ci_data (this table AND the cutoff summary written below).
        prod_lower, prod_upper, prod_basis = recenter_production_ci(
            ci_data.get("production_ci_lower", 0.0),
            ci_data.get("production_ci_upper", 0.0),
            grid_optimum_production,
            _optimum_production(summary_table),
        )
        ci_data = {**ci_data, "production_ci_lower": prod_lower, "production_ci_upper": prod_upper}
        mask_opt = summary_table["Metric"] == "Optimum selected"
        if mask_opt.any():
            summary_table.loc[mask_opt, "production_ci_lower"] = prod_lower
            summary_table.loc[mask_opt, "production_ci_upper"] = prod_upper
            summary_table.loc[mask_opt, "production_ci_basis"] = prod_basis
            summary_table.loc[mask_opt, "risk_ci_lower"] = ci_data.get("risk_ci_lower", 0.0)
            summary_table.loc[mask_opt, "risk_ci_upper"] = ci_data.get("risk_ci_upper", 0.0)
            summary_table.loc[mask_opt, "risk_ci_basis"] = ci_data.get("risk_ci_basis", "booked_realized")
            summary_table.loc[mask_opt, "risk_booked_ci_lower"] = ci_data.get("risk_booked_ci_lower", np.nan)
            summary_table.loc[mask_opt, "risk_booked_ci_upper"] = ci_data.get("risk_booked_ci_upper", np.nan)

    # HRI interval: columns exist only when the run carries HRI (b2-only tables keep their layout).
    if hri_ci:
        mask_opt = summary_table["Metric"] == "Optimum selected"
        summary_table["hri_ci_lower"] = np.nan
        summary_table["hri_ci_upper"] = np.nan
        summary_table["hri_ci_basis"] = None
        for column, value in hri_ci.items():
            summary_table.loc[mask_opt, column] = value

    # Selection-aware uncertainty columns (audit #28 Phase B; NaN off the MILP path)
    summary_table["risk_ci_sel_lower"] = np.nan
    summary_table["risk_ci_sel_upper"] = np.nan
    summary_table["selection_optimism_pp"] = np.nan
    summary_table["selection_reselect_pct"] = np.nan
    # risk_ci_sel_* are in the SELECTED indicator's units (HRI % for an HRI-optimised run) — unlike
    # risk_ci_*, which always decorates the b2 column. Outside b2 a column says which; a b2 table
    # keeps its layout.
    if settings.risk_indicator != "b2_ever_h6":
        summary_table["selection_ci_indicator"] = None
    if sel_boot is not None:
        mask_opt = summary_table["Metric"] == "Optimum selected"
        if mask_opt.any():
            if "selection_ci_indicator" in summary_table.columns:
                summary_table.loc[mask_opt, "selection_ci_indicator"] = sel_indicator.key
            summary_table.loc[mask_opt, "risk_ci_sel_lower"] = sel_boot.risk_ci_sel_lower
            summary_table.loc[mask_opt, "risk_ci_sel_upper"] = sel_boot.risk_ci_sel_upper
            summary_table.loc[mask_opt, "selection_optimism_pp"] = sel_boot.selection_optimism_pp
            summary_table.loc[mask_opt, "selection_reselect_pct"] = sel_boot.reselect_pct

    summary_table["selection_basis_requested"] = None
    summary_table["selection_basis_applied"] = None
    summary_table["ci_upper_feasible"] = None
    mask_opt = summary_table["Metric"] == "Optimum selected"
    if mask_opt.any():
        summary_table.loc[mask_opt, "selection_basis_requested"] = settings.selection_risk_basis
        summary_table.loc[mask_opt, "selection_basis_applied"] = selection_basis_applied
        summary_table.loc[mask_opt, "ci_upper_feasible"] = ci_upper_feasible

    # Add swap-in risk adjustment diagnostics to summary table (Swap-in row only)
    for diag_col, diag_label in [
        ("ri_multiplier_rep", "ri_multiplier"),
        ("stress_factor_rep", "stress_factor"),
    ]:
        summary_table[f"{diag_label}_min"] = None
        summary_table[f"{diag_label}_avg"] = None
        summary_table[f"{diag_label}_max"] = None
        if diag_col in data_summary_desagregado.columns:
            vals = data_summary_desagregado[diag_col].dropna()
            if not vals.empty:
                mask_swapin = summary_table["Metric"] == "Swap-in"
                if mask_swapin.any():
                    summary_table.loc[mask_swapin, f"{diag_label}_min"] = vals.min()
                    summary_table.loc[mask_swapin, f"{diag_label}_avg"] = vals.mean()
                    summary_table.loc[mask_swapin, f"{diag_label}_max"] = vals.max()

    # Save outputs
    visualizer.save_html(output.risk_production_visualizer_html(suffix))
    summary_table.to_csv(output.risk_production_summary_csv(suffix), index=False)
    data_summary_desagregado.to_csv(output.data_summary_desagregado_csv(suffix), index=False)
    opt_sol.to_csv(output.optimal_solution_csv(suffix), index=False)
    # Export full efficient frontier for global optimization
    data_summary.to_csv(output.efficient_frontier_csv(suffix), index=False)
    logger.debug(f"[{segment}] Scenario {scenario_name} outputs saved with suffix '{suffix}'")

    # Extract risk and production values from summary table for cutoff summary
    optimum_row = summary_table[summary_table["Metric"] == "Optimum selected"]
    risk_pct = optimum_row["Risk (%)"].values[0] if not optimum_row.empty else None
    production = optimum_row["Production (€)"].values[0] if not optimum_row.empty else None

    # Calculate confidence intervals (Already done above)
    # cut_map logic removed as it's duped

    # Generate cutoff summary for this scenario
    cutoff_summary = generate_cutoff_summary(
        optimal_solution_df=opt_sol,
        variables=settings.variables,
        segment_name=segment,
        scenario_name=scenario_name,
        risk_value=risk_pct,
        production_value=production,
        ci_data=ci_data,
        # Pass mask/grid for ANY N (not just N>2): the cell-level summary they
        # produce carries the `accepted` column the consolidated Excel/HTML
        # acceptance grids require — 2-var runs lost those grids otherwise.
        mask=selected_mask,
        grid=grid,
    )

    # Generate acceptance grid visualization for N>2
    if is_nd and selected_mask is not None and grid is not None:
        try:
            from src.report.plots import plot_acceptance_grid_nd

            plot_acceptance_grid_nd(
                mask=selected_mask,
                grid=grid,
                output_path=output.acceptance_grid_html(suffix),
                multiplier=settings.multiplier,
                inv_vars=settings.inv_vars,
            )
        except Exception as e:
            logger.warning(f"[{segment}] Acceptance grid plot failed (non-blocking): {e}")

    # Save accepted cell coordinates for sequential cutoff ordering
    if scenario_name == "base" and grid is not None and selected_mask is not None:
        accepted_coords = []
        for coord, idx in grid.cell_index.items():
            if selected_mask[idx] == 1:
                accepted_coords.append({var: float(val) for var, val in zip(settings.variables, coord)})
        if accepted_coords:
            pd.DataFrame(accepted_coords).to_csv(output.accepted_cells_csv(suffix), index=False)
            logger.debug(f"[{segment}] Saved {len(accepted_coords)} accepted cells for cutoff ordering")

    if scenario_name == "base":
        # Also save as default filenames for backward compatibility
        visualizer.save_html(output.risk_production_visualizer_html())
        summary_table.to_csv(output.risk_production_summary_csv(), index=False)
        opt_sol.to_csv(output.optimal_solution_csv(), index=False)
        data_summary_desagregado.to_csv(output.data_summary_desagregado_csv(), index=False)
        logger.debug(f"[{segment}] Base scenario outputs also saved to default filenames")

    # Scenario MR Processing — run ONCE. The base scenario needs its MR artifacts under both the
    # scenario suffix ("_base") and the default "" names; running process_mr_period a second time
    # (the old "default filenames" call) recomputed the whole MR pipeline, including a time-limited
    # re-optimization MILP whose incumbent can differ between wall-clock-timed runs, so the two
    # artifact sets could silently diverge. Run once, then mirror the files (below).
    process_mr_period(
        data_clean=data_clean,
        data_booked=data_booked,
        settings=settings,
        risk_inference=risk_inference,
        reg_todu_amt_pile=reg_todu_amt_pile,
        stress_factor=stress_factor,
        tasa_fin=tasa_fin,
        annual_coef=annual_coef_mr,
        optimal_solution_df=opt_sol,
        file_suffix=suffix,
        output=output,
        mask=selected_mask,
        grid=grid,
        per_bin_stress=per_bin_stress,
        per_bin_tasa_fin=per_bin_tasa_fin,
        audit_mr_df=audit_mr if len(audit_mr) else None,
        fixed_cells=fixed_cells,
    )
    if scenario_name == "base":
        # Mirror the "_base" MR artifacts to the default ("") names so both are byte-identical
        # (replaces the second process_mr_period run; audit_base_mr.csv is single-named already).
        _mirror_mr_artifacts(output, src_suffix=suffix, dst_suffix="")

    elapsed = time.perf_counter() - t0
    logger.info(
        f"[{segment}] Scenario {scenario_name} done | risk={current_risk} | "
        f"main={n_months_main}mo MR={n_months_mr}mo | {elapsed:.1f}s"
    )

    return cutoff_summary


def build_scenario_list(settings: PreprocessingSettings, use_fixed_cutoffs: bool) -> list[tuple[float, str]]:
    """Build the list of (risk_threshold, name) scenarios to run.

    Thresholds (and risk_step) are expressed in the SELECTED indicator's units:
    b2-% by default, HRI-% when risk_indicator='hri_h6' (then base = optimum_hri).
    --resimulate targets are interpreted on the same basis.
    """
    base_optimum_risk = settings.selected_target
    scenario_step = settings.risk_step
    segment = settings.segment_filter

    if settings.baseline_mode or settings.base_scenario_only:
        scenarios = [(base_optimum_risk, "base")]
        reason = "baseline mode" if settings.baseline_mode else "base_scenario_only"
        logger.debug(f"[{segment}] {reason}: running base scenario only")
        return scenarios

    if use_fixed_cutoffs:
        fixed_cutoffs = settings.fixed_cutoffs or {}
        run_all_scenarios = fixed_cutoffs.get("run_all_scenarios", False)
        if run_all_scenarios:
            scenarios = [
                (base_optimum_risk - scenario_step, "pessimistic"),
                (base_optimum_risk, "base"),
                (base_optimum_risk + scenario_step, "optimistic"),
            ]
            logger.debug(f"[{segment}] Fixed cutoffs: running all scenarios")
        else:
            scenarios = [(base_optimum_risk, "base")]
            logger.debug(f"[{segment}] Fixed cutoffs: running base scenario only")
    else:
        scenarios = [
            (base_optimum_risk - scenario_step, "pessimistic"),
            (base_optimum_risk, "base"),
            (base_optimum_risk + scenario_step, "optimistic"),
        ]

    return scenarios


def compute_mr_annual_coef(settings: PreprocessingSettings) -> float:
    """Compute the annual coefficient for the MR period.

    Returns 1.0 if MR dates are not configured.
    """
    if settings.date_ini_book_obs_mr is None or settings.date_fin_book_obs_mr is None:
        logger.warning("MR dates not configured — using annual_coef_mr=1.0")
        return 1.0
    date_ini_mr = settings.get_date("date_ini_book_obs_mr")
    date_fin_mr = settings.get_date("date_fin_book_obs_mr")
    annual_coef_mr = calculate_annual_coef(
        date_ini_book_obs=date_ini_mr, date_fin_book_obs=date_fin_mr, seasonal_index=settings.seasonal_index_in_use()
    )
    logger.debug(f"MR annual_coef={annual_coef_mr:.2f} ({date_ini_mr.date()} to {date_fin_mr.date()})")
    return annual_coef_mr


def save_cutoff_summaries(
    cutoff_summaries: list[pd.DataFrame],
    settings: PreprocessingSettings,
    output: OutputPaths | None = None,
) -> None:
    """Consolidate and save cutoff summaries across scenarios."""
    if output is None:
        output = OutputPaths()

    segment = settings.segment_filter

    consolidated_cutoffs = consolidate_cutoff_summaries(
        summaries=cutoff_summaries, output_path=output.cutoff_summary_by_segment_csv
    )

    if not consolidated_cutoffs.empty:
        # Branch on FORMAT, not variable count: with mask/grid available the
        # summaries are cell-level (any N) and carry the `accepted` column the
        # consolidated Excel/HTML acceptance grids require — write them as-is.
        # The classic wide pivot remains the fallback for mask-less paths.
        if "accepted" in consolidated_cutoffs.columns:
            consolidated_cutoffs.to_csv(output.cutoff_summary_wide_csv, index=False)
            logger.debug(f"[{segment}] Cell-level cutoff summaries saved to {output.cutoff_summary_wide_csv}")
            accepted_count = consolidated_cutoffs["accepted"].sum()
            total_cells = len(consolidated_cutoffs)
            logger.debug(f"[{segment}] Cell-level cutoff summary: {int(accepted_count)}/{total_cells} cells accepted")
        elif len(settings.variables) == 2:
            wide_cutoffs = format_cutoff_summary_table(
                cutoff_summary=consolidated_cutoffs,
                variables=settings.variables,
            )
            wide_cutoffs.to_csv(output.cutoff_summary_wide_csv, index=False)
            logger.debug(f"[{segment}] Cutoff summaries saved to {output.cutoff_summary_by_segment_csv}")
            logger.debug(f"[{segment}] Cutoff summary:\n{wide_cutoffs.to_string()}")
        else:
            # N>2 without an accepted column (no mask available): keep raw
            consolidated_cutoffs.to_csv(output.cutoff_summary_wide_csv, index=False)
            logger.debug(f"[{segment}] Cutoff summaries saved to {output.cutoff_summary_wide_csv}")
