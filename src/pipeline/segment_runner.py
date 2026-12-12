"""Single-segment pipeline: config -> data -> preprocessing -> inference -> optimization -> scenarios -> reports.

Called by ``main.py`` (CLI) and ``src.pipeline.batch`` (one call per segment). Also hosts resimulation
(re-run scenarios at new risk targets on a completed run, no retraining).
"""

import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from loguru import logger
from pydantic import ValidationError

from src.core.config import OutputPaths
from src.core.console import full_console
from src.core.constants import Columns, StatusName
from src.core.utils import calculate_annual_coef, seasonal_index
from src.data.data_manager import DataValidationError, load_and_prepare_data
from src.data.stress import NEUTRAL_STRESS_FACTOR
from src.governance.lineage import build_lineage, log_run_banner, write_lineage
from src.pipeline.config_loader import load_and_validate_config
from src.pipeline.inference import run_inference_phase
from src.pipeline.optimization import (
    build_scenario_list,
    compute_mr_annual_coef,
    run_optimization_phase,
    run_ri_optimizer_phase,
    run_scenario_analysis,
    save_cutoff_summaries,
)
from src.pipeline.preprocessing import run_preprocessing_phase


class PipelineExecutionError(RuntimeError):
    """Base exception for pipeline execution failures."""


class ConfigLoadError(PipelineExecutionError):
    """Raised when config load/validation fails."""


class DataLoadError(PipelineExecutionError):
    """Raised when data load/validation fails."""


class DataQualityHaltError(PipelineExecutionError):
    """Raised when the fail-closed data-quality gate halts the run."""


class InferencePhaseError(PipelineExecutionError):
    """Raised when inference phase fails."""


class ResimulationError(PipelineExecutionError):
    """Raised when resimulation cannot run (missing artifacts / model)."""


def _config_hash(settings) -> str:
    """Compute a short hash of key config fields for staleness detection.

    Includes the resolved per-variable bin_edges (#40): a bin-edge change alone (same variables /
    multiplier / data_path) redefines every grid cell, so the old 3-field hash missed it and a
    resimulation would reuse a Pareto frontier built on a different grid.
    """
    edges = ""
    if getattr(settings, "bins", None):
        edges = ";".join(f"{v}={list(settings.bins[v].bin_edges)}" for v in sorted(settings.bins))
    key_fields = f"{settings.variables}|{settings.multiplier}|{settings.data_path}|{edges}"
    return hashlib.md5(key_fields.encode()).hexdigest()[:12]


#: Settings a resimulation may legitimately change: the risk targets it re-selects at, logging, and the
#: DQ escape hatch (it only relaxes the fail-closed gate; resimulation runs no DQ). Every other field —
#: including CLI overrides such as --baseline — shapes the population, risk surface or frontier reloaded.
_RESIM_ALLOWED_CHANGES = frozenset(
    {
        "optimum_risk",
        "optimum_hri",
        "risk_step",
        "log_level",
        "base_scenario_only",
        "dq_allow_warnings",
        "dq_min_booked_ratio",
    }
)


def _config_snapshot(settings) -> dict:
    """Canonical JSON-safe view of the validated config, minus the fields resimulation may change."""
    dumped = settings.model_dump(exclude=set(_RESIM_ALLOWED_CHANGES))
    return json.loads(json.dumps(dumped, sort_keys=True, default=str))


def _config_fingerprint(snapshot: dict) -> str:
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[:16]


def _unexplained_config_changes(saved: dict, current: dict, settings) -> list[str]:
    """Config keys that differ between the saved full run and now, minus settings ADDED since.

    A field that did not exist when the run was saved and now sits at its default changes
    nothing — new settings are default-neutral by convention — yet it alters the fingerprint,
    which would make every earlier run un-resimulable the day a setting is introduced. Such keys
    are not counted. A new field set away from its default, a removed field, or any changed value
    still is.
    """
    fields = type(settings).model_fields
    changed = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) == current.get(key):
            continue
        if key not in saved and key in fields:
            default = json.loads(json.dumps(fields[key].get_default(call_default_factory=True), default=str))
            if current[key] == default:
                continue
        changed.append(key)
    return changed


def _with_seasonal_index(settings, data: pd.DataFrame, segment: str):
    """Settings carrying the month-of-year index for seasonal annualisation.

    Estimated on the BOOKED volume of the whole loaded dataset (every segment: one index for
    the portfolio — per-segment profiles are noise on small segments), unless the config pins
    one. Off, pinned or not estimable (no complete calendar year) leaves the settings as they
    are; the last case warns and the run is annualised by cohort count.
    """
    if not settings.annualization_seasonal_adjust or settings.annualization_seasonal_index is not None:
        return settings
    needed = (Columns.MIS_DATE, Columns.STATUS_NAME, Columns.OA_AMT)
    index = None
    if all(col in data.columns for col in needed):
        booked = data[data[Columns.STATUS_NAME] == StatusName.BOOKED.value]
        index = seasonal_index(booked[Columns.MIS_DATE], booked[Columns.OA_AMT])
    if index is None:
        logger.warning(
            f"[{segment}] annualization_seasonal_adjust is on but no complete calendar year of booked "
            "volume is available: production is annualised by month count."
        )
        return settings
    logger.info(
        f"[{segment}] Seasonal annualisation index (booked volume, whole portfolio): "
        + ", ".join(f"{month}={value:.2f}" for month, value in sorted(index.items()))
    )
    return settings.model_copy(update={"annualization_seasonal_index": index})


def _restore_directions(settings, meta: dict, segment: str) -> None:
    """Give a resimulation the variable directions the full run worked with (in place).

    Preprocessing sets ``settings.directions`` / ``settings.inv_vars`` — from the config or inferred
    from the data — and a resimulation does not run it, so both stayed empty: the MR reject
    inference, the audit and the acceptance grids then read every variable as rising risk. Runs
    saved before 2026-12-12 carry no directions; the config's explicit ones are used and a
    variable without one is reported.
    """
    if "inv_vars" in meta:
        settings.directions.update(meta.get("directions", {}))
        settings.inv_vars[:] = meta["inv_vars"]
        return
    undeclared = [v for v in settings.variables if v not in settings.directions]
    settings.inv_vars[:] = [v for v in settings.variables if settings.directions.get(v) == -1]
    if undeclared:
        logger.warning(
            f"[{segment}] This run was saved without its variable directions and the config declares none for "
            f"{undeclared}: they are read as rising risk in the resimulation. Re-run the full pipeline to fix."
        )


def _save_resimulation_artifacts(
    output: OutputPaths,
    data_clean: pd.DataFrame,
    data_booked: pd.DataFrame,
    stress_factor: float,
    tasa_fin: float,
    annual_coef: float,
    settings,
    per_bin_stress: pd.DataFrame | None = None,
    per_bin_tasa_fin: pd.DataFrame | None = None,
    config_snapshot: dict | None = None,
) -> None:
    """Save artifacts needed for resimulation mode.

    ``config_snapshot`` is the effective validated config (CLI overrides applied, optional-column stripping
    not yet), so a resimulation reloading the same config file reproduces its fingerprint unless the full
    run used an override (e.g. --baseline) — which resimulation then refuses.
    """
    data_clean.to_parquet(output.data_clean_parquet, index=False)
    data_booked.to_parquet(output.data_booked_parquet, index=False)
    meta = {
        "stress_factor": stress_factor,
        "tasa_fin": tasa_fin,
        "annual_coef": annual_coef,
        "config_hash": _config_hash(settings),
        # Set by preprocessing (explicit or inferred from the data), which a resimulation skips.
        "directions": dict(settings.directions),
        "inv_vars": list(settings.inv_vars),
    }
    if settings.seasonal_index_in_use() is not None:
        meta["seasonal_index"] = {str(month): value for month, value in settings.seasonal_index_in_use().items()}
    if config_snapshot is not None:
        meta["config_fingerprint"] = _config_fingerprint(config_snapshot)
        meta["config_snapshot"] = config_snapshot
    Path(output.resimulation_meta_json).write_text(json.dumps(meta, indent=2))
    if per_bin_stress is not None and not per_bin_stress.empty:
        per_bin_stress.to_csv(output.per_bin_stress_csv, index=False)
    if per_bin_tasa_fin is not None and not per_bin_tasa_fin.empty:
        per_bin_tasa_fin.to_csv(output.per_bin_tasa_fin_csv, index=False)
    logger.debug(f"Resimulation artifacts saved to {output.data_dir}")


def _build_resimulation_scenarios(risk_values: list[float]) -> list[tuple[float, str]]:
    """Build scenario list from user-provided risk values."""
    risk_values = sorted(risk_values)
    if len(risk_values) == 1:
        return [(risk_values[0], "base")]
    if len(risk_values) == 3:
        return [
            (risk_values[0], "pessimistic"),
            (risk_values[1], "base"),
            (risk_values[2], "optimistic"),
        ]
    return [(r, f"target_{r:.2f}") for r in risk_values]


def _scenario_artifacts(output: OutputPaths, name: str) -> list[str]:
    """Every per-scenario artifact path for scenario ``name`` (main + MR + audit).

    Used to purge a stale scenario so a run that produces a different set of
    scenarios than the previous one cannot leave orphaned files behind for
    scenario auto-detection or the consolidated report to pick up (#48).
    """
    suffix = f"_{name}"
    data_dir = Path(output.data_dir)
    return [
        output.risk_production_summary_csv(suffix),
        output.data_summary_desagregado_csv(suffix),
        output.optimal_solution_csv(suffix),
        output.efficient_frontier_csv(suffix),
        output.risk_production_visualizer_html(suffix),
        output.acceptance_grid_html(suffix),
        output.accepted_cells_csv(suffix),
        output.sensitivity_analysis_csv(suffix),
        output.cell_marginal_impact_csv(suffix),
        output.ri_optimizer_csv(suffix),
        output.stability_report_html(suffix),
        output.stability_psi_csv(suffix),
        output.drift_alerts_json(suffix),
        # MR variants
        output.mr_summary_csv(suffix),
        output.mr_b2_visualization_html(suffix),
        output.mr_cutoff_drift_html(suffix),
        output.mr_cutoff_summary_wide_csv(suffix),
        output.mr_optimal_solution_csv(suffix),
        output.mr_risk_production_summary_csv(suffix),
        output.mr_risk_comparison_csv(suffix),
        # audit tables (written directly by src/audit.py — no OutputPaths helper)
        str(data_dir / f"audit_{name}.csv"),
        str(data_dir / f"audit_{name}_mr.csv"),
    ]


def _discover_scenario_names(output: OutputPaths) -> set[str]:
    """Scenario names present on disk, from ``risk_production_summary_table_*.csv`` markers.

    Mirrors the scenario auto-detection in ``src.pipeline.reporting._detect_scenarios``
    (skips the ``_mr`` variants) so cleanup and the report agree on what a scenario is.
    """
    data_dir = Path(output.data_dir)
    if not data_dir.exists():
        return set()
    prefix = "risk_production_summary_table_"
    names: set[str] = set()
    for f in data_dir.glob(f"{prefix}*.csv"):
        if "_mr_" in f.name or f.name.endswith("_mr.csv"):
            continue  # MR variant, not a distinct scenario marker
        name = f.stem[len(prefix) :]
        if name:
            names.add(name)
    return names


def cleanup_stale_scenarios(
    output: OutputPaths,
    active_names,
    segment: str = "",
    protect=frozenset(),
) -> list[str]:
    """Remove artifacts for scenarios present on disk but not being (re)generated.

    A run — full or resimulation — that produces a different set of scenarios
    than a previous run would otherwise leave the old scenario files behind,
    and scenario auto-detection / the consolidated report would present a mixed
    family (a fresh base target next to a stale pessimistic/optimistic, or an
    orphaned ``target_X.XX`` from a prior resimulation). ``protect`` names are
    never removed — resimulation protects ``"base"`` because the base
    desagregado grid is its optimization input, not just a report output (#48).

    Returns the list of scenario names purged.
    """
    active = {str(n) for n in active_names} | {str(n) for n in protect}
    stale = sorted(_discover_scenario_names(output) - active)
    for name in stale:
        for path in _scenario_artifacts(output, name):
            p = Path(path)
            if p.exists():
                p.unlink()
                logger.debug(f"[{segment}] Removed stale scenario artifact: {p.name}")
    if stale:
        logger.info(f"[{segment}] Purged stale scenario(s) not regenerated by this run: {', '.join(stale)}")
    return stale


def _resolve_resimulation_model_path(output: OutputPaths, config_path: str, segment: str = "") -> str | None:
    """Find the model directory to reuse for resimulation.

    Order: the segment's OWN model dir, else THIS segment's modelling supersegment
    (`output/_supersegment_<ms>/models/`, resolved from the segment config — #40),
    else, as a loud last resort, any `_supersegment_*` model. The last resort was
    the only prior behaviour, and a bare lexicographic glob over ALL supersegments
    picks the wrong model the moment a second modelling supersegment exists.
    Returns the model-dir path, or ``None`` when nothing is found.
    """
    import tomllib

    from src.core.utils import resolve_modelling_supersegment

    output_root = output.base_dir.parent
    model_dirs = sorted(Path(output.models_dir).glob("model_*"), reverse=True)
    if model_dirs:
        return str(model_dirs[0])

    try:
        raw = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
        seg_cfg = raw.get("preprocessing", raw)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        seg_cfg = {}
    modelling_ss = resolve_modelling_supersegment(seg_cfg)

    if modelling_ss:
        ss_dirs = sorted((output_root / f"_supersegment_{modelling_ss}" / "models").glob("model_*"), reverse=True)
        if seg_cfg.get("risk_indicator") == "hri_h6":
            # A later batch of b2-only members may have retrained the supersegment without the
            # HRI pair: take the newest model that carries it (none → the newest, refused loudly).
            from src.model.persistence import has_hri_pair

            ss_dirs = [d for d in ss_dirs if has_hri_pair(d)] or ss_dirs
        if ss_dirs:
            logger.info(f"[{segment}] Resimulation: using modelling supersegment '{modelling_ss}' model.")
            return str(ss_dirs[0])

    fallback = sorted(output_root.glob("_supersegment_*/models/model_*"), reverse=True)
    if fallback:
        logger.warning(
            f"[{segment}] Resimulation: no model for modelling_supersegment '{modelling_ss or '(none)'}'; "
            f"falling back to {fallback[0]} — verify it is the intended model."
        )
        return str(fallback[0])
    return None


def run_resimulation(
    config_path: str,
    resimulate_risk: list[float],
    output: OutputPaths | None = None,
) -> None:
    """Re-run scenario analysis with different risk targets using saved artifacts.

    Skips data loading, preprocessing, training, and optimization — loads all
    required artifacts from a previous full run.
    """
    t0 = time.perf_counter()

    if output is None:
        # Infer output directory from config path: if it's config_segment.toml
        # inside an output dir, use that dir as base.
        config_dir = Path(config_path).resolve().parent
        if (config_dir / "data").exists() and (config_dir / "models").exists():
            output = OutputPaths(base_dir=config_dir)
        else:
            output = OutputPaths()

    # 1. Load config
    settings, date_ini, date_fin, annual_coef = load_and_validate_config(config_path)
    segment = settings.segment_filter

    # 2. Validate required artifacts
    required_files = {
        "data_clean.parquet": output.data_clean_parquet,
        "data_booked.parquet": output.data_booked_parquet,
        "resimulation_meta.json": output.resimulation_meta_json,
        "pareto_optimal_solutions.csv": output.pareto_solutions_csv,
        "data_summary_desagregado_base.csv": output.data_summary_desagregado_csv("_base"),
    }
    missing = [name for name, path in required_files.items() if not Path(path).exists()]
    if missing:
        # #48: raise (do not return) so callers — run_batch's per-segment
        # try/except and the CLI exit code — see the failure instead of the run
        # silently consolidating the previous run's artifacts as "resimulated".
        raise ResimulationError(
            f"[{segment}] Resimulation requires a previous full run. Missing: {', '.join(missing)}. "
            "Run the full pipeline first."
        )

    # 3. Load saved scalars
    meta = json.loads(Path(output.resimulation_meta_json).read_text())
    # Artifacts saved before the stress floor (audit 2026-11-27 A20) can hold a factor below
    # neutral — 0 included; a resimulation must not re-apply it.
    stress_factor = meta["stress_factor"]
    if stress_factor < NEUTRAL_STRESS_FACTOR:
        logger.warning(
            f"[{segment}] Saved stress factor {stress_factor:.4f} is below neutral (run predates the stress "
            f"floor); using {NEUTRAL_STRESS_FACTOR}. Re-run the full pipeline to refresh the frontier."
        )
        stress_factor = NEUTRAL_STRESS_FACTOR
    tasa_fin = meta["tasa_fin"]
    annual_coef = meta.get("annual_coef", annual_coef)

    # Staleness check (audit 2026-10-31 F5): the saved frontier, cell summaries and populations were
    # built under the full-run config, so any change beyond the risk targets is refused.
    if "config_fingerprint" in meta:
        current = _config_snapshot(settings)
        if _config_fingerprint(current) != meta["config_fingerprint"]:
            saved = meta.get("config_snapshot")
            changed = _unexplained_config_changes(saved, current, settings) if saved else ["unknown fields"]
            if changed:
                raise ResimulationError(
                    f"[{segment}] Config changed since the last full run ({', '.join(changed)}). "
                    "Resimulation only re-selects risk targets on the saved frontier; run the full pipeline "
                    "to apply other changes."
                )
            logger.info(
                f"[{segment}] Config fingerprint differs from the saved run only by settings added since, "
                "all at their defaults; resimulation proceeds."
            )
    elif meta.get("config_hash") and meta["config_hash"] != _config_hash(settings):
        raise ResimulationError(
            f"[{segment}] Config changed since the last full run (variables / multiplier / data_path / bin edges). "
            "Run the full pipeline to regenerate artifacts."
        )
    else:
        logger.warning(
            f"[{segment}] This run predates the full config fingerprint: only variables, multiplier, data_path and "
            "bin edges could be verified. Re-run the full pipeline to enable the complete check."
        )

    if settings.annualization_seasonal_adjust and settings.annualization_seasonal_index is None:
        # The index was estimated on the full run's data; a resimulation must reuse it. Restored AFTER the
        # staleness check: the fingerprint is taken before the index exists, in both runs.
        saved_index = meta.get("seasonal_index")
        if saved_index:
            settings = settings.model_copy(
                update={"annualization_seasonal_index": {int(month): float(v) for month, v in saved_index.items()}}
            )

    _restore_directions(settings, meta, segment)

    # 4. Load data artifacts
    logger.info(f"[{segment}] Resimulation: loading artifacts...")
    data_clean = pd.read_parquet(output.data_clean_parquet)
    data_booked = pd.read_parquet(output.data_booked_parquet)
    data_summary = pd.read_csv(output.pareto_solutions_csv)
    data_summary_desagregado = pd.read_csv(output.data_summary_desagregado_csv("_base"))

    per_bin_stress = None
    if Path(output.per_bin_stress_csv).exists():
        per_bin_stress = pd.read_csv(output.per_bin_stress_csv)
        below_neutral = per_bin_stress["stress_factor"] < NEUTRAL_STRESS_FACTOR
        if below_neutral.any():
            logger.warning(
                f"[{segment}] {int(below_neutral.sum())} saved per-bin stress factor(s) below neutral (run "
                f"predates the stress floor); raised to {NEUTRAL_STRESS_FACTOR}."
            )
            per_bin_stress["stress_factor"] = per_bin_stress["stress_factor"].clip(lower=NEUTRAL_STRESS_FACTOR)
    per_bin_tasa_fin = None
    if Path(output.per_bin_tasa_fin_csv).exists():
        per_bin_tasa_fin = pd.read_csv(output.per_bin_tasa_fin_csv)

    # 5. Reconstruct grid + masks
    from src.optimize.optimization_utils import CellGrid, decode_mask

    grid = CellGrid.from_summary(data_summary_desagregado, settings.variables)
    pareto_masks = []
    if "acceptance_mask" in data_summary.columns:
        for _, row in data_summary.iterrows():
            mask_str = row.get("acceptance_mask")
            if pd.notna(mask_str):
                pareto_masks.append(decode_mask(str(mask_str)))

    values_per_var = {var: sorted(data_summary_desagregado[var].unique()) for var in settings.variables}

    # 6. Load model (fast — just loads from disk).
    model_path = _resolve_resimulation_model_path(output, config_path, segment)
    if model_path is None:
        # #48: raise (do not return) — see the missing-artifacts branch above.
        raise ResimulationError(f"[{segment}] No model directory found in {output.models_dir} or supersegment dirs")
    risk_inference, reg_todu_amt_pile = run_inference_phase(data_clean, settings, model_path, output=output)

    # 7. Compute total_demand from data_clean
    from src.data.preprocess_improved import filter_by_date

    data_demand_period = filter_by_date(data_clean, "mis_date", settings.date_ini_book_obs, settings.date_fin_book_obs)
    if "status_name" in data_demand_period.columns and "oa_amt_h0" in data_demand_period.columns:
        total_demand = data_demand_period.loc[data_demand_period["status_name"] != "canceled", "oa_amt_h0"].sum()
    else:
        total_demand = data_demand_period["oa_amt_h0"].sum() if "oa_amt_h0" in data_demand_period.columns else 0.0

    # 8. Build scenarios and run
    scenarios = _build_resimulation_scenarios(resimulate_risk)

    # #48: purge scenarios from the previous run that this resimulation does not
    # regenerate (e.g. --resimulate 1.0 → only "base"; the old pessimistic/
    # optimistic would otherwise be consolidated as a mixed family). "base" is
    # protected: its desagregado grid is the optimization INPUT read above, so a
    # target_X.XX-only resimulation must not delete it.
    cleanup_stale_scenarios(output, {name for _, name in scenarios}, segment, protect={"base"})

    annual_coef_mr = compute_mr_annual_coef(settings)
    data_summary_sample_no_opt = pd.DataFrame(columns=["oa_amt_h0", "b2_ever_h6"])

    logger.info(
        f"[{segment}] Resimulation: {len(scenarios)} scenario(s) — "
        + ", ".join(f"{name}={risk:.2f}%" for risk, name in scenarios)
    )

    cutoff_summaries = []
    for scenario_risk, scenario_name in scenarios:
        summary = run_scenario_analysis(
            scenario_risk,
            scenario_name,
            data_summary=data_summary,
            data_summary_desagregado=data_summary_desagregado,
            data_summary_sample_no_opt=data_summary_sample_no_opt,
            data_clean=data_clean,
            data_booked=data_booked,
            settings=settings,
            risk_inference=risk_inference,
            reg_todu_amt_pile=reg_todu_amt_pile,
            stress_factor=stress_factor,
            tasa_fin=tasa_fin,
            annual_coef_mr=annual_coef_mr,
            values_per_var=values_per_var,
            grid=grid,
            pareto_masks=pareto_masks,
            output=output,
            total_demand=total_demand,
            per_bin_stress=per_bin_stress,
            per_bin_tasa_fin=per_bin_tasa_fin,
        )
        cutoff_summaries.append(summary)

    save_cutoff_summaries(cutoff_summaries, settings, output=output)

    # Generate HTML report
    try:
        from src.pipeline.reporting import generate_segment_report

        report_path = generate_segment_report(
            settings=settings, output=output, scenarios=[name for _, name in scenarios]
        )
        if report_path:
            logger.info(f"[{segment}] Report generated: {report_path}")
    except Exception as e:
        logger.warning(f"[{segment}] Report generation failed (non-blocking): {e}")

    elapsed = time.perf_counter() - t0
    logger.info(f"[{segment}] Resimulation complete | {len(scenarios)} scenarios | {elapsed:.1f}s total")


def run_pipeline(
    config_path: str = "config.toml",
    model_path: str | None = None,
    training_only: bool = False,
    baseline_mode: bool = False,
    base_scenario_only: bool = False,
    skip_dq_checks: bool = False,
    allow_dq_warnings: bool = False,
    preloaded_data: pd.DataFrame | None = None,
    output: OutputPaths | None = None,
    floor_cells_path: str | None = None,
    floor_cells_mode: str = "floor",
    resimulate_risk: list[float] | None = None,
    run_id: str | None = None,
    run_ts_iso: str | None = None,
    train_hri_pair: bool = False,
):
    """
    Run the full single-segment scoring pipeline end-to-end.

    Orchestrates the phases documented in ``CLAUDE.md``: config load,
    data loading, preprocessing, inference, optimization, scenario
    analysis, sensitivity, RI optimizer, trend analysis, and HTML report.

    Args:
        config_path: Path to the configuration TOML file (default: ``config.toml``).
        model_path: Optional path to a pre-trained model directory. When set,
            the inference phase skips training and loads this artefact; paths
            are subject to the ``safe_joblib_load`` trusted-root allowlist
            (see ``src/persistence.py`` and ``SCORING_TRUSTED_MODEL_ROOTS``).
        training_only: If True, run only the preprocessing + inference phases
            (skip optimization, scenario analysis, sensitivity, RI optimizer,
            and report generation).
        baseline_mode: If True, force ``settings.baseline_mode = True`` — show
            the current booked portfolio as-is with no cutoff optimization
            (Optimum = Actual, zero swap-in/swap-out). MR inference still runs.
            Only the base scenario is generated; sensitivity and RI optimizer
            are skipped. Equivalent to the ``--baseline`` CLI flag.
        base_scenario_only: If True, force ``settings.base_scenario_only =
            True`` — generate only the base scenario, skip pessimistic /
            optimistic scenarios. Config-only flag; no CLI equivalent.
        skip_dq_checks: If True, skip data quality checks.
        allow_dq_warnings: If True, force ``settings.dq_allow_warnings = True`` —
            proceed past soft DQ warnings (coverage gaps, outliers, small
            segments) instead of halting. DQ is fail-closed by default (M2);
            this is the analyst escape hatch. Equivalent to the
            ``--allow-dq-warnings`` CLI flag. The flag can only *relax* DQ; when
            absent the resolved ``dq_allow_warnings`` config value is used.
        preloaded_data: Optional pre-loaded and standardized DataFrame. When
            provided, bypasses the SAS read in the data-loading phase.
            ``run_batch.py`` uses this to share a loaded DataFrame across
            segments.
        output: ``OutputPaths`` instance controlling where all artifacts are
            written. Defaults to paths rooted at the current working
            directory.
        floor_cells_path: Path to a CSV of "floor cells" (bins that must be
            accepted regardless of optimization). Used for sequential cutoff
            ordering across segments — see ``cutoff_floor_segment`` /
            ``cutoff_ordering_mode`` in ``CLAUDE.md``.
        floor_cells_mode: ``"floor"`` (must-accept) or ``"ceiling"``
            (must-reject) interpretation of ``floor_cells_path``. Paired with
            the bottom-up vs top-down ordering chosen in batch mode.
        resimulate_risk: Optional list of risk targets (in %). When provided,
            the pipeline skips training and optimization, reloads cached
            optimization artefacts, and re-runs scenario analysis at the
            supplied targets. See the ``--resimulate`` CLI flag and the
            Resimulation section of ``CLAUDE.md``.

    Returns:
        On success: a result tuple from ``run_optimization_phase`` /
        ``run_scenario_analysis`` (full and ``training_only`` runs), or ``None``
        in ``resimulate_risk`` mode (no downstream result to return).
        On failure: ``False`` — a ``PipelineExecutionError`` (a data-quality
        halt included) is caught, logged, and converted to this sentinel so the
        CLI can exit non-zero (``None`` alone cannot distinguish resimulation
        success from failure).
    """
    if output is None:
        output = OutputPaths()
    output.ensure_dirs()

    t0_total = time.perf_counter()

    try:
        # Step 1: Load and validate configuration
        try:
            settings, date_ini, date_fin, annual_coef = load_and_validate_config(config_path)
        except ValidationError as e:
            raise ConfigLoadError(f"Configuration validation failed for '{config_path}'") from e
        except Exception as e:
            raise ConfigLoadError(f"Error loading configuration from '{config_path}'") from e

        segment = settings.segment_filter
        if baseline_mode:
            if settings.fixed_cutoffs:
                # The config validator rejects this pair; the CLI override is applied after
                # validation and used to win silently.
                raise ConfigLoadError(
                    f"[{segment}] --baseline cannot be combined with fixed_cutoffs: baseline shows the "
                    "current portfolio, fixed_cutoffs applies explicit cuts."
                )
            settings.baseline_mode = True
        if base_scenario_only:
            settings.base_scenario_only = True
        if allow_dq_warnings:
            # Analyst escape hatch (M2): relax the fail-closed DQ gate for this run.
            settings.dq_allow_warnings = True
        # Resimulation identity: the EFFECTIVE config (CLI overrides applied — a --baseline run must not
        # pass as an ordinary one; audit follow-up), taken before load_and_prepare_data strips optional
        # columns so a resimulation reloading the same config reproduces it.
        config_snapshot = _config_snapshot(settings)

        # Resimulation mode: skip phases 2-5, load artifacts, run scenarios only
        if resimulate_risk:
            # Let run_resimulation infer output dir from config path unless
            # an explicit output was provided by the caller (e.g., run_batch.py).
            import pathlib

            resim_output = output if output.base_dir != pathlib.Path(".") else None
            run_resimulation(config_path, resimulate_risk, output=resim_output)
            return None

        # Step 2: Load and prepare data
        try:
            data, settings = load_and_prepare_data(settings, preloaded_data)
        except (DataValidationError, FileNotFoundError) as e:
            raise DataLoadError(f"[{segment}] Data error") from e
        except Exception as e:
            raise DataLoadError(f"[{segment}] Unexpected data loading error") from e

        # Seasonal annualisation (default off): the index needs the data, so the main-period
        # coefficient from the config step is recomputed here.
        settings = _with_seasonal_index(settings, data, segment)
        if settings.seasonal_index_in_use() is not None:
            annual_coef = calculate_annual_coef(date_ini, date_fin, settings.seasonal_index_in_use())
            logger.info(f"[{segment}] Seasonally adjusted annual_coef={annual_coef:.4f}")

        # Capture per-run data lineage / provenance (M2). Best-effort: a lineage
        # failure must never abort the pipeline (it is a diagnostic, not decisioning).
        try:
            lineage = build_lineage(
                settings,
                config_path=config_path,
                n_rows=len(data),
                run_id=run_id,
                run_ts_iso=run_ts_iso,
            )
            log_run_banner(lineage)
            write_lineage(output, lineage)
        except Exception:
            logger.warning(f"[{segment}] Could not capture run lineage", exc_info=True)

        # Step 3: Preprocessing (DQ checks, binning, stress factor, transformation rate)
        prep = run_preprocessing_phase(data, settings, skip_dq_checks, output=output)
        if prep is None:
            # A DQ halt is a failure. Returning None here read as success to the CLI, because
            # None is also the resimulation-success value (exit code 0 on a halted run).
            raise DataQualityHaltError(f"[{segment}] Data quality gate halted the run")
        data_clean = prep.data_clean
        data_booked = prep.data_booked
        data_demand = prep.data_demand
        stress_factor = prep.stress_factor
        tasa_fin = prep.tasa_fin
        per_bin_stress = prep.per_bin_stress
        per_bin_tasa_fin = prep.per_bin_tasa_fin

        # Save resimulation artifacts (parquet + scalars) for future --resimulate runs
        try:
            _save_resimulation_artifacts(
                output,
                data_clean,
                data_booked,
                stress_factor,
                tasa_fin,
                annual_coef,
                settings,
                per_bin_stress,
                per_bin_tasa_fin,
                config_snapshot=config_snapshot,
            )
        except Exception as e:
            logger.warning(f"[{segment}] Failed to save resimulation artifacts (non-blocking): {e}")

        # Step 4: Risk inference (model training or loading)
        try:
            # Training is the phase to follow on the console, also in a quiet batch; loading a model is not.
            with full_console() if model_path is None else nullcontext():
                risk_inference, reg_todu_amt_pile = run_inference_phase(
                    data_clean, settings, model_path, output=output, train_hri_pair=train_hri_pair
                )
        except Exception as e:
            raise InferencePhaseError(f"[{segment}] Inference phase failed") from e

        # Early return for training_only mode (supersegment training)
        if training_only:
            elapsed = time.perf_counter() - t0_total
            logger.info(
                f"[{segment}] Training only complete | "
                f"model={risk_inference.get('model_path', 'models/')} | {elapsed:.1f}s total"
            )
            return data_clean, data_booked, data_demand, risk_inference, reg_todu_amt_pile

        # Step 5: Optimization (MILP Pareto frontier or fixed cutoffs). Re-run in 6d with tuned RI params.
        def optimize():
            return run_optimization_phase(
                data_booked,
                data_demand,
                risk_inference,
                reg_todu_amt_pile,
                stress_factor,
                tasa_fin,
                settings,
                annual_coef,
                output=output,
                per_bin_stress=per_bin_stress,
                per_bin_tasa_fin=per_bin_tasa_fin,
                floor_cells_path=floor_cells_path,
                floor_cells_mode=floor_cells_mode,
            )

        def analyze_scenarios(opt) -> None:
            cutoff_summaries = [
                run_scenario_analysis(
                    scenario_risk,
                    scenario_name,
                    data_summary=opt.data_summary,
                    data_summary_desagregado=opt.data_summary_desagregado,
                    data_summary_sample_no_opt=opt.data_summary_sample_no_opt,
                    data_clean=data_clean,
                    data_booked=data_booked,
                    settings=settings,
                    risk_inference=risk_inference,
                    reg_todu_amt_pile=reg_todu_amt_pile,
                    stress_factor=stress_factor,
                    tasa_fin=tasa_fin,
                    annual_coef_mr=annual_coef_mr,
                    values_per_var=opt.values_per_var,
                    grid=opt.grid,
                    pareto_masks=opt.pareto_masks,
                    fixed_cells=opt.floor_fixed_cells,
                    output=output,
                    total_demand=total_demand,
                    per_bin_stress=per_bin_stress,
                    per_bin_tasa_fin=per_bin_tasa_fin,
                )
                for scenario_risk, scenario_name in scenarios
            ]
            save_cutoff_summaries(cutoff_summaries, settings, output=output)

        opt = optimize()

        # Compute total demand (booked + rejected, excluding canceled)
        if "status_name" in data_demand.columns and "oa_amt_h0" in data_demand.columns:
            total_demand = data_demand.loc[data_demand["status_name"] != "canceled", "oa_amt_h0"].sum()
        else:
            total_demand = data_demand["oa_amt_h0"].sum() if "oa_amt_h0" in data_demand.columns else 0.0

        # Step 6: Scenario analysis loop
        use_fixed_cutoffs = settings.fixed_cutoffs is not None and len(settings.fixed_cutoffs) > 0
        scenarios = build_scenario_list(settings, use_fixed_cutoffs)
        annual_coef_mr = compute_mr_annual_coef(settings)

        # Clean up stale scenario files that won't be regenerated (e.g. baseline
        # mode only produces "base", but old pessimistic/optimistic files — or an
        # orphaned target_X.XX from a prior resimulation — would confuse the
        # consolidated report). Discovers on-disk scenarios so it also purges
        # non-canonical target_X.XX names and covers accepted_cells/audit (#48).
        cleanup_stale_scenarios(output, {name for _, name in scenarios}, segment)

        analyze_scenarios(opt)

        # Step 6c: Reject inference parameter optimization (optional, non-blocking, skipped in baseline mode)
        best_ri_params = None
        if not settings.baseline_mode:
            best_ri_params = run_ri_optimizer_phase(
                data_booked=data_booked,
                data_demand=data_demand,
                risk_inference=risk_inference,
                reg_todu_amt_pile=reg_todu_amt_pile,
                stress_factor=stress_factor,
                tasa_fin=tasa_fin,
                settings=settings,
                annual_coef=annual_coef,
                output=output,
                per_bin_stress=per_bin_stress,
                per_bin_tasa_fin=per_bin_tasa_fin,
            )

        # Step 6d: Re-run optimization with tuned RI params if they changed
        if best_ri_params:
            old_uplift = settings.reject_uplift_factor
            old_max_mult = settings.reject_max_risk_multiplier
            new_uplift = best_ri_params["uplift_factor"]
            new_max_mult = best_ri_params["max_risk_multiplier"]

            if abs(old_uplift - new_uplift) > 0.01 or abs(old_max_mult - new_max_mult) > 0.01:
                logger.info(
                    f"[{segment}] RI optimizer found better params: "
                    f"uplift {old_uplift:.2f} -> {new_uplift:.2f}, "
                    f"max_mult {old_max_mult:.2f} -> {new_max_mult:.2f}. Re-running optimization."
                )
                settings.reject_uplift_factor = new_uplift
                settings.reject_max_risk_multiplier = new_max_mult
                opt = optimize()
                analyze_scenarios(opt)
            else:
                logger.info(f"[{segment}] RI optimizer confirmed current params are optimal")

        data_summary_desagregado = opt.data_summary_desagregado
        data_summary = opt.data_summary
        floor_fixed_cells = opt.floor_fixed_cells

        # Step 6e: Sensitivity analysis (optional, non-blocking, skipped in baseline mode).
        # #55: runs AFTER the RI optimizer's re-optimization (6d) so it describes the
        # FINAL surface + shipped base mask, not a pre-tuning policy that may have
        # been superseded.
        if not settings.baseline_mode:
            from src.pipeline.optimization import run_sensitivity_phase

            run_sensitivity_phase(
                data_summary_desagregado=data_summary_desagregado,
                data_summary=data_summary,
                settings=settings,
                output=output,
                fixed_cells=floor_fixed_cells,
            )

        # Step 7: Temporal trend analysis (non-blocking)
        try:
            from src.analysis.trends import compute_monthly_metrics, detect_trend_changes, plot_metric_trends

            monthly = compute_monthly_metrics(
                data_clean,
                date_column="mis_date",
                segment_filter=segment,
                maturity_months=settings.mr_maturity_months,
            )
            if not monthly.empty:
                # Save monthly metrics
                monthly.to_csv(output.monthly_metrics_csv(segment))

                # Plot key metrics
                plot_metric_trends(
                    monthly,
                    ["approval_rate", "total_records", "mean_production"],
                    output_path=output.metric_trends_html(segment),
                )

                # Detect anomalies in approval rate (window=6: the SPC default; >=5 moving ranges
                # per estimate — window=3 gave only 2, an unstable scale; audit #10)
                anomalies = detect_trend_changes(monthly, "approval_rate", window=6)
                anomaly_months = anomalies[anomalies["is_anomaly"]]
                if not anomaly_months.empty:
                    anomalies.to_csv(output.trend_anomalies_csv(segment))
                    logger.warning(f"[{segment}] Trend anomalies detected in {len(anomaly_months)} month(s)")
                else:
                    logger.info(f"[{segment}] No trend anomalies detected")
            else:
                logger.info(f"[{segment}] Insufficient data for trend analysis")
        except Exception as e:
            logger.warning(f"[{segment}] Trend analysis failed (non-blocking): {e}")

        # Step 8: Generate HTML report (non-blocking)
        try:
            from src.pipeline.reporting import generate_segment_report

            report_path = generate_segment_report(
                settings=settings, output=output, scenarios=[name for _, name in scenarios]
            )
            if report_path:
                logger.info(f"[{segment}] Report generated: {report_path}")
        except Exception as e:
            logger.warning(f"[{segment}] Report generation failed (non-blocking): {e}")

        elapsed_total = time.perf_counter() - t0_total
        logger.info(f"[{segment}] Pipeline complete | {len(scenarios)} scenarios | {elapsed_total:.1f}s total")

        return data_clean, data_booked, data_demand, data_summary_desagregado, data_summary
    except PipelineExecutionError as e:
        logger.exception(str(e))
        # #61: return an explicit failure sentinel (not None) so the CLI can set
        # a non-zero exit code — resimulation-mode SUCCESS also returns None, so
        # None alone cannot distinguish success from failure.
        return False
