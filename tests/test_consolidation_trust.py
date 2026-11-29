"""Tests for the consolidated-report trust layer (CIs, Validation & Governance, Out-of-time sheets)."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from openpyxl import Workbook

from src.report.consolidation import (
    _backtest_flags_by_segment,
    _ci_eur,
    _ci_pct,
    _fmt_pct_or_na,
    _read_backtest_consolidated,
    _segment_status,
    _write_exec_recommendation,
    _write_sheet_oot_validation,
    _write_sheet_validation_governance,
)

# ------------------------------- CI formatters -------------------------------


def test_ci_pct_and_eur():
    row = {"risk_ci_lower": 0.42, "risk_ci_upper": 1.24, "production_ci_lower": 39.4e6, "production_ci_upper": 42.0e6}
    assert _ci_pct(row, "risk_ci_lower", "risk_ci_upper") == "95% CI [0.42–1.24]"
    assert _ci_eur(row, "production_ci_lower", "production_ci_upper") == "95% CI [€39.4M–€42.0M]"


def test_ci_none_when_missing():
    assert _ci_pct({"risk_ci_lower": None, "risk_ci_upper": 1.0}, "risk_ci_lower", "risk_ci_upper") is None
    assert _ci_eur({}, "production_ci_lower", "production_ci_upper") is None


# ------------------------------- status mapping ------------------------------


def test_segment_status_traffic_light():
    assert _segment_status("OK", {})[0] == "OK"
    assert _segment_status("INCONCLUSIVE", {})[0] == "WATCH"
    assert _segment_status("DRIFT", {})[0] == "REVIEW"
    assert _segment_status("OK", {"critical": 1})[0] == "REVIEW"  # stability overrides up
    assert _segment_status("OK", {"warning": 2})[0] == "WATCH"
    assert _segment_status(None, {"worst_status": "moderate"})[0] == "WATCH"


# --------------------------- synthetic output tree ---------------------------


def _build_tree(tmp_path, seg="no_premium_cd"):
    data = tmp_path / seg / "data"
    data.mkdir(parents=True)
    (data / "run_lineage.json").write_text(
        json.dumps(
            {
                "run_id": "20260606T120000Z_abc123",
                "data": {
                    "path": "data/x.sas7bdat",
                    "sha256": "deadbeefcafe0000",
                    "mtime": "2026-03-11",
                    "rows_loaded": 1444802,
                },
                "git": {"short": "abc123", "dirty": False},
                "config": {"hash": "cfg123"},
                "assumptions": {"multiplier": 7.0, "stress_mode": "disabled", "use_mr_outcomes": True},
            }
        )
    )
    (data / "drift_alerts_base.json").write_text(json.dumps({"summary": {"info": 4, "warning": 0, "critical": 0}}))
    pd.DataFrame({"variable": ["oa_amt"], "psi": [0.08], "status": ["stable"], "n_bins": [9]}).to_csv(
        data / "stability_psi_base.csv", index=False
    )
    bt = tmp_path / "backtest"
    bt.mkdir()
    pd.DataFrame(
        [
            {
                "segment": seg,
                "drift_flag": "OK",
                "n_defaults_oot": 12,
                "predicted_risk_pct": 1.389,
                "in_sample_realized_risk_pct": 0.97,
                "in_sample_risk_ci": "[0.62, 1.37]",
                "oot_realized_risk_pct": 2.11,
                "oot_risk_ci": "[0.73, 3.93]",
                "in_sample_acceptance_rate": 0.46,
                "oot_acceptance_rate": 0.45,
                "holdout_start": "2025-05-01",
                "holdout_end": "2025-07-01",
                "pct_mature": 0.26,
            }
        ]
    ).to_csv(bt / "backtest_consolidated_base.csv", index=False)
    return seg


def test_read_backtest_consolidated(tmp_path):
    seg = _build_tree(tmp_path)
    df = _read_backtest_consolidated(tmp_path, "_base")
    assert df is not None and df.iloc[0]["segment"] == seg and df.iloc[0]["drift_flag"] == "OK"
    assert _read_backtest_consolidated(tmp_path / "nope", "_base") is None


def test_validation_governance_sheet(tmp_path):
    seg = _build_tree(tmp_path)
    wb = Workbook()
    _write_sheet_validation_governance(wb, tmp_path, {seg: {}}, pd.DataFrame(), "_base")
    assert "Validation & Governance" in wb.sheetnames
    text = "\n".join(
        str(c.value) for rowcells in wb["Validation & Governance"].iter_rows() for c in rowcells if c.value
    )
    assert "deadbeefcafe0000" in text  # data SHA pinned
    assert "multiplier" in text and "FIXED" in text  # assumptions + tier
    assert seg in text  # per-segment reproducibility/stability row


def test_oot_validation_sheet(tmp_path):
    seg = _build_tree(tmp_path)
    wb = Workbook()
    _write_sheet_oot_validation(wb, tmp_path, "_base")
    assert "Out-of-time Validation" in wb.sheetnames
    text = "\n".join(str(c.value) for rowcells in wb["Out-of-time Validation"].iter_rows() for c in rowcells if c.value)
    assert seg in text and "OK" in text and "noise-aware" in text


def test_oot_sheet_graceful_when_missing(tmp_path):
    (tmp_path / "empty").mkdir()
    wb = Workbook()
    _write_sheet_oot_validation(wb, tmp_path / "empty", "_base")
    text = "\n".join(str(c.value) for rowcells in wb["Out-of-time Validation"].iter_rows() for c in rowcells if c.value)
    assert "not available" in text and "run_backtest" in text


# ----------------- audit 2026-11-27 A11 / A12: no evidence is not "OK" -----------------


def test_segment_status_does_not_call_missing_evidence_ok():
    """No backtest row, an insufficient backtest ("—") or a failed one is not a pass."""
    stable = {"worst_status": "stable", "info": 3}
    for flag in (None, "—", "FAILED", float("nan")):
        assert _segment_status(flag, {})[0] == "UNVERIFIED"
        assert _segment_status(flag, stable)[0] == "UNVERIFIED"
    assert _segment_status("BELOW", stable)[0] == "OK"  # realized risk clearly lower: a pass


def test_segment_status_unstable_psi_is_review_even_without_alert_counts():
    """worst_status comes from stability_psi; the alert counts from drift_alerts, which may be absent."""
    assert _segment_status("OK", {"worst_status": "unstable"})[0] == "REVIEW"
    assert _segment_status(None, {"worst_status": "unstable"})[0] == "REVIEW"
    assert _segment_status(None, {"warning": 1})[0] == "WATCH"  # PSI evidence still counts without a backtest


def test_backtest_flags_are_matched_by_segment_filter():
    """The backtest writes ``settings.segment_filter`` ("direct/pl/new") in its ``segment`` column,
    while the report iterates segment NAMES ("direct-pl-new"). Looking the flag up by name found
    nothing on the live naming, so a DRIFT never reached the status column."""
    bt = pd.DataFrame({"segment": ["direct/pl/new", "legacy_name"], "drift_flag": ["DRIFT", "OK"]})
    segments = {"direct-pl-new": {"segment_filter": "direct/pl/new"}, "legacy_name": {}, "not-backtested": {}}

    flags = _backtest_flags_by_segment(bt, segments)

    assert flags == {"direct-pl-new": "DRIFT", "legacy_name": "OK"}
    assert _backtest_flags_by_segment(None, segments) == {}


def _recommendation_text(tmp_path, backtest_rows: list[dict] | None, segments: dict) -> str:
    if backtest_rows is not None:
        (tmp_path / "backtest").mkdir(exist_ok=True)
        pd.DataFrame(backtest_rows).to_csv(tmp_path / "backtest" / "backtest_consolidated_base.csv", index=False)
    wb = Workbook()
    no_rows = pd.DataFrame(columns=["group", "period", "scenario"])
    _write_exec_recommendation(wb.active, 1, no_rows, tmp_path, segments, "_base")
    return "\n".join(str(c.value) for rowcells in wb.active.iter_rows() for c in rowcells if c.value)


def test_recommendation_does_not_claim_noise_when_a_segment_drifts(tmp_path):
    rows = [
        {"segment": "a", "drift_flag": "DRIFT"},
        {"segment": "b", "drift_flag": "BELOW"},
        {"segment": "c", "drift_flag": "—"},
        {"segment": "d", "drift_flag": "FAILED"},
    ]
    text = _recommendation_text(tmp_path, rows, {name: {} for name in "abcd"})

    assert "within sampling noise" not in text
    assert "OUT-OF-TIME DRIFT flagged for 1 segment(s): a —" in text
    # every flag is counted: nothing disappears from "of 4"
    assert "0 OK, 1 below, 0 inconclusive, 1 drift, 1 insufficient, 1 failed (of 4 segments in the backtest)" in text
    assert "1 OK · 0 watch · 1 review · 2 unverified" in text  # a review, b OK, c and d unverified


def test_recommendation_counts_statuses_per_segment(tmp_path):
    rows = [{"segment": "a", "drift_flag": "OK"}, {"segment": "b", "drift_flag": "INCONCLUSIVE"}]
    text = _recommendation_text(tmp_path, rows, {"a": {}, "b": {}, "c": {}})

    assert "1 OK · 1 watch · 0 review · 1 unverified" in text
    # no drift among the checked segments says nothing about the unchecked one
    assert "within sampling noise" not in text
    assert "1 of 3 segment(s) have no out-of-time verdict" in text


def test_recommendation_keeps_the_noise_sentence_only_when_every_segment_has_a_verdict(tmp_path):
    rows = [{"segment": "a", "drift_flag": "OK"}, {"segment": "b", "drift_flag": "INCONCLUSIVE"}]
    text = _recommendation_text(tmp_path, rows, {"a": {}, "b": {}})

    assert "within sampling noise" in text


def test_drift_warning_names_segments_not_filters(tmp_path):
    rows = [{"segment": "direct/pl/new", "drift_flag": "DRIFT"}]
    text = _recommendation_text(tmp_path, rows, {"direct-pl-new": {"segment_filter": "direct/pl/new"}})

    assert "OUT-OF-TIME DRIFT flagged for 1 segment(s): direct-pl-new —" in text


def test_unmatched_backtest_rows_are_reported(caplog):
    from src.report import consolidation

    bt = pd.DataFrame({"segment": ["direct/pl/new", "direct/other"], "drift_flag": ["OK", "DRIFT"]})
    handler_id = consolidation.logger.add(caplog.handler, format="{message}", level="WARNING")
    try:
        flags = _backtest_flags_by_segment(bt, {"direct-pl-new": {"segment_filter": "direct/pl/new"}})
    finally:
        consolidation.logger.remove(handler_id)

    assert flags == {"direct-pl-new": "OK"}
    assert "direct/other" in caplog.text and "match no segment" in caplog.text


def test_unverified_status_has_a_visible_fill():
    """The near-white stripe colour looks like an unfilled cell next to teal / amber / pink."""
    fills = {_segment_status(flag, {})[1] for flag in ("OK", "INCONCLUSIVE", "DRIFT", None)}
    assert len(fills) == 4
    assert _segment_status(None, {})[1] not in ("FFFFFF", "F8F9FA")


def test_recommendation_without_backtest_makes_no_out_of_time_claim(tmp_path):
    text = _recommendation_text(tmp_path, None, {"a": {}})

    assert "Out-of-time validation: not available" in text
    assert "within sampling noise" not in text
    assert "0 OK · 0 watch · 0 review · 1 unverified" in text


def test_oot_sheet_shows_failed_and_below_rows(tmp_path):
    (tmp_path / "backtest").mkdir()
    pd.DataFrame(
        [
            {"segment": "a", "drift_flag": "FAILED", "message": "backtest failed: no mature holdout"},
            {"segment": "b", "drift_flag": "BELOW"},
        ]
    ).to_csv(tmp_path / "backtest" / "backtest_consolidated_base.csv", index=False)
    wb = Workbook()
    _write_sheet_oot_validation(wb, tmp_path, "_base")
    ws = wb["Out-of-time Validation"]
    fills = {str(c.value): c.fill.start_color.rgb for rowcells in ws.iter_rows() for c in rowcells if c.value}
    assert fills["FAILED"] not in (None, "00000000") and fills["BELOW"] not in (None, "00000000")
    assert "backtest failed: no mature holdout" in fills  # the reason is on the sheet


def test_kpi_rate_formatter_treats_nan_as_missing():
    """A None rate becomes NaN once another row of the column holds a float; ``is not None`` let it
    through and the KPI card read "nan%"."""
    assert _fmt_pct_or_na(12.345) == "12.3%"
    assert _fmt_pct_or_na(0.0) == "0.0%"
    assert _fmt_pct_or_na(None) == "n/a"
    assert _fmt_pct_or_na(float("nan")) == "n/a"


# ----------------- Executive Summary: the decision view management reads -----------------


def _detail_row(seg, actual, optimum, swap_in, swap_out, actual_risk, optimum_risk, pile=1000.0, period="main"):
    return {
        "group": f"segment_{seg}",
        "segments": seg,
        "n_segments": 1,
        "period": period,
        "scenario": "base",
        "actual_production": actual,
        "optimum_production": optimum,
        "production_delta": optimum - actual,
        "production_delta_pct": 100.0 * (optimum - actual) / actual if actual else 0.0,
        "swap_in_production": swap_in,
        "swap_out_production": swap_out,
        "actual_risk_pct": actual_risk,
        "optimum_risk_pct": optimum_risk,
        "risk_delta_pct": optimum_risk - actual_risk,
        "actual_todu_amt_pile_h6": pile,
        "optimum_todu_amt_pile_h6": pile,
    }


def _decision_portfolio(tmp_path):
    """grow: optimised, gains; shrink: optimised, loses, target infeasible; base: baseline, no risk data."""
    rows = [
        _detail_row("grow", 100.0, 180.0, 90.0, 10.0, 2.0, 1.1),
        _detail_row("shrink", 200.0, 110.0, 0.0, 90.0, 3.0, 1.4),
        _detail_row("base", 50.0, 50.0, 0.0, 0.0, 0.0, 0.0, pile=0.0),
    ]
    total = {
        **_detail_row("x", 350e6, 351e6, 20.05e6, 19.05e6, 2.5, 1.3),
        "group": "TOTAL",
        "segments": "grow, shrink, base",
    }
    configs = {
        "grow": "optimum_risk = 1.1",
        "shrink": "optimum_risk = 1.2",
        "base": "baseline_mode = true\noptimum_risk = 1.0",
    }
    for seg, body in configs.items():
        (tmp_path / seg / "data").mkdir(parents=True)
        (tmp_path / seg / "config_segment.toml").write_text(f"[preprocessing]\n{body}\n", encoding="utf-8")
    pd.DataFrame({"Metric": ["Optimum selected"], "Feasible": [False]}).to_csv(
        tmp_path / "shrink" / "data" / "risk_production_summary_table_base.csv", index=False
    )
    (tmp_path / "backtest").mkdir()
    pd.DataFrame({"segment": ["grow"], "drift_flag": ["OK"]}).to_csv(
        tmp_path / "backtest" / "backtest_consolidated_base.csv", index=False
    )
    return pd.DataFrame([*rows, total]), {seg: {} for seg in configs}


def test_decision_table_puts_the_change_and_its_evidence_on_one_row(tmp_path):
    from src.report.consolidation import _build_decision_table

    df, segments = _decision_portfolio(tmp_path)

    table = _build_decision_table(df, tmp_path, segments, "_base").set_index("group")

    assert list(table.index) == ["shrink", "grow", "base"]  # largest move first; TOTAL is not a row
    assert table.loc["grow", ["policy", "risk_target_pct", "target_met", "status"]].tolist() == [
        "optimised",
        1.1,
        "yes",
        "OK",
    ]
    assert table.loc["shrink", "target_met"] == "NO"  # the infeasible fallback is not a met target
    assert table.loc["shrink", "status"] == "UNVERIFIED"  # no backtest row
    assert table.loc["grow", "production_delta"] == 80.0 and table.loc["grow", "optimum_risk_pct"] == 1.1


def test_decision_table_labels_baseline_and_unmeasurable_risk(tmp_path):
    """A baseline segment is not an optimised one that happened not to move, and a segment with no
    exposure has no risk — not a risk of 0.00%."""
    from src.report.consolidation import _build_decision_table

    df, segments = _decision_portfolio(tmp_path)

    base = _build_decision_table(df, tmp_path, segments, "_base").set_index("group").loc["base"]

    assert base["policy"] == "baseline (not optimised)"
    assert base["risk_target_pct"] == "n/a" and base["target_met"] == "n/a"
    assert base["actual_risk_pct"] == "n/a" and base["optimum_risk_pct"] == "n/a"


def test_segment_moves_split_gains_from_reductions():
    """ "Top Segment Opportunities" listed every segment — the ones that lose production and the
    ones that do not move included."""
    from src.report.consolidation import _build_segment_moves_df

    df = pd.DataFrame(
        [
            _detail_row("grow", 100.0, 180.0, 90.0, 10.0, 2.0, 1.1),
            _detail_row("grow_more", 100.0, 400.0, 300.0, 0.0, 2.0, 1.1),
            _detail_row("shrink", 200.0, 120.0, 0.0, 80.0, 3.0, 1.4),
            _detail_row("base", 50.0, 50.0, 0.0, 0.0, 1.0, 1.0),
            _detail_row("mr_only", 10.0, 90.0, 80.0, 0.0, 1.0, 1.0, period="mr"),
            {**_detail_row("x", 450.0, 750.0, 390.0, 90.0, 2.5, 1.3), "group": "TOTAL"},
        ]
    )

    gains = _build_segment_moves_df(df, period="main", gains=True)
    reductions = _build_segment_moves_df(df, period="main", gains=False)

    assert gains["group"].tolist() == ["grow_more", "grow"]
    assert reductions["group"].tolist() == ["shrink"]
    assert "base" not in [*gains["group"], *reductions["group"]]


def test_gross_moves_are_stated_next_to_a_net_that_hides_them():
    """Net +0.0% with €20M in and €20M out is not "nothing changes"."""
    from src.report.consolidation import _gross_moves_text

    text = _gross_moves_text({"swap_in_production": 20.05e6, "swap_out_production": 19.98e6})

    assert text == "+€20.1M newly accepted · −€20.0M no longer accepted"
    assert _gross_moves_text({"swap_in_production": float("nan"), "swap_out_production": 1.0}) is None
    assert _gross_moves_text({}) is None


def test_recommendation_states_the_gross_moves(tmp_path):
    df, segments = _decision_portfolio(tmp_path)
    wb = Workbook()
    _write_exec_recommendation(wb.active, 1, df, tmp_path, segments, "_base")
    text = "\n".join(str(c.value) for rowcells in wb.active.iter_rows() for c in rowcells if c.value)

    assert "(€+1,000,000) net" in text
    assert "Behind that net: +€20.1M newly accepted · −€19.1M no longer accepted" in text


def _one_segment(tmp_path, config: str, **row):
    from src.report.consolidation import _build_decision_table

    (tmp_path / "seg" / "data").mkdir(parents=True)
    (tmp_path / "seg" / "config_segment.toml").write_text(f"[preprocessing]\n{config}\n", encoding="utf-8")
    df = pd.DataFrame([{**_detail_row("seg", 100.0, 180.0, 90.0, 10.0, 2.0, 1.1), **row}])
    return _build_decision_table(df, tmp_path, {"seg": {}}, "_base").iloc[0]


def test_target_met_compares_the_proposed_risk_with_the_target(tmp_path):
    """The saved Feasible flag only says the optimiser did not fall back to its minimum-risk
    point: a locked frontier point, or an older run, can sit above the target and still be
    "feasible"."""
    row = _one_segment(tmp_path, "optimum_risk = 0.96", optimum_risk_pct=0.9986)
    assert row["target_met"] == "NO"


def test_target_met_allows_for_rounding(tmp_path):
    assert _one_segment(tmp_path, "optimum_risk = 1.1", optimum_risk_pct=1.10000001)["target_met"] == "yes"


def test_hri_segment_shows_hri_risk_against_its_hri_target(tmp_path):
    row = _one_segment(
        tmp_path,
        'risk_indicator = "hri_h6"\noptimum_hri = 0.8\noptimum_risk = 1.4',
        actual_hri_pct=1.2,
        optimum_hri_pct=0.75,
        actual_h_den_h6=500.0,
        optimum_h_den_h6=500.0,
    )
    assert row["policy"] == "optimised (HRI)"
    assert (row["actual_risk_pct"], row["optimum_risk_pct"], row["risk_target_pct"]) == (1.2, 0.75, 0.8)
    assert row["target_met"] == "yes"


def test_fixed_cutoff_segment_has_no_target(tmp_path):
    row = _one_segment(tmp_path, "optimum_risk = 1.1\n[preprocessing.fixed_cutoffs]\nsc_octroi_new_clus = [1]")
    assert (row["policy"], row["risk_target_pct"], row["target_met"]) == ("fixed cutoffs", "n/a", "n/a")


def test_segment_with_nothing_swapped_is_not_presented_as_an_optimisation(tmp_path):
    """Also what a `--baseline` run looks like: the flag is not saved in the segment config."""
    row = _one_segment(
        tmp_path,
        "optimum_risk = 1.1",
        optimum_production=100.0,
        production_delta=0.0,
        swap_in_production=0.0,
        swap_out_production=0.0,
    )
    assert (row["policy"], row["target_met"]) == ("no change", "n/a")


def test_segment_inside_a_reporting_supersegment_is_a_row(tmp_path):
    row = _one_segment(tmp_path, "optimum_risk = 1.1", group="pl_new/seg")
    assert row["group"] == "seg · pl_new" and row["policy"] == "optimised"


def test_decision_table_status_and_missed_target_cells_are_coloured(tmp_path):
    from src.report.consolidation import _build_decision_table, _write_decision_table

    df, segments = _decision_portfolio(tmp_path)
    table = _build_decision_table(df, tmp_path, segments, "_base")
    wb = Workbook()
    _write_decision_table(wb.active, table, 1)
    ws, columns = wb.active, list(table.columns)
    by_group = {ws.cell(row=r, column=1).value: r for r in range(3, 3 + len(table))}
    status_col, target_col = columns.index("status") + 1, columns.index("target_met") + 1

    assert ws.cell(row=by_group["grow"], column=status_col).value == "OK"
    fills = {name: ws.cell(row=r, column=status_col).fill.start_color.rgb for name, r in by_group.items()}
    assert fills["grow"] != fills["shrink"]  # OK vs UNVERIFIED
    assert ws.cell(row=by_group["shrink"], column=target_col).value == "NO"
    assert ws.cell(row=by_group["shrink"], column=target_col).fill.start_color.rgb not in (None, "00000000")
