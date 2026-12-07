"""Tests for the How-We-Got-Here sheet and its matplotlib renderings."""

import openpyxl
import pandas as pd
import pytest

from src.report.consolidation import _collect_frontier_specs, _write_sheet_how_we_got_here
from src.report.consolidation_charts import render_frontier_small_multiples, render_production_bridge

TOTALS = {
    "actual_production": 336_800_000.0,
    "swap_out_production": 55_400_000.0,
    "swap_in_production": 22_600_000.0,
    "optimum_production": 304_000_000.0,
    "actual_risk_pct": 1.92,
    "optimum_risk_pct": 1.17,
}


def test_render_production_bridge(tmp_path):
    out = render_production_bridge(TOTALS, tmp_path / "bridge.png")
    assert out is not None and out.exists() and out.stat().st_size > 0


def test_render_production_bridge_missing_fields_returns_none(tmp_path):
    assert render_production_bridge({"actual_production": 1.0}, tmp_path / "bridge.png") is None


def test_render_frontier_small_multiples(tmp_path):
    specs = [
        {
            "name": "seg_a",
            "risk": [0.5, 1.0, 2.0, 3.0],
            "production": [1e6, 2e6, 3e6, 3.5e6],
            "chosen_risk": 1.0,
            "chosen_production": 2e6,
            "target": 1.1,
        },
        # no chosen point / no target — panel still renders
        {"name": "seg_b", "risk": [1.0, 2.0], "production": [1e6, 2e6], "chosen_risk": None, "chosen_production": None},
    ]
    out = render_frontier_small_multiples(specs, tmp_path / "frontiers.png")
    assert out is not None and out.exists() and out.stat().st_size > 0


def test_render_frontier_filters_degenerate_specs(tmp_path):
    # fewer than 2 frontier points cannot draw a curve; all-degenerate -> no image
    specs = [{"name": "seg", "risk": [1.0], "production": [1e6]}]
    assert render_frontier_small_multiples(specs, tmp_path / "frontiers.png") is None


def _make_segment_artifacts(output_base, seg="seg_a", target=1.1):
    data_dir = output_base / seg / "data"
    data_dir.mkdir(parents=True)
    pd.DataFrame({"b2_ever_h6": [0.5, 1.0, 2.0], "oa_amt_h0": [1e6, 2e6, 3e6]}).to_csv(
        data_dir / "efficient_frontier_base.csv", index=False
    )
    pd.DataFrame({"b2_ever_h6": [1.0], "oa_amt_h0": [2e6]}).to_csv(data_dir / "optimal_solution_base.csv", index=False)
    pd.DataFrame({"cell": range(7)}).to_csv(data_dir / "data_summary_desagregado_base.csv", index=False)
    (output_base / seg / "config_segment.toml").write_text(f"[preprocessing]\noptimum_risk = {target}\n")


def test_collect_frontier_specs(tmp_path):
    _make_segment_artifacts(tmp_path)
    specs, n_cells, n_frontier = _collect_frontier_specs(tmp_path, {"seg_a": {}, "missing_seg": {}}, "_base")
    assert len(specs) == 1  # missing_seg has no artifacts -> dropped, not crashed
    assert n_cells == 7 and n_frontier == 3
    s = specs[0]
    assert s["target"] == pytest.approx(1.1)
    assert s["chosen_risk"] == pytest.approx(1.0)
    assert s["chosen_production"] == pytest.approx(2e6)


def _consolidated_df():
    return pd.DataFrame([{"group": "TOTAL", "period": "main", "scenario": "base", "total_demand": 5e8, **TOTALS}])


def test_write_sheet_how_we_got_here(tmp_path):
    _make_segment_artifacts(tmp_path)
    wb = openpyxl.Workbook()
    _write_sheet_how_we_got_here(wb, tmp_path, {"seg_a": {}}, _consolidated_df(), "_base")
    ws = wb["How We Got Here"]
    assert len(ws._images) == 2  # bridge + frontiers embedded
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value is not None)
    assert "Start from every application" in text
    assert "7 score cells" in text  # run's actual numbers flow into the step band
    assert "3 policies" in text and "candidate accept/reject policies" not in text
    assert (tmp_path / "consolidated_charts" / "production_bridge_base.png").exists()
    assert (tmp_path / "consolidated_charts" / "frontiers_base.png").exists()


def test_write_sheet_degrades_without_artifacts(tmp_path):
    """No segment artifacts and no TOTAL row: the sheet still writes, with note cells."""
    wb = openpyxl.Workbook()
    _write_sheet_how_we_got_here(
        wb, tmp_path, {"seg_a": {}}, pd.DataFrame(columns=["group", "period", "scenario"]), "_base"
    )
    ws = wb["How We Got Here"]
    assert len(ws._images) == 0
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value is not None)
    assert "Bridge chart" in text and "Frontier charts" in text  # fallback notes present


# --- per-segment bridge, zoomed frontiers with today's point, plain-language validation (2026-12-06) ---


def _segment_row(name, actual, out, add, risk_before=2.0, risk_after=1.2):
    return {
        "group": name,
        "segments": name,
        "period": "main",
        "scenario": "base",
        "actual_production": actual,
        "swap_out_production": out,
        "swap_in_production": add,
        "optimum_production": actual - out + add,
        "production_delta": add - out,
        "actual_risk_pct": risk_before,
        "optimum_risk_pct": risk_after,
    }


def test_render_segment_bridge(tmp_path):
    from src.report.consolidation_charts import render_segment_bridge

    rows = [
        {"name": "seg_a", "actual": 10e6, "swap_out": 3e6, "swap_in": 1e6},
        {"name": "kept_as_today", "actual": 5e6, "swap_out": 0.0, "swap_in": 0.0},
    ]
    out = render_segment_bridge(rows, tmp_path / "segment_bridge.png")
    assert out is not None and out.exists() and out.stat().st_size > 0


def test_render_segment_bridge_without_usable_rows(tmp_path):
    from src.report.consolidation_charts import render_segment_bridge

    assert render_segment_bridge([], tmp_path / "x.png") is None
    assert (
        render_segment_bridge(
            [{"name": "s", "actual": 1e6, "swap_out": None, "swap_in": float("nan")}], tmp_path / "x.png"
        )
        is None
    )


def test_frontier_window_zooms_on_the_decision_and_keeps_todays_point():
    from src.report.consolidation_charts import frontier_window

    xs = [0.1 * i for i in range(1, 101)]  # frontier runs to 10%
    assert frontier_window(xs, [1.2, 1.19]) == pytest.approx(1.8)  # 1.5x the target, not 10%
    assert frontier_window(xs, [1.2, 1.19], today=1.6) == pytest.approx(1.8)  # today already in view
    assert frontier_window(xs, [1.2], today=5.8) == pytest.approx(6.09)  # today's risk stays in view...
    assert frontier_window(xs, [1.2], today=12.0) == pytest.approx(12.6)  # ...even beyond the frontier's end
    assert frontier_window([0.1, 0.5], [1.2]) == pytest.approx(1.26)  # a short frontier still shows the target
    assert frontier_window(xs, []) == pytest.approx(10.0)  # nothing to anchor on: the whole curve
    assert frontier_window(xs, [float("nan"), None]) == pytest.approx(10.0)


def test_render_frontier_with_todays_point(tmp_path):
    specs = [
        {
            "name": "seg",
            "risk": [0.5, 1.0, 2.0, 9.0],
            "production": [1e6, 2e6, 3e6, 9e6],
            "chosen_risk": 1.0,
            "chosen_production": 2e6,
            "target": 1.1,
            "actual_risk": 1.9,
            "actual_production": 2.5e6,
        }
    ]
    out = render_frontier_small_multiples(specs, tmp_path / "frontiers.png")
    assert out is not None and out.exists()


def test_backtest_flags_read_in_plain_language():
    from src.report.consolidation import _backtest_flags_in_words

    bt = pd.DataFrame({"drift_flag": ["OK", "OK", "INCONCLUSIVE", "DRIFT"]})
    text = _backtest_flags_in_words(bt)
    assert "2 segments in line with their in-sample risk" in text
    assert "1 with too few defaults to tell" in text
    assert "1 above its in-sample risk" in text
    assert "OK" not in text and "INCONCLUSIVE" not in text and "promise" not in text
    assert _backtest_flags_in_words(None) == "see the Out-of-time Validation sheet"
    assert "1 UNKNOWN_FLAG" in _backtest_flags_in_words(pd.DataFrame({"drift_flag": ["UNKNOWN_FLAG"]}))


def test_a_missing_backtest_verdict_never_reads_as_a_pass():
    from src.report.consolidation import _backtest_flags_in_words

    text = _backtest_flags_in_words(pd.DataFrame({"drift_flag": ["—", float("nan"), "OK"]}))
    assert "2 without a usable out-of-time window" in text
    assert "1 segment in line with its in-sample risk" in text
    assert "nan" not in text and "—" not in text


def test_bridge_keeps_the_largest_gain_inside_the_chart():
    """A segment that ADDS the most was clipped: the right side was sized on the largest removal."""
    from src.report.consolidation_charts import bridge_limits

    rows = [
        {"name": "gain", "actual": 20e6, "swap_out": 1e6, "swap_in": 5e6},
        {"name": "cut", "actual": 20e6, "swap_out": 3e6, "swap_in": 0.5e6},
    ]
    left, right = bridge_limits(rows)
    assert right > 5.0 and left > 3.0  # €M, each side beyond its longest bar
    left, right = bridge_limits([{"name": "cut", "swap_out": 8e6, "swap_in": 0.0}])
    assert left > 8.0 and right > 0  # an empty side still has room for the zero line
    assert bridge_limits([{"name": "kept", "swap_out": 0.0, "swap_in": 0.0}]) == (1.0, 1.0)


def test_a_segment_with_missing_swap_figures_is_not_counted_as_kept(tmp_path):
    _make_segment_artifacts(tmp_path)
    moved_without_swaps = {**_segment_row("seg_x", 5e6, 0.0, 0.0), "optimum_production": 4e6, "production_delta": -1e6}
    no_figures = {**_segment_row("seg_y", 5e6, float("nan"), float("nan")), "production_delta": 0.0}
    rows = [
        {"group": "TOTAL", "period": "main", "scenario": "base", "total_demand": 5e8, **TOTALS},
        {**_segment_row("seg_a", 10e6, 3e6, 1e6), "production_delta": -2e6},
        moved_without_swaps,
        no_figures,
    ]
    wb = openpyxl.Workbook()
    _write_sheet_how_we_got_here(wb, tmp_path, {"seg_a": {}}, pd.DataFrame(rows), "_base")
    text = " ".join(str(c.value) for row in wb["How We Got Here"].iter_rows() for c in row if c.value is not None)
    assert "today's policy" not in text  # neither a moved production nor a missing figure is "no change"
    assert "1 segment(s) without swap figures are not shown" in text
    assert "The lines add up to the total bridge above" not in text


def test_sheet_shows_where_the_change_comes_from(tmp_path):
    _make_segment_artifacts(tmp_path)
    rows = [
        {"group": "TOTAL", "period": "main", "scenario": "base", "total_demand": 5e8, **TOTALS},
        _segment_row("seg_a", 10e6, 3e6, 1e6),
        _segment_row("seg_kept", 5e6, 0.0, 0.0),
    ]
    wb = openpyxl.Workbook()
    _write_sheet_how_we_got_here(wb, tmp_path, {"seg_a": {}, "seg_kept": {}}, pd.DataFrame(rows), "_base")
    ws = wb["How We Got Here"]
    assert len(ws._images) == 3  # total bridge + per-segment bridge + frontiers
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value is not None)
    assert "Where the change comes from" in text
    assert "1 segment keeps today's policy" in text
    assert "Check it on newer loans" in text and "Prove it holds up" not in text
    assert (tmp_path / "consolidated_charts" / "segment_bridge_base.png").exists()


def test_frontier_specs_carry_todays_point(tmp_path):
    _make_segment_artifacts(tmp_path)
    df = pd.DataFrame([_segment_row("seg_a", 10e6, 3e6, 1e6, risk_before=2.5)])
    specs, _, _ = _collect_frontier_specs(tmp_path, {"seg_a": {}}, "_base", df)
    assert specs[0]["actual_risk"] == pytest.approx(2.5)
    assert specs[0]["actual_production"] == pytest.approx(10e6)
