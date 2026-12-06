"""A nine-segment batch wrote 14,351 log lines and 8,944 to the console (2026-12-06), most of them
repeats: per-cell rows logged as warnings, whole tables dumped at INFO, one line per MILP solve.
A warning is one line that says what is wrong; the rows behind it belong at DEBUG."""

import pandas as pd
import pytest
from loguru import logger


@pytest.fixture
def records():
    """Every loguru record emitted during the test, as (level, message)."""
    seen: list[tuple[str, str]] = []
    sink = logger.add(lambda m: seen.append((m.record["level"].name, m.record["message"])), level="TRACE")
    yield seen
    logger.remove(sink)


def _at(records, level):
    return [message for name, message in records if name == level]


class TestFilterByDate:
    @staticmethod
    def _data():
        dates = pd.date_range("2024-01-01", periods=400, freq="D")
        return pd.DataFrame({"mis_date": dates, "x": range(400)})

    def test_one_info_line_with_the_window_and_the_counts(self, records):
        from src.data.preprocess_improved import filter_by_date

        out = filter_by_date(self._data(), "mis_date", "2024-03-01", "2024-06-01")

        info = _at(records, "INFO")
        assert len(info) == 1
        assert "2024-03-01" in info[0] and "2024-06-01" in info[0]
        assert f"{len(out):,}" in info[0] and "400" in info[0]

    def test_monthly_distribution_is_debug_detail(self, records):
        from src.data.preprocess_improved import filter_by_date

        filter_by_date(self._data(), "mis_date", "2024-03-01", "2024-06-01")

        assert not any("\n" in message for message in _at(records, "INFO"))
        assert any("Monthly distribution" in message for message in _at(records, "DEBUG"))

    def test_empty_result_still_warns(self, records):
        from src.data.preprocess_improved import filter_by_date

        filter_by_date(self._data(), "mis_date", "2030-01-01", "2030-02-01")

        assert any("No records remain" in message for message in _at(records, "WARNING"))


class TestRiskDriftWarning:
    @staticmethod
    def _comparison(n):
        return pd.DataFrame(
            {
                "efx": range(n),
                "oct": range(n),
                "b2_main": [1.0] * n,
                "b2_mr": [1.0 + 0.1 * (i + 3) for i in range(n)],
                "b2_delta_pct": [10.0 * (i + 3) for i in range(n)],
                "risk_source": ["mr_observed"] * n,
            }
        )

    def test_one_warning_however_many_bins_drift(self, records):
        from src.analysis.mr_pipeline import _log_risk_drift

        _log_risk_drift(self._comparison(40), ["efx", "oct"])

        warnings = _at(records, "WARNING")
        assert len(warnings) == 1
        assert "40 bins" in warnings[0]
        assert "+420.0%" in warnings[0]  # the worst bin is named in the warning itself
        assert len([m for m in _at(records, "DEBUG") if "delta=" in m]) == 40  # every row is still in the file

    def test_silent_without_drift(self, records):
        from src.analysis.mr_pipeline import _log_risk_drift

        calm = self._comparison(5).assign(b2_delta_pct=5.0)
        _log_risk_drift(calm, ["efx", "oct"])

        assert not records


class TestZeroRiskDiagnostic:
    def test_one_warning_with_the_totals_instead_of_one_per_cell(self, records):
        from src.analysis.mr_pipeline import _log_zero_risk_diagnostic

        cells = pd.DataFrame(
            {
                "efx": range(200),
                "todu_30ever_h6_boo": [0.0] * 200,
                "todu_amt_pile_h6_boo": [10.0] * 150 + [0.0] * 50,
                "passes_cut": [True] * 200,
            }
        )

        _log_zero_risk_diagnostic(cells, ["efx"])

        warnings = _at(records, "WARNING")
        assert len(warnings) == 1
        assert "200 bins" in warnings[0] and "150" in warnings[0]  # bins with exposure
        assert len(_at(records, "DEBUG")) == 200


def test_monotonicity_bridging_is_not_logged_once_per_solve(records):
    """2,634 identical DEBUG lines in one batch: the count never changes between solves of a grid."""
    from src.optimize.optimization_utils import CellGrid, _build_monotonicity_constraints
    from tests.test_optimization_utils import _make_summary_2d

    summary = _make_summary_2d(3, 3)
    summary = summary[~((summary["var0"] == 2) & (summary["var1"] == 2))]  # a phantom cell to bridge over
    grid = CellGrid.from_summary(summary, ["var0", "var1"])
    records.clear()

    _build_monotonicity_constraints(grid, inv_vars=[])

    assert any("bridged" in message for message in _at(records, "TRACE"))
    assert not any("bridged" in message for message in _at(records, "DEBUG"))


class TestZeroRiskDiagnosticWithoutData:
    def test_missing_outcome_columns_are_named_not_reported_as_no_defaults(self, records):
        from src.analysis.mr_pipeline import _log_zero_risk_diagnostic

        _log_zero_risk_diagnostic(pd.DataFrame({"efx": [1, 2]}), ["efx"])

        warning = _at(records, "WARNING")[0]
        assert "zero or undefined" in warning
        assert "Missing columns: todu_30ever_h6_boo, todu_amt_pile_h6_boo" in warning


def test_risk_drift_names_the_worst_bin_with_a_repeated_index(records):
    from src.analysis.mr_pipeline import _log_risk_drift

    comparison = TestRiskDriftWarning._comparison(3)
    comparison.index = [0, 0, 0]

    _log_risk_drift(comparison, ["efx", "oct"])

    assert "+50.0%" in _at(records, "WARNING")[0]
