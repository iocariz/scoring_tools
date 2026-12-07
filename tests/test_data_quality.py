import numpy as np
import pandas as pd
import pytest

from src.core.config import PreprocessingSettings
from src.data.data_quality import (
    CheckResult,
    CheckStatus,
    DataQualityReport,
    check_booked_ratio,
    check_date_range,
    check_duplicate_rows,
    check_indicator_values,
    check_missing_values,
    check_numeric_outliers,
    check_required_columns,
    check_segment_exists,
    check_segment_size,
    run_data_quality_checks,
    validate_data_or_fail,
)

# =============================================================================
# CheckResult Tests
# =============================================================================


class TestCheckResult:
    def test_str_passed(self):
        r = CheckResult(name="Test", status=CheckStatus.PASSED, message="ok")
        assert "✓" in str(r)
        assert "Test" in str(r)

    def test_str_failed(self):
        r = CheckResult(name="Test", status=CheckStatus.FAILED, message="bad")
        assert "✗" in str(r)

    def test_str_warning(self):
        r = CheckResult(name="Test", status=CheckStatus.WARNING, message="warn")
        assert "⚠" in str(r)

    def test_str_skipped(self):
        r = CheckResult(name="Test", status=CheckStatus.SKIPPED, message="skip")
        assert "○" in str(r)

    def test_details_optional(self):
        r = CheckResult(name="Test", status=CheckStatus.PASSED, message="ok")
        assert r.details is None


# =============================================================================
# DataQualityReport Tests
# =============================================================================


class TestDataQualityReport:
    def test_empty_report_is_valid(self):
        report = DataQualityReport()
        assert report.is_valid
        assert len(report.checks) == 0

    def test_add_check(self):
        report = DataQualityReport()
        report.add(CheckResult("Test", CheckStatus.PASSED, "ok"))
        assert len(report.checks) == 1

    def test_passed_filter(self):
        report = DataQualityReport()
        report.add(CheckResult("Pass1", CheckStatus.PASSED, "ok"))
        report.add(CheckResult("Fail1", CheckStatus.FAILED, "bad"))
        assert len(report.passed) == 1
        assert report.passed[0].name == "Pass1"

    def test_warnings_filter(self):
        report = DataQualityReport()
        report.add(CheckResult("Warn1", CheckStatus.WARNING, "warn"))
        report.add(CheckResult("Pass1", CheckStatus.PASSED, "ok"))
        assert len(report.warnings) == 1

    def test_failures_filter(self):
        report = DataQualityReport()
        report.add(CheckResult("Fail1", CheckStatus.FAILED, "bad"))
        report.add(CheckResult("Fail2", CheckStatus.FAILED, "bad2"))
        assert len(report.failures) == 2

    def test_is_valid_with_failures(self):
        report = DataQualityReport()
        report.add(CheckResult("Fail1", CheckStatus.FAILED, "bad"))
        assert not report.is_valid

    def test_is_valid_with_warnings_only(self):
        report = DataQualityReport()
        report.add(CheckResult("Warn1", CheckStatus.WARNING, "warn"))
        assert report.is_valid

    def test_summary(self):
        report = DataQualityReport()
        report.add(CheckResult("Pass1", CheckStatus.PASSED, "ok"))
        report.add(CheckResult("Warn1", CheckStatus.WARNING, "warn"))
        report.add(CheckResult("Fail1", CheckStatus.FAILED, "bad"))
        summary = report.summary()
        assert "1/3 passed" in summary
        assert "1 warnings" in summary
        assert "1 failures" in summary

    def test_print_report(self):
        """After R1 #61, print_report() routes through loguru instead of print().

        Capture emitted records with a dedicated loguru sink so we can assert
        on both content and severity mapping.
        """
        from loguru import logger as loguru_logger

        captured: list[tuple[str, str]] = []

        def _sink(message):
            record = message.record
            captured.append((record["level"].name, record["message"]))

        handler_id = loguru_logger.add(_sink, level="DEBUG")
        try:
            report = DataQualityReport()
            report.add(CheckResult("Pass1", CheckStatus.PASSED, "ok"))
            report.add(CheckResult("Fail1", CheckStatus.FAILED, "bad", details={"key": "val"}))
            report.print_report()
        finally:
            loguru_logger.remove(handler_id)

        text = "\n".join(m for _, m in captured)
        assert "DATA QUALITY REPORT" in text
        assert "FAILURES" in text
        assert "key" in text

        # Severity mapping: any line mentioning the FAILED check goes out at ERROR.
        levels_for_failure = {lvl for lvl, msg in captured if "Fail1" in msg}
        assert "ERROR" in levels_for_failure


# =============================================================================
# check_required_columns Tests
# =============================================================================


class TestCheckRequiredColumns:
    def test_all_present(self):
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        result = check_required_columns(df, ["a", "b", "c"])
        assert result.status == CheckStatus.PASSED

    def test_missing_columns(self):
        df = pd.DataFrame({"a": [1], "b": [2]})
        result = check_required_columns(df, ["a", "b", "c"])
        assert result.status == CheckStatus.FAILED
        assert "c" in result.details["missing_columns"]

    def test_case_sensitive_exact_match(self):
        # audit #20: now case-SENSITIVE (matches validate_data_columns + pandas access). A mixed-case
        # column does NOT satisfy a lowercase requirement -> FAILED (was falsely PASSED before).
        mixed = pd.DataFrame({"Status_Name": [1]})
        assert check_required_columns(mixed, ["status_name"]).status == CheckStatus.FAILED
        # exact (post-standardization) lowercase match -> PASSED
        lower = pd.DataFrame({"status_name": [1]})
        assert check_required_columns(lower, ["status_name"]).status == CheckStatus.PASSED


# =============================================================================
# check_missing_values Tests
# =============================================================================


class TestCheckMissingValues:
    def test_no_missing(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_missing_values(df, ["a", "b"])
        assert result.status == CheckStatus.PASSED

    def test_high_missing_fails(self):
        df = pd.DataFrame({"a": [1, np.nan, np.nan, np.nan, np.nan]})
        result = check_missing_values(df, ["a"], threshold_fail=0.5)
        assert result.status == CheckStatus.FAILED

    def test_moderate_missing_warns(self):
        df = pd.DataFrame({"a": [1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10]})
        result = check_missing_values(df, ["a"], threshold_warn=0.05, threshold_fail=0.20)
        assert result.status == CheckStatus.WARNING

    def test_nonexistent_columns_skipped(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = check_missing_values(df, ["nonexistent"])
        assert result.status == CheckStatus.SKIPPED


# =============================================================================
# check_segment_exists Tests
# =============================================================================


class TestCheckSegmentExists:
    def test_segment_found(self):
        df = pd.DataFrame({"segment_cut_off": ["A", "A", "B"]})
        result = check_segment_exists(df, "A")
        assert result.status == CheckStatus.PASSED

    def test_segment_not_found(self):
        df = pd.DataFrame({"segment_cut_off": ["A", "A"]})
        result = check_segment_exists(df, "B")
        assert result.status == CheckStatus.FAILED

    def test_regex_pattern(self):
        df = pd.DataFrame({"segment_cut_off": ["seg_a", "seg_b", "seg_c"]})
        result = check_segment_exists(df, "seg_a|seg_b")
        assert result.status == CheckStatus.PASSED

    def test_missing_column(self):
        df = pd.DataFrame({"other_col": [1, 2]})
        result = check_segment_exists(df, "A")
        assert result.status == CheckStatus.SKIPPED

    def test_fullmatch_rejects_prefix_extended_segment(self):
        # Only prefix-EXTENDED values present (no exact match). str.match (start-anchored) would
        # absorb them (PASS); str.fullmatch requires the whole string → 0 match → FAILED (#39).
        df = pd.DataFrame({"segment_cut_off": ["premium_plus", "premium_extra"]})
        result = check_segment_exists(df, "premium|precon")
        assert result.status == CheckStatus.FAILED

    def test_fullmatch_matches_exact_or_pattern(self):
        # Exact values under the OR pattern still match (no-op on real, exactly-named segments).
        df = pd.DataFrame({"segment_cut_off": ["premium", "precon", "premium_plus", "no_premium"]})
        result = check_segment_exists(df, "premium|precon")
        assert result.status == CheckStatus.PASSED
        assert "Found 2 rows" in result.message  # premium + precon only; the other two excluded


# =============================================================================
# check_segment_size Tests
# =============================================================================


class TestCheckSegmentSize:
    def test_sufficient_size(self):
        df = pd.DataFrame({"segment_cut_off": ["A"] * 2000})
        result = check_segment_size(df, "A", min_rows_warn=1000, min_rows_fail=100)
        assert result.status == CheckStatus.PASSED

    def test_too_small_fails(self):
        df = pd.DataFrame({"segment_cut_off": ["A"] * 50})
        result = check_segment_size(df, "A", min_rows_fail=100)
        assert result.status == CheckStatus.FAILED

    def test_small_warns(self):
        df = pd.DataFrame({"segment_cut_off": ["A"] * 500})
        result = check_segment_size(df, "A", min_rows_warn=1000, min_rows_fail=100)
        assert result.status == CheckStatus.WARNING

    def test_regex_segment(self):
        df = pd.DataFrame({"segment_cut_off": ["seg_a"] * 500 + ["seg_b"] * 600})
        result = check_segment_size(df, "seg_a|seg_b", min_rows_warn=500, min_rows_fail=100)
        assert result.status == CheckStatus.PASSED

    def test_missing_column(self):
        df = pd.DataFrame({"other": [1]})
        result = check_segment_size(df, "A")
        assert result.status == CheckStatus.SKIPPED


# =============================================================================
# check_date_range Tests
# =============================================================================


class TestCheckDateRange:
    def test_covers_expected_range(self):
        df = pd.DataFrame({"date": pd.date_range("2023-01-01", "2023-12-31", freq="MS")})
        result = check_date_range(df, "date", "2023-01-01", "2023-12-01")
        assert result.status == CheckStatus.PASSED

    def test_data_starts_late(self):
        df = pd.DataFrame({"date": pd.date_range("2023-06-01", "2023-12-31", freq="MS")})
        result = check_date_range(df, "date", "2023-01-01", "2023-12-01")
        assert result.status == CheckStatus.WARNING
        assert "starts" in result.message

    def test_data_ends_early(self):
        df = pd.DataFrame({"date": pd.date_range("2023-01-01", "2023-06-30", freq="MS")})
        result = check_date_range(df, "date", "2023-01-01", "2023-12-01")
        assert result.status == CheckStatus.WARNING
        assert "ends" in result.message

    def test_unparseable_dates_fail(self):
        # audit #18: dates that cannot be parsed break downstream filtering -> FAILED (fail closed)
        df = pd.DataFrame({"date": ["not-a-date", "still-not-a-date", "nope"]})
        result = check_date_range(df, "date", "2023-01-01", "2023-12-01")
        assert result.status == CheckStatus.FAILED

    def test_missing_column(self):
        df = pd.DataFrame({"other": [1]})
        result = check_date_range(df, "date", "2023-01-01", "2023-12-01")
        assert result.status == CheckStatus.SKIPPED


# =============================================================================
# check_numeric_outliers Tests
# =============================================================================


class TestCheckNumericOutliers:
    def test_no_outliers(self):
        np.random.seed(42)
        df = pd.DataFrame({"a": np.random.normal(0, 1, 1000)})
        result = check_numeric_outliers(df, ["a"], z_threshold=5.0)
        assert result.status == CheckStatus.PASSED

    def test_with_outliers(self):
        data = np.random.normal(0, 1, 1000)
        data[:50] = 100  # Extreme outliers
        df = pd.DataFrame({"a": data})
        result = check_numeric_outliers(df, ["a"], z_threshold=3.0, max_outlier_pct=0.01)
        assert result.status == CheckStatus.WARNING

    def test_no_numeric_columns(self):
        df = pd.DataFrame({"a": ["x", "y", "z"]})
        result = check_numeric_outliers(df, ["a"])
        assert result.status == CheckStatus.SKIPPED

    def test_nonexistent_columns(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = check_numeric_outliers(df, ["nonexistent"])
        assert result.status == CheckStatus.SKIPPED

    def test_zero_std_column(self):
        df = pd.DataFrame({"a": [5, 5, 5, 5, 5]})
        result = check_numeric_outliers(df, ["a"])
        assert result.status == CheckStatus.PASSED

    def test_mad_zero_fallback_uses_mean_ad_consistency_constant(self):
        # >50% of values identical → MAD == 0, so the check falls back to the MEAN absolute
        # deviation. 90 values at the mode (0) + 10 at 100 give median=0, MAD=0, mean_ad=10, so
        # each outlier's modified z is `consistency * 100 / 10` (independent of the outlier
        # magnitude — mean_ad scales with it). With the CORRECT mean-AD constant (0.7979) that is
        # 7.979 (> 7.0 → flagged, 10% > max_outlier_pct → WARNING); with the old MAD constant
        # (0.6745) it is 6.745 (< 7.0 → missed → PASS). z_threshold=7.0 straddles the two, so this
        # fails on the pre-fix code and asserts the corrected, more-conservative behavior.
        df = pd.DataFrame({"a": [0.0] * 90 + [100.0] * 10})
        result = check_numeric_outliers(df, ["a"], z_threshold=7.0, max_outlier_pct=0.05)
        assert result.status == CheckStatus.WARNING
        assert "a" in result.details

    def test_mad_zero_fallback_constant_is_not_overscaled(self):
        # Same MAD-zero fixture (z of each outlier == consistency * 10). A threshold just above the
        # corrected z (7.979 < 8.0) must PASS — the fix rescales to σ via √(2/π)≈0.7979, it does NOT
        # simply inflate every deviation. Together with the test above this brackets the effective
        # constant to [0.70, 0.80), i.e. the mean-AD value, excluding the old 0.6745 MAD constant.
        df = pd.DataFrame({"a": [0.0] * 90 + [100.0] * 10})
        result = check_numeric_outliers(df, ["a"], z_threshold=8.0, max_outlier_pct=0.05)
        assert result.status == CheckStatus.PASSED


# =============================================================================
# check_indicator_values Tests
# =============================================================================


class TestCheckIndicatorValues:
    def test_all_positive(self):
        df = pd.DataFrame({"ind1": [1, 2, 3], "ind2": [4, 5, 6]})
        result = check_indicator_values(df, ["ind1", "ind2"])
        assert result.status == CheckStatus.PASSED

    def test_negative_values_fail(self):
        # audit #18: negative counts/amounts are genuine corruption -> FAILED (fail closed), not WARNING
        df = pd.DataFrame({"ind1": [1, -2, 3]})
        result = check_indicator_values(df, ["ind1"])
        assert result.status == CheckStatus.FAILED

    def test_no_indicators(self):
        df = pd.DataFrame({"a": [1]})
        result = check_indicator_values(df, ["nonexistent"])
        assert result.status == CheckStatus.SKIPPED


# =============================================================================
# check_booked_ratio Tests
# =============================================================================


class TestCheckBookedRatio:
    def test_good_ratio(self):
        df = pd.DataFrame({"status_name": ["booked"] * 30 + ["rejected"] * 70})
        result = check_booked_ratio(df)
        assert result.status == CheckStatus.PASSED

    def test_very_low_ratio_fails(self):
        df = pd.DataFrame({"status_name": ["rejected"] * 1000})
        result = check_booked_ratio(df, min_ratio_fail=0.01)
        assert result.status == CheckStatus.FAILED

    def test_low_ratio_warns(self):
        df = pd.DataFrame({"status_name": ["booked"] * 3 + ["rejected"] * 97})
        result = check_booked_ratio(df, min_ratio_warn=0.05, min_ratio_fail=0.01)
        assert result.status == CheckStatus.WARNING

    def test_missing_column(self):
        df = pd.DataFrame({"other": [1]})
        result = check_booked_ratio(df)
        assert result.status == CheckStatus.SKIPPED

    def test_segment_filter_denominator(self):
        """audit #18: the ratio is computed on the segment's demand population, not the full frame.
        Target segment 'cd' has a healthy 30% booked ratio; the global ratio is ~1.5% (FAILED)."""
        # cd: 30 booked / 100 ; other segment: 0 booked / 5000
        cd = pd.DataFrame({"status_name": ["booked"] * 30 + ["rejected"] * 70, "segment_cut_off": "cd"})
        other = pd.DataFrame({"status_name": ["rejected"] * 5000, "segment_cut_off": "other"})
        df = pd.concat([cd, other], ignore_index=True)
        # Without segment scoping: 30/5100 ≈ 0.59% < 1% -> FAILED (the old global-denominator bug)
        assert check_booked_ratio(df).status == CheckStatus.FAILED
        # With segment scoping: 30/100 = 30% -> PASSED
        assert check_booked_ratio(df, segment_filter="cd").status == CheckStatus.PASSED

    def test_segment_filter_applies_demand_exclusions(self):
        """Fraud/legal/out-of-norm rows are excluded from the denominator (demand population)."""
        df = pd.DataFrame(
            {
                "status_name": ["booked"] * 30 + ["rejected"] * 70 + ["rejected"] * 500,
                "segment_cut_off": "cd",
                "fuera_norma": ["n"] * 100 + ["s"] * 500,  # 500 out-of-norm rows excluded
                "fraud_flag": "n",
                "nature_holder": "individual",
            }
        )
        # only the 100 in-norm rows count -> 30/100 = 30% PASSED (vs 30/600 = 5% borderline otherwise)
        assert check_booked_ratio(df, segment_filter="cd").status == CheckStatus.PASSED

    def test_regex_supersegment_filter(self):
        df = pd.DataFrame(
            {
                "status_name": ["booked"] * 30 + ["rejected"] * 70,
                "segment_cut_off": ["cd"] * 50 + ["ef"] * 50,
            }
        )
        result = check_booked_ratio(df, segment_filter="(cd)|(ef)")
        assert result.status == CheckStatus.PASSED  # regex matches both -> 30/100 = 30%


# =============================================================================
# check_duplicate_rows Tests
# =============================================================================


class TestCheckDuplicateRows:
    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_duplicate_rows(df)
        assert result.status == CheckStatus.PASSED

    def test_with_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 1, 2, 3], "b": [4, 4, 4, 5, 6]})
        result = check_duplicate_rows(df, max_dup_pct=0.01)
        assert result.status == CheckStatus.WARNING

    def test_key_columns(self):
        df = pd.DataFrame({"id": [1, 1, 2, 3], "val": [10, 20, 30, 40]})
        result = check_duplicate_rows(df, key_columns=["id"], max_dup_pct=0.01)
        assert result.status == CheckStatus.WARNING

    def test_nonexistent_key_columns(self):
        df = pd.DataFrame({"a": [1]})
        result = check_duplicate_rows(df, key_columns=["nonexistent"])
        assert result.status == CheckStatus.SKIPPED


# =============================================================================
# run_data_quality_checks Tests
# =============================================================================


def _make_settings(**overrides) -> PreprocessingSettings:
    """Build a PreprocessingSettings with sensible defaults for tests."""
    defaults = dict(
        keep_vars=["score"],
        indicators=["oa_amt"],
        segment_filter="A",
        octroi_bins=[-float("inf"), 0.5, float("inf")],
        efx_bins=[-float("inf"), 0.5, float("inf")],
        date_ini_book_obs="2023-01-01",
        date_fin_book_obs="2023-07-01",
        variables=["sc_octroi_new_clus", "new_efx_clus"],
    )
    defaults.update(overrides)
    return PreprocessingSettings(**defaults)


class TestRunDataQualityChecks:
    def _make_df(self):
        return pd.DataFrame(
            {
                "segment_cut_off": ["A"] * 200,
                "status_name": ["booked"] * 100 + ["rejected"] * 100,
                "mis_date": pd.date_range("2023-01-01", periods=200, freq="D"),
                "oa_amt": np.random.rand(200) * 1000,
                "score": np.random.rand(200),
            }
        )

    def test_basic_run(self):
        df = self._make_df()
        settings = _make_settings()
        report = run_data_quality_checks(df, settings, verbose=False)
        assert isinstance(report, DataQualityReport)
        assert len(report.checks) > 0

    @staticmethod
    def _two_segment_df():
        """Segment A is clean; segment B is 100%-missing on `score`."""
        n = 200
        df_a = pd.DataFrame(
            {
                "segment_cut_off": ["A"] * n,
                "status_name": ["booked"] * (n // 2) + ["rejected"] * (n // 2),
                "mis_date": pd.date_range("2023-01-01", periods=n, freq="D"),
                "oa_amt": np.random.rand(n) * 1000,
                "score": np.random.rand(n),
            }
        )
        df_b = df_a.copy()
        df_b["segment_cut_off"] = "B"
        df_b["score"] = np.nan
        return pd.concat([df_a, df_b], ignore_index=True)

    def test_content_checks_scoped_to_segment(self):
        """Audit #34: a defect confined to segment B must not halt segment A's
        run (the old file-wide basis saw B's 50%-of-file missing score and
        flagged A), and must still be caught when running segment B."""
        df = self._two_segment_df()

        report_a = run_data_quality_checks(df, _make_settings(segment_filter="A"), verbose=False)
        missing_a = next(c for c in report_a.checks if c.name == "Missing Values")
        assert missing_a.status == CheckStatus.PASSED, f"segment A flagged for segment B's defect: {missing_a.message}"

        report_b = run_data_quality_checks(df, _make_settings(segment_filter="B"), verbose=False)
        missing_b = next(c for c in report_b.checks if c.name == "Missing Values")
        assert missing_b.status == CheckStatus.FAILED, "segment B's 100%-missing score must FAIL its own run"

    def test_dilution_no_longer_hides_small_segment_defect(self):
        """Audit #34 (the other direction): a tiny segment 100%-missing on a
        column used to pass because the file-wide missing share stayed under
        threshold."""
        n_big = 2000
        df_big = pd.DataFrame(
            {
                "segment_cut_off": ["A"] * n_big,
                "status_name": ["booked"] * (n_big // 2) + ["rejected"] * (n_big // 2),
                "mis_date": pd.to_datetime(["2023-03-01"] * n_big),
                "oa_amt": np.random.rand(n_big) * 1000,
                "score": np.random.rand(n_big),
            }
        )
        n_small = 40  # 2% of the file → file-wide missing 2% < 5% warn threshold
        df_small = df_big.iloc[:n_small].copy()
        df_small["segment_cut_off"] = "B"
        df_small["score"] = np.nan
        df = pd.concat([df_big, df_small], ignore_index=True)

        report_b = run_data_quality_checks(df, _make_settings(segment_filter="B"), verbose=False)
        missing_b = next(c for c in report_b.checks if c.name == "Missing Values")
        assert missing_b.status == CheckStatus.FAILED, (
            "the small segment's 100%-missing column must no longer hide behind the file-wide denominator"
        )

    def test_empty_segment_falls_back_to_full_frame(self):
        """Missing segment → segment-exists FAILS and gates the run; the content
        checks fall back to the full frame instead of running on 0 rows."""
        df = self._make_df()
        report = run_data_quality_checks(df, _make_settings(segment_filter="NOPE"), verbose=False)
        seg_check = next(c for c in report.checks if c.name == "Segment Filter")
        assert seg_check.status == CheckStatus.FAILED
        missing = next(c for c in report.checks if c.name == "Missing Values")
        assert missing.status != CheckStatus.SKIPPED  # ran on the full frame, not an empty slice


# =============================================================================
# validate_data_or_fail Tests
# =============================================================================


class TestValidateDataOrFail:
    def test_fails_on_failure(self):
        df = pd.DataFrame({"a": [1]})  # Missing required columns
        settings = _make_settings(
            keep_vars=["missing_col"],
            indicators=["missing_ind"],
            date_fin_book_obs="2023-12-01",
        )
        with pytest.raises(ValueError, match="Data quality validation failed"):
            validate_data_or_fail(df, settings)

    def test_passes_valid_data(self):
        df = pd.DataFrame(
            {
                "segment_cut_off": ["A"] * 200,
                "status_name": ["booked"] * 100 + ["rejected"] * 100,
                "mis_date": pd.date_range("2023-01-01", periods=200, freq="D"),
                "oa_amt": np.random.rand(200) * 1000,
            }
        )
        settings = _make_settings(keep_vars=["oa_amt"], indicators=["oa_amt"])
        report = validate_data_or_fail(df, settings)
        assert report.is_valid


class TestConfigurableMinimumBookedRatio:
    """New-customer segments book under 1% of demand by nature (0.9% and 0.7% on the 2026-12
    extract). The 1% minimum was hard-coded and failure-tier, so the only way to run them was to
    skip every data-quality check."""

    @staticmethod
    def _demand(n_booked: int, n_total: int) -> pd.DataFrame:
        return pd.DataFrame({"status_name": ["booked"] * n_booked + ["rejected"] * (n_total - n_booked)})

    def test_default_minimum_still_fails_below_one_percent(self):
        from src.data.data_quality import check_booked_ratio

        result = check_booked_ratio(self._demand(9, 1000))
        assert result.status.value == "failed"
        assert "minimum: 1.0%" in result.message

    def test_lower_minimum_turns_the_failure_into_a_warning(self):
        """Still below the 5% warning level: the analyst sees it and needs --allow-dq-warnings."""
        from src.data.data_quality import check_booked_ratio

        result = check_booked_ratio(self._demand(9, 1000), min_ratio_fail=0.005)
        assert result.status.value == "warning"

    def test_still_fails_below_the_configured_minimum(self):
        from src.data.data_quality import check_booked_ratio

        result = check_booked_ratio(self._demand(4, 1000), min_ratio_fail=0.005)
        assert result.status.value == "failed"
        assert "minimum: 0.5%" in result.message

    def test_setting_default_bounds_and_wiring(self):
        import inspect

        import pytest
        from pydantic import ValidationError

        from src.core.config import PreprocessingSettings
        from src.data import data_quality
        from src.pipeline.segment_runner import _RESIM_ALLOWED_CHANGES

        assert PreprocessingSettings.model_fields["dq_min_booked_ratio"].default == 0.01
        for bad in (-0.1, 1.5):
            # match: without it the error for the other, missing required fields would pass the test
            with pytest.raises(ValidationError, match="dq_min_booked_ratio"):
                PreprocessingSettings.model_validate({"dq_min_booked_ratio": bad})
        assert "min_ratio_fail=settings.dq_min_booked_ratio" in inspect.getsource(data_quality.run_data_quality_checks)
        assert "dq_min_booked_ratio" in _RESIM_ALLOWED_CHANGES  # resimulation runs no DQ
