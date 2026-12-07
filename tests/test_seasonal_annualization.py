"""Seasonality-aware annualisation (Expert, default off).

Production is annualised with 12 / months-in-window. A window that is not a whole number of
years counts some calendar months more than others: the 15-month MR window Aug-2025 → Oct-2026
holds August, September and October twice. With the option on, months are weighted by a
month-of-year index estimated on complete calendar years (as in the Apple study).
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.core.config import PreprocessingSettings
from src.core.utils import calculate_annual_coef, effective_months, seasonal_index

FLAT = dict.fromkeys(range(1, 13), 1.0)


def _settings(**overrides) -> PreprocessingSettings:
    values = {
        "keep_vars": ["mis_date"],
        "indicators": ["oa_amt", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"],
        "segment_filter": "seg_a",
        "date_ini_book_obs": "2024-01-01",
        "date_fin_book_obs": "2024-12-01",
        "variables": ["sc_octroi_new_clus", "new_efx_clus"],
        "octroi_bins": [0.0, 1.0, 2.0],
        "efx_bins": [0.0, 1.0, 2.0],
    }
    values.update(overrides)
    return PreprocessingSettings(**values)


def _monthly(start: str, end: str, level: dict[int, float], growth: float = 1.0) -> pd.DataFrame:
    months = pd.date_range(start, end, freq="MS")
    first_year = months[0].year
    return pd.DataFrame(
        {"mis_date": months, "oa_amt": [level[m.month] * growth ** (m.year - first_year) for m in months]}
    )


class TestSeasonalIndex:
    def test_recovers_the_profile_and_ignores_growth_between_years(self):
        profile = {**FLAT, 12: 0.5, 9: 1.5}
        data = _monthly("2023-01-01", "2024-12-01", profile, growth=2.0)

        index = seasonal_index(data["mis_date"], data["oa_amt"])

        assert sum(index.values()) == pytest.approx(12.0)
        assert index[12] == pytest.approx(0.5) and index[9] == pytest.approx(1.5)

    def test_incomplete_years_do_not_enter(self):
        profile = {**FLAT, 12: 0.5, 9: 1.5}
        full = _monthly("2023-01-01", "2023-12-01", profile)
        partial = _monthly("2024-01-01", "2024-03-01", dict.fromkeys(range(1, 13), 99.0))

        index = seasonal_index(pd.concat([full, partial])["mis_date"], pd.concat([full, partial])["oa_amt"])

        assert index[1] == pytest.approx(1.0)

    def test_no_complete_year_gives_no_index(self):
        data = _monthly("2024-03-01", "2024-11-01", FLAT)

        assert seasonal_index(data["mis_date"], data["oa_amt"]) is None

    def test_a_month_without_volume_makes_the_year_unusable(self):
        data = _monthly("2023-01-01", "2023-12-01", {**FLAT, 6: 0.0})

        assert seasonal_index(data["mis_date"], data["oa_amt"]) is None


class TestEffectiveMonths:
    def test_without_an_index_it_is_the_cohort_count(self):
        assert effective_months(pd.Timestamp("2025-08-01"), pd.Timestamp("2026-10-01")) == 15

    def test_a_full_year_is_twelve_whatever_the_profile(self):
        index = {**FLAT, 12: 0.5, 9: 1.5}

        assert effective_months(pd.Timestamp("2024-08-01"), pd.Timestamp("2025-07-01"), index) == pytest.approx(12.0)

    def test_repeated_months_weigh_what_they_weigh(self):
        index = {**FLAT, 8: 0.9, 9: 1.5, 12: 0.6}

        months = effective_months(pd.Timestamp("2025-08-01"), pd.Timestamp("2026-10-01"), index)

        assert months == pytest.approx(12.0 + 0.9 + 1.5 + 1.0)

    def test_annual_coefficient_uses_effective_months(self):
        index = {**FLAT, 12: 0.5, 11: 1.5}
        december = pd.Timestamp("2025-12-01")

        assert calculate_annual_coef(december, december) == pytest.approx(12.0)
        assert calculate_annual_coef(december, december, index) == pytest.approx(24.0)


class TestSettings:
    def test_off_by_default_and_then_no_index_is_used(self):
        settings = _settings(annualization_seasonal_index=FLAT)

        assert settings.annualization_seasonal_adjust is False
        assert settings.seasonal_index_in_use() is None

    def test_index_from_toml_string_keys(self):
        settings = _settings(
            annualization_seasonal_adjust=True, annualization_seasonal_index={str(m): 1.0 for m in range(1, 13)}
        )

        assert settings.seasonal_index_in_use() == FLAT

    @pytest.mark.parametrize(
        "bad",
        [
            dict.fromkeys(range(1, 12), 1.0),  # a month is missing
            {**FLAT, 3: 0.0},  # a month without weight
            {**FLAT, 3: np.nan},
            {**FLAT, 3: 2.0},  # does not sum to 12
        ],
    )
    def test_invalid_index_is_rejected(self, bad):
        with pytest.raises(ValidationError, match="annualization_seasonal_index"):
            _settings(annualization_seasonal_index=bad)

    def test_mr_coefficient_follows_the_index(self):
        from src.pipeline.scenarios import compute_mr_annual_coef

        index = {**FLAT, 8: 1.5, 2: 0.5}
        base = {"date_ini_book_obs_mr": "2025-08-01", "date_fin_book_obs_mr": "2026-08-01"}
        off = _settings(**base, annualization_seasonal_index=index)
        on = _settings(**base, annualization_seasonal_index=index, annualization_seasonal_adjust=True)

        assert compute_mr_annual_coef(off) == pytest.approx(12 / 13)
        assert compute_mr_annual_coef(on) == pytest.approx(12 / 13.5)


class TestPipelineWiring:
    def test_index_is_estimated_on_booked_loans_of_the_whole_portfolio(self):
        from src.pipeline.segment_runner import _with_seasonal_index

        profile = {**FLAT, 12: 0.5, 9: 1.5}
        booked = _monthly("2023-01-01", "2023-12-01", profile).assign(status_name="booked", segment_cut_off="a")
        rejected = _monthly("2023-01-01", "2023-12-01", {**FLAT, 1: 9.0}).assign(
            status_name="rejected", segment_cut_off="a"
        )
        data = pd.concat([booked, rejected], ignore_index=True)
        settings = _settings(annualization_seasonal_adjust=True)

        updated = _with_seasonal_index(settings, data, "seg")

        assert updated.seasonal_index_in_use()[12] == pytest.approx(0.5)
        assert updated.seasonal_index_in_use()[1] == pytest.approx(1.0)

    def test_off_or_pinned_index_is_left_alone(self):
        from src.pipeline.segment_runner import _with_seasonal_index

        data = _monthly("2023-01-01", "2023-12-01", {**FLAT, 12: 0.5, 9: 1.5}).assign(status_name="booked")
        off = _settings()
        pinned = _settings(annualization_seasonal_adjust=True, annualization_seasonal_index=FLAT)

        assert _with_seasonal_index(off, data, "seg").annualization_seasonal_index is None
        assert _with_seasonal_index(pinned, data, "seg").seasonal_index_in_use() == FLAT

    def test_without_a_complete_year_the_run_is_not_adjusted(self):
        from src.pipeline.segment_runner import _with_seasonal_index

        data = _monthly("2024-03-01", "2024-11-01", FLAT).assign(status_name="booked")
        settings = _settings(annualization_seasonal_adjust=True)

        assert _with_seasonal_index(settings, data, "seg").seasonal_index_in_use() is None


class TestResimulation:
    def test_index_is_restored_after_the_config_check(self):
        """The fingerprint is taken before the index exists. Restoring the saved index first made the
        resimulation of a seasonally adjusted run refuse itself (seen on the 2026-12 extract)."""
        import inspect

        from src.pipeline import segment_runner

        source = inspect.getsource(segment_runner.run_resimulation)
        assert source.index("_config_fingerprint(current)") < source.index('meta.get("seasonal_index")')

    def test_runtime_index_does_not_change_the_fingerprint_inputs(self):
        """A run and its resimulation load the same file: neither carries the estimated index."""
        from src.pipeline.segment_runner import _config_fingerprint, _config_snapshot

        on = _settings(annualization_seasonal_adjust=True)
        with_index = on.model_copy(update={"annualization_seasonal_index": FLAT})

        assert _config_fingerprint(_config_snapshot(on)) != _config_fingerprint(_config_snapshot(with_index))
        assert _config_snapshot(on)["annualization_seasonal_index"] is None
