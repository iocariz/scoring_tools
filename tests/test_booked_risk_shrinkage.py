"""Shrinkage of booked cell risk toward the calibrated model surface (Expert, default off).

The optimiser took each booked cell's OBSERVED risk as it was. On a thin segment
(direct-pl-new, 2026-12 extract: 1,375 loans over 263 cells) a cell with no default is mostly a
cell with few loans: the policy kept 45 cells with 352 loans and zero defaults, reported 0.00%
on them, and the same cells realized 1.13% out of time.
"""

import numpy as np
import pandas as pd
import pytest

from src.model.booked_shrinkage import shrink_booked_cell_risk

VARIABLES = ["v0", "v1"]
NUM, DEN = "todu_30ever_h6_boo", "todu_amt_pile_h6_boo"


def _cells(rows: list[tuple[int, int, float, float, int, float]]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frame = pd.DataFrame(rows, columns=[*VARIABLES, NUM, DEN, "n", "model"])
    return frame[[*VARIABLES, NUM, DEN]], frame["n"], frame["model"]


def _rate(summary: pd.DataFrame) -> pd.Series:
    return summary[NUM] / summary[DEN]


# Two thin cells without defaults, one thin cell with one, one large cell.
ROWS = [
    (1, 1, 0.0, 1000.0, 3, 1.0),
    (1, 2, 0.0, 1000.0, 3, 4.0),
    (2, 1, 30.0, 1000.0, 3, 2.0),
    (2, 2, 400.0, 100000.0, 5000, 2.0),
]


class TestShrinkage:
    def test_total_defaults_and_every_exposure_are_preserved(self):
        summary, counts, model = _cells(ROWS)

        out = shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0)

        assert out[NUM].sum() == pytest.approx(summary[NUM].sum())
        pd.testing.assert_series_equal(out[DEN], summary[DEN])

    def test_a_thin_cell_without_defaults_is_no_longer_risk_free(self):
        summary, counts, model = _cells(ROWS)

        out = shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0)

        assert (_rate(out).iloc[:2] > 0).all()

    def test_thin_cells_follow_the_order_of_the_model(self):
        summary, counts, model = _cells(ROWS)

        rate = _rate(shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0))

        assert rate.iloc[1] > rate.iloc[0]  # same data, model says the second is four times riskier

    def test_a_large_cell_keeps_its_own_rate(self):
        summary, counts, model = _cells(ROWS)

        rate = _rate(shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0))

        assert rate.iloc[3] == pytest.approx(_rate(summary).iloc[3], rel=0.05)

    def test_more_strength_moves_thin_cells_further(self):
        summary, counts, model = _cells(ROWS)

        weak = _rate(shrink_booked_cell_risk(summary, counts, model, prior_strength=5.0))
        strong = _rate(shrink_booked_cell_risk(summary, counts, model, prior_strength=100.0))

        assert strong.iloc[0] > weak.iloc[0] > 0

    def test_zero_strength_is_the_identity(self):
        summary, counts, model = _cells(ROWS)

        pd.testing.assert_frame_equal(shrink_booked_cell_risk(summary, counts, model, prior_strength=0.0), summary)

    def test_input_is_not_mutated(self):
        summary, counts, model = _cells(ROWS)
        before = summary.copy()

        shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0)

        pd.testing.assert_frame_equal(summary, before)


class TestDegenerateInputs:
    def test_no_observed_default_leaves_the_summary_alone(self):
        rows = [(1, 1, 0.0, 1000.0, 3, 1.0), (1, 2, 0.0, 1000.0, 3, 4.0)]
        summary, counts, model = _cells(rows)

        pd.testing.assert_frame_equal(shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0), summary)

    def test_a_model_without_signal_leaves_the_summary_alone(self):
        rows = [(1, 1, 0.0, 1000.0, 3, 0.0), (1, 2, 30.0, 1000.0, 3, np.nan)]
        summary, counts, model = _cells(rows)

        pd.testing.assert_frame_equal(shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0), summary)

    def test_cells_without_exposure_or_model_rate_are_untouched(self):
        rows = [*ROWS, (3, 1, 0.0, 0.0, 2, 3.0), (3, 2, 7.0, 500.0, 2, np.nan)]
        summary, counts, model = _cells(rows)

        out = shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0)

        assert out[NUM].iloc[4] == 0.0
        assert out[NUM].iloc[5] == 7.0
        assert out[NUM].sum() == pytest.approx(summary[NUM].sum())


class TestWiring:
    def test_setting_is_off_by_default_and_cannot_be_negative(self):
        from pydantic import ValidationError

        from src.core.config import PreprocessingSettings

        assert PreprocessingSettings.model_fields["booked_risk_shrinkage_strength"].default == 0.0
        with pytest.raises(ValidationError, match="booked_risk_shrinkage_strength"):
            PreprocessingSettings.model_validate({"booked_risk_shrinkage_strength": -1})

    def test_pipeline_passes_the_setting_through(self):
        import inspect

        from src.model import inference_optimized
        from src.pipeline import cutoff_optimization

        assert "booked_risk_shrinkage_strength=settings.booked_risk_shrinkage_strength" in inspect.getsource(
            cutoff_optimization
        )
        assert "shrink_booked_summary" in inspect.getsource(inference_optimized.run_optimization_pipeline)
