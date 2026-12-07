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

        assert "booked_risk_shrinkage_strength=_booked_shrinkage_strength(settings)" in inspect.getsource(
            cutoff_optimization
        )
        assert "shrink_booked_summary" in inspect.getsource(inference_optimized.run_optimization_pipeline)


class TestWhereItApplies:
    @staticmethod
    def _settings(**overrides):
        from src.core.config import PreprocessingSettings

        values = {
            "keep_vars": ["mis_date"],
            "indicators": ["oa_amt", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"],
            "segment_filter": "seg_a",
            "date_ini_book_obs": "2024-01-01",
            "date_fin_book_obs": "2024-12-01",
            "variables": ["sc_octroi_new_clus", "new_efx_clus"],
            "octroi_bins": [0.0, 1.0, 2.0],
            "efx_bins": [0.0, 1.0, 2.0],
            "mr_reoptimize_cutoffs": False,
        }
        values.update(overrides)
        return PreprocessingSettings(**values)

    def test_off_and_on(self):
        from src.pipeline.cutoff_optimization import _booked_shrinkage_strength

        assert _booked_shrinkage_strength(self._settings()) == 0.0
        assert _booked_shrinkage_strength(self._settings(booked_risk_shrinkage_strength=25.0)) == 25.0

    def test_applies_when_the_run_optimises_hri(self):
        """It used to be ignored there (b2 only): a b2-optimised run was shrunk and an HRI-optimised
        one was not, so the two could not be compared."""
        from src.pipeline.cutoff_optimization import _booked_shrinkage_strength

        settings = self._settings(booked_risk_shrinkage_strength=25.0, risk_indicator="hri_h6", optimum_hri=1.0)

        assert _booked_shrinkage_strength(settings) == 25.0

    def test_a_cell_with_exposure_and_no_loan_count_is_an_error(self):
        from src.model.booked_shrinkage import shrink_booked_summary

        summary = pd.DataFrame({"v0": [1], "v1": [1], NUM: [1.0], DEN: [100.0]})
        loans = pd.DataFrame(
            {"v0": [9], "v1": [9], "status_name": ["booked"], "todu_30ever_h6": [0.0], "todu_amt_pile_h6": [50.0]}
        )

        with pytest.raises(ValueError, match="no loan count"):
            shrink_booked_summary(summary, loans, {"best_model_info": {"model": None}, "features": []}, VARIABLES, 25.0)


class TestConfidenceIntervalOnTheShrunkBasis:
    """The bootstrap resampled raw loan outcomes. With the accepted cells holding no observed
    default, the interval could not bracket the shrunk headline (direct-pl-new: point 1.19%,
    interval 0.83-0.99%)."""

    @staticmethod
    def _case():
        from src.model.booked_shrinkage import CellShrinkage
        from src.optimize.optimization_utils import CellGrid

        rng = np.random.RandomState(42)
        rows = []
        # Accepted cells: few loans, no default. Rejected cells: many loans, some defaults.
        for v0, v1, n, p_default in ((1, 1, 6, 0.0), (1, 2, 6, 0.0), (2, 1, 300, 0.05), (2, 2, 300, 0.10)):
            for _ in range(n):
                rows.append((v0, v1, 1000.0, 1000.0 if rng.rand() < p_default else 0.0, 6000.0))
        loans = pd.DataFrame(rows, columns=["v0", "v1", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"])
        cells = loans.groupby(VARIABLES, as_index=False)[["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"]].sum()
        grid = CellGrid.from_summary(cells, VARIABLES)
        mask = np.array([1 if combo[0] == 1 else 0 for combo in grid.cell_index])
        model = np.array(
            [
                {(1, 1): 1.0, (1, 2): 2.0, (2, 1): 4.0, (2, 2): 8.0}[tuple(int(c) for c in combo)]
                for combo in grid.cell_index
            ]
        )
        return loans, grid, mask, CellShrinkage(model, 25.0)

    def test_object_reproduces_the_summary_shrinkage(self):
        from src.model.booked_shrinkage import CellShrinkage

        summary, counts, model = _cells(ROWS)

        applied = CellShrinkage(model.to_numpy(), 25.0).apply(summary[NUM], summary[DEN], counts)

        expected = shrink_booked_cell_risk(summary, counts, model, prior_strength=25.0)[NUM]
        np.testing.assert_allclose(applied, expected)

    def test_interval_brackets_the_shrunk_point_and_raw_realized_stays_at_zero(self):
        from src.analysis.bootstrap import calculate_bootstrap_intervals

        loans, grid, mask, shrinkage = self._case()
        cells = loans.assign(n=1).groupby(VARIABLES)[["todu_30ever_h6", "todu_amt_pile_h6", "n"]].sum()
        cells = cells.reindex(pd.MultiIndex.from_tuples(list(grid.cell_index)))
        shrunk = shrinkage.apply(cells["todu_30ever_h6"], cells["todu_amt_pile_h6"], cells["n"])
        accepted = mask == 1
        point = 7 * 100 * shrunk[accepted].sum() / cells["todu_amt_pile_h6"].to_numpy()[accepted].sum()

        raw = calculate_bootstrap_intervals(loans, mask=mask, grid=grid, variables=VARIABLES, n_bootstraps=200)
        on = calculate_bootstrap_intervals(
            loans, mask=mask, grid=grid, variables=VARIABLES, n_bootstraps=200, shrinkage=shrinkage
        )

        assert point > 0
        assert raw["risk_ci_upper"] == 0.0  # the defect: no default can ever be drawn
        assert on["risk_ci_basis"] == "shrunk_booked"
        assert on["risk_ci_lower"] <= point <= on["risk_ci_upper"]
        assert on["risk_booked_ci_upper"] == 0.0  # realized basis is untouched

    def test_selection_aware_bootstrap_reads_the_shrunk_surface(self):
        from src.analysis.selection_uncertainty import selection_aware_bootstrap

        loans, grid, mask, shrinkage = self._case()
        kwargs = {
            "data_booked": loans,
            "grid": grid,
            "pareto_masks": [mask],
            "variables": VARIABLES,
            "threshold": 5.0,
            "n_bootstraps": 50,
        }

        raw = selection_aware_bootstrap(**kwargs)
        on = selection_aware_bootstrap(**kwargs, shrinkage=shrinkage)

        assert raw.candidate_risk_orig[0] == 0.0
        assert on.candidate_risk_orig[0] > 0.0

    def test_scenarios_pass_the_shrinkage_to_both_bootstraps(self):
        import inspect
        from types import SimpleNamespace

        from src.core.risk_indicators import B2_H6
        from src.pipeline import scenarios

        source = inspect.getsource(scenarios.run_scenario_analysis)
        assert source.count("shrinkage=shrinkage") == 1  # the fixed-mask interval of the b2 column
        # the selection-aware one takes the selected indicator's shrinkage: the b2 one in a b2 run
        assert source.count("shrinkage=sel_shrinkage") == 1
        b2_run = SimpleNamespace(risk_indicator="b2_ever_h6", selected_indicator=B2_H6, multiplier=7.0)
        assert scenarios._selection_bootstrap_basis(b2_run, "b2", "hri")[2] == "b2"

    def test_unresampled_loans_reproduce_the_headline_numerators(self):
        """The interval is only 'on the same basis' if the bootstrap, fed the original loans,
        lands exactly on the shrunk numerators the optimiser read — annualisation included."""
        from src.analysis.bootstrap import _ShrinkageBootstrapContext
        from src.optimize.optimization_utils import CutoffSpec

        loans, grid, mask, shrinkage = self._case()
        annual_coef = 0.8
        summary = (
            loans.assign(n=1).groupby(VARIABLES, as_index=False)[["todu_30ever_h6", "todu_amt_pile_h6", "n"]].sum()
        )
        positions = [grid.cell_index[(row.v0, row.v1)] for row in summary.itertuples()]
        headline = shrink_booked_cell_risk(
            pd.DataFrame(
                {
                    "v0": summary.v0,
                    "v1": summary.v1,
                    NUM: summary.todu_30ever_h6 * annual_coef,
                    DEN: summary.todu_amt_pile_h6 * annual_coef,
                }
            ),
            summary.n,
            pd.Series(shrinkage.model_rate[positions]),
            prior_strength=shrinkage.prior_strength,
        )
        accepted = np.array([mask[p] == 1 for p in positions])

        ctx = _ShrinkageBootstrapContext(shrinkage, grid, CutoffSpec.from_mask(mask, grid))
        num, den = ctx.accepted_sums(ctx.with_positions(loans))

        assert annual_coef * num == pytest.approx(headline[NUM][accepted].sum())
        assert annual_coef * den == pytest.approx(headline[DEN][accepted].sum())


class TestHriPair:
    H_NUM, H_DEN = "h_num_h6_boo", "h_den_h6_boo"

    def _inputs(self, monkeypatch, with_hri_model: bool):
        from src.model import booked_shrinkage

        summary = pd.DataFrame(
            {
                "v0": [1, 1, 2],
                "v1": [1, 2, 1],
                NUM: [0.0, 30.0, 400.0],
                DEN: [1000.0, 1000.0, 100000.0],
                self.H_NUM: [0.0, 20.0, 900.0],
                self.H_DEN: [500.0, 500.0, 50000.0],
            }
        )
        rows = []
        for v0, v1, n in ((1, 1, 3), (1, 2, 3), (2, 1, 5000)):
            rows += [(v0, v1, "booked", 0.0, 10.0, 0.0, 5.0)] * n
        loans = pd.DataFrame(
            rows, columns=["v0", "v1", "status_name", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"]
        )
        monkeypatch.setattr(booked_shrinkage, "_model_rates", lambda cells, ri, variables: np.array([1.0, 2.0, 2.0]))
        monkeypatch.setattr(
            booked_shrinkage, "_hri_model_rates", lambda cells, ri, variables: np.array([1.0, 3.0, 2.0])
        )
        inference = {"hri_inference": {"best_model_info": {}}} if with_hri_model else {}
        return summary, loans, inference

    def test_both_pairs_are_shrunk_when_the_run_trained_the_hri_model(self, monkeypatch):
        from src.model.booked_shrinkage import shrink_booked_summary

        summary, loans, inference = self._inputs(monkeypatch, with_hri_model=True)

        out = shrink_booked_summary(summary, loans, inference, VARIABLES, 25.0)

        assert out[NUM].iloc[0] > 0 and out[self.H_NUM].iloc[0] > 0
        assert out[NUM].sum() == pytest.approx(summary[NUM].sum())
        assert out[self.H_NUM].sum() == pytest.approx(summary[self.H_NUM].sum())
        pd.testing.assert_series_equal(out[self.H_DEN], summary[self.H_DEN])

    def test_hri_is_left_raw_without_its_model(self, monkeypatch):
        from src.model.booked_shrinkage import shrink_booked_summary

        summary, loans, inference = self._inputs(monkeypatch, with_hri_model=False)

        out = shrink_booked_summary(summary, loans, inference, VARIABLES, 25.0)

        assert out[NUM].iloc[0] > 0
        pd.testing.assert_series_equal(out[self.H_NUM], summary[self.H_NUM])

    def test_a_model_without_signal_gives_a_flat_prior(self, monkeypatch):
        from src.model import booked_shrinkage

        cells = pd.DataFrame({"v0": [1, 2], "v1": [1, 1]})
        inference = {"hri_inference": {"best_model_info": {"model": object(), "cv_mean_r2": -0.2}}}

        rates = booked_shrinkage._hri_model_rates(cells, inference, VARIABLES)

        np.testing.assert_array_equal(rates, np.ones(2))
