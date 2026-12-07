"""Confidence interval of the HRI of the proposed policy.

The bootstrap only knew the b2 pair, so an HRI-optimised run decorated its headline with an
interval of a different indicator. The HRI numerator is sparse by design (NaN = no event),
which the b2 completeness rule would read as 'outcome missing'.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.bootstrap import _ShrinkageBootstrapContext, calculate_bootstrap_intervals
from src.core.risk_indicators import B2_H6, HRI_H6
from src.model.booked_shrinkage import CellShrinkage, build_hri_cell_shrinkage
from src.optimize.optimization_utils import CellGrid, CutoffSpec

VARIABLES = ["v0", "v1"]


def _loans(seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for v0, v1, n, p_event in ((1, 1, 400, 0.02), (1, 2, 400, 0.04), (2, 1, 300, 0.10), (2, 2, 300, 0.20)):
        for _ in range(n):
            event = rng.rand() < p_event
            rows.append((v0, v1, 1000.0, 1000.0 if event else 0.0, 6000.0, 900.0 if event else np.nan, 1000.0))
    loans = pd.DataFrame(
        rows, columns=["v0", "v1", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"]
    )
    loans.loc[loans.index[::50], "h_den_h6"] = np.nan  # immature loans: no HRI exposure yet
    loans.loc[loans["h_den_h6"].isna(), "h_num_h6"] = np.nan
    return loans


def _grid_and_mask(loans: pd.DataFrame) -> tuple[CellGrid, np.ndarray]:
    cells = loans.groupby(VARIABLES, as_index=False)[["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"]].sum()
    grid = CellGrid.from_summary(cells, VARIABLES)
    return grid, np.array([1 if combo[0] == 1 else 0 for combo in grid.cell_index])


def _accepted_hri(loans: pd.DataFrame) -> float:
    kept = loans[loans["v0"] == 1]
    return 100 * kept["h_num_h6"].sum() / kept["h_den_h6"].sum()


class TestIndicator:
    def test_hri_numerator_is_declared_sparse(self):
        assert HRI_H6.sparse_numerator is True
        assert B2_H6.sparse_numerator is False

    def test_interval_brackets_the_realised_hri(self):
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        point = _accepted_hri(loans)

        ci = calculate_bootstrap_intervals(
            loans, mask=mask, grid=grid, variables=VARIABLES, multiplier=1.0, n_bootstraps=200, indicator=HRI_H6
        )

        assert ci["risk_ci_basis"] == "booked_realized"
        assert 0 < ci["risk_ci_lower"] < point < ci["risk_ci_upper"]
        # Reading a missing numerator as a missing outcome would keep only the loans with an event (90%).
        assert ci["risk_ci_upper"] < 10

    def test_b2_replicate_matches_the_joint_completeness_rule(self):
        """The b2 worker, replicate by replicate, against the rule written out by hand: a loan
        with either side of the pair missing leaves both sums."""
        from src.analysis.bootstrap import _bootstrap_worker

        loans = _loans()
        loans.loc[loans.index[::7], "todu_30ever_h6"] = np.nan
        loans.loc[loans.index[3::11], "todu_amt_pile_h6"] = np.nan
        grid, mask = _grid_and_mask(loans)
        spec = CutoffSpec.from_mask(mask, grid)

        for seed in (1, 2, 3):
            sample = loans.sample(frac=1.0, replace=True, random_state=seed)
            kept = sample[spec.classify(sample)]
            complete = kept["todu_30ever_h6"].notna() & kept["todu_amt_pile_h6"].notna()
            expected = 7 * kept.loc[complete, "todu_30ever_h6"].sum() / kept.loc[complete, "todu_amt_pile_h6"].sum()

            production, blended, booked = _bootstrap_worker(loans, spec, 7, random_state=seed)

            assert booked == pytest.approx(expected, abs=1e-6)
            assert production == pytest.approx(kept["oa_amt_h0"].sum())
            assert np.isnan(blended)

    def test_missing_columns_are_an_error(self):
        loans = _loans().drop(columns=["h_num_h6", "h_den_h6"])
        grid, mask = _grid_and_mask(loans)

        with pytest.raises(ValueError, match="h_num_h6"):
            calculate_bootstrap_intervals(loans, mask=mask, grid=grid, variables=VARIABLES, indicator=HRI_H6)


class TestRejectInferredComponent:
    @staticmethod
    def _rep(loans: pd.DataFrame, hri_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        rejected = loans[VARIABLES].assign(oa_amt_h0=500.0).iloc[::3]
        rep = rejected.groupby(VARIABLES, as_index=False)["oa_amt_h0"].sum()
        rep = rep.rename(columns={"oa_amt_h0": "oa_amt_h0_rep"})
        rep["todu_30ever_h6_rep"] = 0.0
        rep["todu_amt_pile_h6_rep"] = rep["oa_amt_h0_rep"] * 6
        rep["h_den_h6_rep"] = rep["oa_amt_h0_rep"] if hri_rate > 0 else 0.0
        rep["h_num_h6_rep"] = rep["h_den_h6_rep"] * hri_rate
        return rejected, rep

    def test_modelled_hri_of_the_rejected_demand_enters_the_interval(self):
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        rejected, rep = self._rep(loans, hri_rate=0.5)
        kwargs = {"mask": mask, "grid": grid, "variables": VARIABLES, "multiplier": 1.0, "n_bootstraps": 100}

        booked = calculate_bootstrap_intervals(loans, **kwargs, indicator=HRI_H6)
        blended = calculate_bootstrap_intervals(
            loans, **kwargs, indicator=HRI_H6, rejected_loans=rejected, rep_cells=rep
        )

        assert blended["risk_ci_basis"] == "blended_booked_plus_ri"
        assert blended["risk_ci_lower"] > booked["risk_ci_upper"]  # rejected demand at 50% lifts the blend

    def test_without_a_modelled_hri_the_basis_is_the_booked_one(self):
        """A b2-optimised run carries zeros in h_*_rep: its HRI headline is booked only."""
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        rejected, rep = self._rep(loans, hri_rate=0.0)
        kwargs = {"mask": mask, "grid": grid, "variables": VARIABLES, "multiplier": 1.0, "n_bootstraps": 100}

        booked = calculate_bootstrap_intervals(loans, **kwargs, indicator=HRI_H6)
        with_rep = calculate_bootstrap_intervals(
            loans, **kwargs, indicator=HRI_H6, rejected_loans=rejected, rep_cells=rep
        )

        assert with_rep["risk_ci_basis"] == "booked_realized"
        assert with_rep["risk_ci_lower"] == pytest.approx(booked["risk_ci_lower"])
        assert with_rep["risk_ci_upper"] == pytest.approx(booked["risk_ci_upper"])


class TestShrunkBasis:
    def test_unresampled_loans_reproduce_the_shrunk_hri_numerators(self):
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        shrinkage = CellShrinkage(np.arange(1.0, grid.n_cells + 1), 25.0)
        with_outcome = loans[loans["h_den_h6"].notna()].assign(n=1, h_num_h6=lambda d: d["h_num_h6"].fillna(0.0))
        cells = with_outcome.groupby(VARIABLES)[["h_num_h6", "h_den_h6", "n"]].sum()
        cells = cells.reindex(pd.MultiIndex.from_tuples(list(grid.cell_index)))
        expected = shrinkage.apply(cells["h_num_h6"], cells["h_den_h6"], cells["n"])

        ctx = _ShrinkageBootstrapContext(shrinkage, grid, CutoffSpec.from_mask(mask, grid), HRI_H6)
        num, den = ctx.accepted_sums(ctx.with_positions(loans))

        assert num == pytest.approx(expected[mask == 1].sum())
        assert den == pytest.approx(cells["h_den_h6"].to_numpy()[mask == 1].sum())

    def test_interval_is_labelled_shrunk(self):
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        shrinkage = CellShrinkage(np.arange(1.0, grid.n_cells + 1), 25.0)

        ci = calculate_bootstrap_intervals(
            loans,
            mask=mask,
            grid=grid,
            variables=VARIABLES,
            multiplier=1.0,
            n_bootstraps=50,
            indicator=HRI_H6,
            shrinkage=shrinkage,
        )

        assert ci["risk_ci_basis"] == "shrunk_booked"

    def test_no_hri_shrinkage_without_the_hri_model(self):
        loans = _loans()
        grid, _ = _grid_and_mask(loans)

        assert build_hri_cell_shrinkage(grid, {"best_model_info": {}}, 25.0) is None
        assert build_hri_cell_shrinkage(grid, {"hri_inference": {"x": 1}}, 0.0) is None

    def test_hri_shrinkage_uses_the_hri_model_rates(self, monkeypatch):
        from src.model import booked_shrinkage

        loans = _loans()
        grid, _ = _grid_and_mask(loans)
        rates = np.arange(1.0, grid.n_cells + 1)
        monkeypatch.setattr(booked_shrinkage, "_hri_model_rates", lambda cells, ri, variables: rates)

        shrinkage = build_hri_cell_shrinkage(grid, {"hri_inference": {"x": 1}}, 25.0)

        np.testing.assert_array_equal(shrinkage.model_rate, rates)
        assert shrinkage.prior_strength == 25.0


class TestScenarioWiring:
    def test_no_interval_without_hri_columns(self):
        from src.pipeline.scenarios import _hri_interval

        loans = _loans().drop(columns=["h_num_h6", "h_den_h6"])

        assert _hri_interval(loans, shrinkage=None, bootstrap_kwargs={}) == {}

    def test_interval_keys_are_renamed(self):
        from src.pipeline.scenarios import _hri_interval

        loans = _loans()
        grid, mask = _grid_and_mask(loans)

        ci = _hri_interval(
            loans,
            shrinkage=None,
            bootstrap_kwargs={"mask": mask, "grid": grid, "variables": VARIABLES, "n_bootstraps": 50},
        )

        assert set(ci) == {"hri_ci_lower", "hri_ci_upper", "hri_ci_basis"}
        assert ci["hri_ci_lower"] < _accepted_hri(loans) < ci["hri_ci_upper"]

    def test_no_interval_without_loans(self):
        from src.pipeline.scenarios import _hri_interval

        assert _hri_interval(_loans().iloc[:0], shrinkage=None, bootstrap_kwargs={}) == {}

    def test_a_failure_does_not_stop_the_segment(self, monkeypatch):
        from src.pipeline import scenarios

        def boom(*args, **kwargs):
            raise RuntimeError("no")

        monkeypatch.setattr(scenarios, "calculate_bootstrap_intervals", boom)

        assert scenarios._hri_interval(_loans(), shrinkage=None, bootstrap_kwargs={}) == {}


class TestConsolidation:
    @staticmethod
    def _metrics(h_num: float, h_den: float, lower: float | None, upper: float | None) -> dict:
        empty = {"production": 0.0, "todu_30ever_h6": 0.0, "todu_amt_pile_h6": 0.0}
        optimum = {"production": 100.0, "todu_30ever_h6": 1.0, "todu_amt_pile_h6": 700.0}
        optimum |= {"h_num_h6": h_num, "h_den_h6": h_den}
        if lower is not None:
            optimum |= {"hri_ci_lower": lower, "hri_ci_upper": upper}
        return {"actual": dict(empty), "optimum": optimum, "swap_in": dict(empty), "swap_out": dict(empty)}

    def test_segments_combine_around_the_aggregated_hri(self):
        from src.report.consolidation import aggregate_metrics

        agg = aggregate_metrics(
            [self._metrics(1.0, 100.0, 0.8, 1.2), self._metrics(6.0, 300.0, 1.6, 2.4)], multiplier=7
        )

        point = 100 * 7.0 / 400.0
        half = 1.96 * np.sqrt((0.25 * 0.4 / 3.92) ** 2 + (0.75 * 0.8 / 3.92) ** 2)
        assert agg["optimum"]["hri_ci_lower"] == pytest.approx(point - half)
        assert agg["optimum"]["hri_ci_upper"] == pytest.approx(point + half)

    def test_no_interval_when_no_segment_has_one(self):
        from src.report.consolidation import aggregate_metrics

        agg = aggregate_metrics([self._metrics(1.0, 100.0, None, None)], multiplier=7)

        assert np.isnan(agg["optimum"]["hri_ci_lower"])
        assert np.isnan(agg["optimum"]["hri_ci_upper"])

    def test_no_band_when_a_segment_with_hri_exposure_has_no_interval(self):
        from src.report.consolidation import aggregate_metrics

        agg = aggregate_metrics(
            [self._metrics(1.0, 100.0, 0.8, 1.2), self._metrics(6.0, 300.0, None, None)], multiplier=7
        )

        assert np.isnan(agg["optimum"]["hri_ci_lower"])

    def test_a_segment_without_hri_does_not_remove_the_band(self):
        from src.report.consolidation import aggregate_metrics

        agg = aggregate_metrics(
            [self._metrics(1.0, 100.0, 0.8, 1.2), self._metrics(0.0, 0.0, None, None)], multiplier=7
        )

        assert agg["optimum"]["hri_ci_lower"] == pytest.approx(0.8)
        assert agg["optimum"]["hri_ci_upper"] == pytest.approx(1.2)

    def test_interval_is_read_from_the_summary_table(self):
        from src.report import consolidation

        table = pd.DataFrame(
            {
                "Metric": ["Actual", "Swap-in", "Swap-out", "Optimum selected"],
                "Risk (%)": [2.0, 2.1, 3.3, 1.1],
                "Production (€)": [100.0, 5.0, 40.0, 65.0],
                "todu_30ever_h6": [2.0, 0.1, 1.3, 0.8],
                "todu_amt_pile_h6": [700.0, 35.0, 280.0, 455.0],
                "h_num_h6": [1.6, 0.1, 1.0, 0.6],
                "h_den_h6": [100.0, 5.0, 40.0, 65.0],
                "hri_ci_lower": [np.nan, np.nan, np.nan, 0.7],
                "hri_ci_upper": [np.nan, np.nan, np.nan, 1.2],
            }
        )
        metrics = consolidation.extract_metrics_from_table(table)

        assert (metrics["optimum"]["hri_ci_lower"], metrics["optimum"]["hri_ci_upper"]) == (0.7, 1.2)

    def test_exported_only_with_hri(self):
        from src.report.consolidation import ConsolidatedMetrics

        base = {"group_name": "g", "period": "main", "scenario": "base", "segments": ["s"]}
        with_hri = ConsolidatedMetrics(
            **base, optimum_h_num_h6=1.0, optimum_h_den_h6=100.0, optimum_hri_ci_lower=0.8, optimum_hri_ci_upper=1.2
        ).to_dict()
        without = ConsolidatedMetrics(**base).to_dict()

        assert (with_hri["hri_ci_lower"], with_hri["hri_ci_upper"]) == (0.8, 1.2)
        assert "hri_ci_lower" not in without


class TestMrPeriod:
    """The later (MR) cohort had no HRI interval: the frozen policy's HRI there was a bare point."""

    @staticmethod
    def _demand(loans: pd.DataFrame) -> pd.DataFrame:
        booked = loans.assign(status_name="booked", reject_reason=None)
        rejected = pd.DataFrame(
            {"v0": [2] * 40, "v1": [2] * 40, "oa_amt_h0": [1000.0] * 40, "status_name": "rejected",
             "reject_reason": "09-score"}
        )  # fmt: skip
        return pd.concat([booked, rejected], ignore_index=True)

    def test_interval_brackets_the_realised_hri_of_the_frozen_policy(self):
        from src.analysis.mr_pipeline import mr_hri_interval

        loans = _loans(seed=7)
        grid, mask = _grid_and_mask(loans)
        ci = mr_hri_interval(self._demand(loans), pd.DataFrame(), mask, grid, VARIABLES, n_bootstraps=200)

        assert ci["hri_ci_basis"] == "booked_realized"  # no modelled HRI on the rejected demand
        assert 0 < ci["hri_ci_lower"] < _accepted_hri(loans) < ci["hri_ci_upper"]

    def test_modelled_hri_of_the_rejected_demand_enters_when_the_cells_carry_it(self):
        from src.analysis.mr_pipeline import mr_hri_interval

        loans = _loans(seed=7)
        grid, _ = _grid_and_mask(loans)
        accept_all = np.ones(grid.n_cells, dtype=int)
        rep_cells = pd.DataFrame(
            {"v0": [2], "v1": [2], "oa_amt_h0_rep": [40000.0], "h_num_h6_rep": [20000.0], "h_den_h6_rep": [40000.0]}
        )
        ci = mr_hri_interval(self._demand(loans), rep_cells, accept_all, grid, VARIABLES, n_bootstraps=100)
        assert ci["hri_ci_basis"] == "blended_booked_plus_ri"

    def test_no_interval_without_hri_or_without_a_policy(self):
        from src.analysis.mr_pipeline import mr_hri_interval

        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        demand = self._demand(loans)
        assert (
            mr_hri_interval(demand.drop(columns=["h_num_h6", "h_den_h6"]), pd.DataFrame(), mask, grid, VARIABLES) == {}
        )
        assert mr_hri_interval(demand, pd.DataFrame(), None, None, VARIABLES) == {}
        immature = demand.assign(h_num_h6=np.nan, h_den_h6=np.nan)  # nobody has matured: nothing to resample
        assert mr_hri_interval(immature, pd.DataFrame(), mask, grid, VARIABLES) == {}
        assert mr_hri_interval(demand[demand["status_name"] != "booked"], pd.DataFrame(), mask, grid, VARIABLES) == {}

    def test_a_failure_does_not_stop_the_period(self, monkeypatch):
        from src.analysis import bootstrap, mr_pipeline

        def boom(**_):
            raise RuntimeError("boom")

        monkeypatch.setattr(bootstrap, "calculate_bootstrap_intervals", boom)
        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        assert mr_pipeline.mr_hri_interval(self._demand(loans), pd.DataFrame(), mask, grid, VARIABLES) == {}

    def test_interval_lands_on_the_optimum_row_only(self):
        from src.analysis.mr_pipeline import _with_hri_interval

        table = pd.DataFrame({"Metric": ["Actual", "Optimum selected"], "HRI (%)": [1.5, 1.0]})
        out = _with_hri_interval(table, {"hri_ci_lower": 0.8, "hri_ci_upper": 1.2, "hri_ci_basis": "booked_realized"})
        assert out.loc[1, ["hri_ci_lower", "hri_ci_upper", "hri_ci_basis"]].tolist() == [0.8, 1.2, "booked_realized"]
        assert pd.isna(out.loc[0, "hri_ci_lower"]) and out.loc[0, "hri_ci_basis"] is None
        assert "hri_ci_lower" not in table.columns  # the input table is not modified
        assert list(_with_hri_interval(table, {}).columns) == ["Metric", "HRI (%)"]  # b2-only layout untouched

    def test_too_few_matured_loans_or_no_event_show_no_interval(self):
        """Three matured loans without an event resample to [0, 0]: certainty the data do not hold."""
        from src.analysis.mr_pipeline import MR_HRI_MIN_MATURED_LOANS, mr_hri_interval

        loans = _loans()
        grid, mask = _grid_and_mask(loans)
        few = loans.copy()
        few.loc[few.index[MR_HRI_MIN_MATURED_LOANS - 1 :], ["h_num_h6", "h_den_h6"]] = np.nan
        assert mr_hri_interval(self._demand(few), pd.DataFrame(), mask, grid, VARIABLES, n_bootstraps=50) == {}
        no_event = loans.assign(h_num_h6=np.nan)
        assert mr_hri_interval(self._demand(no_event), pd.DataFrame(), mask, grid, VARIABLES, n_bootstraps=50) == {}

    def test_warns_when_the_swap_in_cannot_be_resampled(self, caplog):
        from loguru import logger

        from src.analysis.mr_pipeline import mr_hri_interval

        loans = _loans(seed=7)
        grid, mask = _grid_and_mask(loans)
        rep_cells = pd.DataFrame(
            {"v0": [1], "v1": [1], "oa_amt_h0_rep": [4e4], "h_num_h6_rep": [2e3], "h_den_h6_rep": [4e4]}
        )
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            ci = mr_hri_interval(
                self._demand(loans).drop(columns="reject_reason"), rep_cells, mask, grid, VARIABLES, n_bootstraps=50
            )
        finally:
            logger.remove(sink)
        assert ci["hri_ci_basis"] == "booked_realized"
        assert any("booked loans only" in str(m) for m in messages)

    def test_summary_table_on_disk_carries_the_interval(self, tmp_path):
        """Through `_write_mr_summary_table`: same mask, same cells, annual coefficient included."""
        from types import SimpleNamespace

        from src.analysis.mr_pipeline import _write_mr_summary_table
        from src.core.config import OutputPaths

        loans = _loans(seed=7)
        demand = self._demand(loans)
        booked_cells = loans.groupby(VARIABLES, as_index=False)[
            ["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"]
        ].sum()
        indicators = ["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"]
        cells = booked_cells.assign(
            **{f"{c}_boo": booked_cells[c] for c in indicators}, **{f"{c}_rep": 0.0 for c in indicators}
        )
        grid = CellGrid.from_summary(cells, VARIABLES)
        mask = np.array([1 if combo[0] == 1 else 0 for combo in grid.cell_index])
        output = OutputPaths(base_dir=tmp_path)
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        settings = SimpleNamespace(
            variables=VARIABLES, inv_vars=[], multiplier=7.0, multiplier_h3=None, baseline_mode=False, n_bootstraps=100
        )
        _write_mr_summary_table(
            data_demand_mr=demand, data_summary_desagregado_mr=cells, optimal_solution_df=pd.DataFrame({"sol_fac": [0]}),
            settings=settings, mask=mask, grid=grid, audit_mr_df=None, file_suffix="", output=output,
        )  # fmt: skip
        table = pd.read_csv(output.mr_risk_production_summary_csv(""))
        optimum = table[table["Metric"] == "Optimum selected"].iloc[0]
        assert optimum["hri_ci_lower"] < optimum["HRI (%)"] < optimum["hri_ci_upper"]
        assert optimum["HRI (%)"] == pytest.approx(_accepted_hri(loans), abs=1e-3)
        assert table.loc[table["Metric"] != "Optimum selected", "hri_ci_lower"].isna().all()
