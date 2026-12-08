"""MR re-optimisation in a run optimised on HRI.

It was disabled (the MR period always kept the main mask) because the re-solve was written for b2.
It now solves on the MR surface of the selected indicator, at the level the main policy reached.
"""

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from src.analysis.mr_pipeline import _rebase_mr_repesca_hri, _reoptimize_mr_mask_after_recalibration
from src.core.config import PreprocessingSettings
from src.optimize.optimization_utils import CellGrid

VARIABLES = ["sc_octroi_new_clus", "new_efx_clus"]
B2 = ["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"]
HRI = ["h_num_h6", "h_den_h6"]


def _settings(**overrides):
    base = dict(
        keep_vars=["mis_date"], indicators=B2 + HRI, segment_filter="seg_a",
        date_ini_book_obs="2024-01-01", date_fin_book_obs="2024-06-30", variables=VARIABLES,
        octroi_bins=[-float("inf"), 1.5, float("inf")], efx_bins=[-float("inf"), 1.5, float("inf")],
        risk_indicator="hri_h6", optimum_hri=1.0,
    )  # fmt: skip
    base.update(overrides)
    return PreprocessingSettings(**base)


def _mr_summary(hri: bool = True) -> pd.DataFrame:
    """2x2 MR cells. b2 is flat (1.4%); the HRI is bad in the cell (2, 2) only (5% vs 0.5%)."""
    df = pd.DataFrame(
        {
            "sc_octroi_new_clus": [1, 2, 1, 2],
            "new_efx_clus": [1, 1, 2, 2],
            "oa_amt_h0": [1000.0, 1000.0, 1000.0, 1000.0],
            "todu_30ever_h6": [2.0, 2.0, 2.0, 2.0],
            "todu_amt_pile_h6": [1000.0, 1000.0, 1000.0, 1000.0],
        }
    )
    if hri:
        df["h_num_h6"] = [5.0, 5.0, 5.0, 50.0]
        df["h_den_h6"] = [1000.0, 1000.0, 1000.0, 1000.0]
    return df


@pytest.fixture
def main_policy():
    grid = CellGrid.from_summary(_mr_summary(), VARIABLES)
    return (
        grid,
        np.ones(len(grid.cell_data), dtype=int),
        pd.DataFrame({"sol_fac": [0], "b2_ever_h6": [1.4], "hri_h6": [0.6]}),
    )


def _hri_of(grid, mask) -> float:
    cells = grid.cell_data[np.asarray(mask).astype(bool)]
    return 100.0 * cells["h_num_h6"].sum() / cells["h_den_h6"].sum()


class TestHriRun:
    def test_resolves_on_the_hri_surface_at_the_level_the_main_policy_reached(self, main_policy):
        grid, mask, opt = main_policy
        assert _hri_of(grid, mask) > 0.6  # the main mask on the MR cohort: 1.625%
        new_mask, new_grid, _ = _reoptimize_mr_mask_after_recalibration(
            _mr_summary(), _settings(), opt, mask, grid, False
        )
        assert new_mask is not mask
        assert _hri_of(new_grid, new_mask) <= 0.6 + 1e-9
        assert new_mask.sum() == 3  # only the bad HRI cell leaves; b2 could not tell the cells apart

    def test_does_not_wait_for_the_b2_recalibration(self, monkeypatch, main_policy):
        grid, mask, opt = main_policy
        calls = []
        monkeypatch.setattr(
            "src.optimize.optimization_utils.milp_solve_cutoffs", lambda *a, **k: (calls.append(k), mask.copy())[1]
        )
        for recalibrated in (False, True):
            _reoptimize_mr_mask_after_recalibration(_mr_summary(), _settings(), opt, mask, grid, recalibrated)
        assert len(calls) == 2
        assert all(
            k["risk_num_col"] == "h_num_h6" and k["risk_den_col"] == "h_den_h6" and k["multiplier"] == 1.0
            for k in calls
        )
        assert all(k["target_risk"] == pytest.approx(0.6) for k in calls)
        assert all(k["swapin_risk_multiplier"] == 7.0 for k in calls)  # the b2 cap keeps its b2 units
        assert all("max_swapin_hri" in k for k in calls)  # the HRI-unit cap reaches the MR solve too

    def test_target_falls_back_to_the_configured_hri(self, monkeypatch, main_policy):
        grid, mask, _ = main_policy
        calls = []
        monkeypatch.setattr(
            "src.optimize.optimization_utils.milp_solve_cutoffs", lambda *a, **k: (calls.append(k), mask.copy())[1]
        )
        _reoptimize_mr_mask_after_recalibration(
            _mr_summary(), _settings(), pd.DataFrame({"sol_fac": [0]}), mask, grid, False
        )
        assert calls[0]["target_risk"] == pytest.approx(1.0)

    @pytest.mark.parametrize("overrides", [{"mr_reoptimize_cutoffs": False},
                                           {"fixed_cutoffs": {"sc_octroi_new_clus": [1.0, 2.0], "new_efx_clus": [2, 2]}},
                                           {"baseline_mode": True}])  # fmt: skip
    def test_a_frozen_policy_stays_frozen(self, monkeypatch, main_policy, overrides):
        grid, mask, opt = main_policy
        called = []
        monkeypatch.setattr("src.optimize.optimization_utils.milp_solve_cutoffs", lambda *a, **k: called.append(1))
        out_mask, out_grid, _ = _reoptimize_mr_mask_after_recalibration(
            _mr_summary(), _settings(**overrides), opt, mask, grid, True
        )
        assert not called and out_mask is mask and out_grid is grid

    def test_no_matured_hri_in_the_cohort_keeps_the_main_mask_and_says_so(self, monkeypatch, main_policy):
        grid, mask, opt = main_policy
        called, seen = [], []
        monkeypatch.setattr("src.optimize.optimization_utils.milp_solve_cutoffs", lambda *a, **k: called.append(1))
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
        try:
            empty = _mr_summary().assign(h_num_h6=0.0, h_den_h6=0.0)
            for summary in (_mr_summary(hri=False), empty):
                out_mask, _, _ = _reoptimize_mr_mask_after_recalibration(summary, _settings(), opt, mask, grid, True)
                assert out_mask is mask
        finally:
            logger.remove(sink)
        assert not called
        assert sum("no matured hri_h6 exposure" in m for m in seen) == 2

    def test_an_infeasible_solve_keeps_the_main_mask(self, main_policy):
        grid, mask, opt = main_policy
        out_mask, _, _ = _reoptimize_mr_mask_after_recalibration(
            _mr_summary(), _settings(), opt.assign(hri_h6=0.01), mask, grid, False
        )
        assert out_mask is mask


class TestB2RunUnchanged:
    def test_solves_on_b2_only_after_the_recalibration(self, monkeypatch, main_policy):
        grid, mask, opt = main_policy
        calls = []
        monkeypatch.setattr(
            "src.optimize.optimization_utils.milp_solve_cutoffs", lambda *a, **k: (calls.append(k), mask.copy())[1]
        )
        settings = _settings(risk_indicator="b2_ever_h6", optimum_hri=None)
        out_mask, _, _ = _reoptimize_mr_mask_after_recalibration(_mr_summary(), settings, opt, mask, grid, False)
        assert not calls and out_mask is mask
        _reoptimize_mr_mask_after_recalibration(_mr_summary(), settings, opt, mask, grid, True)
        assert len(calls) == 1
        assert (calls[0]["risk_num_col"], calls[0]["risk_den_col"], calls[0]["multiplier"]) == (
            "todu_30ever_h6",
            "todu_amt_pile_h6",
            7.0,
        )
        assert calls[0]["target_risk"] == pytest.approx(1.4)


class TestRepescaOnTheMaturedBasis:
    @staticmethod
    def _cells(booked_den):
        return pd.DataFrame({
            "h_num_h6_boo": [1.0, 2.0], "h_den_h6_boo": booked_den, "oa_amt_h0_boo": [100.0, 100.0],
            "h_num_h6_rep": [4.0, 8.0], "h_den_h6_rep": [100.0, 100.0], "oa_amt_h0_rep": [100.0, 100.0],
            "h_num_h6": [5.0, 10.0], "h_den_h6": [150.0, 150.0],
        })  # fmt: skip

    def test_weight_follows_the_matured_share_and_the_rate_is_kept(self):
        cells = self._cells([50.0, 50.0])  # half of the booked exposure has matured
        out = _rebase_mr_repesca_hri(cells)
        assert out["h_den_h6_rep"].tolist() == [50.0, 50.0]
        assert (out["h_num_h6_rep"] / out["h_den_h6_rep"]).tolist() == (
            cells["h_num_h6_rep"] / cells["h_den_h6_rep"]
        ).tolist()
        assert out["h_den_h6"].tolist() == [100.0, 100.0] and out["h_num_h6"].tolist() == [3.0, 6.0]
        assert cells["h_den_h6_rep"].tolist() == [100.0, 100.0]  # the input is not modified

    def test_fully_matured_cohort_is_untouched(self):
        cells = self._cells([100.0, 100.0])
        assert _rebase_mr_repesca_hri(cells) is cells

    @pytest.mark.parametrize("drop", ["h_num_h6_rep", "h_den_h6_boo"])
    def test_a_summary_without_the_pair_is_untouched(self, drop):
        cells = self._cells([50.0, 50.0]).drop(columns=drop)
        assert _rebase_mr_repesca_hri(cells) is cells

    def test_no_modelled_hri_is_untouched(self):
        cells = self._cells([50.0, 50.0]).assign(h_num_h6_rep=0.0, h_den_h6_rep=0.0)
        assert _rebase_mr_repesca_hri(cells) is cells
