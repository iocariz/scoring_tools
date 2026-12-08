"""`max_swapin_hri`: the swap-in risk cap in HRI units, for a run optimised on HRI.

`max_swapin_risk` is a b2-unit knob and stays one; an HRI run had no way to cap the HRI of what it
swaps in.
"""

import numpy as np
import pandas as pd
import pytest
from loguru import logger
from pydantic import ValidationError

from src.optimize.optimization_utils import CellGrid, milp_solve_cutoffs, trace_pareto_frontier
from tests.test_pipeline_phases import make_settings

VARIABLES = ["var0", "var1"]
HRI = {"risk_num_col": "h_num_h6", "risk_den_col": "h_den_h6"}


def _summary(with_rep_hri: bool = True) -> pd.DataFrame:
    """3x4 grid; the rejected demand's HRI worsens with var0 (0.5% → 6%)."""
    rows = []
    for i in range(1, 4):
        for j in range(1, 5):
            booked_den, rep_den = 1000.0, 400.0
            rep_rate = {1: 0.005, 2: 0.02, 3: 0.06}[i]
            row = {
                "var0": i, "var1": j,
                "oa_amt_h0_boo": 100.0, "oa_amt_h0_rep": 40.0, "oa_amt_h0": 140.0,
                "h_num_h6_boo": 0.005 * booked_den, "h_den_h6_boo": booked_den,
                "todu_30ever_h6_boo": 1.0, "todu_amt_pile_h6_boo": booked_den,
                "todu_30ever_h6_rep": 0.4, "todu_amt_pile_h6_rep": rep_den,
            }  # fmt: skip
            if with_rep_hri:
                row |= {"h_num_h6_rep": rep_rate * rep_den, "h_den_h6_rep": rep_den}
            row["h_num_h6"] = row["h_num_h6_boo"] + row.get("h_num_h6_rep", 0.0)
            row["h_den_h6"] = row["h_den_h6_boo"] + row.get("h_den_h6_rep", 0.0)
            row["todu_30ever_h6"] = row["todu_30ever_h6_boo"] + row["todu_30ever_h6_rep"]
            row["todu_amt_pile_h6"] = row["todu_amt_pile_h6_boo"] + row["todu_amt_pile_h6_rep"]
            rows.append(row)
    return pd.DataFrame(rows)


def _swapin_hri(grid: CellGrid, mask: np.ndarray) -> float:
    cells = grid.cell_data[mask.astype(bool)]
    return 100.0 * cells["h_num_h6_rep"].sum() / cells["h_den_h6_rep"].sum()


class TestMilp:
    def test_the_cap_binds_on_the_swapin_hri(self):
        grid = CellGrid.from_summary(_summary(), VARIABLES)
        free = milp_solve_cutoffs(grid, 50.0, [], 1.0, **HRI)
        capped = milp_solve_cutoffs(grid, 50.0, [], 1.0, max_swapin_hri=1.5, **HRI)
        assert _swapin_hri(grid, free) > 1.5  # everything accepted: (6 + 2 + 0.5) / 3
        assert _swapin_hri(grid, capped) <= 1.5 + 1e-9
        assert 0 < capped.sum() < free.sum()

    def test_the_b2_cap_does_not_look_at_the_hri(self):
        grid = CellGrid.from_summary(_summary(), VARIABLES)
        free = milp_solve_cutoffs(grid, 50.0, [], 1.0, **HRI)
        b2_capped = milp_solve_cutoffs(grid, 50.0, [], 1.0, max_swapin_risk=1.5, swapin_risk_multiplier=7.0, **HRI)
        assert np.array_equal(free, b2_capped)  # swap-in b2 is 0.7% everywhere

    def test_no_cap_changes_nothing(self):
        grid = CellGrid.from_summary(_summary(), VARIABLES)
        assert np.array_equal(
            milp_solve_cutoffs(grid, 50.0, [], 1.0, **HRI),
            milp_solve_cutoffs(grid, 50.0, [], 1.0, max_swapin_hri=None, **HRI),
        )


class TestFrontier:
    def _trace(self, summary, **kw):
        return trace_pareto_frontier(
            data_summary_desagregado=summary, variables=VARIABLES, inv_vars=[], multiplier=7.0,
            indicators=["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"], n_points=5,
            risk_num_col="h_num_h6", risk_den_col="h_den_h6", target_multiplier=1.0, show_progress=False, **kw,
        )  # fmt: skip

    def test_every_frontier_point_respects_the_cap(self):
        _, grid, masks = self._trace(_summary(), max_swapin_hri=1.5)
        assert len(masks) > 0
        assert all(_swapin_hri(grid, m) <= 1.5 + 1e-9 for m in masks if m.sum() > 0)

    def test_a_cap_that_cannot_bind_is_warned(self):
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
        try:
            self._trace(_summary(with_rep_hri=False), max_swapin_hri=1.5)
        finally:
            logger.remove(sink)
        assert any("max_swapin_hri=1.5" in m and "NOT be enforced" in m for m in seen)


class TestConfig:
    def test_refused_outside_an_hri_run(self):
        with pytest.raises(ValidationError, match="max_swapin_hri"):
            make_settings(max_swapin_hri=1.0)

    def test_accepted_in_an_hri_run_beside_the_b2_cap(self):
        indicators = ["oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"]
        settings = make_settings(risk_indicator="hri_h6", optimum_hri=0.95, indicators=indicators,
                                 max_swapin_hri=1.0, max_swapin_risk=3.0)  # fmt: skip
        assert (settings.max_swapin_hri, settings.max_swapin_risk) == (1.0, 3.0)
