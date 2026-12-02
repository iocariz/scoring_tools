"""Two defects found on the 2026-12-02 batch (new direct extract).

1. A floor inherited from another segment can pin cells that do not exist in this
   segment's cohort. The main optimisation dropped those vacuous pins; the sensitivity
   step passed them through, every solve was infeasible and the analysis came out empty.
2. With a frozen MR mask, the MR cohort can lack a whole bin value, so its grid is
   smaller than the main grid the mask was built on. The consolidated report then
   discarded the mask and fell back to a 2-variable rule that rejects everything.
"""

import numpy as np
import pandas as pd

from src.optimize.optimization_utils import CellGrid, drop_vacuous_must_accept, milp_solve_cutoffs
from src.report.consolidation import _mask_and_grid

VARIABLES = ["v0", "v1"]


def _summary(rows: list[tuple[int, int, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[*VARIABLES, "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"])


def _grid_with_phantom_cell() -> CellGrid:
    # 2x2 grid; cell (2, 2) is absent from the cohort.
    return CellGrid.from_summary(
        _summary([(1, 1, 100.0, 0.0, 600.0), (1, 2, 100.0, 1.0, 600.0), (2, 1, 100.0, 5.0, 600.0)]), VARIABLES
    )


class TestVacuousFloorCells:
    def test_phantom_pin_is_dropped(self):
        grid = _grid_with_phantom_cell()
        phantom = grid.cell_index[(2, 2)]
        kept = grid.cell_index[(1, 1)]

        cleaned, conflicts = drop_vacuous_must_accept(grid, {phantom: 1, kept: 1})

        assert cleaned == {kept: 1}
        assert conflicts == []

    def test_cell_with_production_and_no_risk_evidence_stays_a_conflict(self):
        grid = CellGrid.from_summary(
            _summary(
                [
                    (1, 1, 100.0, 0.0, 600.0),
                    (1, 2, 100.0, 1.0, 600.0),
                    (2, 1, 100.0, 5.0, 600.0),
                    (2, 2, 50.0, 0.0, 0.0),
                ]
            ),
            VARIABLES,
        )
        pinned = grid.cell_index[(2, 2)]

        cleaned, conflicts = drop_vacuous_must_accept(grid, {pinned: 1})

        assert cleaned == {pinned: 1}
        assert conflicts == [pinned]

    def test_must_reject_pins_and_empty_input_are_untouched(self):
        grid = _grid_with_phantom_cell()
        phantom = grid.cell_index[(2, 2)]

        assert drop_vacuous_must_accept(grid, {phantom: 0}) == ({phantom: 0}, [])
        assert drop_vacuous_must_accept(grid, None) == (None, [])

    def test_solve_is_feasible_once_the_phantom_pin_is_dropped(self):
        grid = _grid_with_phantom_cell()
        pins = {grid.cell_index[(2, 2)]: 1, grid.cell_index[(1, 1)]: 1}

        assert milp_solve_cutoffs(grid, 5.0, [], 7.0, fixed_cells=pins) is None  # the defect
        cleaned, _ = drop_vacuous_must_accept(grid, pins)
        assert milp_solve_cutoffs(grid, 5.0, [], 7.0, fixed_cells=cleaned) is not None

    def test_sensitivity_phase_cleans_the_pins(self):
        import inspect

        from src.pipeline import sensitivity

        assert "drop_vacuous_must_accept" in inspect.getsource(sensitivity.run_sensitivity_phase)


class TestFrozenMaskOnSmallerMrGrid:
    def test_mask_built_on_the_main_grid_is_applied_by_coordinates(self, tmp_path):
        main = _summary([(1, 1, 1.0, 0.0, 1.0), (1, 2, 1.0, 0.0, 1.0), (2, 1, 1.0, 0.0, 1.0), (2, 2, 1.0, 0.0, 1.0)])
        main_path = tmp_path / "main.csv"
        main.to_csv(main_path, index=False)
        main_grid = CellGrid.from_summary(main, VARIABLES)
        mask = np.zeros(main_grid.n_cells, dtype=int)
        mask[main_grid.cell_index[(1, 1)]] = 1
        mask[main_grid.cell_index[(2, 1)]] = 1
        df_opt = pd.DataFrame({"acceptance_mask": [",".join(str(v) for v in mask)]})
        # The MR cohort has no record with v1 == 2: its own grid is 2x1.
        mr = _summary([(1, 1, 1.0, 0.0, 1.0), (2, 1, 1.0, 0.0, 1.0)])

        got_mask, got_grid = _mask_and_grid(df_opt, mr, VARIABLES, "seg", fallback_summary_path=main_path)

        assert got_mask is not None and len(got_mask) == got_grid.n_cells == 4
        from src.optimize.optimization_utils import classify_by_mask

        assert classify_by_mask(mr, got_mask, got_grid).tolist() == [True, True]

    def test_no_fallback_means_no_mask(self, tmp_path):
        df_opt = pd.DataFrame({"acceptance_mask": ["1,0,1,0"]})
        mr = _summary([(1, 1, 1.0, 0.0, 1.0), (2, 1, 1.0, 0.0, 1.0)])

        assert _mask_and_grid(df_opt, mr, VARIABLES, "seg", fallback_summary_path=tmp_path / "absent.csv") == (
            None,
            None,
        )

    def test_matching_grid_is_used_directly(self):
        mr = _summary([(1, 1, 1.0, 0.0, 1.0), (2, 1, 1.0, 0.0, 1.0)])
        df_opt = pd.DataFrame({"acceptance_mask": ["1,0"]})

        got_mask, got_grid = _mask_and_grid(df_opt, mr, VARIABLES, "seg")

        assert list(got_mask) == [1, 0] and got_grid.n_cells == 2

    def test_malformed_mask_is_no_mask_not_a_crash(self):
        mr = _summary([(1, 1, 1.0, 0.0, 1.0), (2, 1, 1.0, 0.0, 1.0)])

        assert _mask_and_grid(pd.DataFrame({"acceptance_mask": ["1,x"]}), mr, VARIABLES, "seg") == (None, None)
        assert _mask_and_grid(pd.DataFrame({"acceptance_mask": ["1,0"]}), mr, ["absent"], "seg") == (None, None)

    def test_mr_tables_are_skipped_without_a_mask_even_with_two_variables(self):
        import inspect

        from src.report import consolidation

        assert 'period == "mr"' in inspect.getsource(consolidation._build_income_bin_tables)
