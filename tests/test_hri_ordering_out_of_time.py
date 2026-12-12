"""Out-of-time check of the gain of ordering cells by HRI (2026-12-12)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.studies.hri import wording
from src.studies.hri.comparison import compare
from src.studies.hri.out_of_time import (
    load_cohorts,
    ordering_check,
    paired_difference,
    production_at_realised,
    read_group,
)
from tests.test_hri_comparison import VARIABLES, _write_run


def _loans(rows: list[tuple]) -> pd.DataFrame:
    """rows: (efx, date, status, events, n) — n loans of exposure 100, `events` of them with a loss of 100."""
    out = []
    for efx, when, status, events, n in rows:
        for i in range(n):
            out.append((efx, 1, 1, when, status, 100.0 if i < events else np.nan, 100.0))
    return pd.DataFrame(out, columns=[*VARIABLES, "mis_date", "status_name", "h_num_h6", "h_den_h6"])


LATER = [(4, "2025-09-01", "booked", 1, 100), (3, "2025-09-01", "booked", 2, 100), (2, "2025-10-01", "booked", 9, 100)]


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    window = 'date_ini_book_obs_mr = "2025-08-01"\ndate_fin_book_obs_mr = "2026-10-01"'
    _write_run(tmp_path, "A", [4, 3], "optimum_risk = 1.05")
    _write_run(tmp_path, "B", [4], f'optimum_risk = 1.05\nrisk_indicator = "hri_h6"\noptimum_hri = 0.85\n{window}')
    data = tmp_path / "B" / "seg" / "data"
    study = _loans([(4, "2025-01-01", "booked", 1, 100), (3, "2025-01-01", "booked", 1, 100)])
    study.drop(columns="mis_date").to_parquet(data / "data_booked.parquet")
    extra = [
        (4, "2025-09-01", "rejected", 0, 50),
        (4, "2025-01-01", "booked", 50, 50),
    ]  # not booked / before the window
    _loans(LATER + extra).to_parquet(data / "data_clean.parquet")
    return tmp_path


def test_the_later_cohort_is_the_booked_loans_of_the_mr_window(runs: Path):
    study, later = load_cohorts(runs / "B" / "seg", VARIABLES)

    assert len(later) == 300 and len(study) == 200
    assert later["h_num_h6"].notna().all()  # sparse numerator: missing = no event


def test_a_group_is_read_on_its_own_cells():
    later = _loans(LATER).assign(h_num_h6=lambda d: d["h_num_h6"].fillna(0))
    cells = pd.DataFrame([(2, 1, 1)], columns=VARIABLES)

    group = read_group(later, cells, VARIABLES)

    assert (group.loans, group.events) == (100, 9) and group.hri_pct == pytest.approx(9.0)
    assert np.isnan(read_group(later, cells.iloc[:0], VARIABLES).hri_pct)


def test_paired_difference_brackets_the_observed_gap():
    later = _loans(LATER).assign(h_num_h6=lambda d: d["h_num_h6"].fillna(0))
    efx = later["new_efx_clus"].to_numpy()

    diff = paired_difference(later, efx >= 3, efx >= 2)  # 1.5% vs 4.0%

    assert diff["lower"] < 2.5 < diff["upper"] and diff["lower"] > 0
    assert diff["share_b_worse"] > 0.95
    assert paired_difference(later, efx > 9, efx >= 2) is None


def test_production_at_a_realised_level_takes_the_best_point_under_it():
    ladder = pd.DataFrame(
        {
            "order": ["b2", "b2", "hri", "hri"],
            "production": [80.0, 100.0, 70.0, 120.0],
            "after_hri_pct": [0.90, 1.10, 0.95, 1.05],
        }
    )

    table = production_at_realised(ladder, [0.85, 0.95, 1.10])

    assert table["b2"].isna().iloc[0] and table["hri"].isna().iloc[0]
    assert table.iloc[1].tolist() == [0.95, 80.0, 70.0]
    assert table.iloc[2].tolist() == [1.10, 100.0, 120.0]


def test_the_check_reads_the_cells_each_ordering_alone_accepts(runs: Path):
    r = compare(runs, "seg")
    o = ordering_check(runs / "B" / "seg", r)

    assert o["later_loans"] == 300 and o["later_events"] == 12
    flags = r["surface"]
    assert o["only_hri"]["cells"] == int((~flags["in_b2"] & flags["in_equal"]).sum())
    assert o["only_b2"]["cells"] == int((flags["in_b2"] & ~flags["in_equal"]).sum())
    assert set(o["ladder"]["order"]) == {"b2", "hri"}
    assert list(o["at_realised"].columns) == ["cap", "b2", "hri"]


def test_the_check_is_skipped_without_loan_level_artifacts(runs: Path):
    r = compare(runs, "seg")
    (runs / "B" / "seg" / "data" / "data_clean.parquet").unlink()

    assert ordering_check(runs / "B" / "seg", r) is None
    assert ordering_check(runs / "B" / "seg", {**r, "equal": None}) is None


def test_deck_gains_the_slide_only_with_the_artifacts(runs: Path, tmp_path: Path):
    from pptx import Presentation

    from src.studies.hri.deck import build

    def slides(out: Path) -> list[str]:
        return [
            "\n".join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame)
            for slide in Presentation(str(out)).slides
        ]

    with_check = slides(build(runs, tmp_path / "a" / "hri.pptx", "seg", "pob", "periodo", today="12 dic 2026"))
    (runs / "B" / "seg" / "data" / "data_clean.parquet").unlink()
    without = slides(build(runs, tmp_path / "b" / "hri.pptx", "seg", "pob", "periodo", today="12 dic 2026"))

    assert len(with_check) == len(without) + 1
    assert any("A igual HRI posterior" in text for text in with_check)
    assert not any("A igual HRI posterior" in text for text in without)


class TestWording:
    @staticmethod
    def _check(b2: float, hri: float, added_after: float = 2.70, dropped_after: float = 2.07, lower: float = -0.10):
        from src.studies.hri.out_of_time import CellGroup

        def group(cells, before, after):
            return {"cells": cells, "before": CellGroup(900, 8, before), "after": CellGroup(615, 14, after)}

        return {
            "later_loans": 7879,
            "later_events": 163,
            "only_hri": group(19, 0.61, added_after),
            "only_b2": group(7, 2.13, dropped_after),
            "difference": {"lower": lower, "upper": 0.41, "share_b_worse": 0.86},
            "at_realised": pd.DataFrame({"cap": [0.90, 0.95], "b2": [np.nan, b2], "hri": [70.0, hri]}),
        }

    @staticmethod
    def _result():
        from types import SimpleNamespace as D

        return {"b2": D(mr_hri_pct=0.94), "equal": D(mr_hri_pct=1.07)}

    def test_title_follows_the_sign_at_the_first_comparable_level(self):
        assert wording.ordering_title(self._check(86.7, 77.6)).endswith("no da más producción")
        assert wording.ordering_title(self._check(86.7, 95.0)).endswith("HRI da más producción")
        assert wording.ordering_title(self._check(86.7, 86.9)).endswith("no cambia la producción")

    def test_title_without_a_comparable_level(self):
        o = self._check(np.nan, 77.6)
        assert "no se pueden comparar" in wording.ordering_title(o)

    def test_cells_sentence_follows_which_group_does_worse(self):
        assert "salen peor" in wording.ordering_cells(self._check(1, 1))[0]
        assert "salen mejor" in wording.ordering_cells(self._check(1, 1, added_after=1.0))[0]
        assert "2,70 %" in wording.ordering_cells(self._check(1, 1))[1]

    def test_an_interval_through_zero_is_not_called_conclusive(self):
        heading, text = wording.ordering_uncertainty(self._check(1, 1), self._result())
        assert heading == "La diferencia no es concluyente." and "+0,13" in text and "-0,10 a +0,41" in text
        assert wording.ordering_uncertainty(self._check(1, 1, lower=0.02), self._result())[0] == (
            "La diferencia es concluyente."
        )
