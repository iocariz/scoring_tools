"""Comparison of cutoff decisions under b2 and under HRI (experiment of 2026-12-02)."""

from pathlib import Path

import pandas as pd
import pytest

from src.studies.hri.comparison import EQUAL_LEVEL_TOLERANCE, compare, equal_level_point, value_cells

VARIABLES = ["new_efx_clus", "sc_octroi_new_clus", "income_bin"]


def _surface() -> pd.DataFrame:
    """Four cells: safe, middling, risky on b2 only, risky on both."""
    rows = [
        # efx, octroi, income, production (booked, repesca), b2 num/den booked, hri num/den booked
        (4, 1, 1, 60.0, 5.0, 6.0, 6000.0, 4.0, 500.0),
        (3, 1, 1, 30.0, 3.0, 5.0, 3000.0, 3.0, 300.0),
        (2, 1, 1, 10.0, 1.0, 6.0, 1000.0, 1.0, 100.0),
        (1, 1, 1, 10.0, 1.0, 9.0, 1000.0, 9.0, 100.0),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            *VARIABLES,
            "oa_amt_h0_boo",
            "oa_amt_h0_rep",
            "todu_30ever_h6_boo",
            "todu_amt_pile_h6_boo",
            "h_num_h6_boo",
            "h_den_h6_boo",
        ],
    )
    frame["oa_amt_h0"] = frame["oa_amt_h0_boo"] + frame["oa_amt_h0_rep"]
    for col in ("todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"):
        frame[col] = frame[col + "_boo"]
    return frame


def _write_run(
    root: Path, run: str, accepted_efx: list[int], config: str, frontier: pd.DataFrame | None = None
) -> None:
    data = root / run / "seg" / "data"
    data.mkdir(parents=True)
    surface = _surface()
    surface.to_csv(data / "data_summary_desagregado_base.csv", index=False)
    surface.to_csv(data / "data_summary_desagregado_mr_base.csv", index=False)
    surface[surface["new_efx_clus"].isin(accepted_efx)][VARIABLES].to_csv(data / "accepted_cells_base.csv", index=False)
    (root / run / "seg" / "config_segment.toml").write_text(f"[preprocessing]\n{config}\n", encoding="utf-8")
    if frontier is not None:
        frontier.to_csv(data / "efficient_frontier_base.csv", index=False)


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    frontier = pd.DataFrame(
        {
            "oa_amt_h0": [65.0, 98.0, 109.0, 120.0],
            "b2_ever_h6": [0.7, 0.86, 1.2, 1.7],
            "hri_h6": [0.8, 0.875, 0.89, 1.7],
        }
    )
    _write_run(tmp_path, "A", [4, 3], "optimum_risk = 1.05")
    _write_run(tmp_path, "B", [4], 'optimum_risk = 1.05\nrisk_indicator = "hri_h6"\noptimum_hri = 0.85')
    _write_run(tmp_path, "C2", [4, 3], "optimum_risk = 1.05\noptimum_hri = 0.9", frontier)
    return tmp_path


def test_value_cells_reads_both_indicators_on_their_own_scale():
    decision = value_cells(_surface().iloc[:2], "x")

    assert decision.cells == 2 and decision.production == pytest.approx(98.0)
    assert decision.b2_pct == pytest.approx(700 * 11 / 9000)  # multiplier 7
    assert decision.hri_pct == pytest.approx(100 * 7 / 800)  # no multiplier


def test_equal_level_point_is_the_most_productive_at_that_level():
    frontier = pd.DataFrame(
        {"oa_amt_h0": [80.0, 96.0, 99.0], "b2_ever_h6": [1.0, 1.1, 1.2], "hri_h6": [0.90, 0.9651, 0.99]}
    )

    assert equal_level_point(frontier, 0.964)["oa_amt_h0"] == 96.0  # 0.9651 is within the tolerance of 0.964
    assert 0.964 * (1 + EQUAL_LEVEL_TOLERANCE) >= 0.9651
    assert equal_level_point(frontier, 0.5) is None


def test_compare_values_every_decision_on_the_same_surface(runs: Path):
    r = compare(runs, "seg")

    assert r["target_b2"] == 1.05 and r["target_hri"] == 0.85
    assert r["b2"].cells == 2 and r["hri"].cells == 1
    assert r["hri"].production < r["b2"].production
    assert r["groups"]["both"].cells == 1 and r["groups"]["only_b2"].cells == 1 and r["groups"]["only_hri"].cells == 0
    assert r["equal"]["production"] == 98.0  # the frontier point at the b2 decision's HRI (0.875)
    assert r["b2"].mr_hri_pct == pytest.approx(r["b2"].hri_pct)  # the synthetic MR cohort is the same data
    assert -1 <= r["rank_correlation"] <= 1


def test_deck_builds_and_quotes_the_headline(runs: Path, tmp_path: Path):
    from pptx import Presentation

    from src.studies.hri.deck import build

    out = build(
        runs, tmp_path / "deck" / "hri.pptx", "seg", "población de prueba", "periodo de prueba", today="2 dic 2026"
    )

    text = "\n".join(
        sh.text_frame.text for slide in Presentation(str(out)).slides for sh in slide.shapes if sh.has_text_frame
    )
    assert len(Presentation(str(out)).slides) == 8
    assert "HRI equivalente al b2 de hoy" in text and "población de prueba" in text
    assert "0,88 %" in text  # the b2 decision's HRI: 100 * 7 / 800
