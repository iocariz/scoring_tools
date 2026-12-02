"""Comparison of cutoff decisions under b2 and under HRI (experiment of 2026-12-02)."""

from pathlib import Path

import pandas as pd
import pytest

from src.studies.hri.comparison import compare, descending_variables, solve_hri_at_level, value_cells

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
    directions = "[preprocessing.directions]\nnew_efx_clus = -1\nsc_octroi_new_clus = -1\nincome_bin = -1\n"
    (root / run / "seg" / "config_segment.toml").write_text(
        f"[preprocessing]\n{config}\n{directions}", encoding="utf-8"
    )
    if frontier is not None:
        frontier.to_csv(data / "efficient_frontier_base.csv", index=False)


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    _write_run(tmp_path, "A", [4, 3], "optimum_risk = 1.05")
    _write_run(tmp_path, "B", [4], 'optimum_risk = 1.05\nrisk_indicator = "hri_h6"\noptimum_hri = 0.85')
    return tmp_path


def test_value_cells_reads_both_indicators_on_their_own_scale():
    decision = value_cells(_surface().iloc[:2], "x")

    assert decision.cells == 2 and decision.production == pytest.approx(98.0)
    assert decision.b2_pct == pytest.approx(700 * 11 / 9000)  # multiplier 7
    assert decision.hri_pct == pytest.approx(100 * 7 / 800)  # no multiplier


def test_directions_give_the_monotone_variables_or_nothing():
    config = {"directions": {"new_efx_clus": -1, "sc_octroi_new_clus": 1}}

    assert descending_variables(config, ["new_efx_clus", "sc_octroi_new_clus"]) == ["new_efx_clus"]
    assert descending_variables(config, VARIABLES) is None  # income_bin is inferred by the pipeline


def test_hri_optimum_at_a_level_respects_it_and_the_monotonicity():
    surface = _surface()

    flags = solve_hri_at_level(surface, VARIABLES, VARIABLES, hri_level=0.9)

    chosen = value_cells(surface[flags])
    assert chosen.hri_pct <= 0.9 + 1e-9
    assert set(surface.loc[flags, "new_efx_clus"]) == {4, 3, 2}  # 0.889%; the last bin would take it to 1.7%


def test_compare_values_every_decision_on_the_same_surface(runs: Path):
    r = compare(runs, "seg")

    assert r["target_b2"] == 1.05 and r["target_hri"] == 0.85
    assert r["b2"].cells == 2 and r["hri"].cells == 1
    assert r["hri"].production < r["b2"].production
    assert r["groups"]["both"].cells == 1 and r["groups"]["only_b2"].cells == 1 and r["groups"]["only_hri"].cells == 0
    assert r["equal"].production == pytest.approx(98.0)  # HRI-optimal at the b2 decision's own HRI (0.875%)
    assert r["equal"].hri_pct <= r["b2"].hri_pct + 1e-9
    assert r["groups_equal"]["both"].cells == 2 and r["groups_equal"]["only_b2"].cells == 0  # same cells here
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
    assert len(Presentation(str(out)).slides) == 9
    assert "(A con B)" in text and "a igual exigencia (A con C)" in text
    assert "HRI equivalente al b2 de hoy" in text and "población de prueba" in text
    assert "0,88 %" in text  # the b2 decision's HRI: 100 * 7 / 800


def _write_batch(root: Path, accepted_by_segment: dict[str, list[int]], baseline: str | None = None) -> Path:
    for segment, accepted_efx in accepted_by_segment.items():
        data = root / segment / "data"
        data.mkdir(parents=True)
        surface = _surface()
        surface.to_csv(data / "data_summary_desagregado_base.csv", index=False)
        surface[surface["new_efx_clus"].isin(accepted_efx)][VARIABLES].to_csv(
            data / "accepted_cells_base.csv", index=False
        )
        extra = "baseline_mode = true\n" if segment == baseline else ""
        (root / segment / "config_segment.toml").write_text(
            f"[preprocessing]\noptimum_risk = 1.2\n{extra}", encoding="utf-8"
        )
    return root


def test_segment_equivalences_read_the_hri_of_each_b2_decision(tmp_path: Path):
    from src.studies.hri.comparison import segment_equivalences

    decisions = {"seg-a": [4], "seg-b": [4, 3], "seg-base": [4, 3, 2, 1]}
    b2_dir = _write_batch(tmp_path / "b2", decisions, baseline="seg-base")
    hri_dir = _write_batch(tmp_path / "hri", {k: v for k, v in decisions.items() if k != "seg-b"} | {"seg-b": [4]})

    table = segment_equivalences(b2_dir, hri_dir).set_index("segment")

    assert list(table.index) == ["seg-a", "seg-b"]  # the baseline segment is not optimised
    assert table.loc["seg-a", "hri_pct"] == pytest.approx(100 * 4 / 500)
    assert table.loc["seg-b", "hri_pct"] == pytest.approx(100 * 7 / 800)  # the b2 run's cells, not the HRI run's
    assert table.loc["seg-b", "ratio"] == pytest.approx((100 * 7 / 800) / (700 * 11 / 9000))
    assert table.loc["seg-a", "target_b2"] == 1.2


def test_deck_gains_the_equivalence_slide_when_both_batches_exist(runs: Path, tmp_path: Path):
    from pptx import Presentation

    from src.studies.hri.deck import build

    batches = (
        _write_batch(tmp_path / "b2", {"seg-a": [4], "seg-b": [4, 3]}),
        _write_batch(tmp_path / "hri", {"seg-a": [4], "seg-b": [4]}),
    )

    out = build(
        runs,
        tmp_path / "deck" / "hri.pptx",
        "seg",
        "población",
        "periodo",
        today="2 dic 2026",
        equivalence_runs=batches,
    )

    slides = Presentation(str(out)).slides
    text = "\n".join(sh.text_frame.text for slide in slides for sh in slide.shapes if sh.has_text_frame)
    assert len(slides) == 10
    assert "Qué objetivo de HRI equivale al de hoy, por segmento" in text and "No hay un factor único." in text
