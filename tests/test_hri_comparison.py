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


class TestHriInterval:
    """The closing slide said the interval was still on the b2 basis; the pipeline now computes
    the HRI one, and the deck reads it from the HRI-optimised run."""

    @staticmethod
    def _table(tmp_path, **columns):
        import pandas as pd

        table = pd.DataFrame({"Metric": ["Actual", "Optimum selected"], **columns})
        table.to_csv(tmp_path / "risk_production_summary_table_base.csv", index=False)
        return tmp_path

    def test_read_from_the_optimum_row(self, tmp_path):
        from src.studies.hri.comparison import hri_interval

        data = self._table(tmp_path, hri_ci_lower=[float("nan"), 0.7], hri_ci_upper=[float("nan"), 1.2])

        assert hri_interval(data) == (0.7, 1.2)

    def test_absent_in_older_runs(self, tmp_path):
        from src.studies.hri.comparison import hri_interval

        assert hri_interval(tmp_path) is None
        assert hri_interval(self._table(tmp_path, risk_ci_lower=[float("nan"), 0.7])) is None

    @staticmethod
    def _result(interval, equivalent=0.98, target=0.95):
        from types import SimpleNamespace

        return {
            "hri_ci": interval,
            "hri": SimpleNamespace(hri_pct=0.945),
            "b2": SimpleNamespace(hri_pct=equivalent),
            "target_hri": target,
        }

    def test_sentence_says_when_target_and_equivalent_are_indistinguishable(self):
        from src.studies.hri.deck import _interval_sentence

        sentence = _interval_sentence(self._result((0.73, 1.17)))

        assert "0,73 a 1,17 %" in sentence
        assert "no los distingue" in sentence

    def test_sentence_does_not_claim_it_when_the_equivalent_is_outside(self):
        from src.studies.hri.deck import _interval_sentence

        sentence = _interval_sentence(self._result((0.90, 0.97)))

        assert "0,90 a 0,97 %" in sentence
        assert "no los distingue" not in sentence

    def test_sentence_without_interval(self):
        from src.studies.hri.deck import _interval_sentence

        assert "no calculan" in _interval_sentence(self._result(None))


class TestWordingFollowsTheSign:
    """With the shared model the HRI decision produces MORE than the b2 one (+2.9%) and the
    ordering effect is large (+8.3%): the deck's fixed sentences ("recorta", "acepta menos",
    "ninguna cumple") became false. Every such sentence now follows the figures."""

    @staticmethod
    def _result(b_production, c_production, b_b2=1.14, a_after=0.94, b_after=1.05, c_after=1.07):
        from types import SimpleNamespace as D

        return {
            "target_b2": 1.10,
            "target_hri": 0.95,
            "actual_production": 147.4e6,
            "rank_correlation": 0.91,
            "b2": D(production=94.2e6, b2_pct=1.09, hri_pct=0.980, mr_hri_pct=a_after, mr_b2_pct=1.02),
            "hri": D(production=b_production, b2_pct=b_b2, hri_pct=0.95, mr_hri_pct=b_after, mr_b2_pct=1.07),
            "equal": D(production=c_production, b2_pct=1.22, hri_pct=0.980, mr_hri_pct=c_after, mr_b2_pct=1.11),
        }

    def _more(self):
        return self._result(97.0e6, 102.1e6)

    def _less(self):
        return self._result(89.8e6, 94.6e6, b_b2=1.08, a_after=0.99, b_after=1.01, c_after=1.02)

    def test_lead_says_more_when_the_hri_decision_produces_more(self):
        from src.studies.hri.wording import lead

        text = lead(self._more())

        assert "aumenta la producción propuesta un 3,0 %" in text
        assert "+8,4 %" in text and "-5,0 %" in text
        assert "recorta" not in text and "no de que el indicador ordene distinto" not in text

    def test_lead_keeps_the_level_story_when_ordering_changes_little(self):
        from src.studies.hri.wording import lead

        text = lead(self._less())

        assert "recorta la producción propuesta un 4,7 %" in text
        assert "no de que el indicador ordene distinto" in text

    def test_titles(self):
        from src.studies.hri.wording import after_title, bridge_title, results_title

        assert results_title(self._more()).endswith("el HRI acepta más")
        assert results_title(self._less()).endswith("el HRI acepta menos")
        assert bridge_title(self._more()) == "Ordenar por HRI suma y el objetivo más exigente resta"
        assert bridge_title(self._less()) == "La diferencia es de nivel, no de indicador"
        assert after_title(self._more()) == "Fuera de muestra, decidir con HRI no da un HRI mejor"
        assert after_title(self._less()) == "Fuera de muestra, ninguna cumple el objetivo de HRI"

    def test_b2_is_not_called_equal_when_it_moves(self):
        from src.studies.hri.wording import results_b_vs_a

        assert "El b2 pasa de 1,09 % a 1,14 %" in results_b_vs_a(self._more())
        assert "El b2 queda igual (1,08 %)" in results_b_vs_a(self._less())

    def test_out_of_time_names_the_decision_that_meets_the_target(self):
        from src.studies.hri.wording import after_summary

        assert "Solo la de hoy cumple el 0,95 %" in after_summary(self._more())[1]
        assert "Ninguna cumple el 0,95 %" in after_summary(self._less())[1]

    def test_recalibration_does_not_claim_a_loss_that_is_a_gain(self):
        from src.studies.hri.wording import recalibrate

        more, less = recalibrate(self._more()), recalibrate(self._less())

        assert "se pierde" not in more and "+3,0 % neto" in more and "b2 de 1,14 %" in more
        assert "se pierde un 4,7 % de producción" in less

    def test_in_sample_gain_is_flagged_when_it_does_not_hold_afterwards(self):
        from src.studies.hri.wording import unconfirmed_gain

        heading, text = unconfirmed_gain(self._more())

        assert "1,07 %" in text and "0,94 %" in text and "no está confirmada" in text
        assert unconfirmed_gain(self._less()) is None  # ordering gain under 1%: nothing to confirm

    def test_missing_out_of_time_hri_is_not_read_as_better(self):
        from src.studies.hri.wording import after_bullet, after_summary, after_title, unconfirmed_gain

        r = self._result(97.0e6, 102.1e6, b_after=float("nan"), c_after=float("nan"))

        assert "mejor" not in after_title(r)
        assert "no se puede comparar" in after_summary(r)[0] and "cumple" not in after_summary(r)[1]
        assert "mejor" not in after_bullet(r)[0]
        assert unconfirmed_gain(r) is None

    def test_looser_target_is_not_described_as_tightening(self):
        from src.studies.hri.wording import lead, recalibrate

        loss = self._less() | {"target_hri": 1.05}  # looser than the 0.98 equivalent, yet production falls
        gain = self._more() | {"target_hri": 1.05}

        assert "se endurece" not in recalibrate(loss) and "se pierde" not in recalibrate(loss)
        assert "lo compensa" not in recalibrate(gain)
        assert "viene de que el objetivo" not in lead(loss)  # a looser target cannot explain a cut

    def test_b2_in_line_with_its_target_is_not_called_above_it(self):
        from src.studies.hri.wording import bridge_result

        assert "en línea con el 1,10 %" in bridge_result(self._result(97.0e6, 102.1e6, b_b2=1.101))
        assert "por encima del 1,10 %" in bridge_result(self._more())
        assert "más estricto que el 1,10 %" in bridge_result(self._less())
