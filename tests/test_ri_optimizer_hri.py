"""The reject-inference optimizer in an HRI-optimised run.

Its trials solved and calibrated on the b2 pair whatever the run's indicator, so with
``risk_indicator = "hri_h6"`` the "best" parameters described a different workflow and the
combination was refused at config validation (audit 2026-10-31 F4). The trials now share the
final run's path: HRI numerator uplifted, MILP and calibration on the HRI pair, HRI target.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.config import OutputPaths
from src.core.risk_indicators import B2_H6, HRI_H6
from src.optimize.reject_inference_optimizer import (
    OptimizerInputs,
    _select_best,
    evaluate_ri_params,
    run_reject_inference_optimization,
    validate_ri_with_mr,
)
from src.pipeline import ri_optimizer as ri_optimizer_module

VARIABLES = ["var0", "var1"]
INDICATORS = ["todu_30ever_h6", "todu_amt_pile_h6", "oa_amt_h0", "h_num_h6", "h_den_h6"]


def _inputs(indicator=HRI_H6, **overrides) -> OptimizerInputs:
    """3x3 grid where b2 falls and HRI rises along var0: the two indicators want opposite cells."""
    booked, repesca, rates = [], [], []
    for v0 in (1, 2, 3):
        for v1 in (1, 2, 3):
            b2_rate, hri_rate = 0.004 * (4 - v0), 0.01 * v0 * v1
            booked.append({"var0": v0, "var1": v1, "todu_30ever_h6_boo": b2_rate * 8000 / 7,
                           "todu_amt_pile_h6_boo": 8000.0, "oa_amt_h0_boo": 10000.0,
                           "h_num_h6_boo": hri_rate * 9000, "h_den_h6_boo": 9000.0})  # fmt: skip
            repesca.append({"var0": v0, "var1": v1, "todu_30ever_h6": b2_rate * 2000 / 7,
                            "todu_amt_pile_h6": 2000.0, "oa_amt_h0": 4000.0,
                            "h_num_h6": hri_rate * 2500, "h_den_h6": 2500.0})  # fmt: skip
            rate = 1.0 - 0.1 * (v0 + v1)
            rates.append({"var0": v0, "var1": v1, "n_booked": int(100 * rate),
                          "n_score_rejected": int(100 * (1 - rate)), "acceptance_rate": rate})  # fmt: skip
    kwargs = {
        "booked_summary": pd.DataFrame(booked),
        "repesca_pre_ri": pd.DataFrame(repesca),
        "acceptance_rates": pd.DataFrame(rates),
        "tasa_fin": 1.0,
        "variables": VARIABLES,
        "indicators": INDICATORS,
        "multiplier": 7.0,
        "indicator": indicator,
        "apply_hri_multiplier": indicator is HRI_H6,
    }
    return OptimizerInputs(**{**kwargs, **overrides})


class TestTrial:
    def test_the_solve_holds_the_hri_target_not_the_b2_one(self):
        target = 3.0  # HRI %: accept-all is ~4.4%, so the solve must cut the high-HRI cells
        hri = evaluate_ri_params(_inputs(HRI_H6), 0.5, 3.0, target)
        assert hri["feasible"] and hri["risk_indicator"] == "hri_h6"
        assert 0 < hri["hri_h6"] <= target + 1e-6
        # Solved on b2 (multiplier 7, b2 pair), the same target accepts everything: HRI above it.
        b2 = evaluate_ri_params(_inputs(B2_H6), 0.5, 3.0, target)
        assert b2["n_cells_accepted"] > hri["n_cells_accepted"]

    def test_the_uplift_reaches_the_hri_numerator(self):
        low = evaluate_ri_params(_inputs(), 0.0, 3.0, 100.0)  # accept-all: the level is the blend's
        high = evaluate_ri_params(_inputs(), 1.5, 3.0, 100.0)
        assert high["hri_h6"] > low["hri_h6"]
        flat = evaluate_ri_params(_inputs(apply_hri_multiplier=False), 1.5, 3.0, 100.0)
        assert flat["hri_h6"] == pytest.approx(low["hri_h6"])

    def test_calibration_is_scored_on_the_hri_pair(self):
        base = evaluate_ri_params(_inputs(), 0.5, 3.0, 100.0)["calibration_error"]
        moved = _inputs()
        other_b2 = moved.booked_summary.assign(todu_30ever_h6_boo=moved.booked_summary["todu_30ever_h6_boo"] * 5)
        assert evaluate_ri_params(_inputs(booked_summary=other_b2), 0.5, 3.0, 100.0)["calibration_error"] == base
        other_hri = moved.booked_summary.assign(h_num_h6_boo=moved.booked_summary["h_num_h6_boo"] * 5)
        assert evaluate_ri_params(_inputs(booked_summary=other_hri), 0.5, 3.0, 100.0)["calibration_error"] != base

    def test_b2_is_still_reported_beside_the_hri(self):
        res = evaluate_ri_params(_inputs(), 0.5, 3.0, 100.0)
        merged_b2 = 7 * 100 * (0.004 * (3 + 2 + 1) * 3 * 8000 / 7) / (9 * 8000)  # booked only, no uplift
        assert res["b2_ever_h6"] > merged_b2 * 0.9  # b2 multiplier (7), not the HRI one (1)

    def test_a_b2_trial_keeps_its_keys(self):
        res = evaluate_ri_params(_inputs(B2_H6, apply_hri_multiplier=False), 0.5, 3.0, 1.0)
        assert "hri_h6" not in res and "risk_indicator" not in res

    def test_missing_hri_columns_are_an_error(self):
        b2_only = ["todu_30ever_h6", "todu_amt_pile_h6", "oa_amt_h0"]
        with pytest.raises(ValueError, match="h_num_h6"):
            evaluate_ri_params(_inputs(indicators=b2_only), 0.5, 3.0, 1.0)

    def test_cells_without_an_hri_event_leave_the_calibration_finite(self):
        """Sparse numerator: most booked cells have no event, so no positive target to score."""
        sparse = _inputs()
        booked = sparse.booked_summary.copy()
        booked.loc[booked.index[2:], "h_num_h6_boo"] = 0.0
        res = evaluate_ri_params(_inputs(booked_summary=booked), 0.5, 3.0, 100.0)
        assert np.isfinite(res["calibration_error"]) and res["feasible"]
        none = booked.assign(h_num_h6_boo=0.0)
        assert evaluate_ri_params(_inputs(booked_summary=none), 0.5, 3.0, 100.0)["calibration_error"] == np.inf


class TestSearch:
    def test_no_feasible_trial_gives_no_parameters(self):
        results, best = run_reject_inference_optimization(_inputs(), risk_target=1e-6, uplift_steps=2, max_mult_steps=2)
        assert best == {} and (results["hri_h6"] == 0.0).all() and not results["feasible"].any()

    def test_optuna_search_carries_the_hri(self):
        pytest.importorskip("optuna")
        from src.optimize.reject_inference_optimizer import run_reject_inference_optimization_optuna

        results, best = run_reject_inference_optimization_optuna(_inputs(), risk_target=3.0, n_trials=4)
        assert best["risk_indicator"] == "hri_h6" and "hri_h6" in results.columns

    def test_best_params_carry_the_hri(self):
        results, best = run_reject_inference_optimization(_inputs(), risk_target=3.0, uplift_steps=3, max_mult_steps=2)
        assert best["risk_indicator"] == "hri_h6" and best["hri_h6"] <= 3.0 + 1e-6
        assert {"hri_h6", "b2_ever_h6", "risk_indicator"} <= set(results.columns)

    def test_b2_best_params_are_unchanged(self):
        rows = pd.DataFrame({"uplift_factor": [1.0], "max_risk_multiplier": [2.0], "oa_amt_h0": [5.0],
                             "b2_ever_h6": [1.0], "feasible": [True], "calibration_error": [0.1]})  # fmt: skip
        _, best = _select_best(rows)
        assert set(best) == {"uplift_factor", "max_risk_multiplier", "oa_amt_h0", "b2_ever_h6", "calibration_error"}

    def test_validation_reports_the_hri(self):
        out = validate_ri_with_mr(_inputs(), _inputs(), {"uplift_factor": 0.5, "max_risk_multiplier": 3.0}, 3.0)
        assert out["mr_hri_h6"] <= 3.0 + 1e-6 and np.isfinite(out["mr_b2_ever_h6"])


HRI_SETTINGS = {
    "indicators": ["oa_amt", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"],
    "risk_indicator": "hri_h6",
    "optimum_hri": 0.95,
}


class TestPhase:
    def test_config_accepts_the_ri_optimizer_in_hri_mode(self):
        from tests.test_pipeline_phases import make_settings

        settings = make_settings(**HRI_SETTINGS, run_ri_optimizer=True)
        assert settings.run_ri_optimizer and settings.selected_target == 0.95

    def _run(self, monkeypatch, tmp_path, risk_inference, **settings_kw):
        from tests.test_pipeline_phases import make_settings

        settings = make_settings(run_ri_optimizer=True, reject_inference_method="parceling",
                                 ri_validation_split=1.0, ri_optimizer_method="grid", **settings_kw)  # fmt: skip
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        seen = {}
        monkeypatch.setattr("src.model.inference_optimized.compute_pre_reject_inference_data",
                            lambda **kw: (pd.DataFrame({"x": [1]}), pd.DataFrame({"y": [2]})))  # fmt: skip
        monkeypatch.setattr("src.optimize.reject_inference.compute_acceptance_rates",
                            lambda *a, **kw: pd.DataFrame({"rate": [0.5]}))  # fmt: skip

        def fake_search(inputs, risk_target, **kw):
            seen.update(inputs=inputs, risk_target=risk_target)
            return pd.DataFrame({"uplift_factor": [1.2], "is_best": [True]}), {
                "uplift_factor": 1.2,
                "max_risk_multiplier": 1.4,
            }

        monkeypatch.setattr("src.optimize.reject_inference_optimizer.run_reject_inference_optimization", fake_search)
        frame = pd.DataFrame({"mis_date": pd.to_datetime(["2024-01-01"])})
        best = ri_optimizer_module.run_ri_optimizer_phase(
            data_booked=frame, data_demand=frame, risk_inference=risk_inference, reg_todu_amt_pile=None,
            stress_factor=1.0, tasa_fin=1.0, settings=settings, annual_coef=1.0, output=OutputPaths(base_dir=tmp_path),
        )  # fmt: skip
        return best, seen

    def test_hri_run_searches_on_the_hri_basis(self, monkeypatch, tmp_path):
        best, seen = self._run(monkeypatch, tmp_path, {"hri_inference": {}, "hri_den_model": object()}, **HRI_SETTINGS)
        assert self._run(monkeypatch, tmp_path, {"hri_inference": {}, "hri_den_model": None}, **HRI_SETTINGS)[0] is None
        assert best is not None
        assert seen["risk_target"] == 0.95
        assert seen["inputs"].indicator is HRI_H6 and seen["inputs"].apply_hri_multiplier is True
        assert seen["inputs"].multiplier == 7  # the b2 multiplier, for the b2 shown beside

    def test_b2_run_is_untouched_even_with_an_hri_model(self, monkeypatch, tmp_path):
        _, seen = self._run(monkeypatch, tmp_path, {"hri_inference": {}, "hri_den_model": object()}, optimum_risk=1.1)
        assert seen["inputs"].indicator is B2_H6 and seen["risk_target"] == 1.1
        # The final run uplifts the HRI numerator whenever the pair exists: the trials mirror it.
        assert seen["inputs"].apply_hri_multiplier is True

    def test_hri_run_without_the_hri_model_does_not_search(self, monkeypatch, tmp_path):
        best, seen = self._run(monkeypatch, tmp_path, {}, **HRI_SETTINGS)
        assert best is None and not seen
