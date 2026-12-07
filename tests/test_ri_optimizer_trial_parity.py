"""The RI optimizer's trials solve on the surface the final run solves on.

The final run feeds the risk model the variables it was trained on (`model_variables`) and, with
`booked_risk_shrinkage_strength > 0`, solves on the shrunk booked cells. The trials did neither:
their MILP — which gates feasibility and breaks ties by production — saw another surface. The
calibration target stays on RAW booked outcomes on purpose.
"""

import pandas as pd
import pytest

from src.core.config import OutputPaths
from src.optimize.reject_inference_optimizer import OptimizerInputs, evaluate_ri_params
from src.pipeline import ri_optimizer as ri_optimizer_module
from tests.test_pipeline_phases import make_settings
from tests.test_reject_inference_optimizer import _make_optimizer_inputs


class TestTrial:
    def test_calibration_reads_the_raw_booked_cells_and_the_solve_the_shrunk_ones(self):
        raw = _make_optimizer_inputs()
        base = evaluate_ri_params(raw, 1.0, 3.0, 5.0)
        # "Shrunk" surface: same total numerator, spread evenly — every cell at the segment's rate.
        shrunk = raw.booked_summary.copy()
        rate = shrunk["todu_30ever_h6_boo"].sum() / shrunk["todu_amt_pile_h6_boo"].sum()
        shrunk["todu_30ever_h6_boo"] = rate * shrunk["todu_amt_pile_h6_boo"]
        both = OptimizerInputs(
            **{**raw.__dict__, "booked_summary": shrunk, "booked_summary_calibration": raw.booked_summary}
        )
        res = evaluate_ri_params(both, 1.0, 3.0, 5.0)
        assert res["calibration_error"] == pytest.approx(base["calibration_error"])  # raw target, as before
        assert (res["oa_amt_h0"], res["n_cells_accepted"]) != (base["oa_amt_h0"], base["n_cells_accepted"])
        # Without the raw frame the calibration follows the solve's surface (the old single-frame behaviour).
        only_shrunk = OptimizerInputs(**{**raw.__dict__, "booked_summary": shrunk})
        assert evaluate_ri_params(only_shrunk, 1.0, 3.0, 5.0)["calibration_error"] != pytest.approx(
            base["calibration_error"]
        )

    def test_default_is_one_frame_for_both(self):
        assert _make_optimizer_inputs().booked_summary_calibration is None


class TestPhase:
    def _run(self, monkeypatch, tmp_path, risk_inference, split=1.0, **settings_kw):
        settings = make_settings(run_ri_optimizer=True, reject_inference_method="parceling",
                                 ri_validation_split=split, ri_optimizer_method="grid", **settings_kw)  # fmt: skip
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        seen = {"pre_calls": [], "shrink_calls": [], "inputs": []}
        raw = pd.DataFrame({"cell": [1], "todu_30ever_h6_boo": [1.0]})

        def fake_pre(**kw):
            seen["pre_calls"].append(kw)
            return raw.copy(), pd.DataFrame({"y": [2]})

        def fake_shrink(booked_summary, data_booked, risk_inference, variables, strength):
            seen["shrink_calls"].append((len(data_booked), strength))
            return booked_summary.assign(todu_30ever_h6_boo=99.0)

        def fake_search(inputs, risk_target, **kw):
            seen["inputs"].append(inputs)
            return pd.DataFrame({"uplift_factor": [1.2], "is_best": [True]}), {
                "uplift_factor": 1.2,
                "max_risk_multiplier": 1.4,
            }

        def fake_validate(inputs, val_inputs, best, target):
            seen["inputs"].append(val_inputs)
            return {"main_calibration_error": 0.1, "mr_calibration_error": 0.1, "degradation_ratio": 1.0}

        monkeypatch.setattr("src.model.inference_optimized.compute_pre_reject_inference_data", fake_pre)
        monkeypatch.setattr("src.model.booked_shrinkage.shrink_booked_summary", fake_shrink)
        monkeypatch.setattr(
            "src.optimize.reject_inference.compute_acceptance_rates", lambda *a, **kw: pd.DataFrame({"rate": [0.5]})
        )
        monkeypatch.setattr("src.optimize.reject_inference_optimizer.run_reject_inference_optimization", fake_search)
        monkeypatch.setattr("src.optimize.reject_inference_optimizer.validate_ri_with_mr", fake_validate)
        frame = pd.DataFrame({"mis_date": pd.to_datetime([f"2024-{m:02d}-01" for m in range(1, 11)])})
        best = ri_optimizer_module.run_ri_optimizer_phase(
            data_booked=frame, data_demand=frame, risk_inference=risk_inference, reg_todu_amt_pile=None,
            stress_factor=1.2, tasa_fin=1.0, settings=settings, annual_coef=1.0, output=OutputPaths(base_dir=tmp_path),
        )  # fmt: skip
        assert best is not None
        return seen

    def test_every_model_call_gets_the_variables_the_model_was_trained_on(self, monkeypatch, tmp_path):
        seen = self._run(monkeypatch, tmp_path, {"model_variables": ["a", "b"]}, split=0.7)
        assert len(seen["pre_calls"]) == 4  # train + stress-free, validation + stress-free
        assert all(call["model_variables"] == ["a", "b"] for call in seen["pre_calls"])

    def test_without_shrinkage_the_trials_keep_one_raw_frame(self, monkeypatch, tmp_path):
        seen = self._run(monkeypatch, tmp_path, {})
        assert not seen["shrink_calls"]
        assert seen["inputs"][0].booked_summary_calibration is None
        assert seen["inputs"][0].booked_summary["todu_30ever_h6_boo"].iloc[0] == 1.0
        assert seen["pre_calls"][0]["model_variables"] is None

    def test_with_shrinkage_the_solve_is_shrunk_and_the_calibration_raw(self, monkeypatch, tmp_path):
        seen = self._run(monkeypatch, tmp_path, {}, split=0.7, booked_risk_shrinkage_strength=25.0)
        train, validation = seen["inputs"]
        for inputs in (train, validation):
            assert inputs.booked_summary["todu_30ever_h6_boo"].iloc[0] == 99.0
            assert inputs.booked_summary_calibration["todu_30ever_h6_boo"].iloc[0] == 1.0
        # Each split is shrunk with its own loans: 7 training months, 3 held out.
        assert seen["shrink_calls"] == [(7, 25.0), (3, 25.0)]

    def test_a_shrinkage_failure_does_not_stop_the_segment(self, monkeypatch, tmp_path):
        """The phase is optional: it reports and returns no parameters, the configured ones stay."""
        from loguru import logger

        def boom(*args, **kwargs):
            raise ValueError("cells and loans do not join")

        settings = make_settings(run_ri_optimizer=True, reject_inference_method="parceling",
                                 ri_validation_split=1.0, booked_risk_shrinkage_strength=25.0)  # fmt: skip
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.model.inference_optimized.compute_pre_reject_inference_data",
                            lambda **kw: (pd.DataFrame({"x": [1]}), pd.DataFrame({"y": [2]})))  # fmt: skip
        monkeypatch.setattr("src.optimize.reject_inference.compute_acceptance_rates", lambda *a, **kw: pd.DataFrame())
        monkeypatch.setattr("src.model.booked_shrinkage.shrink_booked_summary", boom)
        frame = pd.DataFrame({"mis_date": pd.to_datetime(["2024-01-01"])})
        errors: list[str] = []
        sink = logger.add(lambda m: errors.append(str(m)), level="ERROR")
        try:
            best = ri_optimizer_module.run_ri_optimizer_phase(
                data_booked=frame, data_demand=frame, risk_inference={}, reg_todu_amt_pile=None, stress_factor=1.0,
                tasa_fin=1.0, settings=settings, annual_coef=1.0, output=OutputPaths(base_dir=tmp_path),
            )  # fmt: skip
        finally:
            logger.remove(sink)
        assert best is None
        assert any("cells and loans do not join" in e for e in errors)
