"""HRI mode with a shared (supersegment) model.

Saved model directories carried only the b2 pair, so an HRI-optimised segment could not reuse
its supersegment's model and every segment had to train alone.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.core.config import BinConfig, OutputPaths, PreprocessingSettings
from src.model.persistence import (
    ModelIntegrityError,
    has_hri_pair,
    load_hri_pair,
    save_hri_pair,
    save_model_with_metadata,
)
from src.pipeline.inference import run_inference_phase

X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})


def _settings(**overrides):
    base = {
        "variables": ["a"],
        "inference_variables": ["a"],
        "segment_filter": "hri_segment",
        "keep_vars": ["status_name", "reject_reason", "mis_date", "old_score"],
        "date_ini_book_obs": "2023-01-01",
        "date_fin_book_obs": "2023-12-01",
        "bins": {"a": BinConfig(source_col="old_score", output_col="a", bin_edges=[-np.inf, 50, np.inf])},
        "indicators": ["oa_amt", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6", "h_num_h6", "h_den_h6"],
    }
    return PreprocessingSettings(**(base | overrides))


def _hri_settings():
    return _settings(risk_indicator="hri_h6", optimum_hri=1.0)


def _pair():
    rate = LinearRegression().fit(X, [0.01, 0.02, 0.03])
    den = LinearRegression().fit(X, [10.0, 20.0, 30.0])
    hri_inference = {
        "best_model_info": {"model": rate, "name": "LinearRegression", "cv_mean_r2": 0.4, "cv_std_r2": 0.1},
        "features": ["a"],
        "all_data": pd.DataFrame(
            {"a": [1, 2], "h_num_h6": [1.0, 4.0], "h_den_h6": [100.0, 200.0], "n_observations": [50, 60], "x": 0}
        ),
        "heavy": object(),
    }
    return hri_inference, den


@pytest.fixture
def trusted(tmp_path, monkeypatch):
    monkeypatch.setenv("SCORING_TRUSTED_MODEL_ROOTS", str(tmp_path))
    return tmp_path


class TestPersistence:
    def test_round_trip_keeps_what_the_pipeline_reads(self, trusted):
        hri_inference, den = _pair()

        save_hri_pair(trusted, hri_inference, den)
        loaded, loaded_den = load_hri_pair(trusted)

        assert has_hri_pair(trusted)
        np.testing.assert_allclose(
            loaded["best_model_info"]["model"].predict(X), hri_inference["best_model_info"]["model"].predict(X)
        )
        np.testing.assert_allclose(loaded_den.predict(X), den.predict(X))
        assert loaded["best_model_info"]["cv_mean_r2"] == 0.4
        assert loaded["features"] == ["a"]
        assert list(loaded["all_data"].columns) == ["h_num_h6", "h_den_h6", "n_observations"]
        assert "heavy" not in loaded

    def test_absent_pair(self, trusted):
        assert not has_hri_pair(trusted)
        assert load_hri_pair(trusted) is None

    def test_a_save_that_died_before_signing_does_not_count(self, trusted):
        save_hri_pair(trusted, *_pair())
        (trusted / "hri_pair.joblib.sha256").unlink()

        assert not has_hri_pair(trusted)
        assert load_hri_pair(trusted) is None

    def test_loaded_pair_gives_the_same_prior_and_cap_as_the_trained_one(self, trusted):
        """What the pipeline derives from the pair downstream: the shrinkage prior per cell and
        the cap on predicted rates (which needs n_observations)."""
        from src.model.booked_shrinkage import _hri_model_rates
        from src.model.inference_optimized import _observed_hri_cap

        hri_inference, den = _pair()
        save_hri_pair(trusted, hri_inference, den)
        loaded, _ = load_hri_pair(trusted)
        cells = pd.DataFrame({"a": [1.0, 2.0, 3.0]})

        def rates(pair):
            return _hri_model_rates(cells, {"hri_inference": pair, "model_variables": ["a"]}, ["a"])

        assert _observed_hri_cap(loaded["all_data"]) == _observed_hri_cap(hri_inference["all_data"])
        np.testing.assert_allclose(rates(loaded), rates(hri_inference))

    def test_a_modified_file_is_refused(self, trusted):
        save_hri_pair(trusted, *_pair())
        with open(trusted / "hri_pair.joblib", "ab") as handle:
            handle.write(b"x")

        with pytest.raises(ModelIntegrityError):
            load_hri_pair(trusted)


class TestInferencePhase:
    @staticmethod
    def _load(model_dir, settings, tmp_path):
        metadata = {"multiplier": 7, "model_variables": ["a"], "bin_edges": {"a": [-np.inf, 50, np.inf]}}
        (Path(model_dir) / "todu_model.joblib").touch()
        with (
            patch("src.pipeline.inference.load_model_for_prediction", return_value=(object(), metadata, ["a"])),
            patch("src.pipeline.inference.safe_joblib_load", return_value=object()),
        ):
            return run_inference_phase(pd.DataFrame(), settings, str(model_dir), OutputPaths(base_dir=tmp_path))

    def test_hri_segment_reuses_a_model_that_carries_the_pair(self, trusted):
        hri_inference, den = _pair()
        save_hri_pair(trusted, hri_inference, den)

        risk_inference, _ = self._load(trusted, _hri_settings(), trusted)

        np.testing.assert_allclose(risk_inference["hri_den_model"].predict(X), den.predict(X))
        assert risk_inference["hri_inference"]["features"] == ["a"]

    def test_hri_segment_refuses_a_model_without_the_pair(self, trusted):
        with pytest.raises(RuntimeError, match="no HRI model pair"):
            self._load(trusted, _hri_settings(), trusted)

    def test_b2_segment_ignores_the_pair(self, trusted):
        save_hri_pair(trusted, *_pair())

        risk_inference, _ = self._load(trusted, _settings(), trusted)

        assert "hri_inference" not in risk_inference

    @staticmethod
    def _train(monkeypatch, trusted, settings, **kwargs):
        calls = []

        def train_risk(**kw):
            calls.append(kw["target_var"])
            model = LinearRegression().fit(X, [1.0, 2.0, 3.0])
            result = {"features": ["a"], "best_model_info": {"model": model, "name": "LinearRegression"}}
            if kw["save_model"]:
                metadata = {"multiplier": kw["multiplier"], "model_variables": kw["variables"]}
                result["model_path"] = save_model_with_metadata(model, ["a"], metadata, kw["model_base_path"])
            else:
                result["all_data"] = pd.DataFrame({"h_num_h6": [1.0], "h_den_h6": [100.0]})
            return result

        def train_exposure(**kw):
            return None, LinearRegression().fit(X, [10.0, 20.0, 30.0]), None

        monkeypatch.setattr("src.pipeline.inference.inference_pipeline", train_risk)
        monkeypatch.setattr("src.pipeline.inference.todu_average_inference", train_exposure)
        data = pd.DataFrame({"h_num_h6": [1.0], "h_den_h6": [2.0]})
        risk_inference, _ = run_inference_phase(data, settings, output=OutputPaths(base_dir=trusted / "run"), **kwargs)
        return risk_inference, calls

    def test_training_saves_the_pair_beside_the_risk_model(self, monkeypatch, trusted):
        risk_inference, calls = self._train(monkeypatch, trusted, _hri_settings())

        assert calls == ["b2_ever_h6", "hri_h6"]
        assert has_hri_pair(risk_inference["model_path"])

    def test_a_b2_configuration_trains_the_pair_on_request(self, monkeypatch, trusted):
        """Supersegment training runs on the base configuration; a member segment may be the
        one that optimises HRI."""
        risk_inference, calls = self._train(monkeypatch, trusted, _settings(), train_hri_pair=True)

        assert calls == ["b2_ever_h6", "hri_h6"]
        assert has_hri_pair(risk_inference["model_path"])

    def test_no_pair_without_request(self, monkeypatch, trusted):
        risk_inference, calls = self._train(monkeypatch, trusted, _settings())

        assert calls == ["b2_ever_h6"]
        assert not has_hri_pair(risk_inference["model_path"])

    def test_requested_pair_without_hri_columns_still_trains_the_b2_model(self, monkeypatch, trusted):
        """The b2 members of the supersegment must not lose their model because one member
        asks for an indicator the data does not carry."""
        settings = _settings(indicators=["oa_amt", "oa_amt_h0", "todu_30ever_h6", "todu_amt_pile_h6"])

        risk_inference, calls = self._train(monkeypatch, trusted, settings, train_hri_pair=True)

        assert calls == ["b2_ever_h6"]
        assert not has_hri_pair(risk_inference["model_path"])


class TestBatch:
    BASE = {"risk_indicator": "b2_ever_h6"}
    SEGMENTS = {
        "one": {"modelling_supersegment": "direct", "risk_indicator": "hri_h6"},
        "two": {"modelling_supersegment": "direct"},
        "three": {"modelling_supersegment": "other"},
    }

    def test_supersegment_needs_the_pair_when_a_member_optimises_hri(self):
        from src.pipeline.batch import supersegment_needs_hri_pair

        assert supersegment_needs_hri_pair("direct", self.SEGMENTS, self.BASE) is True
        assert supersegment_needs_hri_pair("other", self.SEGMENTS, self.BASE) is False

    def test_base_configuration_counts_for_every_member(self):
        from src.pipeline.batch import supersegment_needs_hri_pair

        assert supersegment_needs_hri_pair("other", self.SEGMENTS, {"risk_indicator": "hri_h6"}) is True

    def test_reused_model_without_the_pair_is_retrained(self, tmp_path):
        from src.pipeline.batch import reusable_supersegment_model

        models = tmp_path / "_supersegment_direct" / "models"
        (models / "model_20260101_000000").mkdir(parents=True)

        assert reusable_supersegment_model(tmp_path, "direct", needs_hri_pair=False) is not None
        assert reusable_supersegment_model(tmp_path, "direct", needs_hri_pair=True) is None

    def test_reused_model_with_the_pair_is_kept(self, trusted):
        from src.pipeline.batch import reusable_supersegment_model

        model_dir = trusted / "_supersegment_direct" / "models" / "model_20260101_000000"
        model_dir.mkdir(parents=True)
        save_hri_pair(model_dir, *_pair())

        assert reusable_supersegment_model(trusted, "direct", needs_hri_pair=True) == str(model_dir)

    @pytest.mark.parametrize("runner", ["run_segments_sequential", "run_segments_parallel"])
    def test_both_runners_ask_training_for_the_pair(self, runner, tmp_path, monkeypatch):
        from src.pipeline import batch

        asked = {}

        def fake_training(**kwargs):
            asked[kwargs["supersegment_name"]] = kwargs["train_hri_pair"]
            return None  # training "fails": no segment runs, which is all this test needs

        monkeypatch.setattr(batch, "run_supersegment_training", fake_training)
        supersegments = {"direct": {"segment_filters": ["x"]}, "other": {"segment_filters": ["y"]}}

        getattr(batch, runner)(self.SEGMENTS, self.BASE, output_base=str(tmp_path), supersegments=supersegments)

        assert asked == {"direct": True, "other": False}

    def test_resimulation_takes_the_newest_model_that_carries_the_pair(self, trusted):
        from src.pipeline.segment_runner import _resolve_resimulation_model_path

        models = trusted / "_supersegment_direct" / "models"
        with_pair, newer_without = models / "model_20260101_000000", models / "model_20260202_000000"
        with_pair.mkdir(parents=True)
        newer_without.mkdir()
        save_hri_pair(with_pair, *_pair())
        segment_dir = trusted / "seg"
        segment_dir.mkdir()
        config = segment_dir / "config_segment.toml"
        output = OutputPaths(base_dir=segment_dir)

        config.write_text('[preprocessing]\nmodelling_supersegment = "direct"\nrisk_indicator = "hri_h6"\n')
        assert _resolve_resimulation_model_path(output, str(config)) == str(with_pair)

        config.write_text('[preprocessing]\nmodelling_supersegment = "direct"\n')
        assert _resolve_resimulation_model_path(output, str(config)) == str(newer_without)

    def test_no_model_to_reuse(self, tmp_path):
        from src.pipeline.batch import reusable_supersegment_model

        assert reusable_supersegment_model(tmp_path, "direct", needs_hri_pair=False) is None
