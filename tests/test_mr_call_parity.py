"""The MR period builds its cell summary with the same settings as the main period.

The MR call to `run_optimization_pipeline` had drifted from the main one: it did not forward
`inv_vars` (so the monotone step of reject inference ordered every variable as rising risk),
the no-demand anchor / confidence settings, the acceptance date column nor the multiplier.
"""

import ast
from pathlib import Path

#: Deliberately different in MR: its own plot is written elsewhere, and MR outcomes are never shrunk.
MR_ONLY_OMITS = {"b2_output_path", "booked_risk_shrinkage_strength"}
#: Passed by both, with a different value by design (no stress in MR).
DIFFERENT_BY_DESIGN = {"stressor", "per_bin_stress", "data_booked", "data_demand"}


REPO = Path(__file__).resolve().parents[1]


def _call_keywords(path: str) -> dict[str, str]:
    tree = ast.parse((REPO / path).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "run_optimization_pipeline"
    ]
    assert len(calls) == 1, f"{path}: expected one call, found {len(calls)}"
    assert not calls[0].args, f"{path}: positional arguments escape this comparison"
    return {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}


def test_mr_forwards_every_setting_the_main_call_forwards():
    main = _call_keywords("src/pipeline/cutoff_optimization.py")
    mr = _call_keywords("src/analysis/mr_pipeline.py")
    assert set(main) - set(mr) == MR_ONLY_OMITS
    assert set(mr) <= set(main)


def test_shared_settings_are_read_from_the_same_place():
    main = _call_keywords("src/pipeline/cutoff_optimization.py")
    mr = _call_keywords("src/analysis/mr_pipeline.py")
    differing = {k for k in mr if k not in DIFFERENT_BY_DESIGN and main[k] != mr[k]}
    assert differing == set()
    for name in ("inv_vars", "multiplier", "reject_no_demand_anchor_percentile", "reject_confidence_scale"):
        assert mr[name] == f"settings.{name}"


class TestResimulationKeepsTheDirections:
    """A resimulation skips preprocessing, which is what fills `inv_vars`: it was left empty there."""

    @staticmethod
    def _settings(directions=None):
        from types import SimpleNamespace

        return SimpleNamespace(variables=["a", "b"], directions=dict(directions or {}), inv_vars=[])

    def test_restored_from_the_run(self):
        from src.pipeline.segment_runner import _restore_directions

        settings = self._settings()
        _restore_directions(settings, {"directions": {"a": -1, "b": 1}, "inv_vars": ["a"]}, "seg")
        assert settings.inv_vars == ["a"] and settings.directions == {"a": -1, "b": 1}

    def test_an_older_run_falls_back_to_the_config_and_reports_what_is_missing(self):
        from loguru import logger

        from src.pipeline.segment_runner import _restore_directions

        settings = self._settings({"a": -1})
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
        try:
            _restore_directions(settings, {}, "seg")
        finally:
            logger.remove(sink)
        assert settings.inv_vars == ["a"]
        assert len(seen) == 1 and "['b']" in seen[0]

    def test_an_older_run_with_every_direction_declared_is_silent(self):
        from loguru import logger

        from src.pipeline.segment_runner import _restore_directions

        settings = self._settings({"a": -1, "b": -1})
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
        try:
            _restore_directions(settings, {}, "seg")
        finally:
            logger.remove(sink)
        assert settings.inv_vars == ["a", "b"] and not seen

    def test_the_run_saves_them(self, tmp_path):
        import json

        from tests.test_audit_2026_10_31 import _resim_fixture, _settings

        settings = _settings()
        settings.directions.update({settings.variables[0]: -1})
        settings.inv_vars.append(settings.variables[0])
        output = _resim_fixture(tmp_path, settings)
        meta = json.loads(Path(output.resimulation_meta_json).read_text())
        assert meta["inv_vars"] == [settings.variables[0]]
        assert meta["directions"][settings.variables[0]] == -1
