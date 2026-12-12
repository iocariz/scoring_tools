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


def _call_keywords(path: str) -> dict[str, str]:
    tree = ast.parse(Path(path).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "run_optimization_pipeline"
    ]
    assert len(calls) == 1, f"{path}: expected one call, found {len(calls)}"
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
