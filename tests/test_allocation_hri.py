"""Global allocation on HRI.

`run_allocation` only knew the b2 column of each frontier: a segment optimised on HRI was
allocated by b2 with a warning, against its own policy basis. The allocator now takes the
indicator, and the CLI reads it from the runs it allocates.
"""

import pandas as pd
import pytest

from src.optimize.global_optimizer import (
    AllocationIndicatorError,
    GlobalAllocator,
    resolve_allocation_indicator,
    segment_risk_indicator,
)
from src.optimize.portfolio_owner import (
    allocation_constraint_narrative,
    policy_cutoff_table_from_allocation,
    what_if_dataframe_row,
)


def _frontier(points) -> pd.DataFrame:
    """(sol_fac, b2, hri, production): b2 and HRI rank the points differently on purpose."""
    df = pd.DataFrame(points, columns=["sol_fac", "b2_ever_h6", "hri_h6", "oa_amt_h0"])
    return df.assign(todu_amt_pile_h6=df["oa_amt_h0"] * 6, h_den_h6=df["oa_amt_h0"] * 2)


def _allocator(risk_indicator="hri_h6") -> GlobalAllocator:
    alloc = GlobalAllocator(risk_indicator=risk_indicator)
    alloc.load_frontier("A", _frontier([(0, 1.5, 0.5, 1000), (1, 1.0, 1.0, 2000), (2, 0.5, 1.5, 2500)]))
    alloc.load_frontier("B", _frontier([(0, 2.0, 0.8, 1500), (1, 1.2, 1.2, 3000), (2, 0.8, 2.0, 4000)]))
    return alloc


class TestAllocator:
    @pytest.mark.parametrize("method", ["exact", "greedy"])
    def test_the_target_binds_on_hri(self, method):
        result = _allocator().optimize(1.1, method=method)
        assert result.risk_indicator == "hri_h6"
        assert result.feasible and result.global_risk <= 1.1 + 1e-9
        hri_mass = sum(d["hri_h6"] * d["oa_amt_h0"] for d in result.segment_details.values())
        assert result.global_risk == pytest.approx(hri_mass / result.global_production)
        assert all(m["risk"] == result.segment_details[s]["hri_h6"] for s, m in result.segment_metrics.items())

    def test_hri_and_b2_allocations_differ(self):
        hri = _allocator("hri_h6").optimize(1.1)
        b2 = _allocator("b2_ever_h6").optimize(1.1)
        assert hri.allocations != b2.allocations
        assert b2.risk_indicator == "b2_ever_h6"

    def test_exposure_weighted_rate_uses_the_hri_exposure(self):
        result = _allocator().optimize(1.1)
        d = result.segment_details
        expected = sum(r["hri_h6"] * r["h_den_h6"] for r in d.values()) / sum(r["h_den_h6"] for r in d.values())
        assert result.portfolio_bad_rate == pytest.approx(expected)

    def test_segment_bounds_are_read_in_hri_units(self):
        from src.optimize.global_optimizer import SegmentConstraints

        result = _allocator().optimize(5.0, constraints={"B": SegmentConstraints(max_risk=1.0)})
        assert result.segment_metrics["B"]["risk"] <= 1.0

    def test_a_frontier_without_hri_is_refused(self):
        alloc = GlobalAllocator(risk_indicator="hri_h6")
        with pytest.raises(ValueError, match="hri_h6"):
            alloc.load_frontier("A", _frontier([(0, 1.0, 0.5, 1000)]).drop(columns="hri_h6"))

    def test_points_without_a_modelled_hri_are_dropped(self):
        alloc = GlobalAllocator(risk_indicator="hri_h6")
        alloc.load_frontier("A", _frontier([(0, 1.0, 0.5, 1000), (1, 1.2, float("nan"), 2000)]))
        assert len(alloc.frontiers["A"]) == 1

    def test_unknown_indicator_is_refused(self):
        with pytest.raises(ValueError, match="risk_indicator"):
            GlobalAllocator(risk_indicator="b3")

    def test_default_is_b2(self):
        alloc = GlobalAllocator()
        alloc.load_frontier("A", _frontier([(0, 1.0, 0.5, 1000)]).drop(columns=["hri_h6", "h_den_h6"]))
        result = alloc.optimize(2.0)
        assert result.risk_indicator == "b2_ever_h6" and result.global_risk == pytest.approx(1.0)


class TestOwnerPack:
    def test_tables_and_narrative_name_the_indicator(self):
        result = _allocator().optimize(1.1)
        table = policy_cutoff_table_from_allocation(result.segment_details, risk_indicator=result.risk_indicator)
        by_segment = table.groupby("segment")["risk_pct"].first()
        assert by_segment["A"] == result.segment_details["A"]["hri_h6"]
        assert (table["risk_indicator"] == "hri_h6").all()
        narrative = allocation_constraint_narrative(result, None)
        assert "HRI" in narrative and "b2 ceiling" not in narrative
        assert what_if_dataframe_row(result, 1.1)["risk_indicator"] == "hri_h6"

    def test_b2_table_keeps_its_columns(self):
        result = _allocator("b2_ever_h6").optimize(1.1)
        table = policy_cutoff_table_from_allocation(result.segment_details)
        assert "risk_indicator" not in table.columns
        assert "risk_indicator" not in what_if_dataframe_row(result, 1.1)
        assert "b2 ceiling" in allocation_constraint_narrative(result, None)


def _warnings(call) -> list[str]:
    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        call()
    finally:
        logger.remove(sink)
    return messages


def _segment(tmp_path, name: str, indicator: str | None) -> None:
    seg = tmp_path / name
    seg.mkdir()
    if indicator is not None:
        (seg / "config_segment.toml").write_text(f'[preprocessing]\nrisk_indicator = "{indicator}"\n')


class TestIndicatorOfTheRuns:
    def test_segment_indicator_is_read_from_its_saved_config(self, tmp_path):
        _segment(tmp_path, "h", "hri_h6")
        _segment(tmp_path, "old", None)
        assert segment_risk_indicator(tmp_path / "h") == "hri_h6"
        assert segment_risk_indicator(tmp_path / "old") == "b2_ever_h6"  # runs before the setting existed

    def test_auto_follows_the_runs(self, tmp_path):
        for name in ("a", "b"):
            _segment(tmp_path, name, "hri_h6")
        dirs = [tmp_path / "a", tmp_path / "b"]
        assert resolve_allocation_indicator(dirs, "auto") == "hri_h6"
        _segment(tmp_path, "c", "b2_ever_h6")
        assert resolve_allocation_indicator([tmp_path / "c"], "auto") == "b2_ever_h6"

    def test_a_mixed_portfolio_has_no_common_target(self, tmp_path):
        _segment(tmp_path, "a", "hri_h6")
        _segment(tmp_path, "b", "b2_ever_h6")
        with pytest.raises(AllocationIndicatorError, match="a.*hri_h6|hri_h6.*a"):
            resolve_allocation_indicator([tmp_path / "a", tmp_path / "b"], "auto")

    def test_an_explicit_indicator_is_a_deliberate_override(self, tmp_path):
        _segment(tmp_path, "a", "hri_h6")
        _segment(tmp_path, "b", "b2_ever_h6")
        messages = _warnings(lambda: resolve_allocation_indicator([tmp_path / "a", tmp_path / "b"], "b2_ever_h6"))
        assert any("'a': 'hri_h6'" in m and "by request" in m for m in messages)
        assert not _warnings(lambda: resolve_allocation_indicator([tmp_path / "a"], "hri_h6"))

    def test_a_run_without_saved_config_is_assumed_b2_and_said(self, tmp_path):
        _segment(tmp_path, "single", None)
        messages = _warnings(lambda: resolve_allocation_indicator([tmp_path / "single"], "auto"))
        assert any("No config_segment.toml" in m for m in messages)
        assert resolve_allocation_indicator([tmp_path / "single"], "hri_h6") == "hri_h6"  # the way out

    def test_an_unknown_indicator_in_a_config_is_a_clear_error(self, tmp_path):
        _segment(tmp_path, "x", "HRI_H6")
        with pytest.raises(AllocationIndicatorError, match="HRI_H6"):
            resolve_allocation_indicator([tmp_path / "x"], "auto")


class TestCli:
    def _run(self, tmp_path, monkeypatch, indicators, *extra):
        import run_allocation

        for name, indicator in indicators.items():
            _segment(tmp_path, name, indicator)
            (tmp_path / name / "data").mkdir()
            _frontier([(0, 1.5, 0.5, 1000), (1, 1.0, 1.0, 2000), (2, 0.5, 1.5, 2500)]).to_csv(
                tmp_path / name / "data" / "efficient_frontier_base.csv", index=False
            )
        out = tmp_path / "alloc.csv"
        argv = ["run_allocation.py", "--target", "1.1", "--data-dir", str(tmp_path), "--output", str(out),
                "--segments-config", str(tmp_path / "none.toml"), *extra]  # fmt: skip
        monkeypatch.setattr("sys.argv", argv)
        run_allocation.main()
        return out

    def test_hri_runs_are_allocated_on_hri(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, {"a": "hri_h6", "b": "hri_h6"})
        chosen = pd.read_csv(out)
        assert (chosen["hri_h6"] * chosen["oa_amt_h0"]).sum() / chosen["oa_amt_h0"].sum() <= 1.1
        assert "HRI" in (tmp_path / "alloc_allocation_narrative.md").read_text()

    def test_every_target_of_a_what_if_pack_is_in_hri_units(self, tmp_path, monkeypatch):
        self._run(tmp_path, monkeypatch, {"a": "hri_h6", "b": "hri_h6"}, "--what-if", "0.9,1.3")
        table = pd.read_csv(tmp_path / "alloc_policy_cutoff_table.csv")
        assert (table["risk_indicator"] == "hri_h6").all() and table["target_risk_pct"].nunique() == 3
        frontier_hri = {0.5, 1.0, 1.5}  # the b2 of the same points is 1.5 / 1.0 / 0.5: check per target
        loosest = table[table["target_risk_pct"] == 1.3].groupby("segment")["risk_pct"].first()
        assert set(loosest) <= frontier_hri and loosest.mean() <= 1.3 < 1.5
        assert (pd.read_csv(tmp_path / "alloc_what_if.csv")["risk_indicator"] == "hri_h6").all()

    def test_a_mixed_portfolio_can_be_forced_onto_one_indicator(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, {"a": "hri_h6", "b": "b2_ever_h6"}, "--risk-indicator", "b2_ever_h6")
        assert out.exists()

    def test_a_mixed_portfolio_writes_nothing(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, {"a": "hri_h6", "b": "b2_ever_h6"})
        assert not out.exists()
