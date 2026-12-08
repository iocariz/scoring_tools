"""Rich progress bars, warnings shown once, and the training log kept on a quiet console."""

import io
import os

import pytest
from loguru import logger
from rich.console import Console

from src.core import console as console_module
from src.core import progress as progress_module
from src.core.console import CONSOLE_LEVEL_ENV, full_console, quiet_console, warn_once


@pytest.fixture
def records():
    seen: list[tuple[str, str]] = []
    sink = logger.add(lambda m: seen.append((m.record["level"].name, m.record["message"])), level="TRACE")
    yield seen
    logger.remove(sink)


@pytest.fixture
def terminal(monkeypatch):
    """A console that believes it is a terminal, writing to a buffer."""
    buffer = io.StringIO()
    fake = Console(file=buffer, force_terminal=True, width=100)
    monkeypatch.setattr(console_module, "_console", fake)
    return buffer


class TestWarnOnce:
    def test_first_time_warning_then_debug(self, records):
        for _ in range(3):
            warn_once("k", "same fact")
        assert [level for level, _ in records] == ["WARNING", "DEBUG", "DEBUG"]

    def test_another_key_warns_again(self, records):
        warn_once("a", "one")
        warn_once("b", "two")
        assert [level for level, _ in records] == ["WARNING", "WARNING"]

    def test_the_record_points_at_the_caller(self):
        seen = []
        sink = logger.add(lambda m: seen.append(m.record["function"]), level="TRACE")
        warn_once("where", "x")
        logger.remove(sink)
        assert seen == ["test_the_record_points_at_the_caller"]


class TestFullConsole:
    def test_lifts_the_quiet_override_and_restores_it(self, monkeypatch):
        levels = []
        monkeypatch.setattr(
            console_module, "configure_console", lambda level: levels.append(console_module.console_level(level))
        )
        monkeypatch.setattr(console_module, "_configured_level", "INFO")
        with quiet_console(True):
            with full_console():
                assert CONSOLE_LEVEL_ENV not in os.environ
            assert os.environ[CONSOLE_LEVEL_ENV] == "WARNING"
        assert levels == ["INFO", "WARNING"]  # shown during the phase, quiet again afterwards

    def test_restores_the_override_when_the_phase_raises(self, monkeypatch):
        monkeypatch.setattr(console_module, "configure_console", lambda level: None)
        with quiet_console(True):
            with pytest.raises(RuntimeError), full_console():
                raise RuntimeError("training failed")
            assert os.environ[CONSOLE_LEVEL_ENV] == "WARNING"

    def test_does_nothing_outside_a_quiet_batch(self, monkeypatch):
        called = []
        monkeypatch.setattr(console_module, "configure_console", lambda level: called.append(level))
        monkeypatch.delenv(CONSOLE_LEVEL_ENV, raising=False)
        with full_console():
            pass
        assert not called


class TestProgress:
    def test_nothing_is_drawn_when_the_output_is_not_a_terminal(self, monkeypatch):
        buffer = io.StringIO()
        monkeypatch.setattr(console_module, "_console", Console(file=buffer, force_terminal=False))
        assert list(progress_module.track([1, 2, 3], "work")) == [1, 2, 3]
        assert buffer.getvalue() == ""

    def test_a_worker_process_draws_nothing(self, terminal, monkeypatch):
        monkeypatch.setattr(progress_module.multiprocessing, "parent_process", lambda: object())
        assert list(progress_module.track(range(2), "work")) == [0, 1]
        assert terminal.getvalue() == ""

    def test_a_terminal_gets_the_bar_with_its_count(self, terminal):
        with progress_module.progress_bar("Segments", 2) as bar:
            bar.note("alpha")
            bar.advance()
            bar.advance()
        out = terminal.getvalue()
        assert "Segments" in out and "alpha" in out and "2/2" in out
        assert progress_module._progress is None  # the live display is closed with its last bar

    def test_nested_bars_share_one_live_display(self, terminal):
        with progress_module.progress_bar("outer", 1) as outer:
            display = progress_module._progress
            for _ in progress_module.track(range(3), "inner"):
                assert progress_module._progress is display
            outer.advance()
        assert progress_module._progress is None

    def test_the_display_closes_when_the_loop_raises(self, terminal):
        with pytest.raises(ValueError), progress_module.progress_bar("outer", 1):
            raise ValueError
        assert progress_module._progress is None and progress_module._open_bars == 0

    def test_optuna_callback_advances_the_bar(self, terminal):
        with progress_module.optuna_progress("Optuna", 2) as on_trial:
            on_trial(None, None)
            on_trial(None, None)
            assert progress_module._progress.tasks[0].completed == 2

    def test_no_tqdm_left_in_the_pipeline(self):
        from pathlib import Path

        offenders = [
            str(p) for p in Path("src").rglob("*.py") if "tqdm" in p.read_text() or "show_progress_bar" in p.read_text()
        ]
        assert offenders == []


class TestQuieterWarnings:
    def test_dq_report_one_line_per_check_details_at_debug(self, records):
        from src.data.data_quality import CheckResult, CheckStatus, DataQualityReport

        check = CheckResult(name="Numeric Outliers", status=CheckStatus.WARNING, message="in 2 columns",
                            details={"a": "1% outliers", "b": "2% outliers"})  # fmt: skip
        report = DataQualityReport(checks=[check])
        report.print_report()
        warnings = [m for level, m in records if level == "WARNING"]
        assert len(warnings) == 1 and "Numeric Outliers" in warnings[0]
        assert sum("outliers" in m for level, m in records if level == "DEBUG") == 2

    def test_shrinkage_blind_variable_is_said_once(self, records):
        from src.model import booked_shrinkage

        for _ in range(2):
            booked_shrinkage.warn_once(
                "shrinkage-blind:['income_bin']", "Booked risk shrinkage: the risk model does not use ['income_bin']"
            )
        assert [level for level, _ in records] == ["WARNING", "DEBUG"]

    def test_a_failed_dq_check_keeps_what_to_fix_at_error(self, records):
        from src.data.data_quality import CheckResult, CheckStatus, DataQualityReport

        check = CheckResult(name="Required Columns", status=CheckStatus.FAILED, message="Missing 1 required columns",
                            details={"missing_columns": ["oa_amt"]})  # fmt: skip
        DataQualityReport(checks=[check]).print_report()
        assert any("oa_amt" in m for level, m in records if level == "ERROR")

    def test_missing_values_warn_again_when_clearly_worse(self, records):
        import numpy as np
        import pandas as pd

        from src.data.preprocess_improved import log_dataframe_stats

        mild = pd.DataFrame({"a": [1.0] * 9 + [np.nan], "b": range(10)})
        same = pd.DataFrame({"a": [2.0] * 9 + [np.nan], "b": range(10)})
        worse = pd.DataFrame({"a": [1.0] + [np.nan] * 9, "b": range(10)})
        for frame in (mild, same, worse):
            log_dataframe_stats(frame, "Preprocessed data")
        assert sum("columns with missing values" in m for level, m in records if level == "WARNING") == 2
