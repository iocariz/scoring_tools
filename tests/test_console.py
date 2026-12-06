"""Console output of a run: compact, level-aware, and quiet by default in batch mode.

The full detail always goes to the log file; the console is for a person watching the run."""

import io

import pandas as pd
import pytest
from loguru import logger
from rich.console import Console

from src.core import console as console_mod


@pytest.fixture
def sink_cleanup():
    added: list[int] = []
    yield added
    for sink_id in added:
        try:
            logger.remove(sink_id)
        except ValueError:
            pass


class TestConsoleLevel:
    def test_config_level_applies_without_override(self, monkeypatch):
        monkeypatch.delenv(console_mod.CONSOLE_LEVEL_ENV, raising=False)

        assert console_mod.console_level("INFO") == "INFO"

    def test_batch_override_wins_and_reaches_worker_processes(self, monkeypatch):
        """An environment variable, so that spawned worker processes inherit it."""
        monkeypatch.setenv(console_mod.CONSOLE_LEVEL_ENV, "WARNING")

        assert console_mod.console_level("INFO") == "WARNING"

    def test_quiet_never_hides_more_than_the_config_asks_to_show_at_error(self, monkeypatch):
        monkeypatch.setenv(console_mod.CONSOLE_LEVEL_ENV, "WARNING")

        assert console_mod.console_level("ERROR") == "ERROR"  # the stricter of the two


class TestConsoleSink:
    def _emit(self, sink_cleanup, console):
        sink_cleanup.append(console_mod.add_console_sink("INFO", console=console))
        logger.info("date filter kept 10 of 20 records")
        logger.debug("a detail")
        logger.warning("booked risk is zero")
        return console.file.getvalue()

    def test_redirected_output_is_plain_one_line_per_record(self, sink_cleanup):
        out = self._emit(sink_cleanup, Console(file=io.StringIO(), force_terminal=False))

        lines = out.strip().splitlines()
        assert len(lines) == 2  # DEBUG is below the level
        assert "INFO" in lines[0] and "date filter kept 10 of 20 records" in lines[0]
        assert "WARNING" in lines[1]
        assert "test_console" not in out and "\x1b[" not in out  # no module:function:line, no colour codes

    def test_long_messages_are_not_wrapped_when_redirected(self, sink_cleanup):
        console = Console(file=io.StringIO(), force_terminal=False)
        sink_cleanup.append(console_mod.add_console_sink("INFO", console=console))

        logger.info("x" * 400)

        assert len(console.file.getvalue().strip().splitlines()) == 1

    def test_terminal_output_goes_through_rich_without_the_call_site(self, sink_cleanup):
        out = self._emit(sink_cleanup, Console(file=io.StringIO(), force_terminal=True, width=120))

        assert "date filter kept" in out and "booked risk is zero" in out
        assert "test_console" not in out
        assert "a detail" not in out

    def test_brackets_in_a_message_are_not_read_as_markup(self, sink_cleanup):
        console = Console(file=io.StringIO(), force_terminal=True, width=120)
        sink_cleanup.append(console_mod.add_console_sink("INFO", console=console))

        logger.info("interval [0.74, 1.15] and [bold]not markup[/bold]")

        assert "[bold]not markup[/bold]" in console.file.getvalue()


class TestBatchSummary:
    @staticmethod
    def _consolidated():
        return pd.DataFrame(
            {
                "group": ["supersegment_a", "a/seg-1", "a/seg-2", "TOTAL", "a/seg-1"],
                "period": ["main", "main", "main", "main", "mr"],
                "scenario": ["base"] * 5,
                "n_segments": [2, 1, 1, 2, 1],
                "segments": ["seg-1, seg-2", "seg-1", "seg-2", "seg-1, seg-2", "seg-1"],
                "actual_production": [300e6, 100e6, 200e6, 300e6, 90e6],
                "optimum_production": [270e6, 80e6, 190e6, 270e6, 70e6],
                "actual_risk_pct": [1.5, 2.0, 1.25, 1.5, 9.9],
                "optimum_risk_pct": [1.1, 1.2, 1.05, 1.1, 9.9],
            }
        )

    def test_one_row_per_segment_from_the_main_base_rows_plus_the_total(self):
        from src.pipeline.batch_summary import summary_rows

        rows = summary_rows({"seg-1": True, "seg-2": True}, self._consolidated())

        assert [r.segment for r in rows] == ["seg-1", "seg-2", "TOTAL"]
        assert rows[0].actual_production == 100e6 and rows[0].optimum_risk_pct == 1.2  # main, not the mr row
        assert rows[2].optimum_production == 270e6

    def test_failed_segment_is_listed_as_failed_without_figures(self):
        from src.pipeline.batch_summary import summary_rows

        rows = summary_rows({"seg-1": True, "seg-3": False}, self._consolidated())

        failed = next(r for r in rows if r.segment == "seg-3")
        assert failed.ok is False and failed.actual_production is None

    def test_without_a_consolidated_report_the_statuses_are_still_shown(self):
        from src.pipeline.batch_summary import summary_rows

        rows = summary_rows({"seg-1": True, "seg-2": False}, None)

        assert [(r.segment, r.ok) for r in rows] == [("seg-1", True), ("seg-2", False)]

    def test_rendered_table_states_the_failures(self):
        from src.pipeline.batch_summary import print_batch_summary

        console = Console(file=io.StringIO(), force_terminal=False, width=140)
        print_batch_summary({"seg-1": True, "seg-3": False}, self._consolidated(), console=console)
        out = console.file.getvalue()

        assert "seg-1" in out and "100.0" in out and "80.0" in out and "-20.0%" in out
        assert "FAILED" in out and "1 of 2 segments failed" in out
