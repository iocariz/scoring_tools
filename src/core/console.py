"""What a run prints for the person watching it.

The log FILE keeps everything (DEBUG). The console shows less: one compact line per record,
without the ``module:function:line`` prefix, coloured by level when it is a terminal and plain
when it is redirected to a file. A batch can lower the console to warnings only through an
environment variable, so that worker processes inherit the choice.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from loguru import logger
from rich.console import Console
from rich.highlighter import NullHighlighter
from rich.logging import RichHandler

CONSOLE_LEVEL_ENV = "SCORING_TOOLS_CONSOLE_LEVEL"
QUIET_LEVEL = "WARNING"
PLAIN_FORMAT = "{time:HH:mm:ss} | {level: <7} | {message}"

_console: Console | None = None
_sink_id: int | None = None


def get_console() -> Console:
    """The one console every part of a run prints to (so tables and log lines do not interleave)."""
    global _console
    if _console is None:
        _console = Console()
    return _console


def console_level(configured: str) -> str:
    """The level the console shows: the configured one, or the batch override if that is stricter."""
    configured = configured.upper()
    override = os.environ.get(CONSOLE_LEVEL_ENV, "").upper()
    if not override:
        return configured
    return max(configured, override, key=lambda name: logger.level(name).no)


@contextmanager
def quiet_console(quiet: bool) -> Iterator[None]:
    """Batch default: only warnings and errors on the console while the batch runs (``--verbose`` lifts it).

    The variable is restored on exit, so whatever runs next in the same process is not silenced.
    """
    previous = os.environ.get(CONSOLE_LEVEL_ENV)
    if quiet:
        os.environ[CONSOLE_LEVEL_ENV] = QUIET_LEVEL
    else:
        os.environ.pop(CONSOLE_LEVEL_ENV, None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(CONSOLE_LEVEL_ENV, None)
        else:
            os.environ[CONSOLE_LEVEL_ENV] = previous


def add_console_sink(level: str, console: Console | None = None) -> int:
    """Add a loguru sink on *console* and return its id.

    A terminal gets rich's columns (time, coloured level, message). Redirected output gets one
    plain line per record: rich would wrap it at 80 columns and multiply the lines of a saved log.
    Messages are never read as markup — they are full of brackets (intervals, lists).
    """
    console = console or get_console()
    if console.is_terminal:
        handler = RichHandler(
            console=console,
            show_path=False,
            markup=False,
            rich_tracebacks=False,
            highlighter=NullHighlighter(),
            log_time_format="[%X]",
        )
        return logger.add(handler, format="{message}", level=level)
    return logger.add(lambda message: console.file.write(message), format=PLAIN_FORMAT, level=level, colorize=False)


def configure_console(configured_level: str) -> None:
    """(Re)install the run's single console sink at the effective level.

    The first call removes loguru's default stderr sink; later calls replace only the sink added
    here, so file sinks added by callers (``--log-file``, per-segment logs) are never stripped.
    """
    global _sink_id
    new_sink = add_console_sink(console_level(configured_level))  # first: a bad level must not leave the run mute
    for old_sink in (0, _sink_id):
        if old_sink is not None:
            try:
                logger.remove(old_sink)
            except ValueError:
                pass
    _sink_id = new_sink
