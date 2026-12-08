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
_configured_level: str | None = None
_warned: set[str] = set()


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


@contextmanager
def full_console() -> Iterator[None]:
    """Lift the batch's warnings-only override for a phase the person wants to follow (model training).

    The console goes back to the level the run configured (``log_level``, INFO by default) and the
    override is restored on exit — also for the worker processes started afterwards.
    """
    previous = os.environ.pop(CONSOLE_LEVEL_ENV, None)
    if previous is not None and _configured_level is not None:
        configure_console(_configured_level)
    try:
        yield
    finally:
        if previous is not None:
            os.environ[CONSOLE_LEVEL_ENV] = previous
            if _configured_level is not None:
                configure_console(_configured_level)


def warn_once(key: str, message: str) -> None:
    """A warning the first time *key* is seen in this process, DEBUG afterwards.

    For facts about the configuration or the shared grid that every segment of a batch would
    repeat. The log file keeps every occurrence (at DEBUG).
    """
    first = key not in _warned
    _warned.add(key)
    logger.opt(depth=1).log("WARNING" if first else "DEBUG", message)


def reset_warned() -> None:
    """Forget what :func:`warn_once` has shown (start of a batch, tests)."""
    _warned.clear()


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
    global _sink_id, _configured_level
    _configured_level = configured_level
    new_sink = add_console_sink(console_level(configured_level))  # first: a bad level must not leave the run mute
    for old_sink in (0, _sink_id):
        if old_sink is not None:
            try:
                logger.remove(old_sink)
            except ValueError:
                pass
    _sink_id = new_sink
