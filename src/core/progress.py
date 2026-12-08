"""Progress bars of a run, drawn by rich on the run's console.

One live display holds every bar that is open (batch, MILP sweep, Optuna trials), so log lines
print above it instead of breaking it. Nothing is drawn when the output is not a terminal (a
redirected run would keep one line per refresh) nor inside a worker process, whose bars would
fight the parent's.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from src.core.console import get_console

_progress: Progress | None = None
_open_bars = 0


def progress_enabled(console: Console | None = None) -> bool:
    """Bars are drawn only on a terminal and only by the main process."""
    console = console or get_console()
    return bool(console.is_terminal) and multiprocessing.parent_process() is None


class Bar:
    """One bar: ``advance()`` after each item, ``note()`` to say what is running."""

    def __init__(self, progress: Progress | None, description: str, total: int | None):
        self._progress = progress
        self._description = description
        self._task = progress.add_task(description, total=total) if progress is not None else None

    def advance(self, steps: int = 1) -> None:
        if self._progress is not None:
            self._progress.advance(self._task, steps)

    def note(self, text: str) -> None:
        if self._progress is not None:
            self._progress.update(
                self._task, description=f"{self._description} · {text}" if text else self._description
            )

    def _close(self, transient: bool) -> None:
        if self._progress is not None and transient:
            self._progress.remove_task(self._task)


def _columns() -> tuple:
    return (
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


@contextmanager
def progress_bar(description: str, total: int | None = None, *, transient: bool = False) -> Iterator[Bar]:
    """Open a bar; a *transient* one disappears when it ends (inner loops)."""
    global _progress, _open_bars
    if not progress_enabled():
        yield Bar(None, description, total)
        return
    if _progress is None:
        _progress = Progress(*_columns(), console=get_console())
        _progress.start()
    _open_bars += 1
    bar = Bar(_progress, description, total)
    try:
        yield bar
    finally:
        bar._close(transient)
        _open_bars -= 1
        if _open_bars == 0:
            _progress.stop()
            _progress = None


def track[T](
    iterable: Iterable[T], description: str, total: int | None = None, *, transient: bool = True
) -> Iterator[T]:
    """Iterate *iterable* under a bar."""
    if total is None and hasattr(iterable, "__len__"):
        total = len(iterable)  # type: ignore[arg-type]
    with progress_bar(description, total, transient=transient) as bar:
        for item in iterable:
            yield item
            bar.advance()


@contextmanager
def optuna_progress(description: str, n_trials: int) -> Iterator[Callable[[Any, Any], None]]:
    """A bar for an Optuna study: pass the yielded callback in ``study.optimize(callbacks=[...])``."""
    with progress_bar(description, n_trials, transient=True) as bar:

        def _on_trial(study: Any, trial: Any) -> None:
            bar.advance()

        yield _on_trial
