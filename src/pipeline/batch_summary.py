"""The table a batch prints when it ends: one row per segment with the figures that matter.

Replaces the list of segment names the batch used to print: whoever launches a batch wants to
know what it proposes, not only that it finished.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from loguru import logger
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from src.core.console import get_console

CONSOLIDATED_CSV = "consolidated_risk_production.csv"
TOTAL = "TOTAL"


@dataclass(frozen=True)
class SummaryRow:
    segment: str
    ok: bool | None  # None for the TOTAL row
    actual_production: float | None = None
    optimum_production: float | None = None
    actual_risk_pct: float | None = None
    optimum_risk_pct: float | None = None


def load_consolidated(output_dir: str | Path, not_before: float) -> pd.DataFrame | None:
    """The consolidated table THIS batch wrote, or ``None`` (not written, or left by an earlier run)."""
    path = Path(output_dir) / CONSOLIDATED_CSV
    try:
        if not path.exists() or path.stat().st_mtime < not_before:
            return None
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        logger.warning(f"Batch summary without figures: could not read {path} ({exc})")
        return None


def _figures(row: pd.Series) -> dict[str, float]:
    columns = ("actual_production", "optimum_production", "actual_risk_pct", "optimum_risk_pct")
    return {col: float(row[col]) for col in columns if col in row.index and pd.notna(row[col])}


def summary_rows(results: dict[str, bool], consolidated: pd.DataFrame | None) -> list[SummaryRow]:
    """One row per segment of *results* (main period, base scenario), then the total."""
    needed = {"group", "period", "scenario", "n_segments", "segments"}
    if consolidated is None or consolidated.empty or not needed <= set(consolidated.columns):
        return [SummaryRow(segment, ok) for segment, ok in results.items()]
    base = consolidated[(consolidated["period"] == "main") & (consolidated["scenario"] == "base")]
    single = base[(base["n_segments"] == 1) & ~base["group"].astype(str).str.startswith("supersegment_")]
    by_segment = {str(row["segments"]).strip(): row for _, row in single.iterrows()}
    rows = [
        SummaryRow(segment, ok, **(_figures(by_segment[segment]) if ok and segment in by_segment else {}))
        for segment, ok in results.items()
    ]
    total = base[base["group"] == TOTAL]
    if not total.empty:
        rows.append(SummaryRow(TOTAL, None, **_figures(total.iloc[0])))
    return rows


def _meur(value: float | None) -> str:
    return "—" if value is None else f"{value / 1e6:,.1f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}%"


def _change(row: SummaryRow) -> str:
    if row.actual_production is None or row.optimum_production is None or row.actual_production == 0:
        return "—"
    return f"{100 * (row.optimum_production / row.actual_production - 1):+.1f}%"


def summary_table(rows: list[SummaryRow]) -> Table:
    table = Table(title="Batch summary — main period, base scenario", title_justify="left")
    table.add_column("Segment")
    table.add_column("Status")
    for header in ("Actual (M€)", "Proposed (M€)", "Change", "Risk actual", "Risk proposed"):
        table.add_column(header, justify="right")
    for row in rows:
        status = "" if row.ok is None else ("[green]OK[/green]" if row.ok else "[bold red]FAILED[/bold red]")
        table.add_row(
            escape(row.segment),
            status,
            _meur(row.actual_production),
            _meur(row.optimum_production),
            _change(row),
            _pct(row.actual_risk_pct),
            _pct(row.optimum_risk_pct),
            end_section=row is not rows[-1] and rows[rows.index(row) + 1].segment == TOTAL,
            style="bold" if row.ok is None else None,
        )
    return table


def print_batch_summary(
    results: dict[str, bool], consolidated: pd.DataFrame | None, console: Console | None = None
) -> None:
    console = console or get_console()
    console.print()
    console.print(summary_table(summary_rows(results, consolidated)))
    failed = [segment for segment, ok in results.items() if not ok]
    if failed:
        console.print(
            f"[bold red]{len(failed)} of {len(results)} segments failed:[/bold red] {escape(', '.join(failed))}"
        )
    else:
        console.print(f"[green]All {len(results)} segments completed.[/green]")
    if consolidated is None:
        console.print("No consolidated report from this run: figures are not shown.")
