"""Deck de la comparación de decisiones con b2_ever_h6 y con HRI (en castellano).

Lee dos ejecuciones del pipeline sobre la misma población —optimizada por b2 y por HRI, cada
una a su zona de confort— y monta un ``.pptx``. La tercera decisión (HRI a la misma exigencia
que la de b2) se resuelve al generar el deck. La lógica está en :mod:`src.studies.hri`.

Uso:
    uv run python generate_hri_deck.py --runs-dir output/exp_hri --segment exp-no-premium
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

from src.studies.hri.deck import build


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="output/exp_hri", help="carpeta con las ejecuciones A (b2) y B (HRI)")
    p.add_argument("--segment", default="exp-no-premium")
    p.add_argument("--population", default="PL conocidos no premium")
    p.add_argument("--period", default="originación ago 2024 - jul 2025")
    p.add_argument("--output", default="output/hri_deck/HRI_vs_b2_no_premium.pptx")
    p.add_argument(
        "--equivalence-runs",
        nargs=2,
        metavar=("B2_DIR", "HRI_DIR"),
        default=None,
        help="dos batches de todos los segmentos (optimizado por b2 y por HRI): añade la equivalencia por segmento. "
        "Por defecto <runs-dir>/all_b2 y <runs-dir>/all_hri si existen.",
    )
    args = p.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    missing = [run for run in ("A", "B") if not (runs_dir / run / args.segment / "data").is_dir()]
    if missing:
        logger.error(f"Faltan las ejecuciones {missing} en {runs_dir}/<ejecución>/{args.segment}/data")
        return 1
    equivalence = tuple(Path(d) for d in args.equivalence_runs) if args.equivalence_runs else None
    if equivalence is None and (runs_dir / "all_b2").is_dir() and (runs_dir / "all_hri").is_dir():
        equivalence = (runs_dir / "all_b2", runs_dir / "all_hri")
    path = build(runs_dir, Path(args.output), args.segment, args.population, args.period, equivalence_runs=equivalence)
    logger.info(f"Deck escrito: {path}")
    print(f"\nDeck: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
