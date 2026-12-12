"""Deck (en castellano) de la comparación de decisiones con b2_ever_h6 y con HRI.

Lee tres ejecuciones del pipeline sobre la misma población (:mod:`src.studies.hri.comparison`)
y monta un ``.pptx`` para la dirección de riesgos. Mismas reglas de gráfico que los decks del
estudio Apple: un eje por panel, etiquetas directas, rejilla recesiva.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from src.studies.apple.deck_charts import CURRENT, GRID, INK, MUTED, PROPOSED, _style, save_chart
from src.studies.apple.followup_deck import (
    C_ACCENT,
    C_MUTED,
    C_RISK,
    C_TILE,
    MARGIN,
    MESES,
    H,
    W,
    _bullets,
    _header,
    _picture,
    _table,
    _text,
    es,
    meur,
)
from src.studies.hri import wording
from src.studies.hri.comparison import compare, segment_equivalences
from src.studies.hri.out_of_time import ordering_check
from src.studies.hri.wording import delta_pct

ONLY_HRI = "#E67E22"  # celdas que solo acepta el HRI
NEITHER = "#EEF0F2"
UNOBSERVED = "#FFFFFF"


# --------------------------------------------------------------------------- #
# gráficos
# --------------------------------------------------------------------------- #
def chart_production(r: dict) -> plt.Figure:
    """Producción propuesta de cada decisión; la línea es la producción actual."""
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    bars = [
        (f"b2 ≤ {es(r['target_b2'], 2)} %\n(decisión de hoy)", b2.production, CURRENT),
        (f"HRI ≤ {es(r['target_hri'], 2)} %\n(zona de confort)", hri.production, PROPOSED),
    ]
    if equal:
        bars.append((f"HRI ≤ {es(b2.hri_pct, 3)} %\n(misma exigencia que hoy)", equal.production, "#85C1E9"))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    top = max(v for _, v, _ in bars) / 1e6
    for i, (_label, value, color) in enumerate(bars):
        ax.bar(i, value / 1e6, 0.58, color=color)
        note = "" if i == 0 else f"  ({delta_pct(value, b2.production)})"
        ax.text(
            i,
            value / 1e6 + 0.012 * top,
            f"{es(value / 1e6)} M€{note}",
            ha="center",
            fontsize=10.5,
            color=INK,
            fontweight="bold",
        )
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9.5)
    ax.set_ylim(0, top * 1.16)
    _style(ax, ylabel="producción propuesta (M€)")
    ax.set_title(
        "Producción propuesta según el indicador y su objetivo", fontsize=12.5, fontweight="bold", loc="left", pad=12
    )
    return fig


def chart_bridge(r: dict) -> plt.Figure:
    """Del b2 al HRI en dos pasos: ordenar distinto y exigir más."""
    b2, hri, equal = r["b2"].production / 1e6, r["hri"].production / 1e6, r["equal"].production / 1e6
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    steps = [
        ("decisión de hoy\n(b2)", 0.0, b2, CURRENT),
        ("ordenar por HRI,\nmisma exigencia", b2, equal - b2, PROPOSED),
        (wording.level_label(r), equal, hri - equal, "#C0392B"),
        ("decisión con HRI\n(zona de confort)", 0.0, hri, PROPOSED),
    ]
    low, high = min(b2, hri) * 0.9, max(b2, equal, hri) * 1.03
    for i, (_label, base, height, color) in enumerate(steps):
        ax.bar(i, height, 0.58, bottom=base, color=color)
        top = base + max(height, 0)
        text = f"{es(base + height)} M€" if i in (0, 3) else f"{height:+.1f} M€".replace(".", ",")
        ax.text(i, top + 0.012 * (high - low), text, ha="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s[0] for s in steps], fontsize=9.5)
    ax.set_ylim(low, high)
    _style(ax, ylabel="producción propuesta (M€, eje cortado)")
    ax.set_title("De dónde sale la diferencia", fontsize=12.5, fontweight="bold", loc="left", pad=12)
    return fig


def chart_cells(r: dict, other: str = "in_hri") -> plt.Figure:
    """Mapa de celdas: qué acepta cada indicador, por tramo de ingresos.

    *other* es la columna de la decisión con HRI que se compara con la de b2: ``in_hri`` (a su
    zona de confort) o ``in_equal`` (a la misma exigencia que la de b2).
    """
    surface, (row_var, col_var, *rest) = r["surface"], r["variables"]
    panels = sorted(surface[rest[0]].unique()) if rest else [None]
    rows, cols = sorted(surface[row_var].unique()), sorted(surface[col_var].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.6), squeeze=False)
    cmap = ListedColormap([UNOBSERVED, NEITHER, CURRENT, ONLY_HRI, PROPOSED])
    for ax, panel in zip(axes[0], panels, strict=True):
        part = surface if panel is None else surface[surface[rest[0]] == panel]
        grid = np.zeros((len(rows), len(cols)))
        for cell in part.itertuples():
            with_hri = getattr(cell, other)
            code = 4 if cell.in_b2 and with_hri else 2 if cell.in_b2 else 3 if with_hri else 1
            grid[rows.index(getattr(cell, row_var)), cols.index(getattr(cell, col_var))] = code
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=4, aspect="auto", origin="lower")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{int(c)}" for c in cols], fontsize=10)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{int(v)}" for v in rows], fontsize=10)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_color(GRID)
        safer = r.get("higher_is_safer", set())
        ax.set_xlabel("tramo de score interno" + (" (más alto = mejor)" if col_var in safer else ""), fontsize=11.5)
        ax.set_ylabel("tramo de score Equifax" + (" (más alto = mejor)" if row_var in safer else ""), fontsize=11.5)
        if panel is not None:
            ax.set_title(f"tramo de ingresos {int(panel)}", fontsize=12.5, color=MUTED, loc="left")
    fig.legend(
        handles=[
            Patch(color=PROPOSED, label="la aceptan los dos"),
            Patch(color=CURRENT, label="solo con b2"),
            Patch(color=ONLY_HRI, label="solo con HRI"),
            Patch(color=NEITHER, label="rechazada por los dos"),
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


# --------------------------------------------------------------------------- #
# diapositivas
# --------------------------------------------------------------------------- #
def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _left_align_last_table(slide, columns: tuple[int, ...]) -> None:
    """Alinea a la izquierda columnas de texto de la última tabla (``_table`` alinea a la derecha, para cifras)."""
    table = slide.shapes[-1].table
    for row in table.rows:
        for c in columns:
            for para in row.cells[c].text_frame.paragraphs:
                para.alignment = PP_ALIGN.LEFT


def _tile(slide, x, y, w, label: str, value: str, note: str, color=C_ACCENT) -> None:
    box = slide.shapes.add_shape(1, x, y, w, Inches(1.55))
    box.fill.solid()
    box.fill.fore_color.rgb = C_TILE
    box.line.fill.background()
    box.shadow.inherit = False
    _text(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.3), label, size=11.5)
    _text(
        slide, x + Inches(0.2), y + Inches(0.42), w - Inches(0.4), Inches(0.6), value, size=28, bold=True, color=color
    )
    _text(slide, x + Inches(0.2), y + Inches(1.1), w - Inches(0.4), Inches(0.4), note, size=10.5, color=C_MUTED)


def slide_title(prs, r: dict, today: str, population: str) -> None:
    slide = _blank(prs)
    _text(
        slide,
        MARGIN,
        Inches(1.2),
        W - 2 * MARGIN,
        Inches(0.4),
        "INDICADOR DE RIESGO · DEL B2 AL HRI",
        13,
        True,
        C_ACCENT,
    )
    _text(
        slide, MARGIN, Inches(1.65), W - 2 * MARGIN, Inches(1.0), "Cómo cambia la decisión de corte", size=38, bold=True
    )
    _text(
        slide,
        MARGIN,
        Inches(2.75),
        Inches(10.5),
        Inches(1.4),
        wording.lead(r),
        size=16,
        color=C_MUTED,
        spacing=1.25,
    )
    _text(
        slide,
        MARGIN,
        Inches(6.5),
        W - 2 * MARGIN,
        Inches(0.3),
        f"Riesgos  ·  {today}  ·  {population}",
        11,
        color=C_MUTED,
    )


def slide_summary(prs, r: dict, period: str, ordering: dict | None = None) -> None:
    slide = _blank(prs)
    y = _header(slide, "Lo que dice la simulación", "Resumen", period)
    b2, hri = r["b2"], r["hri"]
    w = (W - 2 * MARGIN - Inches(0.6)) / 3
    _tile(
        slide,
        MARGIN,
        y,
        w,
        f"Decisión de hoy: b2 ≤ {es(r['target_b2'], 2)} %",
        meur(b2.production),
        f"producción propuesta; su HRI es {es(b2.hri_pct, 2)} %",
        C_MUTED,
    )
    _tile(
        slide,
        MARGIN + w + Inches(0.3),
        y,
        w,
        f"Con HRI ≤ {es(r['target_hri'], 2)} %",
        meur(hri.production),
        f"{delta_pct(hri.production, b2.production)} frente a hoy; su b2 es {es(hri.b2_pct, 2)} %",
    )
    _tile(
        slide,
        MARGIN + 2 * (w + Inches(0.3)),
        y,
        w,
        "HRI equivalente al b2 de hoy",
        f"{es(b2.hri_pct, 2)} %",
        f"no {es(r['target_hri'], 2)} %: el objetivo de HRI pide {'más' if wording.stricter(r) else 'menos'} que el de b2",
        C_RISK,
    )
    items = [
        (
            "Los dos objetivos no piden lo mismo.",
            f"La decisión de hoy cumple el b2 de {es(r['target_b2'], 2)} % con un HRI de {es(b2.hri_pct, 2)} %, "
            f"{'por encima' if wording.stricter(r) else 'por debajo'} de la zona "
            f"de confort de {es(r['target_hri'], 2)} %. Para que el cambio de indicador fuera neutro, el objetivo de HRI tendría que "
            f"ser {es(b2.hri_pct, 2)} %.",
        ),
        wording.indicator_bullet(r),
        wording.after_summary(r),
    ]
    if ordering is not None and (gain := wording.ordering_summary(ordering, r)):
        items.append(gain)
    _bullets(slide, MARGIN, y + Inches(1.9), W - 2 * MARGIN, items, size=13 if len(items) <= 3 else 12.5)


def slide_design(prs, r: dict, period: str, population: str) -> None:
    slide = _blank(prs)
    y = _header(slide, "Qué se ha simulado", "Método", period)
    equal = r["equal"]
    rows = [
        ["Decisión", "Indicador que optimiza", "Objetivo", "Qué responde"],
        ["A", "b2_ever_h6", f"{es(r['target_b2'], 2)} %", "La decisión de hoy"],
        ["B", "HRI", f"{es(r['target_hri'], 2)} %", "La decisión con las zonas de confort tal cual"],
    ]
    if equal:
        rows.append(
            [
                "C",
                "HRI",
                f"{es(r['b2'].hri_pct, 3)} %",
                "Solo el efecto de ordenar distinto: el HRI exacto de la decisión A",
            ]
        )
    bottom = _table(
        slide, MARGIN, y + Inches(0.1), W - 2 * MARGIN, rows, col_w=[1.2, 2.6, 1.4, 6.0], row_h=0.4, font_pt=12
    )
    _left_align_last_table(slide, (1, 3))
    _bullets(
        slide,
        MARGIN,
        bottom + Inches(0.35),
        W - 2 * MARGIN,
        [
            (
                "Población.",
                f"{population}, como un solo segmento y sin suelos entre tramos: {meur(r['actual_production'])} de producción "
                f"actual, b2 de {es(r['actual_b2_pct'], 2)} % y HRI de {es(r['actual_hri_pct'], 2)} %.",
            ),
            (
                "Misma base para las tres.",
                "Mismos datos, mismos tramos de score y el mismo suavizado de las celdas con pocos contratos, aplicado a los dos "
                "indicadores. Las tres decisiones se valoran sobre una única superficie de riesgo. La C se obtiene resolviendo "
                "la optimización con HRI al nivel exacto de la decisión A.",
            ),
            (
                "Cada decisión se mide con los dos indicadores.",
                "Así se ve qué b2 tiene la decisión tomada con HRI y qué HRI tiene la tomada con b2.",
            ),
            (
                "Qué es el HRI aquí.",
                "Numerador entre denominador armonizados a seis meses, sin multiplicador; el b2 lleva su multiplicador de 7. "
                "Por eso los dos objetivos no están en la misma escala.",
            ),
        ],
        size=12.5,
    )


def slide_results(prs, r: dict, img: Path, period: str) -> None:
    slide = _blank(prs)
    y = _header(slide, wording.results_title(r), "Resultados", period)
    half = Inches(6.6)
    _picture(slide, img, MARGIN, y, half, H - y - Inches(0.5))
    x2 = MARGIN + half + Inches(0.35)
    w2 = W - x2 - MARGIN
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    rows = [
        ["Decisión", "Producción", "b2", "HRI", "Celdas"],
        [
            f"A · b2 ≤ {es(r['target_b2'], 2)} %",
            meur(b2.production),
            es(b2.b2_pct, 2, " %"),
            es(b2.hri_pct, 2, " %"),
            str(b2.cells),
        ],
        [
            f"B · HRI ≤ {es(r['target_hri'], 2)} %",
            meur(hri.production),
            es(hri.b2_pct, 2, " %"),
            es(hri.hri_pct, 2, " %"),
            str(hri.cells),
        ],
    ]
    if equal:
        rows.append(
            [
                f"C · HRI ≤ {es(b2.hri_pct, 3)} %",
                meur(equal.production),
                es(equal.b2_pct, 2, " %"),
                es(equal.hri_pct, 2, " %"),
                str(equal.cells),
            ]
        )
    bottom = _table(slide, x2, y + Inches(0.1), w2, rows, col_w=[2.5, 1.5, 1.0, 1.0, 0.9], row_h=0.4, font_pt=11.5)
    _bullets(
        slide,
        x2,
        bottom + Inches(0.3),
        w2,
        [
            ("B frente a A.", wording.results_b_vs_a(r)),
            ("Swap-in.", f"A recupera {meur(b2.swap_in)} de demanda hoy rechazada y B {meur(hri.swap_in)}."),
            ("Actual.", wording.results_actual(r)),
        ],
        size=12,
    )


def slide_bridge(prs, r: dict, img: Path, period: str) -> None:
    slide = _blank(prs)
    y = _header(slide, wording.bridge_title(r), "Descomposición", period)
    half = Inches(6.6)
    _picture(slide, img, MARGIN, y, half, H - y - Inches(0.5))
    x2 = MARGIN + half + Inches(0.35)
    b2, equal = r["b2"], r["equal"]
    _bullets(
        slide,
        x2,
        y + Inches(0.15),
        W - x2 - MARGIN,
        [
            (
                "Paso 1 · Ordenar por HRI.",
                f"Con la misma exigencia que hoy (el HRI de la decisión A, {es(b2.hri_pct, 3)} %), elegir las celdas con el HRI da "
                f"{delta_pct(equal.production, b2.production)} de producción. A cambio el b2 sube a {es(equal.b2_pct, 2)} %.",
            ),
            wording.bridge_level_step(r),
            ("Resultado.", wording.bridge_result(r)),
            (
                "Por qué no cuadra la escala.",
                f"En toda la población el HRI es el {es(100 * r['actual_hri_pct'] / r['actual_b2_pct'], 0)} % del b2, pero en la "
                f"cartera que se acepta es el {es(100 * b2.hri_pct / b2.b2_pct, 0)} %: en las mejores celdas los dos indicadores "
                "se acercan.",
            ),
        ],
        size=12.5,
    )


def slide_cells(prs, r: dict, img: Path, period: str, equal_exigency: bool = False) -> None:
    """Qué celdas distinguen la decisión con b2 de una decisión con HRI.

    Con las zonas de confort (A con B) se mezclan dos efectos: el indicador y un objetivo más
    exigente. A igual exigencia (A con C) solo queda el del indicador.
    """
    slide = _blank(prs)
    title = (
        "Qué celdas cambian a igual exigencia (A con C)"
        if equal_exigency
        else "Qué celdas cambian con las zonas de confort (A con B)"
    )
    y = _header(slide, title, "Detalle", period)
    left = Inches(7.4)
    _picture(slide, img, MARGIN, y, left, H - y - Inches(0.45))
    x2 = MARGIN + left + Inches(0.3)
    w2 = W - x2 - MARGIN
    g = r["groups_equal"] if equal_exigency else r["groups"]
    rows = [["Celdas", "Nº", "Producción", "b2", "HRI"]]
    for label, key in (("Las aceptan los dos", "both"), ("Solo con b2", "only_b2"), ("Solo con HRI", "only_hri")):
        d = g[key]
        rows.append([label, str(d.cells), meur(d.production), es(d.b2_pct, 2, " %"), es(d.hri_pct, 2, " %")])
    bottom = _table(slide, x2, y + Inches(0.1), w2, rows, col_w=[2.2, 0.6, 1.4, 0.9, 0.9], row_h=0.4, font_pt=11)
    common = (
        "Coinciden en casi todo.",
        f"{g['both'].cells} celdas y {meur(g['both'].production)} son comunes a las dos decisiones.",
    )
    if equal_exigency:
        items = [
            common,
            (
                "Lo que el HRI saca.",
                f"{g['only_b2'].cells} celdas ({meur(g['only_b2'].production)}), con b2 de {es(g['only_b2'].b2_pct, 2)} % y HRI de "
                f"{es(g['only_b2'].hri_pct, 2)} %.",
            ),
            (
                "Lo que el HRI mete.",
                f"{g['only_hri'].cells} celdas ({meur(g['only_hri'].production)}): su b2 es alto ({es(g['only_hri'].b2_pct, 2)} %) pero "
                f"su HRI moderado ({es(g['only_hri'].hri_pct, 2)} %).",
            ),
            (
                "Este intercambio es todo el efecto del indicador.",
                f"{delta_pct(r['equal'].production, r['b2'].production)} de producción con el mismo HRI; el b2 sube de "
                f"{es(r['b2'].b2_pct, 2)} % a {es(r['equal'].b2_pct, 2)} %.",
            ),
        ]
    else:
        items = [
            common,
            (
                "Lo que el HRI deja fuera.",
                f"{g['only_b2'].cells} celdas ({meur(g['only_b2'].production)}). Con un b2 de {es(g['only_b2'].b2_pct, 2)} % caben "
                f"en la decisión de hoy, pero su HRI es {es(g['only_b2'].hri_pct, 2)} %, muy por encima del objetivo.",
            ),
            (
                "Lo que el HRI deja entrar.",
                f"{g['only_hri'].cells} celdas ({meur(g['only_hri'].production)}) con un b2 alto ({es(g['only_hri'].b2_pct, 2)} %) y "
                f"un HRI moderado ({es(g['only_hri'].hri_pct, 2)} %).",
            ),
            (
                "Aquí se mezclan dos efectos.",
                "El indicador y un objetivo más exigente. La diapositiva siguiente deja solo el primero.",
            ),
        ]
    _bullets(slide, x2, bottom + Inches(0.3), w2, items, size=12)


def slide_out_of_time(prs, r: dict, period: str) -> None:
    slide = _blank(prs)
    y = _header(slide, wording.after_title(r), "Contraste", period)
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    rows = [
        [
            "Decisión",
            "b2 en la muestra",
            "b2 después",
            "HRI en la muestra",
            "HRI después",
            "Producción contratada después",
        ],
        [
            f"A · b2 ≤ {es(r['target_b2'], 2)} %",
            es(b2.b2_pct, 2, " %"),
            es(b2.mr_b2_pct, 2, " %"),
            es(b2.hri_pct, 2, " %"),
            es(b2.mr_hri_pct, 2, " %"),
            meur(b2.mr_production),
        ],
        [
            f"B · HRI ≤ {es(r['target_hri'], 2)} %",
            es(hri.b2_pct, 2, " %"),
            es(hri.mr_b2_pct, 2, " %"),
            es(hri.hri_pct, 2, " %"),
            es(hri.mr_hri_pct, 2, " %"),
            meur(hri.mr_production),
        ],
    ]
    if equal:
        rows.append(
            [
                f"C · HRI ≤ {es(b2.hri_pct, 3)} %",
                es(equal.b2_pct, 2, " %"),
                es(equal.mr_b2_pct, 2, " %"),
                es(equal.hri_pct, 2, " %"),
                es(equal.mr_hri_pct, 2, " %"),
                meur(equal.mr_production),
            ]
        )
    bottom = _table(
        slide,
        MARGIN,
        y + Inches(0.1),
        W - 2 * MARGIN,
        rows,
        col_w=[2.4, 1.5, 1.4, 1.6, 1.4, 2.6],
        row_h=0.42,
        font_pt=12,
    )
    _bullets(
        slide,
        MARGIN,
        bottom + Inches(0.35),
        W - 2 * MARGIN,
        [
            (
                "Cómo se mide.",
                "Las mismas celdas aceptadas, aplicadas a la cohorte posterior al periodo de estudio, con los impagos reales de lo "
                "contratado (sin inferencia sobre los rechazados).",
            ),
            wording.after_bullet(r),
            (
                "El nivel de HRI ha subido.",
                f"En toda la población el HRI pasa de {es(r['actual_hri_pct'], 2)} % a {es(r['mr_actual_hri_pct'], 2)} % entre los "
                f"dos periodos, mientras el b2 apenas se mueve ({es(r['actual_b2_pct'], 2)} % → {es(r['mr_actual_b2_pct'], 2)} %). "
                "Un objetivo de HRI fijado con el periodo de estudio se queda corto después.",
            ),
        ],
        size=12.5,
    )


def slide_equivalence(prs, r: dict, table: pd.DataFrame, period: str) -> None:
    """Qué objetivo de HRI mantiene la exigencia de hoy en cada segmento."""
    slide = _blank(prs)
    y = _header(slide, "Qué objetivo de HRI equivale al de hoy, por segmento", "Equivalencia", period)
    rows = [
        ["Segmento", "Objetivo b2", "b2 de la decisión", "HRI equivalente", "HRI / b2", "HRI / b2 en lo contratado"]
    ]
    for row in table.itertuples():
        rows.append(
            [
                row.segment,
                es(row.target_b2, 2, " %"),
                es(row.b2_pct, 2, " %"),
                es(row.hri_pct, 2, " %"),
                es(row.ratio, 2),
                es(row.booked_ratio, 2),
            ]
        )
    bottom = _table(
        slide,
        MARGIN,
        y + Inches(0.1),
        W - 2 * MARGIN,
        rows,
        col_w=[3.4, 1.3, 1.6, 1.6, 1.2, 2.2],
        row_h=0.36,
        font_pt=11.5,
    )
    implied = r["target_hri"] / r["target_b2"]
    _bullets(
        slide,
        MARGIN,
        bottom + Inches(0.3),
        W - 2 * MARGIN,
        [
            (
                "Cómo se lee.",
                "Para cada segmento se toma la decisión que hoy sale con su objetivo de b2 y se mide su HRI. Ese HRI es el "
                "objetivo que mantiene la exigencia actual.",
            ),
            (
                "No hay un factor único.",
                f"La relación va de {es(table['ratio'].min(), 2)} a {es(table['ratio'].max(), 2)} según el segmento. Las zonas de "
                f"confort ({es(r['target_hri'], 2)} % sobre {es(r['target_b2'], 2)} %) implican {es(implied, 2)}: "
                f"{int((table['ratio'] > implied + 0.01).sum())} de {len(table)} segmentos quedan por encima, y ahí ese objetivo "
                "de HRI endurece la política.",
            ),
            (
                "Por qué.",
                f"En lo que se acepta, el HRI está más cerca del b2 que en el conjunto de lo contratado (ahí la relación va de "
                f"{es(table['booked_ratio'].min(), 2)} a {es(table['booked_ratio'].max(), 2)}). Un objetivo fijado con la cartera "
                "total sale demasiado exigente para la cartera aceptada.",
            ),
            (
                "Cautela.",
                "Los segmentos comparten el modelo de riesgo, como en producción. Los que tienen pocos contratos por celda dan "
                "una equivalencia menos fiable. Si un objetivo de b2 no se alcanza por un suelo heredado, la fila refleja el b2 "
                "real de la decisión.",
            ),
        ],
        size=12,
    )


def _interval_sentence(r: dict) -> str:
    """What the HRI interval of decision B says about the gap between the target and its equivalent."""
    interval = r.get("hri_ci")
    if interval is None:
        return "Estas ejecuciones no calculan todavía el intervalo de confianza del HRI."
    lower, upper = interval
    sentence = f"El HRI de la decisión B ({es(r['hri'].hri_pct, 2)} %) tiene un intervalo del 95 % de {es(lower, 2)} a {es(upper, 2)} %."
    equivalent = r["b2"].hri_pct
    if lower <= equivalent <= upper and lower <= r["target_hri"] <= upper:
        sentence += (
            f" El objetivo ({es(r['target_hri'], 2)} %) y su equivalente ({es(equivalent, 2)} %) caben los dos dentro: "
            "con este volumen la medida no los distingue."
        )
    return sentence


def slide_closing(prs, r: dict, has_equivalence: bool = False, ordering: dict | None = None) -> None:
    slide = _blank(prs)
    y = _header(slide, "Qué hay que decidir y qué falta", "Decisión y límites")
    half = (W - 2 * MARGIN - Inches(0.5)) / 2
    _text(slide, MARGIN, y, half, Inches(0.4), "Qué hay que decidir", size=15, bold=True, color=C_ACCENT)
    _bullets(
        slide,
        MARGIN,
        y + Inches(0.5),
        half,
        [
            ("Recalibrar el objetivo de HRI.", wording.recalibrate(r)),
            (
                "¿Con qué periodo se fija?",
                "El HRI ha subido entre el periodo de estudio y el posterior más que el b2. Conviene revisar la zona de confort "
                "con la cohorte reciente antes de adoptarla.",
            ),
            (
                "¿Un objetivo por segmento?",
                "La equivalencia cambia de un segmento a otro (diapositiva anterior): un factor único deja a unos más "
                "exigentes y a otros menos. Lo coherente es fijar el HRI de cada segmento a partir de su decisión de hoy."
                if has_equivalence
                else "Solo se ha simulado esta población. La equivalencia entre objetivos puede ser distinta en cada segmento.",
            ),
        ]
        + ([gain] if (gain := _gain_point(r, ordering)) else []),
        size=12.5,
    )
    x2 = MARGIN + half + Inches(0.5)
    _text(slide, x2, y, half, Inches(0.4), "Límites de la simulación", size=15, bold=True, color=C_RISK)
    _bullets(
        slide,
        x2,
        y + Inches(0.5),
        half,
        [
            (
                "Población experimental.",
                "Los tres tramos de no premium juntos y sin suelos; en producción van separados y encadenados.",
            ),
            ("Intervalos de confianza.", _interval_sentence(r)),
            ("Periodo posterior.", "Con HRI se conserva la máscara del periodo de estudio; no se reoptimiza."),
            (
                "Numerador escaso.",
                "El HRI tiene pocos impagos por celda. Por eso se suaviza con un modelo entrenado con todos los segmentos "
                "directos, igual que el b2.",
            ),
            (
                "Ingresos.",
                "El modelo de riesgo no usa el tramo de ingresos, así que el suavizado es igual en los dos tramos.",
            ),
        ],
        size=12.5,
    )


def _gain_point(r: dict, ordering: dict | None) -> tuple[str, str] | None:
    """El punto del cierre sobre la ganancia de ordenar por HRI: contrastado si hay datos por préstamo."""
    if ordering is not None and (point := wording.ordering_summary(ordering, r)):
        return point
    return wording.unconfirmed_gain(r)


def slide_ordering(prs, r: dict, o: dict, period: str) -> None:
    """A igual HRI realizado en la cohorte posterior, ¿qué ordenación da más producción?"""
    slide = _blank(prs)
    y = _header(slide, wording.ordering_title(o, r), "Contraste de la ordenación", period)

    def cell(value: float) -> str:
        return "—" if np.isnan(value) else meur(value)

    rows = [["HRI después, como máximo", "Ordenando por b2", "Ordenando por HRI", "Diferencia", "Intervalo al 95 %"]]
    for _, row in o["at_realised"].iterrows():
        both = not (np.isnan(row["b2"]) or np.isnan(row["hri"]))
        rows.append(
            [
                f"{es(row['cap'], 2)} %",
                cell(row["b2"]),
                cell(row["hri"]),
                delta_pct(row["hri"], row["b2"]) if both else "—",
                wording.ordering_interval(row) if both else "—",
            ]
        )
    bottom = _table(
        slide, MARGIN, y + Inches(0.1), W - 2 * MARGIN, rows, col_w=[2.4, 1.9, 1.9, 1.3, 2.6], row_h=0.38, font_pt=12
    )
    _bullets(
        slide,
        MARGIN,
        bottom + Inches(0.3),
        W - 2 * MARGIN,
        [
            (
                "Cómo se mide.",
                "Las dos ordenaciones se resuelven sobre la misma superficie de celdas en una escalera de niveles (pasos de "
                f"{es(o['level_step'], 2)} puntos) y cada decisión se aplica a la cohorte posterior. La tabla da la mayor "
                "producción en la muestra que cada ordenación consigue sin pasar de ese HRI después; el intervalo remuestrea "
                "los préstamos de esa cohorte. Solo hay diferencia probada si el intervalo no contiene el cero.",
            ),
            wording.ordering_cells(o),
            wording.ordering_uncertainty(o),
        ],
        size=12.5,
    )


def build(
    runs_dir: Path,
    out_path: Path,
    segment: str,
    population: str,
    period: str,
    today: str | None = None,
    equivalence_runs: tuple[Path, Path] | None = None,
) -> Path:
    """*equivalence_runs* = (batch optimised on b2, batch optimised on HRI) of every segment: adds the
    slide with the HRI target equivalent to each segment's b2 target."""
    r = compare(runs_dir, segment)
    equivalence = segment_equivalences(*equivalence_runs) if equivalence_runs else pd.DataFrame()
    img = out_path.parent / "images_hri"
    charts = {
        "production": save_chart(chart_production(r), img / "produccion.png"),
        "bridge": save_chart(chart_bridge(r), img / "descomposicion.png") if r["equal"] else None,
        "cells": save_chart(chart_cells(r), img / "celdas.png"),
        "cells_equal": save_chart(chart_cells(r, "in_equal"), img / "celdas_igual_exigencia.png")
        if r["equal"]
        else None,
    }
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    d = date.today()
    slide_title(prs, r, today or f"{d.day} {MESES[d.month - 1]} {d.year}", population)
    ordering = ordering_check(runs_dir / "B" / segment, r)
    if ordering is not None and ordering["at_realised"].dropna(how="all", subset=["b2", "hri"]).empty:
        ordering = None
    slide_summary(prs, r, period, ordering)
    slide_design(prs, r, period, population)
    slide_results(prs, r, charts["production"], period)
    if charts["bridge"]:
        slide_bridge(prs, r, charts["bridge"], period)
    slide_cells(prs, r, charts["cells"], period)
    if charts["cells_equal"]:
        slide_cells(prs, r, charts["cells_equal"], period, equal_exigency=True)
    slide_out_of_time(prs, r, period)
    if ordering is not None:
        slide_ordering(prs, r, ordering, period)
    if not equivalence.empty:
        slide_equivalence(prs, r, equivalence, period)
    slide_closing(prs, r, has_equivalence=not equivalence.empty, ordering=ordering)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path
