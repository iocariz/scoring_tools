"""Frases del deck b2 vs HRI que dependen del signo de los resultados.

El deck se escribió con un resultado (la decisión con HRI producía menos y el orden apenas
cambiaba) y sus frases lo daban por hecho. Con el modelo compartido la decisión con HRI produce
más y el efecto del orden es grande: cada frase de aquí se decide con las cifras de
:func:`src.studies.hri.comparison.compare`, no con el resultado de una ejecución concreta.
"""

from __future__ import annotations

import math

from src.studies.apple.followup_deck import es, meur

SMALL_EFFECT = 0.01  # por debajo de un 1 % de producción, el efecto del orden «cambia poco»
SAME_RATE_PP = 0.02  # dos tasas a menos de 0,02 pp se leen como iguales
NO_EFFECT = 0.0005  # una producción que se mueve menos de un 0,05 % se imprime como 0,0 %


def delta_pct(new: float, old: float) -> str:
    return f"{100 * (new / old - 1):+.1f}".replace(".", ",") + " %"


def net_effect(r: dict) -> float:
    """Producción de la decisión con HRI frente a la de hoy (fracción)."""
    return r["hri"].production / r["b2"].production - 1


def order_effect(r: dict) -> float | None:
    """Efecto de elegir las celdas con el HRI a igual exigencia; ``None`` sin la decisión C."""
    return r["equal"].production / r["b2"].production - 1 if r["equal"] else None


def stricter(r: dict) -> bool:
    """¿El objetivo de HRI pide más que el HRI de la decisión de hoy?"""
    return r["target_hri"] < r["b2"].hri_pct


def _exigency(r: dict) -> str:
    return "más exigente" if stricter(r) else "menos exigente"


def _order_is_small(r: dict) -> bool:
    order = order_effect(r)
    return order is None or abs(order) < SMALL_EFFECT


def lead(r: dict) -> str:
    """El párrafo de la portada."""
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    net = net_effect(r)
    change = (
        "apenas cambia la producción propuesta"
        if abs(net) < NO_EFFECT
        else f"{'recorta' if net < 0 else 'aumenta'} la producción propuesta un {es(abs(100 * net))} %"
    )
    text = (
        f"Con las zonas de confort tal como están (b2 {es(r['target_b2'], 2)} %, HRI {es(r['target_hri'], 2)} %), pasar al HRI "
        f"{change}. "
    )
    if _order_is_small(r):
        level_explains_it = abs(net) >= NO_EFFECT and (net < 0) == stricter(r)  # only if it points the same way
        if level_explains_it:
            text += f"Casi todo el efecto viene de que el objetivo de HRI es {_exigency(r)}, no de que el indicador ordene distinto. "
    else:
        text += (
            f"Son dos efectos: elegir las celdas con el HRI ({delta_pct(equal.production, b2.production)}) y un objetivo de "
            f"HRI {_exigency(r)} que el equivalente ({delta_pct(hri.production, equal.production)}). "
        )
    return text + f"Para que los dos objetivos pidan lo mismo, el de HRI tendría que ser {es(b2.hri_pct, 2)} %."


def indicator_bullet(r: dict) -> tuple[str, str]:
    b2, equal = r["b2"], r["equal"]
    correlation = f"(correlación de rangos {es(r['rank_correlation'], 2)})"
    if not equal:
        return "El indicador en sí cambia poco.", f"Los dos ordenan las celdas casi igual {correlation}."
    at_equal = (
        f"optimizar con HRI da {meur(equal.production)} ({delta_pct(equal.production, b2.production)}), "
        f"con un b2 de {es(equal.b2_pct, 2)} %."
    )
    if _order_is_small(r):
        return (
            "El indicador en sí cambia poco.",
            f"Los dos ordenan las celdas casi igual {correlation}. A igual exigencia, {at_equal}",
        )
    return (
        "El indicador en sí también mueve la decisión.",
        f"Los dos ordenan las celdas de forma parecida {correlation}, pero a igual exigencia {at_equal}",
    )


def results_title(r: dict) -> str:
    return f"Con las zonas de confort, el HRI acepta {'menos' if net_effect(r) < 0 else 'más'}"


def results_b_vs_a(r: dict) -> str:
    b2, hri = r["b2"], r["hri"]
    hri_move = f"el HRI pasa de {es(b2.hri_pct, 2)} % a {es(hri.hri_pct, 2)} %"
    if abs(hri.b2_pct - b2.b2_pct) < SAME_RATE_PP:
        detail = f"El b2 queda igual ({es(hri.b2_pct, 2)} %): lo que cambia es que {hri_move}."
    else:
        detail = f"El b2 pasa de {es(b2.b2_pct, 2)} % a {es(hri.b2_pct, 2)} % y {hri_move}."
    return f"{delta_pct(hri.production, b2.production)} de producción. {detail}"


def results_actual(r: dict) -> str:
    text = f"La producción actual es {meur(r['actual_production'])}"
    if max(r["b2"].production, r["hri"].production) >= r["actual_production"]:
        return text + "."
    return text + f": las dos decisiones recortan, B algo {'más' if net_effect(r) < 0 else 'menos'}."


def bridge_title(r: dict) -> str:
    if _order_is_small(r):
        return "La diferencia es de nivel, no de indicador"
    if order_effect(r) > 0 and stricter(r):
        return "Ordenar por HRI suma y el objetivo más exigente resta"
    return "La diferencia viene del orden y del nivel"


def level_label(r: dict) -> str:
    """Etiqueta del paso de nivel en el gráfico de descomposición."""
    return f"objetivo de HRI\n{_exigency(r)}"


def bridge_level_step(r: dict) -> tuple[str, str]:
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    heading, move, verb = (
        ("Paso 2 · Exigir más.", "Bajar", "quita") if stricter(r) else ("Paso 2 · Exigir menos.", "Subir", "añade")
    )
    return (
        heading,
        f"{move} el objetivo de {es(b2.hri_pct, 3)} % a {es(r['target_hri'], 2)} % {verb} "
        f"{meur(abs(equal.production - hri.production))} ({delta_pct(hri.production, equal.production)}).",
    )


def bridge_result(r: dict) -> str:
    hri, target = r["hri"], r["target_b2"]
    net = f"{delta_pct(hri.production, r['b2'].production)} neto. "
    shown, shown_target = round(hri.b2_pct, 2), round(target, 2)  # as printed: equal figures must not read as different
    if shown < shown_target:
        return net + f"La zona de confort de HRI equivale a un b2 más estricto que el {es(target, 2)} % de hoy."
    where = "por encima del" if shown > shown_target else "en línea con el"
    return net + f"La decisión con HRI acaba con un b2 de {es(hri.b2_pct, 2)} %, {where} {es(target, 2)} % de hoy."


def _after_is_known(*decisions) -> bool:
    """¿Tienen HRI observado en la cohorte posterior todas las decisiones dadas?"""
    return all(d is not None and not math.isnan(d.mr_hri_pct) for d in decisions)


def _hri_is_worse_after(r: dict) -> bool:
    return r["hri"].mr_hri_pct >= r["b2"].mr_hri_pct


def after_title(r: dict) -> str:
    decisions = [d for d in (r["b2"], r["hri"], r["equal"]) if d]
    if not _after_is_known(*decisions):
        return "Fuera de muestra: lo que dan las mismas celdas después"
    if all(d.mr_hri_pct > r["target_hri"] for d in decisions):
        return "Fuera de muestra, ninguna cumple el objetivo de HRI"
    if _hri_is_worse_after(r):
        return "Fuera de muestra, decidir con HRI no da un HRI mejor"
    return "Fuera de muestra, la decisión con HRI da un HRI mejor"


def after_summary(r: dict) -> tuple[str, str]:
    """El punto del resumen sobre la cohorte posterior (decisiones A y B)."""
    b2, hri, target = r["b2"], r["hri"], r["target_hri"]
    if not _after_is_known(b2, hri):
        return (
            "Fuera de muestra no se puede comparar.",
            "La cohorte posterior no tiene HRI observado en las celdas de las dos decisiones.",
        )
    meets = {
        (False, False): "Ninguna cumple",
        (True, False): "Solo la de hoy cumple",
        (False, True): "Solo la de HRI cumple",
        (True, True): "Las dos cumplen",
    }[(b2.mr_hri_pct <= target, hri.mr_hri_pct <= target)]
    heading = (
        "Fuera de muestra no hay ventaja visible."
        if _hri_is_worse_after(r)
        else "Fuera de muestra la decisión con HRI sale mejor."
    )
    return (
        heading,
        f"Sobre la cohorte posterior, la decisión de hoy da un HRI de {es(b2.mr_hri_pct, 2)} % y la de HRI un "
        f"{es(hri.mr_hri_pct, 2)} %. {meets} el {es(target, 2)} %.",
    )


def after_bullet(r: dict) -> tuple[str, str]:
    """El punto de la diapositiva de contraste sobre las decisiones tomadas con HRI."""
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    figures = (
        f"El HRI posterior de B es {es(hri.mr_hri_pct, 2)} %"
        + (f" y el de C {es(equal.mr_hri_pct, 2)} %" if equal else "")
        + f", frente a {es(b2.mr_hri_pct, 2)} % de la decisión de hoy"
    )
    if not _after_is_known(b2, hri):
        return "Sin dato posterior para comparar.", figures + "."
    if not _hri_is_worse_after(r):
        return "La decisión tomada con HRI sale mejor en HRI.", figures + "."
    same_in_b2 = "; en b2 pasa lo mismo" if hri.mr_b2_pct > b2.mr_b2_pct else ""
    return (
        "Las decisiones tomadas con HRI no salen mejor.",
        f"{figures}{same_in_b2}. La diferencia descansa en pocas celdas: se lee como «no hay ventaja visible», "
        "no como «es peor».",
    )


def recalibrate(r: dict) -> str:
    """El punto «Recalibrar el objetivo de HRI» del cierre."""
    b2, hri, equal = r["b2"], r["hri"], r["equal"]
    target = es(r["target_hri"], 2)
    text = f"Si debe equivaler al de b2, {target} % no lo es: para esta población el equivalente es {es(b2.hri_pct, 2)} %. "
    net = delta_pct(hri.production, b2.production)
    if stricter(r) and net_effect(r) < 0:
        return text + (
            f"Con {target} % se endurece la política y se pierde un {es(abs(100 * net_effect(r)))} % de producción "
            "sin haberlo decidido."
        )
    if stricter(r) and equal and order_effect(r) > 0:
        return text + (
            f"Con {target} % el objetivo es más exigente ({delta_pct(hri.production, equal.production)} de producción); "
            f"en la muestra lo compensa elegir las celdas con el HRI ({net} neto), con un b2 de {es(hri.b2_pct, 2)} %."
        )
    return (
        text
        + f"Con {target} % la producción propuesta cambia un {net} frente a la decisión de hoy sin haberlo decidido."
    )


def unconfirmed_gain(r: dict) -> tuple[str, str] | None:
    """La ganancia de ordenar por HRI en la muestra, cuando la cohorte posterior no la confirma."""
    b2, equal = r["b2"], r["equal"]
    order = order_effect(r)
    if order is None or order < SMALL_EFFECT or not _after_is_known(b2, equal) or equal.mr_hri_pct <= b2.mr_hri_pct:
        return None
    return (
        "¿Fiarse de la ganancia del HRI?",
        f"A igual exigencia el HRI da {delta_pct(equal.production, b2.production)} de producción en la muestra, pero después "
        f"esas celdas dan un HRI de {es(equal.mr_hri_pct, 2)} % frente a {es(b2.mr_hri_pct, 2)} % de la decisión de hoy. "
        "La ganancia no está confirmada fuera de muestra.",
    )


def _signed(value: float, decimals: int = 2, suffix: str = "") -> str:
    return "—" if math.isnan(value) else f"{value:+.{decimals}f}".replace(".", ",") + suffix


def _thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def ordering_row(o: dict):
    """La fila que se cita: el tope más exigente con intervalo; sin ninguno, el más exigente comparable."""
    table = o["at_realised"].dropna(subset=["b2", "hri"])
    if table.empty:
        return None
    measured = table.dropna(subset=["diff_lower", "diff_upper"])
    return (measured if not measured.empty else table).iloc[0]


def ordering_interval(row) -> str:
    """«de −22,0 % a +5,1 %», o raya si no hay intervalo."""
    if math.isnan(row["diff_lower"]) or math.isnan(row["diff_upper"]):
        return "—"
    return f"de {_signed(row['diff_lower'], 1, ' %')} a {_signed(row['diff_upper'], 1, ' %')}"


def ordering_verdict(o: dict) -> str | None:
    """«more» / «less» solo si el intervalo de la diferencia excluye el cero; si no, «unclear»."""
    row = ordering_row(o)
    if row is None:
        return None
    if row["diff_lower"] > 0:
        return "more"
    if row["diff_upper"] < 0:
        return "less"
    return "unclear"


def ordering_title(o: dict, r: dict) -> str:
    """Título de la diapositiva que contrasta la ordenación a igual HRI realizado."""
    verdict = ordering_verdict(o)
    start = "A igual HRI posterior, "
    if verdict is None:
        return start + "las dos ordenaciones no se pueden comparar"
    if verdict == "more":
        return start + "ordenar por HRI da más producción"
    if verdict == "less":
        return start + "ordenar por HRI da menos producción"
    if (order_effect(r) or 0) > SMALL_EFFECT:
        return start + "la ganancia de ordenar por HRI no se confirma"
    return start + "no se distingue qué ordenación da más producción"


def ordering_cells(o: dict) -> tuple[str, str]:
    """Qué pasa después con las celdas que solo acepta cada ordenación (cifras, sin veredicto)."""
    added, dropped = o["only_hri"], o["only_b2"]
    return (
        "Las celdas que cambian.",
        f"Las {added['cells']} que solo acepta el HRI tenían un HRI observado de "
        f"{es(added['before'].hri_pct, 2)} % en la muestra ({added['before'].events} impagos) y dan "
        f"{es(added['after'].hri_pct, 2)} % después ({_thousands(added['after'].loans)} préstamos, "
        f"{added['after'].events} impagos). Las {dropped['cells']} que solo acepta el b2 dan "
        f"{es(dropped['after'].hri_pct, 2)} % después ({dropped['after'].events} impagos). Son pocos impagos en los dos grupos.",
    )


def ordering_uncertainty(o: dict) -> tuple[str, str]:
    """Cuánta confianza merece la diferencia entre la decisión de hoy y la de igual exigencia."""
    base = (
        f"La cohorte posterior tiene {_thousands(o['later_loans'])} préstamos con HRI madurado y "
        f"{o['later_events']} impagos. "
    )
    diff = o["difference"]
    if diff is None:
        return "Con qué confianza.", base + "No hay datos para medir la diferencia entre las dos decisiones."
    conclusive = diff["lower"] > 0 or diff["upper"] < 0
    worse = diff["share_b_worse"]
    share = (
        f"la de HRI sale peor en el {es(100 * worse, 0)} % de las réplicas"
        if worse >= 0.5
        else f"la de HRI sale mejor en el {es(100 * (1 - worse), 0)} % de las réplicas"
    )
    return (
        "La diferencia entre las dos decisiones es concluyente."
        if conclusive
        else "La diferencia entre las dos decisiones no es concluyente.",
        base + f"Entre la decisión de hoy y la de igual exigencia hay {_signed(diff['gap'])} puntos de HRI después "
        f"(intervalo de {_signed(diff['lower'])} a {_signed(diff['upper'])}; {share}).",
    )


def ordering_summary(o: dict, r: dict) -> tuple[str, str] | None:
    """La ganancia de ordenar por HRI contrastada a igual HRI posterior: punto del resumen y del cierre."""
    row, verdict, order = ordering_row(o), ordering_verdict(o), order_effect(r)
    if row is None or order is None:
        return None
    b2, equal, added = r["b2"], r["equal"], o["only_hri"]
    text = (
        f"A igual exigencia el HRI da {delta_pct(equal.production, b2.production)} de producción en la muestra. Con el mismo HRI "
        f"posterior ({es(row['cap'], 2)} %) da {delta_pct(row['hri'], row['b2'])} (intervalo {ordering_interval(row)}), y las "
        f"celdas que añade pasan de {es(added['before'].hri_pct, 2)} % a {es(added['after'].hri_pct, 2)} % de HRI."
    )
    if verdict == "more":
        return "La ganancia de ordenar por HRI se mantiene después.", text
    if verdict == "less":
        return "Ordenar por HRI da menos producción después.", text
    if order > SMALL_EFFECT:
        return "La ganancia de ordenar por HRI no se confirma después.", text + " No conviene contar con ella."
    return "Después no se distingue qué ordenación da más producción.", text
