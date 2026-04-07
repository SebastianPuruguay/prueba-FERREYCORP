from __future__ import annotations

import re
import unicodedata


DOMAIN_KEYWORDS = {
    "cliente",
    "clientes",
    "compra",
    "compras",
    "propension",
    "probabilidad",
    "score",
    "scores",
    "segmento",
    "segmentos",
    "lift",
    "promo",
    "promocion",
    "promociones",
    "marca",
    "edad",
    "visita",
    "visitas",
    "conversion",
    "conversiones",
    "prediccion",
    "predicciones",
    "modelo",
    "top",
    "filtro",
    "filtros",
    "exporta",
    "exportar",
    "csv",
    "kpi",
    "metricas",
    "métricas",
    "ingreso",
}

BLOCK_PATTERNS = [
    r"\bcomo te llamas\b",
    r"\bquien eres\b",
    r"\bcrees en dios\b",
    r"\bdios\b",
    r"\breligion\b",
    r"\bpolitic",
    r"\bvotar\b",
    r"\bpresidente\b",
    r"\bensayo\b",
    r"\bpoema\b",
    r"\bcuento\b",
    r"\bnovia\b",
    r"\bnovio\b",
    r"\bchiste\b",
]


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii").lower()


def out_of_scope_response(message: str) -> dict[str, object] | None:
    text = _normalize(message)
    tokens = set(re.findall(r"[a-z0-9_]+", text))

    if any(re.search(pattern, text) for pattern in BLOCK_PATTERNS):
        return {
            "answer": (
                "Este agente esta restringido al caso de negocio de Ferreycorp. "
                "Solo atiende consultas sobre predicciones de compra, filtros, segmentos, lift, clientes priorizados y exportaciones."
            ),
            "filters_applied": [],
            "tool_calls": [],
            "summary_metrics": {},
            "table_preview": [],
            "export_token": None,
        }

    if tokens & DOMAIN_KEYWORDS:
        return None

    return {
        "answer": (
            "Puedo ayudarte solo con consultas del modelo de propension de compra de Ferreycorp. "
            "Por ejemplo: clientes con alta propension, top 30%, segmentos, filtros por edad, promociones o exportacion de resultados."
        ),
        "filters_applied": [],
        "tool_calls": [],
        "summary_metrics": {},
        "table_preview": [],
        "export_token": None,
    }
