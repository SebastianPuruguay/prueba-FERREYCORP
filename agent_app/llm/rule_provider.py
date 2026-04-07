from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

from agent_app.llm.base import BaseLLMProvider


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return ascii_text.lower()


def _extract_limit(text: str, default: int = 20) -> int:
    match = re.search(r"\b(\d+)\s+(?:clientes|visitas|registros)\b", text)
    if match:
        return min(max(int(match.group(1)), 1), 200)
    match = re.search(r"\btop\s*(\d+)\b", text)
    if match:
        return min(max(int(match.group(1)), 1), 200)
    return default


def _extract_filters(text: str) -> list[dict[str, Any]]:
    filters: list[dict[str, Any]] = []

    probability_patterns = [
        r"probabilidad(?:\s+de\s+compra)?\s+(?:mayor|superior)\s+(?:a|que)\s+([0-9]*\.?[0-9]+)",
        r"probabilidad(?:\s+de\s+compra)?\s+(?:menor|inferior)\s+(?:a|que)\s+([0-9]*\.?[0-9]+)",
    ]
    for pattern in probability_patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        operator = ">" if "mayor" in pattern or "superior" in pattern else "<"
        filters.append({"field": "probabilidad_compra", "operator": operator, "value": float(match.group(1))})
        break

    between_match = re.search(r"edad\s+entre\s+(\d{1,2})\s+y\s+(\d{1,2})", text)
    if between_match:
        filters.append(
            {
                "field": "edad",
                "operator": "between",
                "value": [int(between_match.group(1)), int(between_match.group(2))],
            }
        )
    else:
        age_patterns = [
            (r"(?:edad|clientes?|personas?)\s+(?:menor(?:es)?|inferior(?:es)?)\s+(?:a|de|que)\s+(\d{1,2})", "<"),
            (r"(?:edad|clientes?|personas?)\s+(?:mayor(?:es)?|superior(?:es)?)\s+(?:a|de|que)\s+(\d{1,2})", ">"),
            (r"menores?\s+de\s+(\d{1,2})\s+an", "<"),
            (r"mayores?\s+de\s+(\d{1,2})\s+an", ">"),
        ]
        for pattern, operator in age_patterns:
            match = re.search(pattern, text)
            if match:
                filters.append({"field": "edad", "operator": operator, "value": int(match.group(1))})
                break

    promo_match = re.search(r"promo(?:cion)?(?:\s+de)?\s+marca\s+(\d)", text)
    if promo_match:
        filters.append({"field": f"promo_marca_{promo_match.group(1)}", "operator": "=", "value": 1})

    brand_match = re.search(r"ultima\s+marca\s+comprada\s+(\d)", text)
    if brand_match:
        filters.append({"field": "ultima_marca_comprada", "operator": "=", "value": int(brand_match.group(1))})

    if "media-alta" in text:
        filters.append({"field": "segmento_propension", "operator": "=", "value": "Media-Alta"})
    elif "alta propension" in text or "alta probabilidad" in text:
        filters.append({"field": "segmento_propension", "operator": "in", "value": ["Media-Alta", "Alta"]})
    elif "baja propension" in text or "baja probabilidad" in text:
        filters.append({"field": "segmento_propension", "operator": "in", "value": ["Baja", "Media-Baja"]})

    return filters


def _looks_like_top_clients(text: str) -> bool:
    probability_terms = [
        "mayor probabilidad de compra",
        "mayor probabilidad",
        "mas probabilidad de compra",
        "mas probabilidad",
        "top clientes",
    ]
    return "cliente" in text and any(term in text for term in probability_terms)


class RuleBasedProvider(BaseLLMProvider):
    def run(
        self,
        message: str,
        history: list[dict[str, str]],
        execute_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        text = _normalize_text(message)
        filters = _extract_filters(text)
        limit = _extract_limit(text, default=20)

        if "top 30" in text or "top30" in text:
            result = execute_tool("get_model_metrics", {"include_lift": True})
            return {
                "answer": (
                    f"El top 30% captura {result['top30_recall']:.1%} de las compras observadas "
                    f"y logra un lift de {result['top30_lift']:.2f}x."
                ),
                "tool_calls": [{"name": "get_model_metrics", "arguments": {"include_lift": True}, "result": result}],
                "summary_metrics": {
                    "top30_recall": result["top30_recall"],
                    "top30_lift": result["top30_lift"],
                    "reduccion_contactos_top30": result["reduccion_contactos_top30"],
                },
                "filters_applied": [],
                "table_preview": [],
            }

        if "segmento" in text and ("mayor convers" in text or "mejor convers" in text):
            result = execute_tool("get_top_segments", {"metric": "tasa_conversion", "top_n": 4})
            top_row = result["rows"][0] if result["rows"] else {}
            return {
                "answer": (
                    f"El segmento con mayor conversion es {top_row.get('segmento_cliente', 'N/D')} "
                    f"con una tasa promedio de {top_row.get('tasa_conversion', 0):.2%}."
                ),
                "tool_calls": [{"name": "get_top_segments", "arguments": {"metric": "tasa_conversion", "top_n": 4}, "result": result}],
                "summary_metrics": top_row,
                "filters_applied": [],
                "table_preview": result["rows"],
            }

        if "exporta" in text or "descarga" in text:
            arguments = {
                "filters": filters,
                "format": "csv",
                "sort_by": "probabilidad_compra",
                "sort_dir": "desc",
                "limit": 1000,
                "created_by": "rule-provider",
            }
            result = execute_tool("export_results", arguments)
            return {
                "answer": (
                    f"Genere un CSV con {result['exported_rows']} filas de vista previa "
                    f"para un universo total de {result['total_rows']} registros filtrados."
                ),
                "tool_calls": [{"name": "export_results", "arguments": arguments, "result": result}],
                "filters_applied": result["applied_filters"],
                "summary_metrics": {
                    "exported_rows": result["exported_rows"],
                    "total_rows": result["total_rows"],
                },
                "table_preview": [],
                "export_token": result["export_token"],
            }

        if _looks_like_top_clients(text):
            arguments = {
                "filters": filters,
                "metrics": ["avg_probabilidad_compra", "count_visits", "sum_incidencia_compra"],
                "group_by": ["id"],
                "top_n": limit,
                "sort_metric": "avg_probabilidad_compra",
                "sort_dir": "desc",
            }
            result = execute_tool("aggregate_visits", arguments)
            return {
                "answer": (
                    f"Te muestro los {limit} clientes con mayor probabilidad promedio de compra"
                    f"{' dentro del filtro solicitado' if filters else ''}."
                ),
                "tool_calls": [{"name": "aggregate_visits", "arguments": arguments, "result": result}],
                "filters_applied": result["applied_filters"],
                "summary_metrics": result["totals"],
                "table_preview": result["rows"],
            }

        if filters:
            arguments = {"filters": filters, "limit": limit, "sort_by": "probabilidad_compra", "sort_dir": "desc"}
            result = execute_tool("filter_visits", arguments)
            return {
                "answer": f"Encontre {result['total_rows']} visitas que cumplen los filtros solicitados.",
                "tool_calls": [{"name": "filter_visits", "arguments": arguments, "result": result}],
                "filters_applied": result["applied_filters"],
                "summary_metrics": {"total_rows": result["total_rows"]},
                "table_preview": result["preview_rows"],
            }

        if "top 10" in text or "top10" in text or "top 20" in text or "top20" in text:
            result = execute_tool("get_model_metrics", {"include_lift": True})
            if "top 10" in text or "top10" in text:
                return {
                    "answer": (
                        f"El top 10% captura {result['top10_recall']:.1%} de las compras observadas "
                        f"con un lift de {result['top10_lift']:.2f}x."
                    ),
                    "tool_calls": [{"name": "get_model_metrics", "arguments": {"include_lift": True}, "result": result}],
                    "summary_metrics": {
                        "top10_recall": result["top10_recall"],
                        "top10_lift": result["top10_lift"],
                    },
                    "filters_applied": [],
                    "table_preview": [],
                }
            return {
                "answer": (
                    f"El top 20% captura {result['top20_recall']:.1%} de las compras observadas "
                    f"con un lift de {result['top20_lift']:.2f}x."
                ),
                "tool_calls": [{"name": "get_model_metrics", "arguments": {"include_lift": True}, "result": result}],
                "summary_metrics": {
                    "top20_recall": result["top20_recall"],
                    "top20_lift": result["top20_lift"],
                },
                "filters_applied": [],
                "table_preview": [],
            }

        return {
            "answer": (
                "Puedo ayudarte con consultas de clientes, filtros por edad, score, promociones, lift, segmentos y exportaciones. "
                "Si ya configuraste OPENAI_API_KEY, reinicia Uvicorn y revisa /api/version para confirmar que el proveedor sea openai."
            ),
            "tool_calls": [],
            "filters_applied": [],
            "summary_metrics": {},
            "table_preview": [],
        }
