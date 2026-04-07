from __future__ import annotations

import json
from typing import Any, Callable

from agent_app.repository import DataRepository


VISIT_FILTER_FIELDS = [
    "id",
    "dia_visita",
    "probabilidad_compra",
    "prediccion_compra",
    "segmento_propension",
    "decil_score",
    "score_bucket",
    "promo_marca_1",
    "promo_marca_2",
    "promo_marca_3",
    "promo_marca_4",
    "promo_marca_5",
    "ultima_marca_comprada",
    "genero",
    "estado_civil",
    "edad",
    "nivel_educacion",
    "ingreso_anual",
    "ocupacion",
    "version_modelo",
]

AGG_METRICS = [
    "count_visits",
    "avg_probabilidad_compra",
    "avg_real_conversion",
    "sum_prediccion_compra",
    "sum_incidencia_compra",
    "avg_ingreso_anual",
]

AGG_GROUP_FIELDS = [
    "id",
    "segmento_propension",
    "genero",
    "estado_civil",
    "nivel_educacion",
    "ocupacion",
    "ultima_marca_comprada",
    "prediccion_compra",
    "promo_marca_5",
]


def _filter_schema() -> dict[str, Any]:
    value_schema = {
        "anyOf": [
            {"type": "string"},
            {"type": "number"},
            {"type": "integer"},
            {"type": "boolean"},
            {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "number"},
                        {"type": "integer"},
                        {"type": "boolean"},
                    ]
                },
            },
        ]
    }
    return {
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": VISIT_FILTER_FIELDS},
            "operator": {
                "type": "string",
                "enum": ["=", "!=", ">", ">=", "<", "<=", "between", "in"],
            },
            "value": value_schema,
        },
        "required": ["field", "operator", "value"],
        "additionalProperties": False,
    }


def get_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": "filter_visits",
            "description": "Filtra visitas scoreadas y devuelve una vista previa ordenada para negocio.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {"type": "array", "items": _filter_schema()},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    "sort_by": {"type": "string", "enum": VISIT_FILTER_FIELDS},
                    "sort_dir": {"type": "string", "enum": ["asc", "desc"]},
                },
                "required": ["filters", "limit", "sort_by", "sort_dir"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "aggregate_visits",
            "description": "Agrega visitas por dimensiones seguras para obtener volumenes, conversiones y score promedio.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {"type": "array", "items": _filter_schema()},
                    "metrics": {"type": "array", "items": {"type": "string", "enum": AGG_METRICS}},
                    "group_by": {"type": "array", "items": {"type": "string", "enum": AGG_GROUP_FIELDS}},
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 500},
                    "sort_metric": {"type": "string", "enum": AGG_METRICS},
                    "sort_dir": {"type": "string", "enum": ["asc", "desc"]},
                },
                "required": ["filters", "metrics", "group_by", "top_n", "sort_metric", "sort_dir"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "get_client_detail",
            "description": "Obtiene el detalle resumido de un cliente identificado por id.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"client_id": {"type": "integer"}},
                "required": ["client_id"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "get_top_segments",
            "description": "Devuelve los segmentos de clientes con mejor desempeno segun la metrica solicitada.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": ["tasa_conversion", "prob_media", "compras_reales", "total_visitas"],
                    },
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["metric", "top_n"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "get_model_metrics",
            "description": "Retorna el resumen ejecutivo del modelo y el lift de los tramos top scoreados.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"include_lift": {"type": "boolean"}},
                "required": ["include_lift"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "export_results",
            "description": "Genera un CSV descargable con el resultado de un filtro de negocio.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {"type": "array", "items": _filter_schema()},
                    "format": {"type": "string", "enum": ["csv"]},
                    "sort_by": {"type": "string", "enum": VISIT_FILTER_FIELDS},
                    "sort_dir": {"type": "string", "enum": ["asc", "desc"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20000},
                    "created_by": {"type": "string"},
                },
                "required": ["filters", "format", "sort_by", "sort_dir", "limit", "created_by"],
                "additionalProperties": False,
            },
        },
    ]


def build_tool_executor(repository: DataRepository) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    def execute(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "filter_visits":
            return repository.filter_visits(**arguments)
        if tool_name == "aggregate_visits":
            return repository.aggregate_visits(**arguments)
        if tool_name == "get_client_detail":
            return repository.get_client_detail(**arguments)
        if tool_name == "get_top_segments":
            return repository.get_top_segments(**arguments)
        if tool_name == "get_model_metrics":
            return repository.get_model_metrics()
        if tool_name == "export_results":
            return repository.export_results(**arguments)
        raise ValueError(f"Herramienta no soportada: {tool_name}")

    return execute


def as_tool_output(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)
