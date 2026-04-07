from __future__ import annotations

import json
import secrets
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent_app.config import settings
from agent_app.db_models import ChatExport, ClientSummary, ModelMetrics, VisitPrediction
from agent_app.filters import ALLOWED_VISIT_FILTER_FIELDS, build_sqlalchemy_filters, normalize_filters
from agent_app.storage import build_export_uri, read_bytes, write_dataframe_csv


PREVIEW_COLUMNS = [
    "id",
    "dia_visita",
    "probabilidad_compra",
    "prediccion_compra",
    "segmento_propension",
    "ultima_marca_comprada",
    "edad",
    "ingreso_anual",
    "promo_marca_5",
]

AGGREGATE_METRICS = {
    "count_visits": func.count(VisitPrediction.row_id),
    "avg_probabilidad_compra": func.avg(VisitPrediction.probabilidad_compra),
    "avg_real_conversion": func.avg(VisitPrediction.incidencia_compra),
    "sum_prediccion_compra": func.sum(VisitPrediction.prediccion_compra),
    "sum_incidencia_compra": func.sum(VisitPrediction.incidencia_compra),
    "avg_ingreso_anual": func.avg(VisitPrediction.ingreso_anual),
}

GROUP_FIELDS = {
    "id": VisitPrediction.id,
    "segmento_propension": VisitPrediction.segmento_propension,
    "genero": VisitPrediction.genero,
    "estado_civil": VisitPrediction.estado_civil,
    "nivel_educacion": VisitPrediction.nivel_educacion,
    "ocupacion": VisitPrediction.ocupacion,
    "ultima_marca_comprada": VisitPrediction.ultima_marca_comprada,
    "prediccion_compra": VisitPrediction.prediccion_compra,
    "promo_marca_5": VisitPrediction.promo_marca_5,
}


def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float):
        return round(value, 6)
    return value


def _serialize_visit(visit: VisitPrediction) -> dict[str, Any]:
    return {column: _serialize_value(getattr(visit, column)) for column in PREVIEW_COLUMNS}


class DataRepository:
    def __init__(self, db: Session):
        self.db = db

    def _apply_visit_filters(self, query, filters: list[Any] | None):
        normalized = normalize_filters(filters)
        predicates = build_sqlalchemy_filters(normalized)
        if predicates:
            query = query.filter(*predicates)
        return query, [condition.model_dump() for condition in normalized]

    def filter_visits(
        self,
        filters: list[Any] | None = None,
        limit: int | None = None,
        sort_by: str = "probabilidad_compra",
        sort_dir: str = "desc",
    ) -> dict[str, Any]:
        if sort_by not in ALLOWED_VISIT_FILTER_FIELDS:
            raise ValueError(f"sort_by no permitido: {sort_by}")

        limit = limit or settings.default_preview_limit
        query, applied_filters = self._apply_visit_filters(select(VisitPrediction), filters)
        total_rows = self.db.scalar(select(func.count()).select_from(query.subquery())) or 0

        sort_column = ALLOWED_VISIT_FILTER_FIELDS[sort_by]
        ordered_query = query.order_by(
            sort_column.asc() if sort_dir.lower() == "asc" else sort_column.desc()
        ).limit(limit)
        rows = self.db.scalars(ordered_query).all()

        return {
            "total_rows": int(total_rows),
            "columns": PREVIEW_COLUMNS,
            "preview_rows": [_serialize_visit(row) for row in rows],
            "applied_filters": applied_filters,
        }

    def aggregate_visits(
        self,
        filters: list[Any] | None = None,
        metrics: list[str] | None = None,
        group_by: list[str] | None = None,
        top_n: int = 20,
        sort_metric: str | None = None,
        sort_dir: str = "desc",
    ) -> dict[str, Any]:
        metrics = metrics or ["count_visits"]
        group_by = group_by or []

        for metric in metrics:
            if metric not in AGGREGATE_METRICS:
                raise ValueError(f"Metrica no permitida: {metric}")
        for field in group_by:
            if field not in GROUP_FIELDS:
                raise ValueError(f"group_by no permitido: {field}")

        select_columns = [GROUP_FIELDS[field].label(field) for field in group_by]
        metric_columns = [AGGREGATE_METRICS[metric].label(metric) for metric in metrics]
        query = select(*select_columns, *metric_columns).select_from(VisitPrediction)
        query, applied_filters = self._apply_visit_filters(query, filters)

        if group_by:
            query = query.group_by(*(GROUP_FIELDS[field] for field in group_by))

        sort_metric = sort_metric or metrics[0]
        if sort_metric not in metrics:
            raise ValueError("sort_metric debe estar incluido en metrics.")
        order_column = AGGREGATE_METRICS[sort_metric]
        query = query.order_by(order_column.asc() if sort_dir.lower() == "asc" else order_column.desc()).limit(top_n)
        rows = self.db.execute(query).mappings().all()

        totals_query = select(*(AGGREGATE_METRICS[metric].label(metric) for metric in metrics)).select_from(VisitPrediction)
        totals_query, _ = self._apply_visit_filters(totals_query, filters)
        totals = self.db.execute(totals_query).mappings().first() or {}

        return {
            "rows": [{key: _serialize_value(value) for key, value in dict(row).items()} for row in rows],
            "totals": {key: _serialize_value(value) for key, value in dict(totals).items()},
            "applied_filters": applied_filters,
            "chart_hint": "bar" if len(group_by) == 1 else "table",
        }

    def get_client_detail(self, client_id: int) -> dict[str, Any]:
        client = self.db.get(ClientSummary, client_id)
        if not client:
            return {"found": False, "client_id": client_id}

        visits = self.db.scalars(
            select(VisitPrediction)
            .where(VisitPrediction.id == client_id)
            .order_by(VisitPrediction.dia_visita.desc())
            .limit(10)
        ).all()

        return {
            "found": True,
            "client_summary": {
                "id": client.id,
                "prob_media": _serialize_value(client.prob_media),
                "compras_reales": client.compras_reales,
                "total_visitas": client.total_visitas,
                "tasa_conversion": _serialize_value(client.tasa_conversion),
                "segmento_cliente": client.segmento_cliente,
                "ultimo_dia_visita": client.ultimo_dia_visita,
                "ultima_marca_comprada": client.ultima_marca_comprada,
                "promo_marca_5_visitas": client.promo_marca_5_visitas,
                "ingreso_anual_promedio": _serialize_value(client.ingreso_anual_promedio),
                "edad_promedio": _serialize_value(client.edad_promedio),
                "version_modelo": client.version_modelo,
                "fecha_carga": _serialize_value(client.fecha_carga),
            },
            "recent_visits": [_serialize_visit(visit) for visit in visits],
        }

    def get_top_segments(self, metric: str = "tasa_conversion", top_n: int = 5) -> dict[str, Any]:
        allowed_metrics = {
            "tasa_conversion": func.avg(ClientSummary.tasa_conversion),
            "prob_media": func.avg(ClientSummary.prob_media),
            "compras_reales": func.sum(ClientSummary.compras_reales),
            "total_visitas": func.sum(ClientSummary.total_visitas),
        }
        if metric not in allowed_metrics:
            raise ValueError(f"Metrica no permitida: {metric}")

        query = (
            select(
                ClientSummary.segmento_cliente.label("segmento_cliente"),
                func.count(ClientSummary.id).label("clientes"),
                allowed_metrics[metric].label(metric),
            )
            .group_by(ClientSummary.segmento_cliente)
            .order_by(allowed_metrics[metric].desc())
            .limit(top_n)
        )
        rows = self.db.execute(query).mappings().all()
        return {
            "metric": metric,
            "rows": [{key: _serialize_value(value) for key, value in dict(row).items()} for row in rows],
        }

    def get_model_metrics(self) -> dict[str, Any]:
        metric = self.db.scalars(
            select(ModelMetrics).order_by(ModelMetrics.fecha_carga.desc(), ModelMetrics.id.desc()).limit(1)
        ).first()
        if not metric:
            return {"found": False}

        return {
            "found": True,
            "version_modelo": metric.version_modelo,
            "threshold": _serialize_value(metric.threshold),
            "roc_auc": _serialize_value(metric.roc_auc),
            "f1": _serialize_value(metric.f1),
            "precision": _serialize_value(metric.precision),
            "recall": _serialize_value(metric.recall),
            "accuracy": _serialize_value(metric.accuracy),
            "tasa_base": _serialize_value(metric.tasa_base),
            "top10_recall": _serialize_value(metric.top10_recall),
            "top10_lift": _serialize_value(metric.top10_lift),
            "top20_recall": _serialize_value(metric.top20_recall),
            "top20_lift": _serialize_value(metric.top20_lift),
            "top30_recall": _serialize_value(metric.top30_recall),
            "top30_lift": _serialize_value(metric.top30_lift),
            "reduccion_contactos_top30": _serialize_value(metric.reduccion_contactos_top30),
            "fecha_carga": _serialize_value(metric.fecha_carga),
        }

    def export_results(
        self,
        filters: list[Any] | None = None,
        format: str = "csv",
        sort_by: str = "probabilidad_compra",
        sort_dir: str = "desc",
        limit: int = 1000,
        created_by: str = "system",
    ) -> dict[str, Any]:
        if format != "csv":
            raise ValueError("Solo se soporta export CSV en esta version.")

        filtered = self.filter_visits(filters=filters, limit=limit, sort_by=sort_by, sort_dir=sort_dir)
        export_token = secrets.token_urlsafe(18)
        export_uri = build_export_uri(export_token, file_format=format)
        storage_object = write_dataframe_csv(export_uri, pd.DataFrame(filtered["preview_rows"]))

        export = ChatExport(
            token=export_token,
            file_path=storage_object.location,
            storage_provider=storage_object.provider,
            created_by=created_by,
            format=format,
            filters_json=json.dumps(filtered["applied_filters"], ensure_ascii=False),
        )
        self.db.merge(export)
        self.db.commit()

        return {
            "export_token": export_token,
            "download_url": f"/api/exports/{export_token}",
            "exported_rows": len(filtered["preview_rows"]),
            "total_rows": filtered["total_rows"],
            "applied_filters": filtered["applied_filters"],
        }

    def resolve_export(self, token: str) -> tuple[bytes, str, str] | None:
        export = self.db.get(ChatExport, token)
        if not export:
            return None
        payload = read_bytes(export.file_path)
        filename = f"{token}.{export.format}"
        return payload, filename, "text/csv"
