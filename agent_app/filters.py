from __future__ import annotations

from typing import Any

from sqlalchemy.sql.elements import BinaryExpression

from agent_app.db_models import VisitPrediction
from agent_app.schemas import FilterCondition


ALLOWED_VISIT_FILTER_FIELDS = {
    "id": VisitPrediction.id,
    "dia_visita": VisitPrediction.dia_visita,
    "probabilidad_compra": VisitPrediction.probabilidad_compra,
    "prediccion_compra": VisitPrediction.prediccion_compra,
    "segmento_propension": VisitPrediction.segmento_propension,
    "decil_score": VisitPrediction.decil_score,
    "score_bucket": VisitPrediction.score_bucket,
    "promo_marca_1": VisitPrediction.promo_marca_1,
    "promo_marca_2": VisitPrediction.promo_marca_2,
    "promo_marca_3": VisitPrediction.promo_marca_3,
    "promo_marca_4": VisitPrediction.promo_marca_4,
    "promo_marca_5": VisitPrediction.promo_marca_5,
    "ultima_marca_comprada": VisitPrediction.ultima_marca_comprada,
    "genero": VisitPrediction.genero,
    "estado_civil": VisitPrediction.estado_civil,
    "edad": VisitPrediction.edad,
    "nivel_educacion": VisitPrediction.nivel_educacion,
    "ingreso_anual": VisitPrediction.ingreso_anual,
    "ocupacion": VisitPrediction.ocupacion,
    "version_modelo": VisitPrediction.version_modelo,
}

BOOLEAN_LIKE_INTEGER_FIELDS = {
    "prediccion_compra",
    "promo_marca_1",
    "promo_marca_2",
    "promo_marca_3",
    "promo_marca_4",
    "promo_marca_5",
}


def _coerce_filter_value(field: str, value: Any) -> Any:
    if field not in BOOLEAN_LIKE_INTEGER_FIELDS:
        return value

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (list, tuple)):
        return [_coerce_filter_value(field, item) for item in value]

    return value


def normalize_filters(filters: list[FilterCondition | dict[str, Any]] | None) -> list[FilterCondition]:
    normalized: list[FilterCondition] = []
    for item in filters or []:
        condition = item if isinstance(item, FilterCondition) else FilterCondition.model_validate(item)
        if condition.field not in ALLOWED_VISIT_FILTER_FIELDS:
            allowed = ", ".join(sorted(ALLOWED_VISIT_FILTER_FIELDS))
            raise ValueError(f"Campo de filtro no permitido: {condition.field}. Campos validos: {allowed}")
        condition.value = _coerce_filter_value(condition.field, condition.value)
        normalized.append(condition)
    return normalized


def _build_one_filter(condition: FilterCondition) -> BinaryExpression:
    column = ALLOWED_VISIT_FILTER_FIELDS[condition.field]
    operator = condition.operator
    value = condition.value

    if operator == "=":
        return column == value
    if operator == "!=":
        return column != value
    if operator == ">":
        return column > value
    if operator == ">=":
        return column >= value
    if operator == "<":
        return column < value
    if operator == "<=":
        return column <= value
    if operator == "between":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"El operador between para {condition.field} requiere una lista de 2 valores.")
        lower, upper = value
        return column.between(lower, upper)
    if operator == "in":
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ValueError(f"El operador in para {condition.field} requiere una lista no vacia.")
        return column.in_(list(value))
    raise ValueError(f"Operador no soportado: {operator}")


def build_sqlalchemy_filters(filters: list[FilterCondition | dict[str, Any]] | None) -> list[BinaryExpression]:
    normalized = normalize_filters(filters)
    return [_build_one_filter(condition) for condition in normalized]
