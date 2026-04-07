from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


Operator = Literal["=", "!=", ">", ">=", "<", "<=", "between", "in"]
SortDirection = Literal["asc", "desc"]
UserRole = Literal["commercial", "marketing", "admin"]


class FilterCondition(BaseModel):
    field: str
    operator: Operator
    value: Any


class ChatQueryRequest(BaseModel):
    session_id: str = Field(min_length=2, max_length=100)
    user_id: str = Field(min_length=2, max_length=100)
    role: UserRole
    message: str = Field(min_length=3, max_length=4000)


class FilterVisitsArgs(BaseModel):
    filters: list[FilterCondition] = Field(default_factory=list)
    limit: int = Field(default=20, ge=1, le=200)
    sort_by: str = "probabilidad_compra"
    sort_dir: SortDirection = "desc"


class AggregateVisitsArgs(BaseModel):
    filters: list[FilterCondition] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=lambda: ["count_visits"])
    group_by: list[str] = Field(default_factory=list)
    top_n: int = Field(default=20, ge=1, le=500)
    sort_metric: str = "count_visits"
    sort_dir: SortDirection = "desc"


class ClientDetailArgs(BaseModel):
    client_id: int


class TopSegmentsArgs(BaseModel):
    metric: str = "tasa_conversion"
    top_n: int = Field(default=5, ge=1, le=20)


class ModelMetricsArgs(BaseModel):
    include_lift: bool = True


class ExportResultsArgs(BaseModel):
    filters: list[FilterCondition] = Field(default_factory=list)
    format: Literal["csv"] = "csv"
    sort_by: str = "probabilidad_compra"
    sort_dir: SortDirection = "desc"
    limit: int = Field(default=1000, ge=1, le=20000)
    created_by: str = "system"


class AuthTokenPayload(BaseModel):
    sub: str
    role: UserRole


class ToolExecutionResult(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class ChatQueryResponse(BaseModel):
    answer: str
    filters_applied: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolExecutionResult] = Field(default_factory=list)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    table_preview: list[dict[str, Any]] = Field(default_factory=list)
    export_token: str | None = None


class PublicSuggestion(BaseModel):
    label: str
    prompt: str


class DemoLoginRequest(BaseModel):
    access_code: str = Field(min_length=3, max_length=200)
    user_name: str = Field(default="demo-user", min_length=2, max_length=100)


class DemoLoginResponse(BaseModel):
    token: str
    role: UserRole
    user_id: str
    auth_mode: str
