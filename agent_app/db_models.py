from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from agent_app.database import Base


class VisitPrediction(Base):
    __tablename__ = "visit_predictions"

    row_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    id: Mapped[int] = mapped_column(Integer, index=True)
    dia_visita: Mapped[int] = mapped_column(Integer, index=True)
    incidencia_compra: Mapped[int] = mapped_column(Integer)
    id_marca: Mapped[int] = mapped_column(Integer)
    cantidad: Mapped[int] = mapped_column(Integer)
    ultima_marca_comprada: Mapped[int] = mapped_column(Integer, index=True)
    ultima_cantidad_comprada: Mapped[int] = mapped_column(Integer)
    precio_marca_1: Mapped[float] = mapped_column(Float)
    precio_marca_2: Mapped[float] = mapped_column(Float)
    precio_marca_3: Mapped[float] = mapped_column(Float)
    precio_marca_4: Mapped[float] = mapped_column(Float)
    precio_marca_5: Mapped[float] = mapped_column(Float)
    promo_marca_1: Mapped[int] = mapped_column(Integer)
    promo_marca_2: Mapped[int] = mapped_column(Integer)
    promo_marca_3: Mapped[int] = mapped_column(Integer)
    promo_marca_4: Mapped[int] = mapped_column(Integer)
    promo_marca_5: Mapped[int] = mapped_column(Integer, index=True)
    genero: Mapped[int] = mapped_column(Integer, index=True)
    estado_civil: Mapped[int] = mapped_column(Integer, index=True)
    edad: Mapped[int] = mapped_column(Integer, index=True)
    nivel_educacion: Mapped[int] = mapped_column(Integer, index=True)
    ingreso_anual: Mapped[float] = mapped_column(Float, index=True)
    ocupacion: Mapped[int] = mapped_column(Integer, index=True)
    tamanio_ciudad: Mapped[int] = mapped_column(Integer)
    probabilidad_compra: Mapped[float] = mapped_column(Float, index=True)
    prediccion_compra: Mapped[int] = mapped_column(Integer, index=True)
    segmento_propension: Mapped[str] = mapped_column(String(32), index=True)
    decil_score: Mapped[int] = mapped_column(Integer, index=True)
    score_bucket: Mapped[str] = mapped_column(String(32), index=True)
    fecha_carga: Mapped[datetime] = mapped_column(DateTime, index=True)
    version_modelo: Mapped[str] = mapped_column(String(64), index=True)


class ClientSummary(Base):
    __tablename__ = "client_summary"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prob_media: Mapped[float] = mapped_column(Float, index=True)
    compras_reales: Mapped[int] = mapped_column(Integer)
    total_visitas: Mapped[int] = mapped_column(Integer)
    tasa_conversion: Mapped[float] = mapped_column(Float)
    segmento_cliente: Mapped[str] = mapped_column(String(32), index=True)
    ultimo_dia_visita: Mapped[int] = mapped_column(Integer)
    ultima_marca_comprada: Mapped[int] = mapped_column(Integer)
    promo_marca_5_visitas: Mapped[int] = mapped_column(Integer)
    ingreso_anual_promedio: Mapped[float] = mapped_column(Float)
    edad_promedio: Mapped[float] = mapped_column(Float)
    version_modelo: Mapped[str] = mapped_column(String(64), index=True)
    fecha_carga: Mapped[datetime] = mapped_column(DateTime, index=True)


class ModelMetrics(Base):
    __tablename__ = "model_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_modelo: Mapped[str] = mapped_column(String(64), index=True)
    threshold: Mapped[float] = mapped_column(Float)
    roc_auc: Mapped[float] = mapped_column(Float)
    f1: Mapped[float] = mapped_column(Float)
    precision: Mapped[float] = mapped_column(Float)
    recall: Mapped[float] = mapped_column(Float)
    accuracy: Mapped[float] = mapped_column(Float)
    tasa_base: Mapped[float] = mapped_column(Float)
    top10_recall: Mapped[float] = mapped_column(Float)
    top10_lift: Mapped[float] = mapped_column(Float)
    top20_recall: Mapped[float] = mapped_column(Float)
    top20_lift: Mapped[float] = mapped_column(Float)
    top30_recall: Mapped[float] = mapped_column(Float)
    top30_lift: Mapped[float] = mapped_column(Float)
    reduccion_contactos_top30: Mapped[float] = mapped_column(Float)
    fecha_carga: Mapped[datetime] = mapped_column(DateTime, index=True)


class ChatExport(Base):
    __tablename__ = "chat_exports"

    token: Mapped[str] = mapped_column(String(80), primary_key=True)
    file_path: Mapped[str] = mapped_column(Text)
    storage_provider: Mapped[str] = mapped_column(String(16), default="local")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    created_by: Mapped[str] = mapped_column(String(128))
    format: Mapped[str] = mapped_column(String(16))
    filters_json: Mapped[str] = mapped_column(Text)
