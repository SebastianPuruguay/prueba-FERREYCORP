from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import delete

from agent_app.config import settings
from agent_app.database import Base, engine, session_scope
from agent_app.db_models import ChatExport, ClientSummary, ModelMetrics, VisitPrediction
from agent_app.storage import read_csv, read_pickle, resolve_data_uri


REPO_ROOT = Path(__file__).resolve().parent.parent
MODELADO_DIR = REPO_ROOT / "modelado"
MODELADO_DATA_DIR = MODELADO_DIR / "data"
MODELADO_RESULTS_DIR = MODELADO_DIR / "resultados"


def _segment_scores(series: pd.Series) -> pd.Categorical:
    return pd.cut(
        series,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["Baja", "Media-Baja", "Media-Alta", "Alta"],
        include_lowest=True,
    )


def _score_buckets(series: pd.Series) -> pd.Categorical:
    return pd.cut(
        series,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
        include_lowest=True,
    )


def _score_deciles(series: pd.Series) -> pd.Series:
    ranked = series.rank(method="first", ascending=False)
    deciles = pd.qcut(ranked, q=10, labels=range(1, 11))
    return deciles.astype(int)


def _load_threshold() -> float:
    threshold_location = resolve_data_uri(settings.threshold_uri, MODELADO_RESULTS_DIR / "threshold_optimo.pkl")
    try:
        return float(read_pickle(threshold_location))
    except FileNotFoundError:
        return 0.5


def _build_client_summary(visits: pd.DataFrame, fecha_carga: datetime) -> pd.DataFrame:
    summary = (
        visits.groupby("id")
        .agg(
            prob_media=("probabilidad_compra", "mean"),
            compras_reales=("incidencia_compra", "sum"),
            total_visitas=("incidencia_compra", "count"),
            tasa_conversion=("incidencia_compra", "mean"),
            ultimo_dia_visita=("dia_visita", "max"),
            ultima_marca_comprada=("ultima_marca_comprada", "max"),
            promo_marca_5_visitas=("promo_marca_5", "sum"),
            ingreso_anual_promedio=("ingreso_anual", "mean"),
            edad_promedio=("edad", "mean"),
        )
        .reset_index()
    )
    summary["segmento_cliente"] = _segment_scores(summary["prob_media"]).astype(str)
    summary["version_modelo"] = settings.model_version
    summary["fecha_carga"] = fecha_carga
    return summary


def _build_model_metrics(fecha_carga: datetime) -> pd.DataFrame:
    metrics_location = resolve_data_uri(settings.model_metrics_uri, MODELADO_DATA_DIR / "impacto_kpis_v2.csv")
    df = read_csv(metrics_location)
    threshold = _load_threshold()
    return pd.DataFrame(
        [
            {
                "version_modelo": settings.model_version,
                "threshold": threshold,
                "roc_auc": float(df.loc[0, "roc_auc"]),
                "f1": float(df.loc[0, "f1"]),
                "precision": float(df.loc[0, "precision"]),
                "recall": float(df.loc[0, "recall"]),
                "accuracy": float(df.loc[0, "accuracy"]),
                "tasa_base": float(df.loc[0, "tasa_base"]),
                "top10_recall": float(df.loc[0, "top10_recall"]),
                "top10_lift": float(df.loc[0, "top10_lift"]),
                "top20_recall": float(df.loc[0, "top20_recall"]),
                "top20_lift": float(df.loc[0, "top20_lift"]),
                "top30_recall": float(df.loc[0, "top30_recall"]),
                "top30_lift": float(df.loc[0, "top30_lift"]),
                "reduccion_contactos_top30": float(df.loc[0, "reduccion_contactos_top30"]),
                "fecha_carga": fecha_carga,
            }
        ]
    )


def load_agent_data() -> dict[str, int]:
    fecha_carga = datetime.now(timezone.utc).replace(tzinfo=None)
    source_location = resolve_data_uri(settings.scored_data_uri, MODELADO_DATA_DIR / "compras_data_predicciones_v2.csv")
    visits = read_csv(source_location)
    visits["segmento_propension"] = _segment_scores(visits["probabilidad_compra"]).astype(str)
    visits["decil_score"] = _score_deciles(visits["probabilidad_compra"])
    visits["score_bucket"] = _score_buckets(visits["probabilidad_compra"]).astype(str)
    visits["fecha_carga"] = fecha_carga
    visits["version_modelo"] = settings.model_version

    client_summary = _build_client_summary(visits, fecha_carga)
    model_metrics = _build_model_metrics(fecha_carga)

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    with session_scope() as db:
        db.execute(delete(ChatExport))
        db.execute(delete(ModelMetrics))
        db.execute(delete(ClientSummary))
        db.execute(delete(VisitPrediction))

    visits.to_sql(VisitPrediction.__tablename__, engine, if_exists="append", index=False)
    client_summary.to_sql(ClientSummary.__tablename__, engine, if_exists="append", index=False)
    model_metrics.to_sql(ModelMetrics.__tablename__, engine, if_exists="append", index=False)

    return {
        "visit_predictions": int(len(visits)),
        "client_summary": int(len(client_summary)),
        "model_metrics": int(len(model_metrics)),
    }
