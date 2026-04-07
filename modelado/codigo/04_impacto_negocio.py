# ============================================================================
# 04 - EVALUACION DEL IMPACTO EN EL NEGOCIO Y CAPTURA DE VALOR
# Caso Tecnico - Data Scientist Jr | Ferreycorp
# Version alineada al archivo de predicciones V2
# ============================================================================

from __future__ import annotations

import os
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from path_utils import DATA_DIR, FIGURES_DIR, RESULTS_DIR, ensure_directories

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
ensure_directories()

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("deep")


def load_scored_dataset() -> tuple[pd.DataFrame, Path]:
    candidate_files = [
        DATA_DIR / "compras_data_predicciones_v2.csv",
        DATA_DIR / "compras_data_predicciones.csv",
    ]
    for path in candidate_files:
        if path.exists():
            return pd.read_csv(path), path
    raise FileNotFoundError("No se encontro archivo de predicciones.")


def load_threshold() -> float | None:
    threshold_path = RESULTS_DIR / "threshold_optimo.pkl"
    if threshold_path.exists():
        with open(threshold_path, "rb") as file:
            return float(pickle.load(file))
    return None


def build_visit_segments(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["segmento_propension"] = pd.cut(
        df["probabilidad_compra"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["Baja", "Media-Baja", "Media-Alta", "Alta"],
        include_lowest=True,
    )
    return df


def build_client_summary(df: pd.DataFrame) -> pd.DataFrame:
    client_summary = (
        df.groupby("id")
        .agg(
            prob_media=("probabilidad_compra", "mean"),
            compras_reales=("incidencia_compra", "sum"),
            total_visitas=("incidencia_compra", "count"),
            tasa_conversion=("incidencia_compra", "mean"),
        )
        .reset_index()
    )
    client_summary["segmento"] = pd.cut(
        client_summary["prob_media"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["Baja", "Media-Baja", "Media-Alta", "Alta"],
        include_lowest=True,
    )
    return client_summary


def build_lift_table(df: pd.DataFrame) -> pd.DataFrame:
    ranked = df.sort_values("probabilidad_compra", ascending=False).reset_index(drop=True)
    ranked["decil"] = pd.qcut(np.arange(len(ranked)), q=10, labels=range(1, 11))
    base_rate = df["incidencia_compra"].mean()

    lift_table = (
        ranked.groupby("decil", observed=False)
        .agg(
            n_visitas=("incidencia_compra", "count"),
            compradores=("incidencia_compra", "sum"),
            tasa_compra=("incidencia_compra", "mean"),
            prob_media=("probabilidad_compra", "mean"),
        )
        .reset_index()
    )
    lift_table["lift"] = lift_table["tasa_compra"] / base_rate
    lift_table["ganancia_acum"] = lift_table["compradores"].cumsum() / df["incidencia_compra"].sum()
    return lift_table


def get_top_k_capture(df: pd.DataFrame, fraction: float) -> dict[str, float]:
    ranked = df.sort_values("probabilidad_compra", ascending=False).reset_index(drop=True)
    top_n = max(1, int(len(ranked) * fraction))
    top = ranked.head(top_n)
    precision_top = top["incidencia_compra"].mean()
    recall_top = top["incidencia_compra"].sum() / ranked["incidencia_compra"].sum()
    base_rate = ranked["incidencia_compra"].mean()
    return {
        "top_n": top_n,
        "precision_top": precision_top,
        "recall_top": recall_top,
        "lift_top": precision_top / base_rate,
    }


def compute_kpis(df: pd.DataFrame, client_summary: pd.DataFrame, lift_table: pd.DataFrame) -> dict[str, float]:
    high_clients = client_summary.loc[client_summary["segmento"].isin(["Media-Alta", "Alta"])]
    top30 = get_top_k_capture(df, 0.30)
    top20 = get_top_k_capture(df, 0.20)
    top10 = get_top_k_capture(df, 0.10)

    return {
        "roc_auc": roc_auc_score(df["incidencia_compra"], df["probabilidad_compra"]),
        "f1": f1_score(df["incidencia_compra"], df["prediccion_compra"]),
        "precision": precision_score(df["incidencia_compra"], df["prediccion_compra"]),
        "recall": recall_score(df["incidencia_compra"], df["prediccion_compra"]),
        "accuracy": accuracy_score(df["incidencia_compra"], df["prediccion_compra"]),
        "tasa_base": df["incidencia_compra"].mean(),
        "clientes_totales": float(len(client_summary)),
        "clientes_alta_propension": float(len(high_clients)),
        "pct_clientes_alta_propension": float(len(high_clients) / len(client_summary)),
        "conv_clientes_alta_propension": float(high_clients["tasa_conversion"].mean()),
        "incremento_conversion_alta_propension": float(
            (high_clients["tasa_conversion"].mean() - df["incidencia_compra"].mean()) / df["incidencia_compra"].mean()
        ),
        "top10_precision": top10["precision_top"],
        "top10_recall": top10["recall_top"],
        "top10_lift": top10["lift_top"],
        "top20_precision": top20["precision_top"],
        "top20_recall": top20["recall_top"],
        "top20_lift": top20["lift_top"],
        "top30_precision": top30["precision_top"],
        "top30_recall": top30["recall_top"],
        "top30_lift": top30["lift_top"],
        "reduccion_contactos_top30": 1 - 0.30,
        "decil1_lift": float(lift_table.iloc[0]["lift"]),
        "decil3_ganancia_acum": float(lift_table.iloc[2]["ganancia_acum"]),
    }


def create_plots(df: pd.DataFrame, client_summary: pd.DataFrame, lift_table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    visit_segments = (
        df["segmento_propension"]
        .value_counts()
        .reindex(["Baja", "Media-Baja", "Media-Alta", "Alta"])
        .reset_index()
    )
    visit_segments.columns = ["segmento", "visitas"]
    sns.barplot(data=visit_segments, x="segmento", y="visitas", ax=axes[0], edgecolor="black", alpha=0.9)
    axes[0].set_title("Visitas por segmento de propension", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Numero de visitas")

    client_plot = (
        client_summary.groupby("segmento", observed=False)["tasa_conversion"]
        .mean()
        .reindex(["Baja", "Media-Baja", "Media-Alta", "Alta"])
        .reset_index()
    )
    sns.barplot(data=client_plot, x="segmento", y="tasa_conversion", ax=axes[1], edgecolor="black", alpha=0.9)
    axes[1].set_title("Conversion real promedio por segmento de cliente", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Tasa de conversion")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "18_segmentacion_propension_v2.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(
        lift_table["decil"].astype(int),
        lift_table["lift"],
        color=plt.cm.RdYlGn(np.linspace(0.85, 0.15, 10)),
        edgecolor="black",
        alpha=0.9,
    )
    axes[0].axhline(y=1, color="red", linestyle="--", linewidth=2, label="Baseline")
    axes[0].set_title("Lift por decil", fontweight="bold")
    axes[0].set_xlabel("Decil (1 = mayor score)")
    axes[0].set_ylabel("Lift")
    axes[0].legend()

    axes[1].plot(
        lift_table["decil"].astype(int),
        lift_table["ganancia_acum"] * 100,
        "bo-",
        linewidth=2,
        markersize=8,
        label="Modelo",
    )
    axes[1].plot(range(1, 11), [i * 10 for i in range(1, 11)], "r--", linewidth=2, label="Random")
    axes[1].set_title("Ganancia acumulada", fontweight="bold")
    axes[1].set_xlabel("Decil")
    axes[1].set_ylabel("% compradores capturados")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "12_lift_ganancia.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_tables(client_summary: pd.DataFrame, lift_table: pd.DataFrame, kpis: dict[str, float]) -> None:
    client_summary.to_csv(DATA_DIR / "clientes_segmentados_v2.csv", index=False)
    lift_table.to_csv(DATA_DIR / "lift_table_v2.csv", index=False)
    pd.DataFrame([kpis]).to_csv(DATA_DIR / "impacto_kpis_v2.csv", index=False)


def save_summary_text(dataset_path: Path, threshold: float | None, kpis: dict[str, float]) -> None:
    summary = f"""MODELO DE PROPENSION DE COMPRA - IMPACTO DE NEGOCIO V2

Archivo evaluado: {dataset_path.name}
Threshold operativo: {threshold if threshold is not None else 'No disponible'}

Metricas operativas del scoring:
- ROC-AUC: {kpis['roc_auc']:.4f}
- F1-score: {kpis['f1']:.4f}
- Precision: {kpis['precision']:.4f}
- Recall: {kpis['recall']:.4f}
- Accuracy: {kpis['accuracy']:.4f}

Segmentacion y captura de valor:
- Tasa base de compra: {kpis['tasa_base']:.2%}
- Clientes Media-Alta + Alta: {int(kpis['clientes_alta_propension'])} ({kpis['pct_clientes_alta_propension']:.2%})
- Conversion promedio en clientes Media-Alta + Alta: {kpis['conv_clientes_alta_propension']:.2%}
- Incremento relativo de conversion en clientes priorizados: {kpis['incremento_conversion_alta_propension']:.2%}

Top-N scoreado:
- Top 10%: precision {kpis['top10_precision']:.2%}, recall {kpis['top10_recall']:.2%}, lift {kpis['top10_lift']:.2f}x
- Top 20%: precision {kpis['top20_precision']:.2%}, recall {kpis['top20_recall']:.2%}, lift {kpis['top20_lift']:.2f}x
- Top 30%: precision {kpis['top30_precision']:.2%}, recall {kpis['top30_recall']:.2%}, lift {kpis['top30_lift']:.2f}x

Insight principal:
- Contactando el 30% superior de visitas se captura {kpis['decil3_ganancia_acum']:.2%} de las compras observadas.
- Esto implica una reduccion potencial de cobertura de {kpis['reduccion_contactos_top30']:.0%} frente a una estrategia masiva.
"""
    (DATA_DIR / "impacto_negocio_resumen_v2.txt").write_text(summary, encoding="utf-8")


def main() -> None:
    print("=" * 70)
    print(" EVALUACION DEL IMPACTO EN EL NEGOCIO - V2")
    print("=" * 70)

    df, dataset_path = load_scored_dataset()
    threshold = load_threshold()
    df = build_visit_segments(df)
    client_summary = build_client_summary(df)
    lift_table = build_lift_table(df)
    kpis = compute_kpis(df, client_summary, lift_table)

    print(f"\nDataset evaluado: {dataset_path.name}")
    print(f"Filas: {df.shape[0]:,} | Columnas: {df.shape[1]}")
    if threshold is not None:
        print(f"Threshold operativo encontrado: {threshold:.2f}")

    print("\n" + "=" * 70)
    print(" 1. METRICAS OPERATIVAS")
    print("=" * 70)
    print(f"ROC-AUC   : {kpis['roc_auc']:.4f}")
    print(f"F1-score  : {kpis['f1']:.4f}")
    print(f"Precision : {kpis['precision']:.4f}")
    print(f"Recall    : {kpis['recall']:.4f}")
    print(f"Accuracy  : {kpis['accuracy']:.4f}")

    print("\n" + "=" * 70)
    print(" 2. SEGMENTACION DE VISITAS")
    print("=" * 70)
    visit_counts = df["segmento_propension"].value_counts().reindex(["Baja", "Media-Baja", "Media-Alta", "Alta"])
    for segment, count in visit_counts.items():
        print(f"{segment:12s}: {int(count):6,} visitas ({count/len(df):.1%})")

    print("\n" + "=" * 70)
    print(" 3. SEGMENTACION DE CLIENTES")
    print("=" * 70)
    for segment in ["Baja", "Media-Baja", "Media-Alta", "Alta"]:
        subset = client_summary.loc[client_summary["segmento"] == segment]
        if len(subset) > 0:
            print(
                f"{segment:12s}: {len(subset):3d} clientes | "
                f"Conversion real: {subset['tasa_conversion'].mean():.1%} | "
                f"Compras promedio: {subset['compras_reales'].mean():.1f}"
            )

    print("\n" + "=" * 70)
    print(" 4. LIFT Y GANANCIA ACUMULADA")
    print("=" * 70)
    print(f"{'Decil':>6} {'Visitas':>8} {'Compras':>8} {'Tasa%':>8} {'Lift':>8} {'Ganancia%':>12}")
    print("-" * 60)
    for _, row in lift_table.iterrows():
        print(
            f"{int(row['decil']):6d} {int(row['n_visitas']):8d} {int(row['compradores']):8d} "
            f"{row['tasa_compra']*100:7.1f}% {row['lift']:7.2f}x {row['ganancia_acum']*100:11.1f}%"
        )

    print("\n" + "=" * 70)
    print(" 5. CAPTURA DE VALOR")
    print("=" * 70)
    print(f"Tasa base de compra                   : {kpis['tasa_base']:.1%}")
    print(
        f"Clientes Media-Alta + Alta            : {int(kpis['clientes_alta_propension'])} "
        f"({kpis['pct_clientes_alta_propension']:.1%})"
    )
    print(f"Conversion en clientes priorizados    : {kpis['conv_clientes_alta_propension']:.1%}")
    print(f"Incremento relativo de conversion     : {kpis['incremento_conversion_alta_propension']:.1%}")
    print(f"Top 10% visitas -> recall capturado   : {kpis['top10_recall']:.1%} | lift {kpis['top10_lift']:.2f}x")
    print(f"Top 20% visitas -> recall capturado   : {kpis['top20_recall']:.1%} | lift {kpis['top20_lift']:.2f}x")
    print(f"Top 30% visitas -> recall capturado   : {kpis['top30_recall']:.1%} | lift {kpis['top30_lift']:.2f}x")
    print(f"Reduccion de contactos usando top 30% : {kpis['reduccion_contactos_top30']:.0%}")

    print("\n" + "=" * 70)
    print(" 6. IMPACTO POR AREAS")
    print("=" * 70)
    print(
        f"""
AREA COMERCIAL / VENTAS
- Priorizacion de visitas y clientes con alta probabilidad de compra.
- El top 30% de visitas concentra {kpis['decil3_ganancia_acum']:.1%} de las compras observadas.

AREA MARKETING
- El top 10% ya ofrece una precision de {kpis['top10_precision']:.1%}.
- Una estrategia sobre top 30% puede reducir en {kpis['reduccion_contactos_top30']:.0%} el volumen de contactos.

AREA PRICING
- El modelo incorpora variables de precio, promociones y marca previa para perfilar sensibilidad comercial.

AREA SUPPLY CHAIN
- La segmentacion por score facilita priorizar stock y activaciones sobre grupos con mayor intencion.

AREA TECNOLOGIA / DATA
- Ya existe un archivo scoreado listo para consulta: {dataset_path.name}
- Esto habilita una capa API y luego un agente conversacional sobre filtros de negocio.
"""
    )

    create_plots(df, client_summary, lift_table)
    save_tables(client_summary, lift_table, kpis)
    save_summary_text(dataset_path, threshold, kpis)

    print("\nArchivos generados:")
    print("- graficos/18_segmentacion_propension_v2.png")
    print("- graficos/12_lift_ganancia.png")
    print("- clientes_segmentados_v2.csv")
    print("- lift_table_v2.csv")
    print("- impacto_kpis_v2.csv")
    print("- impacto_negocio_resumen_v2.txt")

    print("\n" + "=" * 70)
    print(" IMPACTO DE NEGOCIO V2 COMPLETADO")
    print("=" * 70)


if __name__ == "__main__":
    main()
