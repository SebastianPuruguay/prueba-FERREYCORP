# ============================================================================
# 01 - ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# Caso Técnico - Data Scientist Jr | Ferreycorp
# Modelo de Propensión de Compra
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from path_utils import DATA_DIR, FIGURES_DIR, ensure_directories
warnings.filterwarnings('ignore')

# Configuración visual
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

# Crear carpeta para guardar gráficos
ensure_directories()

# ============================================================================
# 1. CARGA DE DATOS
# ============================================================================
print("=" * 70)
print(" 1. CARGA DE DATOS")
print("=" * 70)

df = pd.read_csv(DATA_DIR / 'compras_data.csv')

print(f"\n📊 Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
print(f"\n📋 Columnas del dataset:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2d}. {col}")

print(f"\n📌 Primeras 5 filas:")
print(df.head().to_string())

# ============================================================================
# 2. ESTRUCTURA Y TIPOS DE DATOS
# ============================================================================
print("\n" + "=" * 70)
print(" 2. ESTRUCTURA Y TIPOS DE DATOS")
print("=" * 70)

print(f"\n📐 Tipos de datos:")
for col in df.columns:
    print(f"   {col:30s} -> {df[col].dtype}")

print(f"\n🔍 Valores nulos por columna:")
nulls = df.isnull().sum()
print(f"   Total de valores nulos: {nulls.sum()}")
if nulls.sum() > 0:
    print(nulls[nulls > 0])
else:
    print("   ✅ No hay valores nulos en ninguna columna")

print(f"\n📊 Valores duplicados: {df.duplicated().sum()}")

# ============================================================================
# 3. ANÁLISIS DE LA VARIABLE OBJETIVO: incidencia_compra
# ============================================================================
print("\n" + "=" * 70)
print(" 3. ANÁLISIS DE LA VARIABLE OBJETIVO: incidencia_compra")
print("=" * 70)

target_counts = df['incidencia_compra'].value_counts()
target_pct = df['incidencia_compra'].value_counts(normalize=True) * 100

print(f"\n   No compró (0): {target_counts[0]:,} registros ({target_pct[0]:.2f}%)")
print(f"   Sí compró (1): {target_counts[1]:,} registros ({target_pct[1]:.2f}%)")
print(f"\n   ⚠️ Dataset desbalanceado: ratio {target_counts[0]/target_counts[1]:.1f}:1")

# Gráfico de la variable objetivo
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = ['#e74c3c', '#2ecc71']
axes[0].bar(['No Compró (0)', 'Sí Compró (1)'], target_counts.values, color=colors, edgecolor='black', alpha=0.85)
axes[0].set_title('Distribución de Incidencia de Compra', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Frecuencia')
for i, v in enumerate(target_counts.values):
    axes[0].text(i, v + 500, f'{v:,}\n({target_pct.values[i]:.1f}%)', ha='center', fontweight='bold')

axes[1].pie(target_counts.values, labels=['No Compró', 'Sí Compró'], colors=colors,
            autopct='%1.1f%%', startangle=90, explode=(0, 0.05), shadow=True,
            textprops={'fontsize': 13, 'fontweight': 'bold'})
axes[1].set_title('Proporción de Compras', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES_DIR / '01_variable_objetivo.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n   ✅ Gráfico guardado: graficos/01_variable_objetivo.png")

# ============================================================================
# 4. ESTADÍSTICAS DESCRIPTIVAS
# ============================================================================
print("\n" + "=" * 70)
print(" 4. ESTADÍSTICAS DESCRIPTIVAS")
print("=" * 70)

print("\n📊 Resumen estadístico de variables numéricas continuas:")
continuous_vars = ['dia_visita', 'cantidad', 'precio_marca_1', 'precio_marca_2',
                   'precio_marca_3', 'precio_marca_4', 'precio_marca_5', 'edad', 'ingreso_anual']
print(df[continuous_vars].describe().round(2).to_string())

# ============================================================================
# 5. ANÁLISIS DE VARIABLES CATEGÓRICAS / BINARIAS
# ============================================================================
print("\n" + "=" * 70)
print(" 5. ANÁLISIS DE VARIABLES CATEGÓRICAS")
print("=" * 70)

cat_vars = {
    'genero': {0: 'Femenino', 1: 'Masculino'},
    'estado_civil': {0: 'Soltero', 1: 'Casado'},
    'nivel_educacion': {0: 'Sin estudios', 1: 'Secundaria', 2: 'Universitario', 3: 'Posgrado'},
    'ocupacion': {0: 'Desempleado', 1: 'Empleado', 2: 'Independiente'}
}

for var, mapping in cat_vars.items():
    print(f"\n   📌 {var.upper()}:")
    vc = df[var].value_counts().sort_index()
    for val, count in vc.items():
        label = mapping.get(val, str(val))
        pct = count / len(df) * 100
        print(f"      {val} ({label}): {count:,} ({pct:.1f}%)")

# Gráfico de variables categóricas vs target
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, (var, mapping) in enumerate(cat_vars.items()):
    ct = pd.crosstab(df[var], df['incidencia_compra'], normalize='index') * 100
    ct.columns = ['No Compró', 'Sí Compró']
    ct.index = [mapping.get(v, str(v)) for v in ct.index]
    ct.plot(kind='bar', ax=axes[idx], color=colors, edgecolor='black', alpha=0.85)
    axes[idx].set_title(f'Tasa de Compra por {var.replace("_", " ").title()}', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Porcentaje (%)')
    axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=0)
    axes[idx].legend(loc='upper right')

plt.tight_layout()
plt.savefig(FIGURES_DIR / '02_categoricas_vs_target.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n   ✅ Gráfico guardado: graficos/02_categoricas_vs_target.png")

# ============================================================================
# 6. ANÁLISIS DE id_marca Y cantidad
# ============================================================================
print("\n" + "=" * 70)
print(" 6. ANÁLISIS DE MARCA Y CANTIDAD")
print("=" * 70)

print("\n   📌 RELACIÓN id_marca con incidencia_compra:")
print("   Cuando no hay compra (incidencia=0), id_marca=0 (sin marca)")
print("   Cuando hay compra (incidencia=1), id_marca indica la marca comprada:")
marca_compra = df[df['incidencia_compra'] == 1]['id_marca'].value_counts().sort_index()
for marca, count in marca_compra.items():
    pct = count / marca_compra.sum() * 100
    print(f"      Marca {marca}: {count:,} compras ({pct:.1f}%)")

print(f"\n   📌 CANTIDAD comprada (solo cuando hay compra):")
cant = df[df['incidencia_compra'] == 1]['cantidad']
print(f"      Media: {cant.mean():.2f}")
print(f"      Mediana: {cant.median():.0f}")
print(f"      Min: {cant.min()}, Max: {cant.max()}")

# Gráfico de marcas
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

marca_colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
marca_compra.plot(kind='bar', ax=axes[0], color=marca_colors, edgecolor='black', alpha=0.85)
axes[0].set_title('Distribución de Compras por Marca', fontsize=13, fontweight='bold')
axes[0].set_xlabel('ID Marca')
axes[0].set_ylabel('Frecuencia')
axes[0].set_xticklabels([f'Marca {i}' for i in marca_compra.index], rotation=0)

axes[1].hist(cant, bins=15, color='#3498db', edgecolor='black', alpha=0.85)
axes[1].set_title('Distribución de Cantidad Comprada', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Cantidad')
axes[1].set_ylabel('Frecuencia')
axes[1].axvline(cant.mean(), color='red', linestyle='--', label=f'Media: {cant.mean():.1f}')
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURES_DIR / '03_marca_cantidad.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n   ✅ Gráfico guardado: graficos/03_marca_cantidad.png")

# ============================================================================
# 7. ANÁLISIS DE PRECIOS Y PROMOCIONES
# ============================================================================
print("\n" + "=" * 70)
print(" 7. ANÁLISIS DE PRECIOS Y PROMOCIONES")
print("=" * 70)

price_cols = [f'precio_marca_{i}' for i in range(1, 6)]
promo_cols = [f'promo_marca_{i}' for i in range(1, 6)]

print("\n   📌 ESTADÍSTICAS DE PRECIOS POR MARCA:")
print(df[price_cols].describe().round(3).to_string())

print("\n   📌 FRECUENCIA DE PROMOCIONES:")
for col in promo_cols:
    pct_promo = df[col].mean() * 100
    print(f"      {col}: {pct_promo:.1f}% días en promoción")

# Gráfico de distribución de precios
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df[price_cols].boxplot(ax=axes[0])
axes[0].set_title('Distribución de Precios por Marca', fontsize=13, fontweight='bold')
axes[0].set_xticklabels([f'Marca {i}' for i in range(1, 6)])
axes[0].set_ylabel('Precio')

promo_rates = [df[col].mean() * 100 for col in promo_cols]
axes[1].bar([f'Marca {i}' for i in range(1, 6)], promo_rates, color=marca_colors, edgecolor='black', alpha=0.85)
axes[1].set_title('Tasa de Promoción por Marca (%)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('% Días en Promoción')
for i, v in enumerate(promo_rates):
    axes[1].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(FIGURES_DIR / '04_precios_promociones.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n   ✅ Gráfico guardado: graficos/04_precios_promociones.png")

# ============================================================================
# 8. ANÁLISIS DE VARIABLES DEMOGRÁFICAS
# ============================================================================
print("\n" + "=" * 70)
print(" 8. ANÁLISIS DE VARIABLES DEMOGRÁFICAS")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Edad
df.groupby('incidencia_compra')['edad'].plot(kind='kde', ax=axes[0], alpha=0.7)
axes[0].set_title('Distribución de Edad por Incidencia de Compra', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Edad')
axes[0].legend(['No Compró', 'Sí Compró'])

# Ingreso anual
df.groupby('incidencia_compra')['ingreso_anual'].plot(kind='kde', ax=axes[1], alpha=0.7)
axes[1].set_title('Distribución de Ingreso por Incidencia de Compra', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Ingreso Anual')
axes[1].legend(['No Compró', 'Sí Compró'])

# Día de visita
df.groupby('incidencia_compra')['dia_visita'].plot(kind='kde', ax=axes[2], alpha=0.7)
axes[2].set_title('Distribución de Día de Visita por Incidencia', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Día de Visita')
axes[2].legend(['No Compró', 'Sí Compró'])

plt.tight_layout()
plt.savefig(FIGURES_DIR / '05_demograficas.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\n   📌 EDAD: media={df['edad'].mean():.1f}, min={df['edad'].min()}, max={df['edad'].max()}")
print(f"   📌 INGRESO ANUAL: media={df['ingreso_anual'].mean():,.0f}, min={df['ingreso_anual'].min():,}, max={df['ingreso_anual'].max():,}")
print("\n   ✅ Gráfico guardado: graficos/05_demograficas.png")

# ============================================================================
# 9. MATRIZ DE CORRELACIÓN
# ============================================================================
print("\n" + "=" * 70)
print(" 9. MATRIZ DE CORRELACIÓN")
print("=" * 70)

# Excluir tamanio_ciudad según el diccionario de datos
cols_for_corr = [c for c in df.columns if c not in ['id', 'tamanio_ciudad']]
corr_matrix = df[cols_for_corr].corr()

fig, ax = plt.subplots(figsize=(16, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, square=True,
            linewidths=0.5, annot_kws={'size': 8})
ax.set_title('Matriz de Correlación (excluyendo id y tamanio_ciudad)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / '06_correlacion.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n   📌 TOP 10 Correlaciones con incidencia_compra:")
corr_target = corr_matrix['incidencia_compra'].drop('incidencia_compra').abs().sort_values(ascending=False)
for var, corr_val in corr_target.head(10).items():
    sign = '+' if corr_matrix.loc[var, 'incidencia_compra'] > 0 else '-'
    print(f"      {var:30s} {sign}{corr_val:.4f}")
print("\n   ✅ Gráfico guardado: graficos/06_correlacion.png")

# ============================================================================
# 10. HALLAZGOS CLAVE DEL EDA
# ============================================================================
print("\n" + "=" * 70)
print(" 10. HALLAZGOS CLAVE DEL EDA")
print("=" * 70)
print("""
   1. DATASET DESBALANCEADO: 75% no compra vs 25% sí compra (ratio 3:1)
      → Se requieren técnicas de balanceo (SMOTE, class_weight, etc.)

   2. NO HAY VALORES NULOS: El dataset está completo, lo cual facilita el preprocesamiento.

   3. VARIABLES DE ALTA CORRELACIÓN CON TARGET:
      - id_marca (0.90): Esperable, indica qué marca se compró (0 = no compra)
      - cantidad (0.80): Esperable, cantidad comprada (0 = no compra)
      ⚠️ ESTAS VARIABLES GENERAN DATA LEAKAGE → deben excluirse del modelo

   4. VARIABLES PREDICTORAS RELEVANTES:
      - ultima_marca_comprada (0.25): Historial de compra pasado
      - ultima_cantidad_comprada (0.21): Cantidad histórica
      - tamanio_ciudad: NO CONSIDERAR (según diccionario)
      - Variables demográficas y de precio tienen correlaciones moderadas

   5. MARCAS: La marca 5 es la más popular (34%), seguida de la marca 2 (31%)

   6. Los precios varían entre marcas (marca 1 más barata, marca 5 más cara)
""")

print("=" * 70)
print(" EDA COMPLETADO - Revisa la carpeta 'graficos/' para visualizaciones")
print("=" * 70)
