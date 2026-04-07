# ============================================================================
# 02 V2 - PROCESAMIENTO Y LIMPIEZA DE DATOS (MEJORADO)
# Caso Técnico - Data Scientist Jr | Ferreycorp
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from path_utils import DATA_DIR, FIGURES_DIR, ensure_directories
warnings.filterwarnings('ignore')

ensure_directories()
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# 1. CARGA DE DATOS
# ============================================================================
print("=" * 70)
print(" PROCESAMIENTO Y LIMPIEZA DE DATOS (V2 - MEJORADO)")
print("=" * 70)

df = pd.read_csv(DATA_DIR / 'compras_data.csv')
print(f"\n📊 Dataset original: {df.shape[0]} filas x {df.shape[1]} columnas")

# ============================================================================
# 2. ELIMINACIÓN DE VARIABLES NO RELEVANTES
# ============================================================================
print("\n" + "=" * 70)
print(" 2. ELIMINACIÓN DE VARIABLES")
print("=" * 70)

# Solo eliminamos tamanio_ciudad (diccionario dice NO CONSIDERAR) e id
# id_marca y cantidad SE CONSERVAN -> No hay data leakage, es data interna
cols_to_drop = ['tamanio_ciudad', 'id']
print(f"\n   Variables eliminadas:")
print(f"   - tamanio_ciudad: Diccionario indica NO CONSIDERAR")
print(f"   - id: Identificador, no aporta poder predictivo")
print(f"\n   ✅ Se CONSERVAN id_marca y cantidad (no hay data leakage,")
print(f"      son datos internos de la empresa)")

df_clean = df.drop(columns=cols_to_drop)
print(f"\n   📊 Dataset: {df_clean.shape[1]} columnas restantes")

# ============================================================================
# 3. ANÁLISIS POR VARIABLE PARA NORMALIZACIÓN
# ============================================================================
print("\n" + "=" * 70)
print(" 3. ANÁLISIS DE DISTRIBUCIÓN POR VARIABLE")
print("=" * 70)

num_cols = ['dia_visita', 'cantidad', 'precio_marca_1', 'precio_marca_2',
            'precio_marca_3', 'precio_marca_4', 'precio_marca_5',
            'edad', 'ingreso_anual']

print(f"\n   {'Variable':25s} {'Skewness':>10s} {'Kurtosis':>10s} {'Decisión':30s}")
print(f"   {'-'*75}")

for col in num_cols:
    sk = df_clean[col].skew()
    kt = df_clean[col].kurtosis()
    if abs(sk) > 1:
        decision = "⚠️ NECESITA TRANSFORMACIÓN LOG"
    elif abs(sk) > 0.5:
        decision = "⚡ Asimetría moderada (aceptable)"
    else:
        decision = "✅ Distribución aceptable"
    print(f"   {col:25s} {sk:+10.3f} {kt:+10.3f} {decision}")

# ============================================================================
# 4. TRANSFORMACIONES LOGARÍTMICAS
# ============================================================================
print("\n" + "=" * 70)
print(" 4. TRANSFORMACIONES LOGARÍTMICAS")
print("=" * 70)

# 4.1 ingreso_anual (skew = +1.43, distribución sesgada a la derecha)
print(f"\n   📌 ingreso_anual:")
print(f"      Skewness original: {df_clean['ingreso_anual'].skew():.3f}")
df_clean['log_ingreso_anual'] = np.log1p(df_clean['ingreso_anual'])
print(f"      Skewness log:      {df_clean['log_ingreso_anual'].skew():.3f}")
print(f"      → Se aplica log1p para normalizar distribución")

# 4.2 cantidad (skew = +2.94, muchos ceros + cola derecha)
print(f"\n   📌 cantidad:")
print(f"      Skewness original: {df_clean['cantidad'].skew():.3f}")
df_clean['log_cantidad'] = np.log1p(df_clean['cantidad'])
print(f"      Skewness log:      {df_clean['log_cantidad'].skew():.3f}")
print(f"      → Se aplica log1p (maneja ceros correctamente)")

# 4.3 precio_marca_2 (skew = -1.38)
print(f"\n   📌 precio_marca_2:")
print(f"      Skewness original: {df_clean['precio_marca_2'].skew():.3f}")
# Para skew negativo: log(max+1 - x)
max_p2 = df_clean['precio_marca_2'].max()
df_clean['log_precio_marca_2'] = np.log1p(max_p2 + 1 - df_clean['precio_marca_2'])
print(f"      Skewness log_reflected: {df_clean['log_precio_marca_2'].skew():.3f}")
print(f"      → Reflexión + log para corregir asimetría negativa")

# 4.4 precio_marca_4 (skew = -1.33)
print(f"\n   📌 precio_marca_4:")
print(f"      Skewness original: {df_clean['precio_marca_4'].skew():.3f}")
max_p4 = df_clean['precio_marca_4'].max()
df_clean['log_precio_marca_4'] = np.log1p(max_p4 + 1 - df_clean['precio_marca_4'])
print(f"      Skewness log_reflected: {df_clean['log_precio_marca_4'].skew():.3f}")

# 4.5 precio_marca_5 (skew = -1.53)
print(f"\n   📌 precio_marca_5:")
print(f"      Skewness original: {df_clean['precio_marca_5'].skew():.3f}")
max_p5 = df_clean['precio_marca_5'].max()
df_clean['log_precio_marca_5'] = np.log1p(max_p5 + 1 - df_clean['precio_marca_5'])
print(f"      Skewness log_reflected: {df_clean['log_precio_marca_5'].skew():.3f}")

# Gráfico de antes/después de transformaciones
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
transform_pairs = [
    ('ingreso_anual', 'log_ingreso_anual'),
    ('cantidad', 'log_cantidad'),
    ('precio_marca_2', 'log_precio_marca_2'),
]
for idx, (orig, trans) in enumerate(transform_pairs):
    axes[0, idx].hist(df_clean[orig], bins=50, color='#e74c3c', alpha=0.7, edgecolor='black')
    axes[0, idx].set_title(f'Original: {orig}\n(skew={df_clean[orig].skew():.2f})', fontweight='bold')
    axes[1, idx].hist(df_clean[trans], bins=50, color='#2ecc71', alpha=0.7, edgecolor='black')
    axes[1, idx].set_title(f'Transformado: {trans}\n(skew={df_clean[trans].skew():.2f})', fontweight='bold')
plt.suptitle('Transformaciones Logarítmicas - Antes vs Después', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIGURES_DIR / '13_transformaciones_log.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n   ✅ Gráfico guardado: graficos/13_transformaciones_log.png")

# ============================================================================
# 5. FEATURE ENGINEERING AVANZADO
# ============================================================================
print("\n" + "=" * 70)
print(" 5. FEATURE ENGINEERING AVANZADO")
print("=" * 70)

# 5.1 Precio promedio del mercado
df_clean['precio_promedio_mercado'] = df_clean[[f'precio_marca_{i}' for i in range(1, 6)]].mean(axis=1)
print(f"   ✅ precio_promedio_mercado")

# 5.2 Rango de precios (volatilidad del mercado)
df_clean['rango_precios'] = (df_clean[[f'precio_marca_{i}' for i in range(1, 6)]].max(axis=1) -
                              df_clean[[f'precio_marca_{i}' for i in range(1, 6)]].min(axis=1))
print(f"   ✅ rango_precios (volatilidad)")

# 5.3 Desviación estándar de precios
df_clean['std_precios'] = df_clean[[f'precio_marca_{i}' for i in range(1, 6)]].std(axis=1)
print(f"   ✅ std_precios (dispersión de precios)")

# 5.4 Total de promociones activas
df_clean['total_promos_activas'] = df_clean[[f'promo_marca_{i}' for i in range(1, 6)]].sum(axis=1)
print(f"   ✅ total_promos_activas")

# 5.5 Flag de historial de compra
df_clean['tiene_historial'] = (df_clean['ultima_marca_comprada'] > 0).astype(int)
print(f"   ✅ tiene_historial")

# 5.6 Segmento de ingreso (cuartiles)
df_clean['segmento_ingreso'] = pd.qcut(df_clean['ingreso_anual'], q=4, labels=[0, 1, 2, 3]).astype(int)
print(f"   ✅ segmento_ingreso (cuartiles)")

# 5.7 Grupo de edad
df_clean['grupo_edad'] = pd.cut(df_clean['edad'], bins=[0, 25, 35, 50, 100], labels=[0, 1, 2, 3]).astype(int)
print(f"   ✅ grupo_edad (joven/adulto joven/adulto/senior)")

# 5.8 Ratio precio marca comprada vs promedio (cuando hay historial)
# Si ultima_marca_comprada > 0, calcular el precio de esa marca relativo al promedio
def get_last_brand_price(row):
    marca = int(row['ultima_marca_comprada'])
    if marca == 0:
        return 0
    return row[f'precio_marca_{marca}']

df_clean['precio_ultima_marca'] = df_clean.apply(get_last_brand_price, axis=1)
df_clean['ratio_precio_ultima_vs_prom'] = np.where(
    df_clean['precio_promedio_mercado'] > 0,
    df_clean['precio_ultima_marca'] / df_clean['precio_promedio_mercado'],
    0
)
print(f"   ✅ precio_ultima_marca + ratio_precio_ultima_vs_prom")

# 5.9 Flag marca en promoción (de la última marca comprada)
def get_last_brand_promo(row):
    marca = int(row['ultima_marca_comprada'])
    if marca == 0:
        return 0
    return row[f'promo_marca_{marca}']

df_clean['promo_ultima_marca'] = df_clean.apply(get_last_brand_promo, axis=1)
print(f"   ✅ promo_ultima_marca (si la última marca está en promo)")

# 5.10 Precio mínimo del mercado (marca más barata)
df_clean['precio_min_mercado'] = df_clean[[f'precio_marca_{i}' for i in range(1, 6)]].min(axis=1)
print(f"   ✅ precio_min_mercado")

# 5.11 Diferencia de precio de última marca vs marca más barata
df_clean['diff_precio_ultima_vs_min'] = df_clean['precio_ultima_marca'] - df_clean['precio_min_mercado']
print(f"   ✅ diff_precio_ultima_vs_min (sensibilidad al precio)")

# 5.12 Interacción ingreso x marca
df_clean['ingreso_x_historial'] = df_clean['log_ingreso_anual'] * df_clean['tiene_historial']
print(f"   ✅ ingreso_x_historial (interacción)")

# 5.13 Interacción edad x promociones
df_clean['edad_x_promos'] = df_clean['edad'] * df_clean['total_promos_activas']
print(f"   ✅ edad_x_promos (interacción)")

# 5.14 Día de visita relativo (normalizado 0-1)
df_clean['dia_visita_norm'] = df_clean['dia_visita'] / df_clean['dia_visita'].max()
print(f"   ✅ dia_visita_norm (normalizado 0-1)")

print(f"\n   📊 Total features creadas: 14 nuevas variables")
print(f"   📊 Dataset final: {df_clean.shape[1]} columnas")

# ============================================================================
# 6. CORRELACIÓN DE NUEVAS FEATURES CON TARGET
# ============================================================================
print("\n" + "=" * 70)
print(" 6. CORRELACIÓN DE NUEVAS FEATURES CON TARGET")
print("=" * 70)

new_features = ['log_ingreso_anual', 'log_cantidad', 'log_precio_marca_2',
                'log_precio_marca_4', 'log_precio_marca_5',
                'precio_promedio_mercado', 'rango_precios', 'std_precios',
                'total_promos_activas', 'tiene_historial', 'segmento_ingreso',
                'grupo_edad', 'precio_ultima_marca', 'ratio_precio_ultima_vs_prom',
                'promo_ultima_marca', 'precio_min_mercado',
                'diff_precio_ultima_vs_min', 'ingreso_x_historial',
                'edad_x_promos', 'dia_visita_norm']

print(f"\n   {'Feature':35s} {'Correlación':>12s}")
print(f"   {'-'*48}")
corrs = []
for feat in new_features:
    corr = df_clean[feat].corr(df_clean['incidencia_compra'])
    corrs.append((feat, corr))
corrs.sort(key=lambda x: abs(x[1]), reverse=True)
for feat, corr in corrs:
    print(f"   {feat:35s} {corr:+12.4f}")

# ============================================================================
# 7. GUARDAR DATASET PROCESADO
# ============================================================================
print("\n" + "=" * 70)
print(" 7. GUARDAR DATASET PROCESADO V2")
print("=" * 70)

df_clean.to_csv(DATA_DIR / 'compras_data_procesado_v2.csv', index=False)
print(f"\n   ✅ Dataset guardado: compras_data_procesado_v2.csv")
print(f"   📊 Dimensiones: {df_clean.shape[0]} filas x {df_clean.shape[1]} columnas")
print(f"\n   📋 Todas las columnas ({df_clean.shape[1]}):")
for i, col in enumerate(df_clean.columns, 1):
    print(f"      {i:2d}. {col}")

print("\n" + "=" * 70)
print(" PROCESAMIENTO V2 COMPLETADO")
print("=" * 70)
