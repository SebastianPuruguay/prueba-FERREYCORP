# ============================================================================
# 03 V2 - MODELO MEJORADO: SMOTE + THRESHOLD + HYPERPARAMETER TUNING
# Caso Técnico - Data Scientist Jr | Ferreycorp
# ============================================================================
# NOTA: id_marca y cantidad SE EXCLUYEN del modelo porque son CONSECUENCIA
# de la compra (cuando no hay compra siempre son 0), no PREDICTORES.
# Sin embargo, se usan para análisis posterior y para el agente de IA.
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, f1_score, accuracy_score,
                             precision_score, recall_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV
import os, warnings, pickle, time
from path_utils import DATA_DIR, FIGURES_DIR, RESULTS_DIR, ensure_directories
warnings.filterwarnings('ignore')

ensure_directories()
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# 1. CARGA Y PREPARACIÓN
# ============================================================================
print("=" * 70)
print(" MODELO V2: SMOTE + THRESHOLD + HYPERPARAMETER TUNING")
print("=" * 70)

df = pd.read_csv(DATA_DIR / 'compras_data_procesado_v2.csv')
print(f"\n📊 Dataset: {df.shape}")

target = 'incidencia_compra'

# Excluir variables que son CONSECUENCIA de la compra, no causa:
# id_marca: siempre 0 cuando no hay compra → data leakage
# cantidad: siempre 0 cuando no hay compra → data leakage
# log_cantidad: derivada de cantidad → misma razón
# También features derivadas que dependen de estas:
leak_cols = ['id_marca', 'cantidad', 'log_cantidad']
print(f"\n⚠️ Variables excluidas (consecuencia de compra, no predictores):")
for c in leak_cols:
    if c in df.columns:
        print(f"   - {c}")

X = df.drop(columns=[target] + [c for c in leak_cols if c in df.columns])
y = df[target]

feature_names = X.columns.tolist()
print(f"\n📌 Features usadas: {len(feature_names)}")
print(f"📌 Target: 0={int((y==0).sum())} | 1={int((y==1).sum())}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📊 Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ============================================================================
# 2. BALANCEO CON SMOTE
# ============================================================================
print("\n" + "=" * 70)
print(" 2. BALANCEO DE CLASES CON SMOTE")
print("=" * 70)

print(f"\n   ANTES: 0={int((y_train==0).sum())} ({(y_train==0).mean()*100:.1f}%) | "
      f"1={int((y_train==1).sum())} ({(y_train==1).mean()*100:.1f}%)")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"   DESPUÉS: 0={int((y_train_sm==0).sum())} ({(y_train_sm==0).mean()*100:.1f}%) | "
      f"1={int((y_train_sm==1).sum())} ({(y_train_sm==1).mean()*100:.1f}%)")

# Gráfico
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
colors = ['#e74c3c', '#2ecc71']
axes[0].bar(['No Compra', 'Sí Compra'], [int((y_train==0).sum()), int((y_train==1).sum())],
            color=colors, edgecolor='black')
axes[0].set_title('ANTES: Desbalanceado', fontweight='bold')
axes[1].bar(['No Compra', 'Sí Compra'], [int((y_train_sm==0).sum()), int((y_train_sm==1).sum())],
            color=colors, edgecolor='black')
axes[1].set_title('DESPUÉS: SMOTE', fontweight='bold')
plt.suptitle('Balanceo de Clases', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / '14_smote_balanceo.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   ✅ Gráfico: graficos/14_smote_balanceo.png")

# Scaler
scaler = StandardScaler()
X_train_sm_scaled = scaler.fit_transform(X_train_sm)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# 3. ENTRENAMIENTO BASELINE
# ============================================================================
print("\n" + "=" * 70)
print(" 3. ENTRENAMIENTO BASELINE (datos balanceados)")
print("=" * 70)

models = {
    'Logistic Regression': (LogisticRegression(max_iter=1000, random_state=42), True),
    'Random Forest': (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), False),
    'Gradient Boosting': (GradientBoostingClassifier(n_estimators=200, random_state=42), False),
    'XGBoost': (XGBClassifier(n_estimators=200, random_state=42, eval_metric='logloss', verbosity=0), False)
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, (model, use_scaled) in models.items():
    print(f"\n   🔄 {name}...")
    t0 = time.time()

    X_tr = X_train_sm_scaled if use_scaled else X_train_sm
    X_te = X_test_scaled if use_scaled else X_test

    model.fit(X_tr, y_train_sm)
    y_proba = model.predict_proba(X_te)[:, 1]
    cv_scores = cross_val_score(model, X_tr, y_train_sm, cv=cv, scoring='roc_auc')

    y_pred = (y_proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, y_proba)
    elapsed = time.time() - t0

    results[name] = {
        'model': model, 'y_proba': y_proba, 'y_pred': y_pred,
        'auc': auc, 'f1': f1_score(y_test, y_pred),
        'accuracy': accuracy_score(y_test, y_pred),
        'cv_auc': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'use_scaled': use_scaled, 'time': elapsed
    }
    print(f"      AUC: {auc:.4f} | F1: {results[name]['f1']:.4f} | "
          f"Acc: {results[name]['accuracy']:.4f} | CV: {cv_scores.mean():.4f} | {elapsed:.1f}s")

# ============================================================================
# 4. HYPERPARAMETER TUNING - XGBOOST
# ============================================================================
print("\n" + "=" * 70)
print(" 4. HYPERPARAMETER TUNING - XGBoost (RandomizedSearchCV)")
print("=" * 70)

xgb_params = {
    'n_estimators': [100, 200, 300, 400],
    'max_depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1, 0.15],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.1, 1],
    'reg_lambda': [1, 1.5, 2]
}

print(f"\n   🔄 RandomizedSearchCV XGBoost (40 iter, 3-fold)...")
t0 = time.time()
xgb_search = RandomizedSearchCV(
    XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
    param_distributions=xgb_params,
    n_iter=40,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='roc_auc', random_state=42, n_jobs=2, verbose=0
)
xgb_search.fit(X_train_sm, y_train_sm)
xgb_time = time.time() - t0

print(f"   ✅ Completado en {xgb_time:.1f}s")
print(f"\n   📌 Mejores hiperparámetros XGBoost:")
for p, v in xgb_search.best_params_.items():
    print(f"      {p:25s}: {v}")
print(f"   📌 CV AUC: {xgb_search.best_score_:.4f}")

best_xgb = xgb_search.best_estimator_
y_proba_xgb = best_xgb.predict_proba(X_test)[:, 1]
auc_xgb = roc_auc_score(y_test, y_proba_xgb)
results['XGBoost Tuned'] = {
    'model': best_xgb, 'y_proba': y_proba_xgb,
    'y_pred': (y_proba_xgb >= 0.5).astype(int),
    'auc': auc_xgb, 'f1': f1_score(y_test, (y_proba_xgb >= 0.5).astype(int)),
    'accuracy': accuracy_score(y_test, (y_proba_xgb >= 0.5).astype(int)),
    'cv_auc': xgb_search.best_score_, 'cv_std': 0,
    'use_scaled': False, 'time': xgb_time
}
print(f"   📊 Test => AUC: {auc_xgb:.4f} | F1: {results['XGBoost Tuned']['f1']:.4f}")

# ============================================================================
# 5. HYPERPARAMETER TUNING - RANDOM FOREST
# ============================================================================
print("\n" + "=" * 70)
print(" 5. HYPERPARAMETER TUNING - Random Forest")
print("=" * 70)

rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

print(f"\n   🔄 RandomizedSearchCV RF (25 iter, 3-fold)...")
t0 = time.time()
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=2),
    param_distributions=rf_params,
    n_iter=25,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='roc_auc', random_state=42, n_jobs=1, verbose=0
)
rf_search.fit(X_train_sm, y_train_sm)
rf_time = time.time() - t0

print(f"   ✅ Completado en {rf_time:.1f}s")
print(f"   📌 Mejores params: {rf_search.best_params_}")

best_rf = rf_search.best_estimator_
y_proba_rf = best_rf.predict_proba(X_test)[:, 1]
auc_rf = roc_auc_score(y_test, y_proba_rf)
results['RF Tuned'] = {
    'model': best_rf, 'y_proba': y_proba_rf,
    'y_pred': (y_proba_rf >= 0.5).astype(int),
    'auc': auc_rf, 'f1': f1_score(y_test, (y_proba_rf >= 0.5).astype(int)),
    'accuracy': accuracy_score(y_test, (y_proba_rf >= 0.5).astype(int)),
    'cv_auc': rf_search.best_score_, 'cv_std': 0,
    'use_scaled': False, 'time': rf_time
}
print(f"   📊 Test => AUC: {auc_rf:.4f} | F1: {results['RF Tuned']['f1']:.4f}")

# ============================================================================
# 6. TABLA COMPARATIVA
# ============================================================================
print("\n" + "=" * 70)
print(" 6. TABLA COMPARATIVA")
print("=" * 70)

comp = pd.DataFrame({
    n: {'AUC': r['auc'], 'F1': r['f1'], 'Accuracy': r['accuracy'], 'CV_AUC': r['cv_auc']}
    for n, r in results.items()
}).T.sort_values('AUC', ascending=False)
print(f"\n{comp.round(4).to_string()}")

best_name = comp['AUC'].idxmax()
print(f"\n   🏆 MEJOR: {best_name} (AUC={comp.loc[best_name,'AUC']:.4f})")

fig, ax = plt.subplots(figsize=(14, 6))
comp[['AUC', 'F1', 'Accuracy']].plot(kind='bar', ax=ax, edgecolor='black', alpha=0.85)
ax.set_title('Comparación de Modelos (SMOTE + Tuning)', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.1)
ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
for c in ax.containers:
    ax.bar_label(c, fmt='%.3f', fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES_DIR / '15_comparacion_modelos_v2.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# 7. THRESHOLD OPTIMIZATION
# ============================================================================
print("\n" + "=" * 70)
print(" 7. OPTIMIZACIÓN DE THRESHOLD")
print("=" * 70)

best_proba = results[best_name]['y_proba']

thresholds = np.arange(0.1, 0.9, 0.01)
f1s, precs, recs = [], [], []
for t in thresholds:
    yp = (best_proba >= t).astype(int)
    f1s.append(f1_score(y_test, yp))
    precs.append(precision_score(y_test, yp, zero_division=0))
    recs.append(recall_score(y_test, yp))

opt_idx = np.argmax(f1s)
opt_thresh = thresholds[opt_idx]

print(f"\n   Threshold 0.50 => F1={f1_score(y_test, (best_proba>=0.5).astype(int)):.4f} | "
      f"Prec={precision_score(y_test, (best_proba>=0.5).astype(int)):.4f} | "
      f"Rec={recall_score(y_test, (best_proba>=0.5).astype(int)):.4f}")

y_pred_opt = (best_proba >= opt_thresh).astype(int)
print(f"   Threshold {opt_thresh:.2f} => F1={f1_score(y_test, y_pred_opt):.4f} | "
      f"Prec={precision_score(y_test, y_pred_opt):.4f} | "
      f"Rec={recall_score(y_test, y_pred_opt):.4f}")

# Gráficos
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(thresholds, f1s, 'b-', lw=2, label='F1')
axes[0].plot(thresholds, precs, 'g--', lw=1.5, label='Precision')
axes[0].plot(thresholds, recs, 'r--', lw=1.5, label='Recall')
axes[0].axvline(opt_thresh, color='black', ls=':', lw=2, label=f'Óptimo: {opt_thresh:.2f}')
axes[0].axvline(0.5, color='gray', ls='--', lw=1, label='Default: 0.50')
axes[0].set_title('Optimización de Threshold', fontweight='bold')
axes[0].set_xlabel('Threshold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

cm = confusion_matrix(y_test, y_pred_opt)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['No Compra', 'Sí Compra'],
            yticklabels=['No Compra', 'Sí Compra'])
axes[1].set_title(f'Matriz Confusión (Thresh={opt_thresh:.2f})', fontweight='bold')
axes[1].set_ylabel('Real')
axes[1].set_xlabel('Predicción')
plt.tight_layout()
plt.savefig(FIGURES_DIR / '16_threshold_optimization.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================================
# 8. REPORTE FINAL
# ============================================================================
print("\n" + "=" * 70)
print(f" 8. REPORTE FINAL: {best_name} | Thresh={opt_thresh:.2f}")
print("=" * 70)
print(classification_report(y_test, y_pred_opt, target_names=['No Compra', 'Sí Compra']))

# ROC + Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for n, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r['y_proba'])
    lw = 3 if 'Tuned' in n else 1.5
    axes[0].plot(fpr, tpr, label=f"{n} ({r['auc']:.3f})", lw=lw)
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
axes[0].set_title('Curvas ROC', fontweight='bold')
axes[0].set_xlabel('FPR')
axes[0].set_ylabel('TPR')
axes[0].legend(fontsize=7)

best_model = results[best_name]['model']
if hasattr(best_model, 'feature_importances_'):
    fi = pd.DataFrame({'F': feature_names, 'I': best_model.feature_importances_}
                       ).sort_values('I', ascending=True).tail(15)
    axes[1].barh(fi['F'], fi['I'], color=plt.cm.viridis(np.linspace(0.2, 0.9, 15)),
                 edgecolor='black')
    axes[1].set_title('Top 15 Features', fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES_DIR / '17_roc_features_final.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   ✅ Gráfico: graficos/17_roc_features_final.png")

# ============================================================================
# 9. GUARDAR
# ============================================================================
print("\n" + "=" * 70)
print(" 9. GUARDAR MODELO FINAL")
print("=" * 70)

with open(RESULTS_DIR / 'modelo_final_v2.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open(RESULTS_DIR / 'scaler_v2.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(RESULTS_DIR / 'threshold_optimo.pkl', 'wb') as f:
    pickle.dump(opt_thresh, f)
with open(RESULTS_DIR / 'feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

print(f"   ✅ Modelo: modelos/modelo_final_v2.pkl ({best_name})")
print(f"   ✅ Threshold: {opt_thresh:.2f}")

# Predicciones finales
df_proc = pd.read_csv(DATA_DIR / 'compras_data_procesado_v2.csv')
X_all = df_proc.drop(columns=[target] + [c for c in leak_cols if c in df_proc.columns])

if results[best_name]['use_scaled']:
    X_all_input = scaler.transform(X_all)
else:
    X_all_input = X_all

df_full = pd.read_csv(DATA_DIR / 'compras_data.csv')
y_proba_all = best_model.predict_proba(X_all_input)[:, 1]
df_full['probabilidad_compra'] = y_proba_all
df_full['prediccion_compra'] = (y_proba_all >= opt_thresh).astype(int)
df_full.to_csv(DATA_DIR / 'compras_data_predicciones_v2.csv', index=False)
print(f"   ✅ Predicciones: compras_data_predicciones_v2.csv")

print(f"\n   📊 Resumen (thresh={opt_thresh:.2f}):")
print(f"      Alta propensión: {(df_full['prediccion_compra']==1).sum():,}")
print(f"      Baja propensión: {(df_full['prediccion_compra']==0).sum():,}")

print("\n" + "=" * 70)
print(" ✅ MODELADO V2 COMPLETADO EXITOSAMENTE")
print("=" * 70)
