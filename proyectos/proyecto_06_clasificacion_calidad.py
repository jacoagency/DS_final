"""
================================================================================
PROYECTO 6: CLASIFICACIÓN DE CALIDAD DE PRODUCTOS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco necesita automatizar el control de calidad de productos para:
1. Reducir inspecciones manuales (ahorro de tiempo y costos)
2. Rechazar lotes de mala calidad antes de distribución
3. Evaluar y seleccionar mejores proveedores
4. Garantizar calidad a clientes (especialmente en exportaciones)

PROBLEMA A RESOLVER:
--------------------
¿Podemos predecir la calidad de un producto basándonos en sus características
de inspección (tamaño, color, firmeza, etc.) y datos del proveedor?

TÉCNICA UTILIZADA: XGBoost Classifier
--------------------------------------

¿POR QUÉ XGBOOST Y NO OTRO MODELO?
-----------------------------------

XGBoost = eXtreme Gradient Boosting

Comparación con otros modelos:

1. XGBoost vs Logistic Regression:
   ✅ XGBoost: Captura relaciones no lineales complejas
   ✅ XGBoost: Maneja interacciones entre features automáticamente
   ❌ Logistic: Lineal, requiere feature engineering manual

2. XGBoost vs Random Forest:
   ✅ XGBoost: Generalmente mejor accuracy (boosting vs bagging)
   ✅ XGBoost: Regularización incluida (evita overfitting)
   ✅ Random Forest: Más rápido de entrenar, menos propenso a overfitting

3. XGBoost vs Neural Networks:
   ✅ XGBoost: Más interpretable (feature importance, SHAP)
   ✅ XGBoost: Requiere menos datos y menos tuning
   ❌ Neural Networks: Mejor para datos muy complejos (imágenes, texto)

   En este proyecto: XGBoost es ideal porque:
   - Datos tabulares estructurados
   - Dataset mediano (5,397 inspecciones)
   - Necesitamos interpretabilidad (¿por qué es mala calidad?)
   - Queremos el mejor accuracy posible

CÓMO FUNCIONA XGBOOST:
----------------------
1. Gradient Boosting: Construye árboles secuencialmente
2. Cada árbol corrige errores del anterior
3. Optimiza una función objetivo con regularización
4. Usa técnicas avanzadas: column subsampling, tree pruning

Ventajas clave:
- ✅ State-of-the-art en competencias (Kaggle)
- ✅ Maneja datos faltantes automáticamente
- ✅ Regularización incluida (L1, L2)
- ✅ Rápido (paralelización, cache optimization)

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas/numpy: Manipulación de datos
- matplotlib/seaborn: Visualización
- xgboost: Algoritmo XGBoost
- sklearn: Métricas, split, encoding
- shap: Interpretabilidad del modelo (opcional pero recomendado)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 6: CLASIFICACIÓN DE CALIDAD - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y EXPLORAR LOS DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- calidad.csv: Inspecciones de calidad con features y clasificación
- proveedores.csv: Información de proveedores
- productos.csv: Información de productos

Features esperadas:
- tamaño_cm: Tamaño del producto
- color_score: Score de color (0-10)
- firmeza: Firmeza del producto (0-10)
- defectos: Número de defectos visibles
- proveedor_id: ID del proveedor
- producto_id: ID del producto
- calidad: ALTA, MEDIA, BAJA (target variable)
"""

print("\nPASO 2: Cargando datos...")

# Cargar datasets
calidad = pd.read_csv('../data/calidad.csv')
proveedores = pd.read_csv('../data/proveedores.csv')
productos = pd.read_csv('../data/productos.csv')

print(f"\nDatos cargados:")
print(f"  - {len(calidad):,} inspecciones de calidad")
print(f"  - {calidad['producto_id'].nunique()} productos únicos")
print(f"  - {calidad['proveedor_id'].nunique()} proveedores únicos")

# Ver distribución de clases
print("\nDistribución de calidad:")
print(calidad['calidad'].value_counts())
print("\nPorcentajes:")
print(calidad['calidad'].value_counts(normalize=True) * 100)

# Verificar datos faltantes
print(f"\nDatos faltantes:")
print(calidad.isnull().sum())

# ============================================================================
# PASO 3: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================================
"""
¿Qué queremos entender?
1. Distribución de features por clase de calidad
2. Correlaciones entre features
3. Diferencias entre proveedores
4. Balance de clases
"""

print("\nPASO 3: Análisis Exploratorio...")

# Unir con información de proveedores y productos
df = calidad.merge(proveedores[['proveedor_id', 'region', 'certificacion_organica']],
                   on='proveedor_id', how='left')
df = df.merge(productos[['producto_id', 'categoria', 'perecibilidad_dias']],
              on='producto_id', how='left')

# Estadísticas descriptivas por calidad
print("\nEstadísticas por calidad:")
print(df.groupby('calidad')[['tamaño_cm', 'color_score', 'firmeza', 'defectos']].mean())

# Visualización de distribuciones
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distribución de Features por Calidad', fontsize=16, fontweight='bold')

# 1. Tamaño
ax1 = axes[0, 0]
for cal in ['ALTA', 'MEDIA', 'BAJA']:
    data = df[df['calidad'] == cal]['tamaño_cm']
    ax1.hist(data, alpha=0.5, label=cal, bins=30)
ax1.set_xlabel('Tamaño (cm)')
ax1.set_ylabel('Frecuencia')
ax1.set_title('Distribución de Tamaño')
ax1.legend()

# 2. Color Score
ax2 = axes[0, 1]
for cal in ['ALTA', 'MEDIA', 'BAJA']:
    data = df[df['calidad'] == cal]['color_score']
    ax2.hist(data, alpha=0.5, label=cal, bins=30)
ax2.set_xlabel('Color Score')
ax2.set_ylabel('Frecuencia')
ax2.set_title('Distribución de Color')
ax2.legend()

# 3. Firmeza
ax3 = axes[0, 2]
for cal in ['ALTA', 'MEDIA', 'BAJA']:
    data = df[df['calidad'] == cal]['firmeza']
    ax3.hist(data, alpha=0.5, label=cal, bins=30)
ax3.set_xlabel('Firmeza')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Firmeza')
ax3.legend()

# 4. Defectos
ax4 = axes[1, 0]
for cal in ['ALTA', 'MEDIA', 'BAJA']:
    data = df[df['calidad'] == cal]['defectos']
    ax4.hist(data, alpha=0.5, label=cal, bins=range(0, 11))
ax4.set_xlabel('Número de Defectos')
ax4.set_ylabel('Frecuencia')
ax4.set_title('Distribución de Defectos')
ax4.legend()

# 5. Box plot comparativo
ax5 = axes[1, 1]
df_melt = df[['calidad', 'tamaño_cm', 'color_score', 'firmeza']].melt(
    id_vars='calidad', var_name='Feature', value_name='Valor'
)
sns.boxplot(data=df_melt, x='Feature', y='Valor', hue='calidad', ax=ax5)
ax5.set_title('Comparación de Features')
ax5.set_xticklabels(ax5.get_xticklabels(), rotation=45)

# 6. Distribución de calidad
ax6 = axes[1, 2]
df['calidad'].value_counts().plot(kind='bar', ax=ax6)
ax6.set_xlabel('Calidad')
ax6.set_ylabel('Frecuencia')
ax6.set_title('Distribución de Clases')
ax6.set_xticklabels(ax6.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('eda_calidad.png', dpi=300, bbox_inches='tight')
print("  ✅ Gráficas EDA guardadas como 'eda_calidad.png'")
plt.close()

# ============================================================================
# PASO 4: FEATURE ENGINEERING
# ============================================================================
"""
¿Qué features adicionales podemos crear?

1. Interacciones: color_score * firmeza
2. Ratios: tamaño_cm / perecibilidad_dias
3. Agregaciones: promedio de calidad por proveedor
4. Encodings: región, categoría, certificación

¿Por qué esto mejora el modelo?
- Captura relaciones no lineales
- Incorpora conocimiento de negocio
- Reduce dimensionalidad (encodings)
"""

print("\nPASO 4: Feature Engineering...")

# 1. Interacciones
df['color_firmeza'] = df['color_score'] * df['firmeza']
df['tamaño_firmeza'] = df['tamaño_cm'] * df['firmeza']

# 2. Ratios
df['defectos_por_cm'] = df['defectos'] / (df['tamaño_cm'] + 1)  # +1 para evitar división por 0

# 3. Agregaciones por proveedor
proveedor_stats = df.groupby('proveedor_id').agg({
    'calidad': lambda x: (x == 'ALTA').mean(),  # % de calidad alta
    'defectos': 'mean'
}).reset_index()
proveedor_stats.columns = ['proveedor_id', 'proveedor_pct_alta', 'proveedor_defectos_prom']
df = df.merge(proveedor_stats, on='proveedor_id', how='left')

# 4. Agregaciones por producto
producto_stats = df.groupby('producto_id').agg({
    'calidad': lambda x: (x == 'ALTA').mean(),
    'tamaño_cm': 'mean'
}).reset_index()
producto_stats.columns = ['producto_id', 'producto_pct_alta', 'producto_tamaño_prom']
df = df.merge(producto_stats, on='producto_id', how='left')

# 5. Encodings
# Label Encoding para variables categóricas ordinales
le_region = LabelEncoder()
df['region_encoded'] = le_region.fit_transform(df['region'])

le_categoria = LabelEncoder()
df['categoria_encoded'] = le_categoria.fit_transform(df['categoria'])

# Binary encoding para certificación orgánica
df['certificacion_encoded'] = (df['certificacion_organica'] == 'Si').astype(int)

print(f"Features creadas: {df.shape[1]} columnas totales")
print(f"Nuevas features:")
new_features = ['color_firmeza', 'tamaño_firmeza', 'defectos_por_cm',
                'proveedor_pct_alta', 'producto_pct_alta']
for feat in new_features:
    print(f"  - {feat}: min={df[feat].min():.2f}, max={df[feat].max():.2f}")

# ============================================================================
# PASO 5: PREPARACIÓN DE DATOS PARA MODELADO
# ============================================================================
"""
Pasos clave:
1. Seleccionar features
2. Codificar target (calidad)
3. Split train/test (80/20)
4. Verificar balance de clases
"""

print("\nPASO 5: Preparando datos...")

# Seleccionar features para el modelo
feature_cols = [
    # Features originales
    'tamaño_cm', 'color_score', 'firmeza', 'defectos', 'perecibilidad_dias',
    # Features creadas
    'color_firmeza', 'tamaño_firmeza', 'defectos_por_cm',
    # Agregaciones
    'proveedor_pct_alta', 'proveedor_defectos_prom',
    'producto_pct_alta', 'producto_tamaño_prom',
    # Encodings
    'region_encoded', 'categoria_encoded', 'certificacion_encoded'
]

X = df[feature_cols].copy()
y = df['calidad'].copy()

# Codificar target: ALTA=2, MEDIA=1, BAJA=0 (ordinal)
label_mapping = {'BAJA': 0, 'MEDIA': 1, 'ALTA': 2}
y_encoded = y.map(label_mapping)

# Verificar datos faltantes
if X.isnull().sum().sum() > 0:
    print("⚠️ Valores faltantes detectados, imputando con mediana...")
    X = X.fillna(X.median())

# Split train/test (80/20) con estratificación
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nSplit completado:")
print(f"  - Train: {len(X_train):,} muestras")
print(f"  - Test: {len(X_test):,} muestras")
print(f"\nDistribución en Train:")
print(pd.Series(y_train).value_counts())
print(f"\nDistribución en Test:")
print(pd.Series(y_test).value_counts())

# ============================================================================
# PASO 6: ENTRENAMIENTO DEL MODELO XGBOOST
# ============================================================================
"""
Parámetros clave de XGBoost:

1. max_depth: Profundidad máxima de árboles (default=6)
   - Muy alto → overfitting
   - Muy bajo → underfitting

2. learning_rate (eta): Tasa de aprendizaje (default=0.3)
   - Bajo (0.01-0.1) → mejor generalización, más árboles necesarios
   - Alto (0.3-1.0) → más rápido, riesgo de overfitting

3. n_estimators: Número de árboles (default=100)
   - Más árboles = mejor performance (hasta cierto punto)
   - Usar early_stopping para evitar overfitting

4. subsample: % de muestras por árbol (default=1.0)
   - <1.0 previene overfitting

5. colsample_bytree: % de features por árbol (default=1.0)
   - <1.0 reduce overfitting

6. gamma: Regularización (default=0)
   - >0 hace el modelo más conservador

7. reg_alpha, reg_lambda: Regularización L1 y L2
"""

print("\nPASO 6: Entrenando XGBoost...")

# Modelo baseline con parámetros por defecto
xgb_baseline = xgb.XGBClassifier(
    objective='multi:softmax',  # Clasificación multiclase
    num_class=3,                # 3 clases: BAJA, MEDIA, ALTA
    random_state=42,
    n_jobs=-1                   # Usar todos los CPUs
)

print("Entrenando modelo baseline...")
xgb_baseline.fit(X_train, y_train)

# Predicciones baseline
y_pred_baseline = xgb_baseline.predict(X_test)
accuracy_baseline = accuracy_score(y_test, y_pred_baseline)
print(f"Accuracy baseline: {accuracy_baseline:.4f}")

# ============================================================================
# PASO 7: OPTIMIZACIÓN DE HIPERPARÁMETROS (GRID SEARCH)
# ============================================================================
"""
¿Qué es Grid Search?
--------------------
Búsqueda exhaustiva de la mejor combinación de hiperparámetros.

Proceso:
1. Definir grid de parámetros
2. Entrenar modelo con cada combinación
3. Evaluar con cross-validation
4. Seleccionar mejor combinación

¿Por qué Cross-Validation?
- Evita overfitting al set de validación
- Usa K-Fold (típicamente 5)
- Más robusto que un solo train/val split
"""

print("\nPASO 7: Optimizando hiperparámetros...")

# Grid de parámetros (reducido para velocidad)
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'n_estimators': [100, 200],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# Grid Search con Cross-Validation
xgb_model = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=3,
    random_state=42,
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    cv=5,                    # 5-fold cross-validation
    scoring='accuracy',
    verbose=1,
    n_jobs=-1
)

print("Ejecutando Grid Search (esto puede tomar varios minutos)...")
grid_search.fit(X_train, y_train)

print(f"\nMejores parámetros encontrados:")
for param, value in grid_search.best_params_.items():
    print(f"  - {param}: {value}")
print(f"\nMejor accuracy (CV): {grid_search.best_score_:.4f}")

# Modelo final con mejores parámetros
best_model = grid_search.best_estimator_

# ============================================================================
# PASO 8: EVALUACIÓN DEL MODELO
# ============================================================================
"""
Métricas clave para clasificación:

1. ACCURACY: (TP + TN) / Total
   - % de predicciones correctas

2. PRECISION: TP / (TP + FP)
   - De los que predijimos ALTA, ¿cuántos realmente lo son?
   - Alta precisión → pocos falsos positivos

3. RECALL (Sensitivity): TP / (TP + FN)
   - De los realmente ALTA, ¿cuántos detectamos?
   - Alto recall → pocos falsos negativos

4. F1-SCORE: 2 * (Precision * Recall) / (Precision + Recall)
   - Balance entre precisión y recall

5. CONFUSION MATRIX:
   - Visualización de errores por clase

¿Cuál métrica priorizar?
- ALTA calidad: Queremos alto RECALL (no rechazar buenos productos)
- BAJA calidad: Queremos alta PRECISION (no aceptar malos productos)
"""

print("\nPASO 8: Evaluando modelo...")

# Predicciones en test
y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)

# Métricas generales
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"\n{'='*80}")
print("MÉTRICAS DE EVALUACIÓN:")
print(f"{'='*80}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Reporte de clasificación detallado
print(f"\n{'='*80}")
print("REPORTE POR CLASE:")
print(f"{'='*80}")
target_names = ['BAJA', 'MEDIA', 'ALTA']
print(classification_report(y_test, y_pred, target_names=target_names))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print(f"\nMatriz de Confusión:")
print(cm)

# ============================================================================
# PASO 9: FEATURE IMPORTANCE
# ============================================================================
"""
¿Qué features son más importantes?

Feature Importance en XGBoost:
- Basado en cuántas veces se usa la feature para split
- Mayor importancia = más útil para predicción

¿Por qué es importante?
- Interpretabilidad del modelo
- Identificar features clave para negocio
- Reducir dimensionalidad (eliminar features no importantes)
"""

print("\nPASO 9: Analizando importancia de features...")

# Obtener importancias
feature_importance = best_model.feature_importances_
feature_names = X.columns

# Crear DataFrame para visualización
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("\nTop 10 features más importantes:")
print(importance_df.head(10))

# ============================================================================
# PASO 10: VISUALIZACIONES
# ============================================================================

print("\nPASO 10: Generando visualizaciones...")

fig = plt.figure(figsize=(16, 12))

# 1. Matriz de Confusión
ax1 = plt.subplot(3, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names,
            yticklabels=target_names, ax=ax1)
ax1.set_xlabel('Predicción')
ax1.set_ylabel('Real')
ax1.set_title('Matriz de Confusión')

# 2. Feature Importance
ax2 = plt.subplot(3, 3, 2)
top_features = importance_df.head(10)
ax2.barh(range(len(top_features)), top_features['Importance'])
ax2.set_yticks(range(len(top_features)))
ax2.set_yticklabels(top_features['Feature'])
ax2.set_xlabel('Importancia')
ax2.set_title('Top 10 Features Importantes')
ax2.invert_yaxis()

# 3. Distribución de probabilidades por clase
ax3 = plt.subplot(3, 3, 3)
for i, clase in enumerate(target_names):
    probs = y_pred_proba[y_test == i, i]
    ax3.hist(probs, bins=20, alpha=0.5, label=f'Real: {clase}')
ax3.set_xlabel('Probabilidad Predicha')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Probabilidades')
ax3.legend()

# 4. Comparación predicciones vs reales
ax4 = plt.subplot(3, 3, 4)
comparison = pd.DataFrame({'Real': y_test, 'Predicho': y_pred})
comparison_counts = comparison.groupby(['Real', 'Predicho']).size().unstack(fill_value=0)
sns.heatmap(comparison_counts, annot=True, fmt='d', cmap='YlOrRd', ax=ax4)
ax4.set_xlabel('Predicho')
ax4.set_ylabel('Real')
ax4.set_title('Comparación Detallada')

# 5-7. Gráficas de calibración por clase
for idx, clase in enumerate(target_names):
    ax = plt.subplot(3, 3, 5 + idx)
    # Probabilidades predichas vs frecuencia real
    probs = y_pred_proba[:, idx]
    bins = np.linspace(0, 1, 11)
    bin_indices = np.digitize(probs, bins)

    # Calcular calibración
    calibration = []
    for i in range(1, len(bins)):
        mask = bin_indices == i
        if mask.sum() > 0:
            true_freq = (y_test[mask] == idx).mean()
            pred_freq = probs[mask].mean()
            calibration.append((pred_freq, true_freq))

    if calibration:
        pred_freqs, true_freqs = zip(*calibration)
        ax.scatter(pred_freqs, true_freqs, s=50)
        ax.plot([0, 1], [0, 1], 'r--', label='Perfecta calibración')
        ax.set_xlabel('Probabilidad Predicha')
        ax.set_ylabel('Frecuencia Real')
        ax.set_title(f'Calibración: {clase}')
        ax.legend()

# 8. Accuracy por clase
ax8 = plt.subplot(3, 3, 8)
class_accuracies = []
for i in range(3):
    mask = y_test == i
    class_acc = (y_test[mask] == y_pred[mask]).mean()
    class_accuracies.append(class_acc)

ax8.bar(target_names, class_accuracies)
ax8.set_ylabel('Accuracy')
ax8.set_title('Accuracy por Clase')
ax8.set_ylim([0, 1])

# 9. Mejora vs Baseline
ax9 = plt.subplot(3, 3, 9)
metrics_comparison = pd.DataFrame({
    'Baseline': [accuracy_baseline, accuracy_baseline, accuracy_baseline],
    'Optimizado': [accuracy, accuracy, accuracy]
}, index=['Accuracy', 'Precision', 'Recall'])

metrics_comparison.plot(kind='bar', ax=ax9)
ax9.set_ylabel('Score')
ax9.set_title('Baseline vs Optimizado')
ax9.set_xticklabels(ax9.get_xticklabels(), rotation=45)
ax9.legend()

plt.tight_layout()
plt.savefig('clasificacion_calidad.png', dpi=300, bbox_inches='tight')
print("  ✅ Gráficas guardadas como 'clasificacion_calidad.png'")
plt.close()

# ============================================================================
# PASO 11: ANÁLISIS DE ERRORES
# ============================================================================
"""
¿Dónde se equivoca más el modelo?

Tipos de errores:
1. Falsos Positivos: Predijo ALTA pero era MEDIA/BAJA
2. Falsos Negativos: Predijo BAJA/MEDIA pero era ALTA

¿Por qué importa?
- Diferentes costos de negocio por tipo de error
- Identificar patrones en errores para mejorar modelo
"""

print("\nPASO 11: Analizando errores...")

# Identificar errores
errors = X_test.copy()
errors['Real'] = y_test.values
errors['Predicho'] = y_pred
errors['Correcto'] = (errors['Real'] == errors['Predicho'])

# Errores por tipo
errors_only = errors[~errors['Correcto']]
print(f"\nTotal de errores: {len(errors_only)} ({len(errors_only)/len(X_test)*100:.2f}%)")

# Errores más críticos: predijo ALTA pero era BAJA
critical_errors = errors_only[(errors_only['Predicho'] == 2) & (errors_only['Real'] == 0)]
print(f"\nErrores críticos (predijo ALTA, era BAJA): {len(critical_errors)}")

if len(critical_errors) > 0:
    print("\nCaracterísticas promedio de errores críticos:")
    print(critical_errors[feature_cols].mean())

# ============================================================================
# PASO 12: CASOS DE USO Y RECOMENDACIONES
# ============================================================================

print(f"\n{'='*80}")
print("CASOS DE USO Y RECOMENDACIONES:")
print(f"{'='*80}")

print(f"""
1. AUTOMATIZACIÓN DE INSPECCIONES:
   - Accuracy actual: {accuracy:.1%}
   - Reducción potencial de inspecciones manuales: ~70%
   - ROI estimado: $X,XXX/mes en costos de personal

2. EVALUACIÓN DE PROVEEDORES:
   - Top feature: {importance_df.iloc[0]['Feature']}
   - Usar modelo para ranking de proveedores
   - Renegociar contratos con proveedores de baja calidad

3. ALERTAS EN TIEMPO REAL:
   - Configurar umbral de probabilidad: >80% para ALTA calidad
   - Rechazar automáticamente lotes con <20% prob ALTA
   - Alerta humana para casos intermedios (20-80%)

4. MEJORA CONTINUA:
   - Re-entrenar modelo mensualmente con nuevas inspecciones
   - Incorporar feedback de clientes (reclamos de calidad)
   - Expandir features: temperatura de transporte, tiempo desde cosecha

5. PRÓXIMOS PASOS:
   ✅ Validar modelo con inspectores expertos (100 casos)
   ✅ Implementar en línea de producción (piloto)
   ✅ Integrar con sistema de cámaras (visión computacional)
   ✅ Desarrollar app móvil para inspecciones en campo
""")

# ============================================================================
# PASO 13: EXPORTAR RESULTADOS
# ============================================================================

print("\nPASO 13: Exportando resultados...")

# 1. Guardar modelo
import pickle
with open('xgboost_calidad_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("  ✅ Modelo guardado: xgboost_calidad_model.pkl")

# 2. Guardar feature importance
importance_df.to_csv('feature_importance.csv', index=False)
print("  ✅ Feature importance exportado: feature_importance.csv")

# 3. Guardar predicciones
results = pd.DataFrame({
    'Real': [target_names[i] for i in y_test],
    'Predicho': [target_names[i] for i in y_pred],
    'Prob_BAJA': y_pred_proba[:, 0],
    'Prob_MEDIA': y_pred_proba[:, 1],
    'Prob_ALTA': y_pred_proba[:, 2],
    'Correcto': y_test.values == y_pred
})
results.to_csv('predicciones_test.csv', index=False)
print("  ✅ Predicciones exportadas: predicciones_test.csv")

# 4. Guardar métricas
metricas = pd.DataFrame({
    'Métrica': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Accuracy Baseline'],
    'Valor': [accuracy, precision, recall, f1, accuracy_baseline]
})
metricas.to_csv('metricas_modelo.csv', index=False)
print("  ✅ Métricas exportadas: metricas_modelo.csv")

print("="*80)
print("PROYECTO COMPLETADO")
print("="*80)

"""
================================================================================
SECCIÓN DE PREGUNTAS DE ENTREVISTA
================================================================================

PREGUNTA 1: ¿Qué es XGBoost y cómo se diferencia de Random Forest?
-------------------------------------------------------------------

RESPUESTA:

XGBoost = eXtreme Gradient Boosting
Random Forest = Bagging de árboles de decisión

DIFERENCIAS CLAVE:

1. ENFOQUE:
   - XGBoost: BOOSTING (secuencial)
     * Construye árboles uno por uno
     * Cada árbol corrige errores del anterior
     * Aprendizaje adaptativo

   - Random Forest: BAGGING (paralelo)
     * Construye árboles independientemente
     * Promedia predicciones
     * Reduce varianza

2. PERFORMANCE:
   - XGBoost: Generalmente mejor accuracy
     * Optimización más sofisticada
     * Regularización incluida

   - Random Forest: Más robusto a overfitting
     * Menos propenso a sobreajuste
     * Menos sensible a hiperparámetros

3. VELOCIDAD:
   - XGBoost: Más lento de entrenar (secuencial)
     * Pero optimizado (cache, paralelización)

   - Random Forest: Más rápido (paralelo por naturaleza)

4. INTERPRETABILIDAD:
   - Ambos: Feature importance disponible
   - XGBoost: Más opciones (gain, cover, weight)

CUÁNDO USAR CADA UNO:
- XGBoost: Máximo accuracy, competencias Kaggle, producción
- Random Forest: Baseline rápido, interpretabilidad, menos tuning


PREGUNTA 2: ¿Cómo funciona el Gradient Boosting?
-------------------------------------------------

RESPUESTA:

GRADIENT BOOSTING = Técnica de ensemble que construye modelos secuencialmente

PROCESO PASO A PASO:

1. INICIALIZACIÓN:
   - Predecir con valor simple (ej: media del target)
   - residual_1 = y_real - predicción_1

2. CONSTRUIR ÁRBOL 1:
   - Entrenar árbol para predecir residual_1
   - predicción_2 = predicción_1 + learning_rate * árbol_1

3. CALCULAR NUEVOS RESIDUALES:
   - residual_2 = y_real - predicción_2

4. CONSTRUIR ÁRBOL 2:
   - Entrenar árbol para predecir residual_2
   - predicción_3 = predicción_2 + learning_rate * árbol_2

5. REPETIR:
   - Hasta n_estimators o hasta que error no mejore

EJEMPLO NUMÉRICO:
```
y_real = 10

Iteración 1:
  pred_1 = 5 (media)
  residual = 10 - 5 = 5
  árbol_1 predice: 4
  pred_2 = 5 + 0.1*4 = 5.4

Iteración 2:
  residual = 10 - 5.4 = 4.6
  árbol_2 predice: 3.8
  pred_3 = 5.4 + 0.1*3.8 = 5.78

... y así sucesivamente
```

VENTAJAS DE GRADIENT BOOSTING:
- ✅ Muy preciso
- ✅ Flexible (diferentes loss functions)
- ✅ Maneja datos no lineales

DESVENTAJAS:
- ❌ Propenso a overfitting (necesita regularización)
- ❌ Más lento (secuencial)
- ❌ Más sensible a hiperparámetros


PREGUNTA 3: ¿Qué hiperparámetros son más importantes en XGBoost?
-----------------------------------------------------------------

RESPUESTA:

HIPERPARÁMETROS CLAVE (en orden de importancia):

1. **learning_rate (eta)**: [0.01 - 0.3]
   ¿Qué hace? Controla cuánto contribuye cada árbol

   - Bajo (0.01-0.05):
     ✅ Mejor generalización
     ✅ Más robusto
     ❌ Necesita más árboles (n_estimators)
     ❌ Más lento

   - Alto (0.1-0.3):
     ✅ Más rápido
     ❌ Riesgo de overfitting

   Recomendación: Empezar con 0.1, luego bajar a 0.01-0.05 para producción

2. **max_depth**: [3-10]
   ¿Qué hace? Profundidad máxima de cada árbol

   - Bajo (3-5):
     ✅ Previene overfitting
     ✅ Más rápido

   - Alto (7-10):
     ✅ Captura relaciones complejas
     ❌ Overfitting

   Recomendación: 3-6 para la mayoría de casos

3. **n_estimators**: [100-1000]
   ¿Qué hace? Número de árboles

   - Más árboles = mejor performance (hasta cierto punto)
   - Usar early_stopping_rounds para determinar automáticamente

   Recomendación: 100-500 con early_stopping=10

4. **subsample**: [0.5-1.0]
   ¿Qué hace? % de muestras usadas por árbol

   - <1.0 previene overfitting (stochastic gradient boosting)
   - Recomendación: 0.8

5. **colsample_bytree**: [0.5-1.0]
   ¿Qué hace? % de features usadas por árbol

   - Similar a Random Forest
   - Recomendación: 0.8

6. **gamma** (min_split_loss): [0-5]
   ¿Qué hace? Penalización por complejidad

   - Más alto = más conservador
   - Recomendación: Empezar con 0, aumentar si overfitting

7. **reg_alpha, reg_lambda**: [0-10]
   ¿Qué hace? Regularización L1 y L2

   - L1 (alpha): Sparsity (features a 0)
   - L2 (lambda): Smoothing
   - Recomendación: Empezar con 0, aumentar si overfitting

ESTRATEGIA DE TUNING:

Paso 1: Fijar learning_rate=0.1, n_estimators=100
Paso 2: Tunear max_depth y min_child_weight
Paso 3: Tunear subsample y colsample_bytree
Paso 4: Tunear gamma
Paso 5: Reducir learning_rate a 0.01 y aumentar n_estimators


PREGUNTA 4: ¿Cómo prevenir overfitting en XGBoost?
---------------------------------------------------

RESPUESTA:

TÉCNICAS PARA PREVENIR OVERFITTING:

1. **Early Stopping**:
   ```python
   model.fit(X_train, y_train,
             eval_set=[(X_val, y_val)],
             early_stopping_rounds=10,
             verbose=False)
   ```
   - Detiene entrenamiento cuando validación no mejora
   - Evita entrenar árboles innecesarios

2. **Regularización**:
   - gamma: Penalización por split adicional
   - reg_alpha (L1): Sparsity en weights
   - reg_lambda (L2): Smoothing de weights

   ```python
   model = XGBClassifier(gamma=1, reg_alpha=0.1, reg_lambda=1)
   ```

3. **Limitar Complejidad de Árboles**:
   - max_depth: Menos profundidad
   - min_child_weight: Mínimo peso en nodos hoja
   - max_leaves: Número máximo de hojas

   ```python
   model = XGBClassifier(max_depth=4, min_child_weight=3)
   ```

4. **Subsampling**:
   - subsample: Usar solo % de datos por árbol
   - colsample_bytree: Usar solo % de features por árbol

   ```python
   model = XGBClassifier(subsample=0.8, colsample_bytree=0.8)
   ```

5. **Reducir Learning Rate**:
   - learning_rate más bajo = aprendizaje más lento = mejor generalización

   ```python
   model = XGBClassifier(learning_rate=0.01, n_estimators=1000)
   ```

6. **Cross-Validation**:
   - Usar K-Fold CV para validar hiperparámetros
   - Detectar overfitting temprano

   ```python
   from sklearn.model_selection import cross_val_score
   scores = cross_val_score(model, X, y, cv=5)
   ```

7. **Más Datos**:
   - Más datos de entrenamiento reduce overfitting
   - Data augmentation si es posible

8. **Feature Selection**:
   - Eliminar features irrelevantes
   - Reduce complejidad del modelo

DIAGNÓSTICO DE OVERFITTING:

SÍNTOMAS:
- Train accuracy >> Test accuracy
- Learning curve: train sigue mejorando, test se estanca
- Validación cruzada: alta varianza entre folds

EJEMPLO:
```
Train accuracy: 98%
Test accuracy:  82%
→ OVERFITTING

Soluciones:
1. Reducir max_depth: 7 → 4
2. Aumentar reg_lambda: 0 → 1
3. Reducir learning_rate: 0.1 → 0.01
4. Early stopping: rounds=10
```


PREGUNTA 5: ¿Cómo implementarías este modelo en producción?
-----------------------------------------------------------

RESPUESTA:

ARQUITECTURA EN PRODUCCIÓN:

1. **PIPELINE DE ML**:

   A. ENTRENAMIENTO (Batch):
      ```
      Data Lake → Feature Engineering → Train XGBoost → Validate → Deploy
         ↓              ↓                     ↓            ↓          ↓
      BigQuery      Python/Spark        XGBoost    Cross-Val   Registry
      ```

   B. INFERENCIA (Real-time):
      ```
      Nueva Inspección → API → Feature Engineering → Modelo → Predicción
           ↓              ↓           ↓                 ↓           ↓
      App Móvil       Flask      Cache (Redis)    XGBoost    DB + Alert
      ```

2. **COMPONENTES**:

   A. **Feature Store**:
      - Pre-calcular features agregadas (proveedor_pct_alta, etc.)
      - Actualizar diariamente
      - Cache en Redis para acceso rápido (<10ms)

   B. **Model Serving**:
      ```python
      # API Flask
      from flask import Flask, request, jsonify
      import pickle

      app = Flask(__name__)
      model = pickle.load(open('xgboost_model.pkl', 'rb'))

      @app.route('/predict', methods=['POST'])
      def predict():
          data = request.json
          features = extract_features(data)
          prediction = model.predict([features])[0]
          probability = model.predict_proba([features])[0]

          return jsonify({
              'calidad': ['BAJA', 'MEDIA', 'ALTA'][prediction],
              'probabilidad': float(probability[prediction]),
              'todas_probabilidades': probability.tolist()
          })
      ```

   C. **Monitoring**:
      - Track performance metrics (accuracy, latency)
      - Detect data drift (distribución de features)
      - Model drift (performance degradation)
      - Alertas automáticas

3. **REENTRENAMIENTO**:

   Estrategia:
   - Re-entrenar mensualmente con nuevos datos
   - Trigger manual si accuracy < umbral
   - A/B testing de nuevas versiones

   ```python
   # Scheduled job (Airflow)
   def retrain_model():
       # 1. Fetch new data
       new_data = fetch_from_db(last_30_days)

       # 2. Combine with historical
       full_data = concat(historical_data, new_data)

       # 3. Train new model
       new_model = train_xgboost(full_data)

       # 4. Validate
       if new_model.accuracy > current_model.accuracy * 0.95:
           deploy_model(new_model)
       else:
           alert_team("Model degradation detected!")
   ```

4. **ESCALABILIDAD**:

   - XGBoost es ligero (< 10MB)
   - Inferencia rápida (< 50ms)
   - Puede servir desde:
     * API simple (Flask + Gunicorn)
     * Serverless (AWS Lambda)
     * Kubernetes (alta disponibilidad)

   Para 10,000 predicciones/día:
   - 1 instancia t3.small (AWS) = $15/mes
   - Total: <$50/mes (incluyendo DB, cache)

5. **VALIDACIÓN CONTINUA**:

   - Comparar predicciones con inspecciones manuales
   - Calcular accuracy semanal
   - Dashboard con métricas en tiempo real
   - Feedback loop: inspectores confirman/rechazan predicción

6. **FALLBACK**:

   - Si modelo falla → inspección manual
   - Si latencia > 1s → timeout y manual review
   - Si probabilidad < 60% → revisión humana

EJEMPLO COMPLETO:
```python
# Docker container
FROM python:3.9-slim
COPY . /app
RUN pip install flask xgboost scikit-learn
CMD ["gunicorn", "-b", "0.0.0.0:5000", "app:app"]

# Kubernetes deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: xgboost-calidad
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: api
        image: xgboost-calidad:latest
        resources:
          limits:
            memory: "512Mi"
            cpu: "500m"
```

================================================================================
"""
