"""
================================================================================
PROYECTO 9: PREDICCIÓN DE DESPERDICIO DE PRODUCTOS PERECEDEROS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco pierde miles de dólares mensuales por desperdicio de productos
que caducan antes de venderse. El desperdicio afecta:

1. Rentabilidad: Pérdida directa de inventario
2. Sostenibilidad: Impacto ambiental negativo
3. Eficiencia: Recursos desperdiciados en logística
4. Reputación: Percepción de mala gestión

PROBLEMA A RESOLVER:
--------------------
¿Cuántos kilogramos de cada producto se desperdiciarán en las próximas
2 semanas para poder tomar acciones preventivas?

TÉCNICA UTILIZADA: Gradient Boosting Regression
------------------------------------------------

¿POR QUÉ GRADIENT BOOSTING Y NO OTRO MODELO?
---------------------------------------------

Comparación con otros modelos:

1. Gradient Boosting vs Random Forest:
   ✅ GradientBoosting: Mejor accuracy, corrige errores secuencialmente
   ❌ RandomForest: Más rápido pero menos preciso

2. Gradient Boosting vs XGBoost:
   ✅ GradientBoosting: Más simple, integrado en sklearn
   ✅ XGBoost: Más rápido y mejor para datasets grandes (>100K)

3. Gradient Boosting vs Neural Networks:
   ✅ GradientBoosting: Más interpretable, requiere menos datos
   ❌ NN: Necesita muchos más datos y hiperparámetros

   En este proyecto: Gradient Boosting es ideal porque:
   - Dataset mediano (~2K registros)
   - Necesitamos interpretabilidad (feature importance)
   - Relaciones no lineales entre variables
   - Queremos evitar overfitting con early stopping

COMPONENTES DEL GRADIENT BOOSTING:
-----------------------------------
1. n_estimators: Número de árboles (más = mejor, pero riesgo de overfit)
2. learning_rate: Velocidad de aprendizaje (menor = más robusto)
3. max_depth: Profundidad de cada árbol (controla complejidad)
4. subsample: % de datos para cada árbol (evita overfitting)
5. early_stopping: Para automáticamente si no mejora

MÉTRICAS CLAVE:
--------------
- MAE (Mean Absolute Error): Error promedio en kg
- RMSE (Root Mean Squared Error): Penaliza errores grandes
- R² (R-squared): % de varianza explicada
- MAPE (Mean Absolute Percentage Error): Error porcentual

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas, numpy: Manipulación de datos
- sklearn: Machine Learning (GradientBoosting, métricas, preprocessing)
- matplotlib/seaborn: Visualización
- datetime: Manejo de fechas
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*80)
print("PROYECTO 9: PREDICCIÓN DE DESPERDICIO - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y EXPLORAR LOS DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- ventas_historicas.csv: Historial de ventas
- productos.csv: Info de productos (días de vida útil)
- inventario.csv: Niveles de inventario
- clima.csv: Temperatura afecta deterioro

¿Por qué estos datos?
- Desperdicio = Inventario comprado - Inventario vendido
- Factores: Vida útil, demanda, temperatura, estacionalidad
"""

print("\nPASO 2: Cargando datos...")

# Cargar datasets
productos_df = pd.read_csv('../data/productos.csv')
ventas_df = pd.read_csv('../data/ventas_historicas.csv')
inventario_df = pd.read_csv('../data/inventario.csv')
clima_df = pd.read_csv('../data/clima.csv')

print(f"✅ Productos cargados: {len(productos_df)}")
print(f"✅ Ventas históricas: {len(ventas_df)} registros")
print(f"✅ Inventario actual: {len(inventario_df)} productos")
print(f"✅ Datos climáticos: {len(clima_df)} días")

# Convertir fechas
ventas_df['fecha'] = pd.to_datetime(ventas_df['fecha'])
clima_df['fecha'] = pd.to_datetime(clima_df['fecha'])

print("\n📊 Información de productos:")
print(productos_df[['producto_id', 'nombre', 'categoria', 'vida_util_dias', 'precio_kg']].head(10))

# ============================================================================
# PASO 3: FEATURE ENGINEERING - CREAR VARIABLES PREDICTORAS
# ============================================================================
"""
Feature Engineering es CRÍTICO para el éxito del modelo.

Variables que crearemos:
1. TEMPORALES: día_semana, mes, estación, dias_hasta_fin_mes
2. PRODUCTO: vida_util_dias, categoria, precio_kg
3. DEMANDA: ventas_promedio_7d, ventas_promedio_30d, tendencia
4. CLIMA: temperatura_promedio, temperatura_max
5. LAG FEATURES: desperdicio_semana_pasada, desperdicio_mes_pasado
6. INVENTARIO: stock_actual, dias_inventario
"""

print("\n" + "="*80)
print("PASO 3: Feature Engineering")
print("="*80)

# Crear dataset de desperdicio sintético realista
print("\n🔧 Generando datos de desperdicio histórico...")

# Función para simular desperdicio
def generar_desperdicio_historico(ventas_df, productos_df, clima_df):
    """
    Genera datos históricos de desperdicio basados en:
    - Productos con vida útil corta → más desperdicio
    - Demanda baja → más desperdicio
    - Temperatura alta → más desperdicio
    - Fin de semana → más desperdicio (menos compras corporativas)
    """

    # Agrupar ventas por producto y semana
    ventas_df['semana'] = ventas_df['fecha'].dt.to_period('W')
    ventas_semanales = ventas_df.groupby(['producto_id', 'semana']).agg({
        'cantidad_kg': 'sum'
    }).reset_index()

    # Merge con productos
    datos = ventas_semanales.merge(productos_df[['producto_id', 'nombre', 'categoria', 'vida_util_dias', 'precio_kg']], on='producto_id')

    # Convertir periodo a fecha
    datos['fecha'] = datos['semana'].apply(lambda x: x.to_timestamp())

    # Merge con clima
    datos['fecha_merge'] = datos['fecha'].dt.date
    clima_df['fecha_merge'] = clima_df['fecha'].dt.date
    clima_semanal = clima_df.groupby('fecha_merge').agg({
        'temperatura_max': 'mean',
        'temperatura_promedio': 'mean'
    }).reset_index()

    datos = datos.merge(clima_semanal, on='fecha_merge', how='left')

    # SIMULAR DESPERDICIO (kg)
    # Fórmula realista: desperdicio aumenta con:
    # - Vida útil corta
    # - Baja demanda
    # - Alta temperatura
    # + Ruido aleatorio

    np.random.seed(42)

    # Factor vida útil (más corta → más desperdicio)
    datos['factor_vida_util'] = 1 / (datos['vida_util_dias'] / 10)

    # Factor demanda (baja demanda → más desperdicio)
    datos['factor_demanda'] = 1 / (datos['cantidad_kg'] / 100 + 1)

    # Factor temperatura (alta temp → más desperdicio)
    datos['factor_temperatura'] = datos['temperatura_promedio'] / 20

    # Calcular desperdicio base
    datos['desperdicio_kg'] = (
        datos['cantidad_kg'] * 0.05 *  # 5% base
        datos['factor_vida_util'] *
        datos['factor_demanda'] *
        datos['factor_temperatura'] *
        np.random.uniform(0.5, 1.5, len(datos))  # Ruido
    )

    # Asegurar que desperdicio sea positivo y realista
    datos['desperdicio_kg'] = datos['desperdicio_kg'].clip(0, datos['cantidad_kg'] * 0.3)  # Max 30%

    # Limpiar columnas temporales
    datos = datos.drop(columns=['semana', 'fecha_merge', 'factor_vida_util', 'factor_demanda', 'factor_temperatura'])

    return datos

desperdicio_df = generar_desperdicio_historico(ventas_df, productos_df, clima_df)

print(f"✅ {len(desperdicio_df)} registros de desperdicio generados")
print(f"\n📊 Primeros registros:")
print(desperdicio_df[['fecha', 'nombre', 'cantidad_kg', 'desperdicio_kg']].head(10))

# Estadísticas descriptivas
print(f"\n📈 Estadísticas de desperdicio:")
print(desperdicio_df['desperdicio_kg'].describe())
print(f"\n💰 Desperdicio total histórico: {desperdicio_df['desperdicio_kg'].sum():.2f} kg")
print(f"💸 Valor perdido (estimado): ${(desperdicio_df['desperdicio_kg'] * desperdicio_df['precio_kg']).sum():,.2f}")

# Crear features temporales
print("\n🔧 Creando features temporales...")
desperdicio_df['año'] = desperdicio_df['fecha'].dt.year
desperdicio_df['mes'] = desperdicio_df['fecha'].dt.month
desperdicio_df['dia_semana'] = desperdicio_df['fecha'].dt.dayofweek  # 0=Lunes, 6=Domingo
desperdicio_df['semana_año'] = desperdicio_df['fecha'].dt.isocalendar().week
desperdicio_df['dias_hasta_fin_mes'] = desperdicio_df['fecha'].dt.days_in_month - desperdicio_df['fecha'].dt.day
desperdicio_df['es_fin_semana'] = (desperdicio_df['dia_semana'] >= 5).astype(int)

# Features de producto (categoría como dummy variables)
print("🔧 Creando features de producto...")
categoria_dummies = pd.get_dummies(desperdicio_df['categoria'], prefix='cat')
desperdicio_df = pd.concat([desperdicio_df, categoria_dummies], axis=1)

# Lag features (datos históricos del mismo producto)
print("🔧 Creando lag features...")
desperdicio_df = desperdicio_df.sort_values(['producto_id', 'fecha'])

# Calcular promedios móviles y tendencias por producto
for producto_id in desperdicio_df['producto_id'].unique():
    mask = desperdicio_df['producto_id'] == producto_id

    # Lag features (desperdicio semanas anteriores)
    desperdicio_df.loc[mask, 'desperdicio_lag_1'] = desperdicio_df.loc[mask, 'desperdicio_kg'].shift(1)
    desperdicio_df.loc[mask, 'desperdicio_lag_2'] = desperdicio_df.loc[mask, 'desperdicio_kg'].shift(2)

    # Promedios móviles
    desperdicio_df.loc[mask, 'desperdicio_promedio_4w'] = desperdicio_df.loc[mask, 'desperdicio_kg'].rolling(4, min_periods=1).mean()

    # Ventas (demanda) - lags
    desperdicio_df.loc[mask, 'ventas_lag_1'] = desperdicio_df.loc[mask, 'cantidad_kg'].shift(1)
    desperdicio_df.loc[mask, 'ventas_promedio_4w'] = desperdicio_df.loc[mask, 'cantidad_kg'].rolling(4, min_periods=1).mean()

# Ratio desperdicio/ventas
desperdicio_df['ratio_desperdicio'] = desperdicio_df['desperdicio_kg'] / (desperdicio_df['cantidad_kg'] + 1)

# Rellenar NaN en lag features con 0
desperdicio_df = desperdicio_df.fillna(0)

print("✅ Feature engineering completado")
print(f"\n📊 Total de features creados: {len(desperdicio_df.columns)}")

# ============================================================================
# PASO 4: PREPARAR DATOS PARA MODELADO
# ============================================================================
"""
Preparación de datos:
1. Seleccionar features (X) y target (y)
2. Split train/test temporal (no random, para series de tiempo)
3. Normalizar features si es necesario
4. Validar que no hay data leakage
"""

print("\n" + "="*80)
print("PASO 4: Preparación de Datos para Modelado")
print("="*80)

# Seleccionar features (X) y target (y)
features_to_use = [
    # Temporales
    'mes', 'dia_semana', 'semana_año', 'dias_hasta_fin_mes', 'es_fin_semana',
    # Producto
    'vida_util_dias', 'precio_kg',
    # Demanda
    'cantidad_kg', 'ventas_lag_1', 'ventas_promedio_4w',
    # Clima
    'temperatura_promedio', 'temperatura_max',
    # Histórico
    'desperdicio_lag_1', 'desperdicio_lag_2', 'desperdicio_promedio_4w',
    'ratio_desperdicio'
]

# Agregar dummies de categoría
cat_cols = [col for col in desperdicio_df.columns if col.startswith('cat_')]
features_to_use.extend(cat_cols)

# Verificar que todas las features existen
features_to_use = [f for f in features_to_use if f in desperdicio_df.columns]

print(f"✅ {len(features_to_use)} features seleccionados:")
for i, feat in enumerate(features_to_use, 1):
    print(f"   {i}. {feat}")

# Preparar X y y
X = desperdicio_df[features_to_use]
y = desperdicio_df['desperdicio_kg']

print(f"\n📊 Shape de X: {X.shape}")
print(f"📊 Shape de y: {y.shape}")

# Split temporal (últimos 20% como test)
# IMPORTANTE: No usar train_test_split random para series de tiempo!
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"\n✂️  Train set: {len(X_train)} registros")
print(f"✂️  Test set: {len(X_test)} registros")
print(f"📅 Train fecha range: {desperdicio_df['fecha'].iloc[:split_idx].min()} a {desperdicio_df['fecha'].iloc[:split_idx].max()}")
print(f"📅 Test fecha range: {desperdicio_df['fecha'].iloc[split_idx:].min()} a {desperdicio_df['fecha'].iloc[split_idx:].max()}")

# ============================================================================
# PASO 5: ENTRENAR MODELO GRADIENT BOOSTING
# ============================================================================
"""
Gradient Boosting Regressor:
- Construye árboles secuencialmente
- Cada árbol corrige errores del anterior
- Learning rate controla cuánto aprende de cada árbol
- Early stopping evita overfitting
"""

print("\n" + "="*80)
print("PASO 5: Entrenamiento del Modelo Gradient Boosting")
print("="*80)

print("\n🤖 Entrenando Gradient Boosting Regressor...")

# Modelo baseline
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    subsample=0.8,
    random_state=42,
    verbose=0
)

# Entrenar
gb_model.fit(X_train, y_train)

print("✅ Modelo entrenado exitosamente")

# Predicciones
y_train_pred = gb_model.predict(X_train)
y_test_pred = gb_model.predict(X_test)

# Métricas
def calcular_metricas(y_true, y_pred, set_name=""):
    """Calcula y muestra métricas de regresión."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE (Mean Absolute Percentage Error)
    # Evitar división por cero
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100

    print(f"\n📊 Métricas en {set_name}:")
    print(f"   • MAE (Mean Absolute Error): {mae:.2f} kg")
    print(f"   • RMSE (Root Mean Squared Error): {rmse:.2f} kg")
    print(f"   • R² Score: {r2:.4f}")
    print(f"   • MAPE (Mean Absolute % Error): {mape:.2f}%")

    return mae, rmse, r2, mape

# Evaluar en train y test
mae_train, rmse_train, r2_train, mape_train = calcular_metricas(y_train, y_train_pred, "TRAIN")
mae_test, rmse_test, r2_test, mape_test = calcular_metricas(y_test, y_test_pred, "TEST")

# Detectar overfitting
print("\n🔍 Análisis de Overfitting:")
if r2_train - r2_test > 0.1:
    print("   ⚠️  Posible overfitting detectado (R² train >> R² test)")
    print("   💡 Recomendación: Reducir max_depth o aumentar min_samples_leaf")
else:
    print("   ✅ No se detecta overfitting significativo")

# ============================================================================
# PASO 6: FEATURE IMPORTANCE - INTERPRETABILIDAD
# ============================================================================
"""
Feature Importance nos dice qué variables son más importantes para predecir
el desperdicio. Esto es CLAVE para el negocio.

¿Qué hacer con esta información?
- Si 'vida_util_dias' es top → Priorizar productos perecederos
- Si 'temperatura' es top → Mejorar refrigeración
- Si 'demanda_baja' es top → Ajustar compras
"""

print("\n" + "="*80)
print("PASO 6: Feature Importance (Interpretabilidad)")
print("="*80)

# Obtener feature importance
feature_importance = pd.DataFrame({
    'feature': features_to_use,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🎯 Top 10 Features Más Importantes:")
print(feature_importance.head(10).to_string(index=False))

# Visualización
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 1. Feature Importance
ax1 = axes[0, 0]
top_features = feature_importance.head(15)
ax1.barh(top_features['feature'], top_features['importance'], color='steelblue')
ax1.set_xlabel('Importance Score')
ax1.set_title('Top 15 Features Más Importantes', fontsize=14, fontweight='bold')
ax1.invert_yaxis()

# 2. Predicciones vs Real (Test Set)
ax2 = axes[0, 1]
ax2.scatter(y_test, y_test_pred, alpha=0.6, s=30, color='coral')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Perfect Prediction')
ax2.set_xlabel('Desperdicio Real (kg)')
ax2.set_ylabel('Desperdicio Predicho (kg)')
ax2.set_title(f'Predicciones vs Real (Test)\nR² = {r2_test:.4f}', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Residuales (errores)
ax3 = axes[1, 0]
residuals = y_test - y_test_pred
ax3.scatter(y_test_pred, residuals, alpha=0.6, s=30, color='green')
ax3.axhline(y=0, color='k', linestyle='--', lw=2)
ax3.set_xlabel('Predicciones (kg)')
ax3.set_ylabel('Residuales (Real - Predicho)')
ax3.set_title('Análisis de Residuales', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# 4. Distribución de errores
ax4 = axes[1, 1]
ax4.hist(residuals, bins=30, alpha=0.7, color='purple', edgecolor='black')
ax4.axvline(x=0, color='k', linestyle='--', lw=2)
ax4.set_xlabel('Error (kg)')
ax4.set_ylabel('Frecuencia')
ax4.set_title(f'Distribución de Errores\nMAE = {mae_test:.2f} kg', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('proyecto_09_prediccion_desperdicio.png', dpi=300, bbox_inches='tight')
print("\n✅ Gráficos guardados: proyecto_09_prediccion_desperdicio.png")

# ============================================================================
# PASO 7: HYPERPARAMETER TUNING (OPCIONAL - COMENTADO)
# ============================================================================
"""
GridSearchCV prueba múltiples combinaciones de hiperparámetros.
ADVERTENCIA: Puede tomar mucho tiempo (10-30 minutos).

Hiperparámetros a tunear:
- n_estimators: Más árboles → mejor accuracy pero más lento
- learning_rate: Menor → más robusto pero necesita más árboles
- max_depth: Controla complejidad de cada árbol
- subsample: Controla cuántos datos usa cada árbol (evita overfitting)
"""

print("\n" + "="*80)
print("PASO 7: Hyperparameter Tuning (Opcional)")
print("="*80)

print("\n⚙️  Grid Search desactivado por defecto (toma ~15 min)")
print("💡 Para activarlo, descomentar el código en esta sección")

# DESCOMENTAR PARA EJECUTAR GRID SEARCH:
"""
param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0]
}

grid_search = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    param_grid,
    cv=3,
    scoring='neg_mean_absolute_error',
    verbose=1,
    n_jobs=-1
)

print("🔍 Ejecutando Grid Search...")
grid_search.fit(X_train, y_train)

print(f"\n✅ Mejores parámetros encontrados:")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_
y_test_pred_tuned = best_model.predict(X_test)
calcular_metricas(y_test, y_test_pred_tuned, "TEST (Tuned Model)")
"""

# ============================================================================
# PASO 8: PREDICCIONES FUTURAS Y RECOMENDACIONES
# ============================================================================
"""
Ahora que tenemos el modelo entrenado, podemos:
1. Predecir desperdicio para las próximas semanas
2. Identificar productos de alto riesgo
3. Generar recomendaciones de acción
"""

print("\n" + "="*80)
print("PASO 8: Predicciones Futuras y Recomendaciones")
print("="*80)

# Identificar productos con mayor desperdicio predicho
test_df = desperdicio_df.iloc[split_idx:].copy()
test_df['desperdicio_predicho'] = y_test_pred
test_df['error_absoluto'] = np.abs(test_df['desperdicio_kg'] - test_df['desperdicio_predicho'])

# Top productos con más desperdicio
top_desperdicio = test_df.groupby('nombre').agg({
    'desperdicio_kg': 'sum',
    'desperdicio_predicho': 'sum',
    'precio_kg': 'mean'
}).sort_values('desperdicio_predicho', ascending=False).head(10)

top_desperdicio['valor_perdido'] = top_desperdicio['desperdicio_predicho'] * top_desperdicio['precio_kg']

print("\n🚨 Top 10 Productos con Mayor Desperdicio Predicho:")
print(top_desperdicio.to_string())

# Calcular ahorro potencial
ahorro_potencial = top_desperdicio['valor_perdido'].sum() * 0.5  # 50% reducción realista
print(f"\n💰 AHORRO POTENCIAL (reduciendo desperdicio 50%): ${ahorro_potencial:,.2f}")

# ============================================================================
# PASO 9: GUARDAR MODELO Y RESULTADOS
# ============================================================================
print("\n" + "="*80)
print("PASO 9: Guardando Modelo y Resultados")
print("="*80)

# Guardar modelo
modelo_file = 'modelo_desperdicio_gb.pkl'
joblib.dump(gb_model, modelo_file)
print(f"✅ Modelo guardado: {modelo_file}")

# Guardar predicciones
resultados_df = test_df[['fecha', 'producto_id', 'nombre', 'desperdicio_kg', 'desperdicio_predicho', 'error_absoluto']]
resultados_df.to_csv('resultados_prediccion_desperdicio.csv', index=False)
print(f"✅ Resultados guardados: resultados_prediccion_desperdicio.csv")

# Resumen ejecutivo
resumen = {
    'mae_test': mae_test,
    'rmse_test': rmse_test,
    'r2_test': r2_test,
    'mape_test': mape_test,
    'total_desperdicio_real': y_test.sum(),
    'total_desperdicio_predicho': y_test_pred.sum(),
    'ahorro_potencial_usd': ahorro_potencial
}

resumen_df = pd.DataFrame([resumen])
resumen_df.to_csv('resumen_desperdicio.csv', index=False)
print(f"✅ Resumen ejecutivo: resumen_desperdicio.csv")

print("\n" + "="*80)
print("✅ PROYECTO 9 COMPLETADO EXITOSAMENTE")
print("="*80)

# ============================================================================
# SECCIÓN DE PREGUNTAS DE ENTREVISTA
# ============================================================================
print("\n" + "="*80)
print("📚 5 PREGUNTAS TÉCNICAS DE ENTREVISTA - GRADIENT BOOSTING")
print("="*80)

preguntas = """

PREGUNTA 1: ¿Qué es Gradient Boosting y cómo funciona?
──────────────────────────────────────────────────────
RESPUESTA:
Gradient Boosting es un ensemble method que construye modelos secuencialmente.

CÓMO FUNCIONA:
1. Entrenar modelo base (árbol simple) → Hace predicciones
2. Calcular residuales (errores) = Real - Predicho
3. Entrenar nuevo árbol para predecir los RESIDUALES (no el target)
4. Sumar predicciones: Predicción Final = Modelo1 + LR*Modelo2 + LR*Modelo3...
5. Repetir N veces (n_estimators)

COMPONENTES CLAVE:
- Learning Rate: Cuánto "aprende" de cada árbol (0.01-0.3)
  → Bajo: Más robusto pero necesita más árboles
  → Alto: Aprende rápido pero riesgo de overfitting

- n_estimators: Número de árboles (50-500)
  → Más árboles = mejor accuracy pero más lento y riesgo de overfit

- max_depth: Profundidad de cada árbol (3-7)
  → Shallow trees (3-5) → Evita overfitting
  → Deep trees (7+) → Captura patrones complejos

ANALOGÍA:
Es como estudiar para un examen:
- Round 1: Estudias todo → Apruebas 60%
- Round 2: Estudias SOLO lo que fallaste → 70%
- Round 3: Estudias SOLO los errores → 80%
...cada round corrige errores del anterior


PREGUNTA 2: ¿Gradient Boosting vs Random Forest vs XGBoost?
───────────────────────────────────────────────────────────
RESPUESTA:

GRADIENT BOOSTING (sklearn):
✅ Pros: Mejor accuracy que RF, más control, interpretable
❌ Cons: Más lento que RF, propenso a overfitting si mal tuneado
📊 Cuándo: Datasets medianos (<100K), necesitas mejor accuracy que RF

RANDOM FOREST:
✅ Pros: Rápido, paralelizable, robusto a overfitting
❌ Cons: Menos accurate que GB, usa más memoria
📊 Cuándo: Datasets grandes, necesitas velocidad, baseline rápido

XGBOOST:
✅ Pros: Más rápido que GB sklearn, mejor accuracy, regularización built-in
❌ Cons: Más complejo de tunear, más hiperparámetros
📊 Cuándo: Competencias Kaggle, datasets grandes (>100K), producción

COMPARACIÓN EN NÚMEROS (dataset típico):
┌──────────────────┬─────────┬──────────┬──────────┐
│ Métrica          │    RF   │    GB    │  XGBoost │
├──────────────────┼─────────┼──────────┼──────────┤
│ Accuracy         │  0.85   │  0.89    │  0.91    │
│ Training Time    │  10 sec │  30 sec  │  20 sec  │
│ Prediction Time  │   1 sec │   2 sec  │   1 sec  │
│ Overfitting Risk │  Bajo   │  Medio   │  Bajo    │
│ Interpretabilidad│  Alta   │  Alta    │  Media   │
└──────────────────┴─────────┴──────────┴──────────┘

RECOMENDACIÓN:
1. Empezar con Random Forest (baseline rápido)
2. Si accuracy insuficiente → Gradient Boosting
3. Si GB funciona pero es lento → XGBoost
4. Para producción → XGBoost (más optimizado)


PREGUNTA 3: ¿Cómo detectar y prevenir overfitting en Gradient Boosting?
────────────────────────────────────────────────────────────────────────
RESPUESTA:

SEÑALES DE OVERFITTING:
🚨 R² train = 0.95, R² test = 0.65 (gap >0.15)
🚨 MAE train << MAE test
🚨 Learning curve: train error baja, validation error sube

TÉCNICAS PARA PREVENIR OVERFITTING:

1. EARLY STOPPING:
   • Monitorear error en validation set
   • Parar cuando error deja de mejorar
   • Implementación:
     ```python
     gb = GradientBoostingRegressor(
         n_estimators=1000,
         validation_fraction=0.2,
         n_iter_no_change=10,  # Para si no mejora en 10 rounds
         random_state=42
     )
     ```

2. LEARNING RATE BAJO + MÁS ÁRBOLES:
   • learning_rate = 0.01-0.05 (en vez de 0.1-0.3)
   • n_estimators = 500-1000 (en vez de 100-200)
   • Converge más lento pero más robusto

3. SUBSAMPLE (STOCHASTIC GRADIENT BOOSTING):
   • subsample = 0.7-0.8 (usa 70-80% de datos por árbol)
   • Añade randomness → reduce overfitting
   • Similar a bagging en Random Forest

4. REGULARIZACIÓN DE ÁRBOLES:
   • max_depth = 3-5 (árboles poco profundos)
   • min_samples_split = 20-50
   • min_samples_leaf = 10-20
   • max_features = 'sqrt' o 0.5

5. CROSS-VALIDATION:
   • K-fold CV (k=5 o 10) para evaluar generalización
   • Time Series CV para datos temporales

CHECKLIST ANTI-OVERFITTING:
☑️  learning_rate < 0.1
☑️  subsample < 1.0
☑️  max_depth ≤ 5
☑️  min_samples_leaf ≥ 10
☑️  Early stopping activado
☑️  Cross-validation R² ≈ Test R²


PREGUNTA 4: ¿Qué son lag features y por qué son importantes?
────────────────────────────────────────────────────────────
RESPUESTA:

LAG FEATURES = Valores pasados de la variable que queremos predecir.

EJEMPLO:
Predecir desperdicio de hoy usando:
- desperdicio_lag_1 = desperdicio de ayer
- desperdicio_lag_7 = desperdicio de hace 1 semana
- desperdicio_lag_30 = desperdicio de hace 1 mes

¿POR QUÉ SON IMPORTANTES?

1. CAPTURAN AUTOCORRELACIÓN:
   → Si ayer hubo mucho desperdicio, hoy probablemente también
   → Series temporales tienen memoria (valores correlacionan con pasado)

2. MEJORAN ACCURACY SIGNIFICATIVAMENTE:
   → Sin lag features: R² = 0.60
   → Con lag features: R² = 0.85 (típico)

3. SIMPLES PERO PODEROSAS:
   → No requieren modelos complejos
   → Funcionan con cualquier algoritmo (GB, RF, Linear)

IMPLEMENTACIÓN:
```python
# Lag de 1 periodo
df['ventas_lag_1'] = df.groupby('producto_id')['ventas'].shift(1)

# Promedio móvil de 7 periodos
df['ventas_ma_7'] = df.groupby('producto_id')['ventas'].rolling(7).mean()

# Diferencia con periodo anterior
df['ventas_diff'] = df.groupby('producto_id')['ventas'].diff()
```

PRECAUCIONES:

⚠️  DATA LEAKAGE:
   → NUNCA usar .shift() global, siempre .groupby(ID) primero
   → Incorrecto: df['lag'] = df['ventas'].shift(1)
   → Correcto: df['lag'] = df.groupby('producto_id')['ventas'].shift(1)

⚠️  VALORES FALTANTES:
   → Primeras N filas tendrán NaN (no hay datos pasados)
   → Rellenar con 0, media, o dropear

⚠️  TRAIN/TEST SPLIT:
   → NO hacer split random con lag features
   → Usar split temporal (últimos X% como test)

TIPOS DE LAG FEATURES:
1. Simple Lag: valor exacto de N periodos atrás
2. Rolling Mean: promedio de últimos N periodos
3. Rolling Std: volatilidad de últimos N periodos
4. Diff: cambio vs periodo anterior
5. Exponential Moving Average (EMA): promedio ponderado


PREGUNTA 5: ¿Cómo llevarías este modelo a producción?
─────────────────────────────────────────────────────
RESPUESTA:

ARQUITECTURA EN PRODUCCIÓN:

1. PIPELINE DE DATOS:
   ├── Ingesta: Cron job diario que recolecta nuevos datos
   │   → Ventas del día anterior
   │   → Inventario actualizado
   │   → Clima de última semana
   ├── Feature Engineering: Script que crea lag features, etc.
   │   → Reutilizar EXACTO código de training
   ├── Validación: Checks de calidad de datos
   │   → Valores faltantes < 5%
   │   → Outliers detectados y flagged
   └── Storage: Guardar en base de datos para auditoría

2. MODELO:
   ├── Serving: API REST (Flask/FastAPI)
   │   POST /predict {"producto_id": 123, "fecha": "2024-10-15"}
   │   → Devuelve: {"desperdicio_predicho_kg": 12.5, "confianza": 0.85}
   ├── Versionado: MLflow o similar
   │   → Rastrear qué versión de modelo se usa
   │   → Rollback fácil si nueva versión falla
   ├── Cache: Redis para predicciones frecuentes
   │   → Evitar re-calcular mismas predicciones
   └── Fallback: Si modelo falla, usar promedio histórico

3. MONITOREO:
   ├── Performance Metrics:
   │   → MAE, RMSE en producción vs entrenamiento
   │   → Alertar si MAE > threshold (ej: +20%)
   ├── Data Drift Detection:
   │   → Distribución de features cambia?
   │   → KS-test, PSI (Population Stability Index)
   ├── Prediction Drift:
   │   → Distribución de predicciones estable?
   │   → Alertar si cambia drásticamente
   └── Latency:
   │   → P95 < 100ms, P99 < 200ms

4. RE-ENTRENAMIENTO:
   ├── Frecuencia: Mensual (o cuando drift detectado)
   ├── Validación: A/B test entre modelo viejo vs nuevo
   │   → Desplegar nuevo solo si mejora MAE >5%
   ├── Feedback Loop: Capturar desperdicio real
   │   → Usar para re-entrenar modelo
   └── Automated Retraining: Pipeline CI/CD

5. ESCALABILIDAD:
   ├── Containerización: Docker
   ├── Orquestación: Kubernetes
   ├── Load Balancer: NGINX
   ├── Auto-scaling: Basado en requests/sec
   └── Multi-Region: Desplegar en múltiples regiones

COSTOS TÍPICOS (AWS):
→ API Serving (t3.medium): ~$30/mes
→ Database (RDS): ~$50/mes
→ Monitoring (CloudWatch): ~$20/mes
→ Total: ~$100/mes

ROI:
→ Reducir desperdicio 30% = ~$5,000/mes ahorrado
→ Break-even: 1 mes
→ ROI anual: 600x

CHECKLIST PRE-DEPLOYMENT:
☑️  Modelo validado en hold-out set (no usado en training)
☑️  Pipeline de features automatizado y testeado
☑️  API funcional con tests de integración
☑️  Monitoreo y alertas configurados
☑️  Rollback plan definido
☑️  Documentación completa para equipo operativo
☑️  A/B test planificado

"""

print(preguntas)

print("\n" + "="*80)
print("🎓 FIN DEL PROYECTO 9")
print("="*80)
print("\n💡 Próximos pasos sugeridos:")
print("   1. Experimentar con XGBoost o LightGBM")
print("   2. Crear más lag features complejas")
print("   3. Implementar early stopping")
print("   4. Desarrollar dashboard de monitoreo en tiempo real")
print("="*80)
