"""
================================================================================
PROYECTO 4: PREDICCIÓN DE PRECIOS DE MERCADO (PRICE FORECASTING)
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Los precios de frutas y verduras FLUCTÚAN constantemente por:
1. Estacionalidad (más caro fuera de temporada)
2. Clima (heladas, sequías afectan oferta)
3. Oferta/demanda (mucha oferta → precios bajan)
4. Días festivos (alta demanda → precios suben)

Comercial Joseco necesita:
- Comprar a proveedores cuando precios están bajos
- Vender cuando precios están altos
- Negociar contratos con información de mercado

PROBLEMA A RESOLVER:
--------------------
¿Cuál será el precio de mercado de cada producto en los próximos 30 días?

TÉCNICA: Random Forest Regression
----------------------------------

¿POR QUÉ RANDOM FOREST Y NO OTROS?

Random Forest = Ensemble de múltiples Decision Trees (árboles de decisión)

Comparación:

1. Random Forest vs Regresión Lineal:
   ✅ RF: Captura relaciones NO lineales (precio vs temperatura no es lineal)
   ❌ RL: Solo relaciones lineales
   ✅ RF: Maneja interacciones entre features automáticamente
   ❌ RL: Requiere crear interacciones manualmente

2. Random Forest vs Single Decision Tree:
   ✅ RF: Más robusto (promedia múltiples árboles)
   ❌ Single Tree: Overfitting fácil
   ✅ RF: Mejor generalización
   ❌ Single Tree: Muy sensible a datos de entrenamiento

3. Random Forest vs Gradient Boosting (XGBoost):
   ✅ RF: Menos propenso a overfitting
   ✅ XGBoost: Mejor performance (típicamente)
   ✅ RF: Más fácil de tunear (menos hiperparámetros críticos)
   ❌ XGBoost: Requiere tuning cuidadoso

4. Random Forest vs Deep Learning (Neural Networks):
   ✅ RF: Requiere menos datos (<10K muestras)
   ❌ NN: Necesita >100K muestras
   ✅ RF: Feature importance interpretable
   ❌ NN: Caja negra

VENTAJAS para predicción de precios:
- Maneja bien features de diferentes tipos (numéricos, categóricos)
- Robusto a outliers (precios extremos ocasionales)
- No requiere normalización de datos
- Feature importance: identifica qué factores más afectan precio

CÓMO FUNCIONA RANDOM FOREST:
1. Crear N árboles de decisión (ej: 100)
2. Cada árbol entrena con muestra aleatoria de datos (bootstrap)
3. Cada árbol usa subset aleatorio de features (decorrelaciona árboles)
4. Predicción final = promedio de todos los árboles
5. Reduce varianza y evita overfitting

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')

print("="*80)
print("PROYECTO 4: PREDICCIÓN DE PRECIOS - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 1: CARGAR DATOS
# ============================================================================

print("\nPASO 1: Cargando datos...")

df_precios = pd.read_csv('data/precios_mercado.csv')
df_productos = pd.read_csv('data/productos.csv')
df_clima = pd.read_csv('data/clima.csv')
df_ventas = pd.read_csv('data/ventas_historicas.csv')

# Convertir fechas
df_precios['fecha'] = pd.to_datetime(df_precios['fecha'])
df_clima['fecha'] = pd.to_datetime(df_clima['fecha'])
df_ventas['fecha'] = pd.to_datetime(df_ventas['fecha'])

print(f"✅ Precios históricos: {len(df_precios):,} registros")
print(f"✅ Datos climáticos: {len(df_clima):,} registros")

# ============================================================================
# PASO 2: FEATURE ENGINEERING
# ============================================================================
"""
Features que influyen en precio:
1. Temporales: día de semana, mes, trimestre, año
2. Climáticas: temperatura, precipitación
3. Precio histórico: precio hace 7 días, 30 días (lag features)
4. Demanda: ventas recientes
5. Producto: categoría, vida útil
"""

print("\nPASO 2: Construyendo features...")

# Unir con información de producto
df_precios = df_precios.merge(df_productos[['producto_id', 'categoria', 'vida_util_dias']], on='producto_id')

# Features temporales
df_precios['dia_semana'] = df_precios['fecha'].dt.dayofweek  # 0=Lunes, 6=Domingo
df_precios['mes'] = df_precios['fecha'].dt.month
df_precios['trimestre'] = df_precios['fecha'].dt.quarter
df_precios['dia_mes'] = df_precios['fecha'].dt.day

# Unir con clima
df_precios = df_precios.merge(df_clima[['fecha', 'temperatura_promedio_c', 'precipitacion_mm']],
                               on='fecha', how='left')

# Calcular demanda diaria por producto
demanda_diaria = df_ventas.groupby(['fecha', 'producto_id'])['cantidad_kg'].sum().reset_index()
demanda_diaria.columns = ['fecha', 'producto_id', 'demanda_kg']
df_precios = df_precios.merge(demanda_diaria, on=['fecha', 'producto_id'], how='left')
df_precios['demanda_kg'].fillna(0, inplace=True)

# Lag features (precio hace 7 y 30 días)
df_precios = df_precios.sort_values(['producto_id', 'fecha'])

for lag in [7, 30]:
    df_precios[f'precio_lag_{lag}d'] = df_precios.groupby('producto_id')['precio_mercado'].shift(lag)

# Rolling statistics (promedio móvil 7 días)
df_precios['precio_ma_7d'] = df_precios.groupby('producto_id')['precio_mercado'].transform(
    lambda x: x.rolling(window=7, min_periods=1).mean()
)

# Eliminar filas con valores faltantes (por lags)
df_precios = df_precios.dropna()

print(f"\n✅ Features construidas: {len(df_precios):,} observaciones")

# ============================================================================
# PASO 3: PREPARAR DATOS PARA MODELADO
# ============================================================================

print("\nPASO 3: Preparando datos para modelo...")

# Codificar categoría (convertir texto a números)
df_precios['categoria_encoded'] = df_precios['categoria'].astype('category').cat.codes

# Features (X) y target (y)
feature_columns = [
    'producto_id', 'dia_semana', 'mes', 'trimestre', 'dia_mes',
    'temperatura_promedio_c', 'precipitacion_mm', 'demanda_kg',
    'vida_util_dias', 'categoria_encoded',
    'precio_lag_7d', 'precio_lag_30d', 'precio_ma_7d'
]

X = df_precios[feature_columns]
y = df_precios['precio_mercado']

print(f"\n📊 Features usadas: {len(feature_columns)}")
print(f"   {feature_columns}")

# Split train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n📊 Train set: {len(X_train):,} muestras")
print(f"📊 Test set: {len(X_test):,} muestras")

# ============================================================================
# PASO 4: ENTRENAR RANDOM FOREST
# ============================================================================
"""
Hiperparámetros importantes:

n_estimators: Número de árboles
- Más árboles = mejor performance, pero más lento
- Típico: 100-500
- Nosotros: 100 (balance velocidad/performance)

max_depth: Profundidad máxima de cada árbol
- Más profundo = más complejo, riesgo de overfitting
- None = sin límite (árboles crecen hasta hojas puras)
- Nosotros: 15 (limitar complejidad)

min_samples_split: Mínimo de muestras para dividir nodo
- Más alto = árboles más simples (menos overfitting)
- Nosotros: 5

random_state: Semilla aleatoria (reproducibilidad)
"""

print("\nPASO 4: Entrenando Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=100,  # 100 árboles
    max_depth=15,      # Profundidad máxima
    min_samples_split=5,
    random_state=42,
    n_jobs=-1          # Usar todos los CPUs disponibles
)

print("⏳ Entrenando modelo... (puede tomar 30-60 segundos)")
rf_model.fit(X_train, y_train)

print("✅ Modelo entrenado")

# ============================================================================
# PASO 5: EVALUAR MODELO
# ============================================================================

print("\nPASO 5: Evaluando modelo...")

# Predicciones en test set
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

# Métricas
mae_train = mean_absolute_error(y_train, y_pred_train)
mae_test = mean_absolute_error(y_test, y_pred_test)

rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

mape_test = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100

print("\n📊 MÉTRICAS DE EVALUACIÓN:")
print("="*60)
print(f"{'Métrica':<20} {'Train':<15} {'Test':<15}")
print("-"*60)
print(f"{'MAE (MXN)':<20} {mae_train:>14.2f} {mae_test:>14.2f}")
print(f"{'RMSE (MXN)':<20} {rmse_train:>14.2f} {rmse_test:>14.2f}")
print(f"{'R² Score':<20} {r2_train:>14.3f} {r2_test:>14.3f}")
print(f"{'MAPE (%)':<20} {'-':>14} {mape_test:>14.2f}")
print("="*60)

print(f"\n💡 Interpretación:")
print(f"   → En promedio, el modelo se equivoca por ±{mae_test:.2f} MXN")
print(f"   → Error porcentual: {mape_test:.1f}%")
print(f"   → R²={r2_test:.3f} → El modelo explica {r2_test*100:.1f}% de la variación en precios")

# ============================================================================
# PASO 6: FEATURE IMPORTANCE
# ============================================================================
"""
Feature Importance = ¿Qué features son más importantes para predicción?

Random Forest calcula importancia midiendo cuánto reduce cada feature
la impureza (varianza) en los árboles.

Interpretación:
- 0.50 = explica 50% de la variación
- 0.05 = explica 5% de la variación
"""

print("\nPASO 6: Analizando importancia de features...")

# Obtener importancias
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 TOP 10 FEATURES MÁS IMPORTANTES:")
print("="*60)
for idx, row in feature_importance.head(10).iterrows():
    print(f"   {row['feature']:<30} {row['importance']:>8.4f} ({row['importance']*100:>5.2f}%)")

# Visualización
plt.figure(figsize=(12, 6))
plt.barh(feature_importance.head(10)['feature'], feature_importance.head(10)['importance'])
plt.xlabel('Importancia')
plt.title('Top 10 Features Más Importantes para Predicción de Precio')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ============================================================================
# PASO 7: VISUALIZAR PREDICCIONES
# ============================================================================

print("\nPASO 7: Visualizando predicciones...")

# Seleccionar un producto para visualización detallada
producto_ejemplo = 11  # Tomate Saladette
nombre_producto = df_productos[df_productos['producto_id'] == producto_ejemplo]['nombre'].values[0]

# Filtrar test set para este producto
mask_producto = X_test['producto_id'] == producto_ejemplo
X_test_producto = X_test[mask_producto]
y_test_producto = y_test[mask_producto]
y_pred_producto = y_pred_test[mask_producto]

# Obtener fechas correspondientes
indices_test = y_test[mask_producto].index
fechas_test = df_precios.loc[indices_test, 'fecha']

# Ordenar por fecha para graficar
orden = np.argsort(fechas_test)
fechas_ordenadas = fechas_test.iloc[orden]
y_test_ordenado = y_test_producto.iloc[orden]
y_pred_ordenado = y_pred_producto[orden]

plt.figure(figsize=(15, 6))
plt.plot(fechas_ordenadas, y_test_ordenado, label='Precio Real', linewidth=2, alpha=0.7)
plt.plot(fechas_ordenadas, y_pred_ordenado, label='Precio Predicho', linewidth=2, linestyle='--', alpha=0.7)
plt.fill_between(fechas_ordenadas, y_test_ordenado, y_pred_ordenado, alpha=0.2)
plt.title(f'Predicción de Precio - {nombre_producto}', fontsize=14, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Precio (MXN/kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Error distribution
errores = y_test - y_pred_test

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(errores, bins=50, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', label='Error = 0')
plt.xlabel('Error de Predicción (MXN)')
plt.ylabel('Frecuencia')
plt.title('Distribución de Errores')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_test, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Precio Real (MXN)')
plt.ylabel('Precio Predicho (MXN)')
plt.title('Predicho vs Real')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# PASO 8: RECOMENDACIONES DE NEGOCIO
# ============================================================================

print("\n" + "="*80)
print("💡 RECOMENDACIONES DE NEGOCIO")
print("="*80)

print(f"""
📈 APLICACIONES PRÁCTICAS:

1. ESTRATEGIA DE COMPRA:
   → Si predicción indica precio subirá próximos 7 días: COMPRAR AHORA
   → Si predicción indica precio bajará: ESPERAR
   → Ahorro potencial: {mape_test:.1f}% de diferencia en timing de compra

2. NEGOCIACIÓN CON PROVEEDORES:
   → Usar predicciones para negociar contratos a plazo fijo
   → Bloquear precios cuando modelo predice aumento

3. PRICING DINÁMICO:
   → Ajustar precios de venta según predicción de costo
   → Mantener margen constante del 30%

4. GESTIÓN DE INVENTARIO:
   → Si precio subirá: aumentar inventario (comprar antes del alza)
   → Si precio bajará: reducir inventario (evitar pérdidas)

5. EXPORTACIONES:
   → Momento óptimo para exportar: cuando precio MX bajo y precio USA alto
   → Predicción puede aumentar margen de exportación en 10-15%

📊 PRÓXIMOS PASOS:
   1. Implementar modelo en producción (actualizar predicciones diariamente)
   2. Crear alertas automáticas cuando predicción difiere >10% del precio actual
   3. Integrar con sistema de compras para sugerencias automáticas
   4. Comparar predicciones vs realidad para mejora continua (reentrenar mensualmente)
""")

print("\n✅ PROYECTO COMPLETADO")

# ============================================================================
# PREGUNTAS DE ENTREVISTA
# ============================================================================
"""
================================================================================
PREGUNTAS DE ENTREVISTA - PREDICCIÓN DE PRECIOS
================================================================================

PREGUNTA 1: ¿Cómo evitarías overfitting en Random Forest?
----------------------------------------------------------
RESPUESTA:
Overfitting = modelo aprende "ruido" de train data, no generaliza a test data

Señales de overfitting:
- Train accuracy >> Test accuracy (ej: Train 95%, Test 70%)
- Error bajo en train, alto en test

Estrategias para evitar overfitting en Random Forest:

1. REDUCIR COMPLEJIDAD DEL MODELO:
   - max_depth: Limitar profundidad (ej: 10-20 en vez de None)
   - min_samples_split: Aumentar (ej: 5-10 en vez de 2)
   - min_samples_leaf: Aumentar (ej: 2-5)

   ¿Por qué funciona? Árboles más simples → menos "memorización"

2. AUMENTAR RANDOMNESS:
   - max_features: Usar menos features por árbol (ej: 'sqrt' o 'log2')
   - bootstrap=True: Cada árbol ve muestra diferente

   ¿Por qué funciona? Más diversidad → mejor ensemble

3. REGULARIZACIÓN:
   - max_leaf_nodes: Limitar número de hojas
   - ccp_alpha: Cost Complexity Pruning (podar árboles)

4. MÁS DATOS:
   - Más train data → más patrones reales, menos ruido
   - Data augmentation (para series temporales: jitter, scaling)

5. CROSS-VALIDATION:
   - K-Fold CV para evaluar en múltiples splits
   - Time Series CV para datos temporales

Código ejemplo:
```python
# Antes (propenso a overfit)
rf = RandomForestRegressor(n_estimators=500, max_depth=None)

# Después (reducir overfit)
rf = RandomForestRegressor(
    n_estimators=100,     # Menos árboles
    max_depth=15,         # Limitar profundidad
    min_samples_split=10, # Más muestras para split
    max_features='sqrt',  # Menos features por árbol
    ccp_alpha=0.01        # Pruning
)
```


PREGUNTA 2: ¿Qué son lag features y por qué son importantes para series temporales?
-----------------------------------------------------------------------------------
RESPUESTA:
Lag Features = Valores pasados de la variable usados como predictores

Ejemplo: Predecir precio HOY usando precio de hace 7 días

¿Por qué son importantes?
- Series temporales tienen AUTOCORRELACIÓN (valores correlacionados con su pasado)
- Precios HOY influenciados por precios AYER
- Capturan inercia temporal que otros features no capturan

Tipos de lag features:

1. LAGS SIMPLES:
   - lag_1: Valor hace 1 día
   - lag_7: Valor hace 1 semana
   - lag_30: Valor hace 1 mes

   ```python
   df['precio_lag_7'] = df.groupby('producto_id')['precio'].shift(7)
   ```

2. ROLLING STATISTICS:
   - Media móvil 7 días (promedio últimos 7 valores)
   - Std móvil (volatilidad)
   - Min/Max móvil

   ```python
   df['precio_ma_7'] = df.groupby('producto_id')['precio'].rolling(7).mean()
   ```

3. DIFFERENCES:
   - Cambio día a día: precio_hoy - precio_ayer
   - Cambio porcentual: (precio_hoy - precio_ayer) / precio_ayer

   ```python
   df['precio_diff'] = df.groupby('producto_id')['precio'].diff()
   ```

¿Cómo elegir qué lags usar?

1. ANÁLISIS DE AUTOCORRELACIÓN (ACF/PACF):
   - Identificar lags significativos estadísticamente

2. CONOCIMIENTO DEL NEGOCIO:
   - Ciclos semanales → lag_7
   - Ciclos mensuales → lag_30
   - Estacionalidad anual → lag_365

3. EXPERIMENTACIÓN:
   - Probar múltiples lags
   - Usar feature importance para ver cuáles ayudan

CUIDADO - Data Leakage:
❌ NO usar lag_1 si quieres predecir 7 días adelante (no tendrás lag_1 en producción)
✅ Usar lags >= horizonte de predicción


PREGUNTA 3: ¿Random Forest vs Gradient Boosting para predicción de precios?
---------------------------------------------------------------------------
RESPUESTA:
Ambos son ensemble methods, pero funcionan diferente:

RANDOM FOREST (Bagging):
- Entrena árboles en PARALELO
- Cada árbol independiente
- Predicción = PROMEDIO de todos los árboles

GRADIENT BOOSTING (Boosting):
- Entrena árboles en SECUENCIA
- Cada árbol corrige errores del anterior
- Predicción = SUMA ponderada de árboles

Comparación:

PERFORMANCE:
✅ Gradient Boosting: Típicamente 2-5% mejor accuracy
❌ Random Forest: Ligeramente peor performance
→ Ganador: Gradient Boosting (marginal)

OVERFITTING:
✅ Random Forest: Menos propenso (árboles independientes)
❌ Gradient Boosting: Más propenso (árboles correlacionados)
→ Ganador: Random Forest

VELOCIDAD DE ENTRENAMIENTO:
✅ Random Forest: Paralelizable (más rápido)
❌ Gradient Boosting: Secuencial (más lento)
→ Ganador: Random Forest

FACILIDAD DE TUNING:
✅ Random Forest: Robusto a hiperparámetros (funciona bien con defaults)
❌ Gradient Boosting: Sensible a learning_rate, n_estimators
→ Ganador: Random Forest

INTERPRETABILIDAD:
≈ Ambos: Feature importance similar
→ Empate

PARA PREDICCIÓN DE PRECIOS (nuestro caso):

Recomendación: RANDOM FOREST
Razones:
1. Datos relativamente pequeños (<20K muestras) → RF suficiente
2. No necesitamos 1% extra de accuracy → RF más rápido/simple
3. Menos riesgo de overfitting con datos ruidosos (precios volátiles)
4. Más fácil explicar a stakeholders

Usar Gradient Boosting si:
- Necesitas máxima accuracy (competencia Kaggle)
- Tienes tiempo para tunear hiperparámetros
- Datos muy grandes (>100K muestras)


PREGUNTA 4: ¿Cómo manejarías features categóricas en Random Forest?
-------------------------------------------------------------------
RESPUESTA:
Features categóricas = variables que toman valores discretos (ej: 'categoria': Fruta/Verdura)

Random Forest maneja categóricas SOLO si son numéricas, así que necesitamos encoding.

Métodos de encoding:

1. LABEL ENCODING:
   Convertir categorías a números: Fruta=0, Verdura=1

   ```python
   df['categoria_encoded'] = df['categoria'].astype('category').cat.codes
   ```

   ✅ Ventajas: Simple, funciona bien con árboles
   ❌ Desventajas: Implica orden (0 < 1) que no existe realmente

   ¿Cuándo usar? Con Random Forest/Decision Trees (BIEN)
   ¿Cuándo NO usar? Con Linear Models (MAL - asume linearidad)

2. ONE-HOT ENCODING:
   Crear columna binaria por cada categoría

   ```python
   pd.get_dummies(df, columns=['categoria'])
   # Resultado: categoria_Fruta, categoria_Verdura (0/1)
   ```

   ✅ Ventajas: No asume orden, funciona con todos los modelos
   ❌ Desventajas: Muchas columnas si muchas categorías (curse of dimensionality)

   ¿Cuándo usar? Pocas categorías (<10), Linear Models

3. TARGET ENCODING:
   Reemplazar categoría con promedio del target

   ```python
   cat_means = df.groupby('categoria')['precio'].mean()
   df['categoria_encoded'] = df['categoria'].map(cat_means)
   ```

   ✅ Ventajas: Una sola columna, captura relación con target
   ❌ Desventajas: Riesgo de data leakage, overfitting

   ¿Cuándo usar? Muchas categorías (>50), con CV correcto

4. FREQUENCY ENCODING:
   Reemplazar con frecuencia de cada categoría

   ✅ Ventajas: Simple, útil si frecuencia importa
   ❌ Desventajas: Pierde información semántica

PARA RANDOM FOREST ESPECÍFICAMENTE:

Recomendación: LABEL ENCODING o ONE-HOT ENCODING

Label Encoding SI:
- Pocas categorías (<20)
- Orden implícito tiene sentido (ej: calidad: Baja=0, Media=1, Alta=2)
- Quieres velocidad

One-Hot Encoding SI:
- Categorías sin orden lógico
- Pocas categorías (<10)
- Quieres máxima interpretabilidad

NUNCA:
❌ Dejar como string (Random Forest no acepta)
❌ Usar Label Encoding en Linear/Logistic Regression


PREGUNTA 5: ¿Cómo implementarías este modelo en producción?
-----------------------------------------------------------
RESPUESTA:
Producción = modelo corriendo 24/7, haciendo predicciones automáticas

Arquitectura recomendada:

1. PIPELINE DE DATOS:
   ```python
   # ETL diario (Airflow/cron)
   def daily_pipeline():
       # 1. Extraer datos nuevos
       precios_hoy = fetch_from_database()
       clima_hoy = fetch_weather_api()

       # 2. Feature engineering
       features = create_features(precios_hoy, clima_hoy)

       # 3. Predecir próximos 30 días
       predicciones = model.predict(features)

       # 4. Guardar en DB
       save_to_database(predicciones)

       # 5. Enviar alertas si cambio >10%
       send_alerts_if_needed(predicciones)
   ```

2. MODELO VERSIONADO:
   - Usar MLflow/DVC para versionar modelos
   - Cada versión con metadata (accuracy, fecha entrenamiento)

   ```python
   import mlflow

   # Guardar modelo
   mlflow.sklearn.log_model(rf_model, "random_forest_v1.2")
   mlflow.log_metric("test_mae", mae_test)
   ```

3. REENTRENAMIENTO PERIÓDICO:
   - Modelo se "pudre" con tiempo (concept drift)
   - Reentrenar cada mes con datos nuevos

   ```python
   if today.day == 1:  # Primer día del mes
       # Cargar últimos 12 meses de datos
       data = load_last_12_months()

       # Reentrenar
       new_model = train_model(data)

       # Validar (no empeoró)
       if new_model.mae < current_model.mae * 1.05:
           deploy(new_model)
   ```

4. MONITOREO:
   - Comparar predicciones vs realidad
   - Dashboard con métricas en tiempo real

   Métricas a monitorear:
   - MAE semanal (¿está aumentando?)
   - Predictions drift (¿distribución cambió?)
   - Data quality (¿features faltantes?)

   Alertas:
   - MAE aumenta >20% → revisar modelo
   - Features faltantes >5% → revisar ETL

5. API REST:
   ```python
   from flask import Flask, request

   app = Flask(__name__)

   @app.route('/predict', methods=['POST'])
   def predict():
       data = request.json
       features = prepare_features(data)
       prediction = model.predict(features)
       return {'price_forecast': prediction.tolist()}
   ```

6. A/B TESTING:
   - Modelo nuevo vs modelo viejo
   - Medir impacto en KPIs de negocio (no solo MAE)

   KPIs:
   - % de órdenes de compra en momento óptimo
   - Ahorro total por mejores decisiones
   - Satisfacción de compradores

ARQUITECTURA COMPLETA:
```
[DB] → [Airflow ETL] → [Feature Store] → [Model API] → [Dashboard]
                             ↓
                    [MLflow Model Registry]
                             ↓
                    [Monitoring/Alerting]
```

================================================================================
"""

print("\n📚 5 PREGUNTAS DE ENTREVISTA INCLUIDAS AL FINAL DEL CÓDIGO")
