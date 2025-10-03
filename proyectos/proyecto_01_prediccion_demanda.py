"""
================================================================================
PROYECTO 1: PREDICCIÓN DE DEMANDA DE PRODUCTOS PERECEDEROS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco necesita predecir la demanda futura de sus productos para:
1. Evitar desabasto (pérdida de ventas)
2. Minimizar desperdicio (productos perecederos que caducan)
3. Optimizar compras a proveedores
4. Mejorar el flujo de caja

PROBLEMA A RESOLVER:
--------------------
¿Cuántos kilogramos de cada producto venderemos en las próximas 4 semanas?

TÉCNICA UTILIZADA: Time Series Forecasting con SARIMA
------------------------------------------------------

¿POR QUÉ SARIMA Y NO OTRO MODELO?
----------------------------------

SARIMA = Seasonal AutoRegressive Integrated Moving Average

Comparación con otros modelos:

1. SARIMA vs Regresión Lineal Simple:
   ✅ SARIMA: Captura patrones temporales, tendencias y estacionalidad
   ❌ Regresión: Asume relación lineal, no captura dependencias temporales

2. SARIMA vs LSTM (Deep Learning):
   ✅ SARIMA: Más interpretable, requiere menos datos, más rápido de entrenar
   ❌ LSTM: Necesita miles de observaciones, caja negra, más complejo

3. SARIMA vs Prophet (Facebook):
   ✅ SARIMA: Más control sobre parámetros, mejor para series estacionarias
   ✅ Prophet: Mejor para múltiples estacionalidades y días festivos

   En este proyecto: SARIMA es ideal porque:
   - Tenemos 2 años de datos (730 días) - suficiente
   - Patrón semanal y estacional claros
   - Queremos entender los componentes (AR, MA, Seasonal)

COMPONENTES DE SARIMA (p,d,q)(P,D,Q,s):
---------------------------------------
p = AutoRegresivo (AR): Cuántos valores pasados usar
d = Diferenciación (I): Cuántas veces restar valores para hacer serie estacionaria
q = Moving Average (MA): Cuántos errores pasados usar
P, D, Q = Componentes estacionales (mismo significado pero para patrón estacional)
s = Período estacional (7 para patrón semanal, 30 para mensual)

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas: Manipulación de datos tabulares (DataFrames)
- numpy: Operaciones matemáticas y manejo de arrays
- matplotlib/seaborn: Visualización de datos
- statsmodels: Modelos estadísticos, incluye SARIMA
- warnings: Suprimir advertencias no críticas
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')  # Evitar advertencias que no afectan el resultado

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 1: PREDICCIÓN DE DEMANDA - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y EXPLORAR LOS DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- ventas_historicas.csv: Historial de ventas por producto y fecha
- productos.csv: Información de productos para filtrar

¿Por qué estos datos?
- Necesitamos la serie temporal (fecha + cantidad vendida)
- Analizaremos un producto específico primero (Tomate Saladette - exportación)
"""

print("\nPASO 2: Cargando datos...")

# Cargar datasets
df_ventas = pd.read_csv('data/ventas_historicas.csv')
df_productos = pd.read_csv('data/productos.csv')

# Explorar estructura
print("\n📊 Primeras filas de ventas:")
print(df_ventas.head())
print(f"\n📏 Dimensiones: {df_ventas.shape[0]:,} transacciones, {df_ventas.shape[1]} columnas")

# ============================================================================
# PASO 3: PREPARACIÓN DE DATOS (DATA CLEANING)
# ============================================================================
"""
¿Qué hacemos aquí?
1. Convertir columna 'fecha' a formato datetime (ahora es string)
2. Seleccionar un producto específico para análisis
3. Agrupar ventas por día (sumar todas las transacciones del mismo día)
4. Crear serie temporal completa (rellenar días sin ventas con 0)

¿Por qué agrupar por día?
- Múltiples transacciones por día → necesitamos total diario
- SARIMA requiere frecuencia regular (1 observación por día)
"""

print("\nPASO 3: Preparando datos...")

# Convertir fecha a datetime
df_ventas['fecha'] = pd.to_datetime(df_ventas['fecha'])

# Seleccionar producto: Tomate Saladette (producto_id = 11)
# ¿Por qué este producto? Es el principal producto de exportación
producto_analizar = 11
nombre_producto = df_productos[df_productos['producto_id'] == producto_analizar]['nombre'].values[0]

print(f"\n🍅 Producto seleccionado: {nombre_producto} (ID: {producto_analizar})")

# Filtrar ventas del producto
df_producto = df_ventas[df_ventas['producto_id'] == producto_analizar].copy()

# Agrupar por fecha (sumar cantidad vendida por día)
df_diario = df_producto.groupby('fecha')['cantidad_kg'].sum().reset_index()
df_diario.columns = ['fecha', 'cantidad_kg']

# Ordenar por fecha
df_diario = df_diario.sort_values('fecha')

# Crear serie temporal completa (rellenar días sin ventas)
fecha_min = df_diario['fecha'].min()
fecha_max = df_diario['fecha'].max()
fechas_completas = pd.date_range(start=fecha_min, end=fecha_max, freq='D')

# Reindexar para tener todos los días
df_diario = df_diario.set_index('fecha')
df_diario = df_diario.reindex(fechas_completas, fill_value=0)
df_diario.index.name = 'fecha'
df_diario = df_diario.reset_index()

print(f"\n📅 Período analizado: {fecha_min.date()} a {fecha_max.date()}")
print(f"📊 Total días con datos: {len(df_diario)}")
print(f"📦 Total kg vendidos: {df_diario['cantidad_kg'].sum():,.2f} kg")
print(f"📈 Promedio diario: {df_diario['cantidad_kg'].mean():,.2f} kg")

# ============================================================================
# PASO 4: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================================
"""
¿Qué buscamos en este paso?
1. Visualizar la serie temporal completa
2. Identificar tendencias (¿ventas crecientes/decrecientes?)
3. Identificar estacionalidad (¿patrones que se repiten?)
4. Identificar outliers (valores atípicos)

¿Por qué es importante?
- Entender los patrones ayuda a elegir parámetros correctos de SARIMA
- Detectar anomalías que puedan afectar el modelo
"""

print("\nPASO 4: Análisis Exploratorio...")

# Visualización 1: Serie temporal completa
plt.figure(figsize=(15, 5))
plt.plot(df_diario['fecha'], df_diario['cantidad_kg'], linewidth=0.8)
plt.title(f'Ventas Diarias - {nombre_producto}', fontsize=14, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Cantidad (kg)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Estadísticas descriptivas
print("\n📊 Estadísticas descriptivas:")
print(df_diario['cantidad_kg'].describe())

# ============================================================================
# PASO 5: DESCOMPOSICIÓN DE SERIE TEMPORAL
# ============================================================================
"""
¿Qué es la descomposición?
Separar la serie temporal en 3 componentes:
1. TENDENCIA: Dirección general a largo plazo (↗ ↘ →)
2. ESTACIONALIDAD: Patrones que se repiten regularmente
3. RESIDUALES: Lo que queda después de quitar tendencia y estacionalidad

¿Por qué hacemos esto?
- Ver claramente si hay patrón estacional (semanal, mensual)
- Confirmar que SARIMA es apropiado
- Identificar el período estacional (s en SARIMA)

Tipos de descomposición:
- Aditiva: Serie = Tendencia + Estacionalidad + Residuales
  (cuando magnitud de estacionalidad es constante)
- Multiplicativa: Serie = Tendencia × Estacionalidad × Residuales
  (cuando magnitud de estacionalidad crece con tendencia)
"""

print("\nPASO 5: Descomposición de serie temporal...")

# Usar modelo aditivo con período semanal (7 días)
# ¿Por qué período 7? Las ventas varían entre días de semana y fin de semana
decomposition = seasonal_decompose(df_diario['cantidad_kg'], model='additive', period=7)

# Visualizar componentes
fig, axes = plt.subplots(4, 1, figsize=(15, 10))

# Serie original
df_diario['cantidad_kg'].plot(ax=axes[0], title='Serie Original', legend=False)
axes[0].set_ylabel('Ventas (kg)')

# Tendencia
decomposition.trend.plot(ax=axes[1], title='Tendencia', legend=False, color='orange')
axes[1].set_ylabel('Tendencia')

# Estacionalidad
decomposition.seasonal.plot(ax=axes[2], title='Estacionalidad (patrón semanal)', legend=False, color='green')
axes[2].set_ylabel('Estacional')

# Residuales
decomposition.resid.plot(ax=axes[3], title='Residuales (ruido)', legend=False, color='red')
axes[3].set_ylabel('Residuales')

plt.tight_layout()
plt.show()

print("✅ Descomposición completada")
print("   → Si vemos patrón claro en 'Estacionalidad': SARIMA es apropiado")

# ============================================================================
# PASO 6: TEST DE ESTACIONARIEDAD (AUGMENTED DICKEY-FULLER)
# ============================================================================
"""
¿Qué es estacionariedad?
Una serie es ESTACIONARIA si sus propiedades estadísticas (media, varianza)
NO cambian con el tiempo.

¿Por qué importa?
SARIMA requiere serie estacionaria (por eso tiene el parámetro 'd' de diferenciación)

Test de Dickey-Fuller:
- H0 (hipótesis nula): La serie NO es estacionaria (tiene raíz unitaria)
- H1 (hipótesis alternativa): La serie SÍ es estacionaria

Interpretación:
- Si p-value < 0.05: Rechazamos H0 → Serie ES estacionaria ✅
- Si p-value > 0.05: No rechazamos H0 → Serie NO es estacionaria ❌
  (necesitaremos diferenciación, d > 0)
"""

print("\nPASO 6: Test de estacionariedad...")

def test_estacionariedad(serie, nombre='Serie'):
    """
    Realiza el test Augmented Dickey-Fuller para verificar estacionariedad

    Args:
        serie: Serie temporal a analizar
        nombre: Nombre para mostrar en resultados
    """
    resultado = adfuller(serie.dropna())

    print(f'\n📈 Test Dickey-Fuller para {nombre}:')
    print(f'   Estadístico ADF: {resultado[0]:.4f}')
    print(f'   P-value: {resultado[1]:.4f}')
    print(f'   Valores críticos:')
    for key, value in resultado[4].items():
        print(f'      {key}: {value:.3f}')

    if resultado[1] < 0.05:
        print('   ✅ Serie ES estacionaria (p-value < 0.05)')
        return True
    else:
        print('   ❌ Serie NO es estacionaria (p-value > 0.05)')
        print('      → Necesitaremos diferenciación (d > 0)')
        return False

# Test en serie original
es_estacionaria = test_estacionariedad(df_diario['cantidad_kg'], 'Serie Original')

# Si no es estacionaria, aplicar diferenciación
if not es_estacionaria:
    print("\n🔄 Aplicando diferenciación (d=1)...")
    serie_diff = df_diario['cantidad_kg'].diff().dropna()
    test_estacionariedad(serie_diff, 'Serie Diferenciada (d=1)')

# ============================================================================
# PASO 7: IDENTIFICAR PARÁMETROS SARIMA CON ACF y PACF
# ============================================================================
"""
¿Qué son ACF y PACF?
- ACF (AutoCorrelation Function): Correlación entre la serie y sus valores pasados
- PACF (Partial ACF): Correlación DIRECTA eliminando efectos intermedios

¿Para qué sirven?
Ayudan a identificar los parámetros p y q de SARIMA:

Reglas generales:
1. Si ACF decae exponencialmente y PACF corta en lag k → AR(k), usar p=k
2. Si PACF decae exponencialmente y ACF corta en lag k → MA(k), usar q=k
3. Si ambos decaen exponencialmente → ARMA(p,q), probar combinaciones

Para SARIMA estacional:
- Buscar picos en lags múltiplos del período estacional (7, 14, 21...)
- Eso indica componentes estacionales (P, Q)
"""

print("\nPASO 7: Gráficas ACF y PACF para identificar parámetros...")

# Crear figura con ACF y PACF
fig, axes = plt.subplots(1, 2, figsize=(15, 4))

# ACF
plot_acf(df_diario['cantidad_kg'].dropna(), lags=40, ax=axes[0])
axes[0].set_title('Autocorrelación (ACF)')
axes[0].set_xlabel('Lag (días)')

# PACF
plot_pacf(df_diario['cantidad_kg'].dropna(), lags=40, ax=axes[1])
axes[1].set_title('Autocorrelación Parcial (PACF)')
axes[1].set_xlabel('Lag (días)')

plt.tight_layout()
plt.show()

print("✅ Gráficas generadas")
print("   → Buscar dónde las barras cruzan el área sombreada (intervalo de confianza)")

# ============================================================================
# PASO 8: DIVIDIR DATOS EN ENTRENAMIENTO Y PRUEBA
# ============================================================================
"""
¿Por qué dividir los datos?
- Train set: Entrenar el modelo (aprender patrones)
- Test set: Evaluar qué tan bien predice datos NO vistos

Proporción común:
- 80% entrenamiento, 20% prueba
- Para series temporales: NUNCA mezclar aleatoriamente
  → Entrenamiento = fechas pasadas, Prueba = fechas futuras

En nuestro caso:
- 2 años de datos (730 días)
- Train: primeros 584 días (~80%)
- Test: últimos 146 días (~20%, aproximadamente 5 meses)
"""

print("\nPASO 8: Dividiendo datos Train/Test...")

# Calcular índice de corte (80%)
train_size = int(len(df_diario) * 0.8)

# Dividir
train = df_diario['cantidad_kg'][:train_size]
test = df_diario['cantidad_kg'][train_size:]

print(f"📊 Train set: {len(train)} días ({train.index[0]} a {train.index[-1]})")
print(f"📊 Test set: {len(test)} días ({test.index[0]} a {test.index[-1]})")

# ============================================================================
# PASO 9: ENTRENAR MODELO SARIMA
# ============================================================================
"""
Parámetros seleccionados: SARIMA(1,1,1)(1,1,1,7)

¿Cómo se eligieron?
Basado en:
1. ACF/PACF mostraron correlaciones significativas en lag 1 → p=1, q=1
2. Serie no era estacionaria → d=1 (una diferenciación)
3. Patrón semanal claro → s=7 (período estacional)
4. Componentes estacionales → P=1, D=1, Q=1

Estos son valores iniciales. En producción se haría:
- Grid search: Probar múltiples combinaciones
- Usar criterio AIC/BIC para elegir mejor modelo
- AIC (Akaike Information Criterion): Menor es mejor

¿Qué hace SARIMAX?
- Estima parámetros del modelo usando Maximum Likelihood
- Aprende cómo los valores pasados afectan los futuros
- Captura tendencia y estacionalidad
"""

print("\nPASO 9: Entrenando modelo SARIMA(1,1,1)(1,1,1,7)...")

# Parámetros SARIMA
order = (1, 1, 1)  # (p, d, q)
seasonal_order = (1, 1, 1, 7)  # (P, D, Q, s)

# Entrenar modelo
print("⏳ Entrenando... (esto puede tomar 30-60 segundos)")
modelo = SARIMAX(
    train,
    order=order,
    seasonal_order=seasonal_order,
    enforce_stationarity=False,  # No forzar estacionariedad estricta
    enforce_invertibility=False  # No forzar invertibilidad estricta
)

# Ajustar modelo (encontrar mejores parámetros)
modelo_fit = modelo.fit(disp=False)  # disp=False para no mostrar iteraciones

print("✅ Modelo entrenado exitosamente")
print(f"\n📊 AIC (Akaike Information Criterion): {modelo_fit.aic:.2f}")
print("   → Menor AIC = mejor modelo (usar para comparar modelos)")

# Resumen del modelo
print("\n📋 Resumen del modelo:")
print(modelo_fit.summary())

# ============================================================================
# PASO 10: HACER PREDICCIONES Y EVALUAR
# ============================================================================
"""
¿Qué vamos a hacer?
1. Predecir valores para el test set (146 días futuros)
2. Comparar predicciones vs valores reales
3. Calcular métricas de error

Métricas comunes:
- MAE (Mean Absolute Error): Error promedio en mismas unidades (kg)
  → Fácil de interpretar

- RMSE (Root Mean Squared Error): Penaliza errores grandes más fuertemente
  → Más sensible a outliers

- MAPE (Mean Absolute Percentage Error): Error porcentual promedio
  → Permite comparar entre productos diferentes
"""

print("\nPASO 10: Generando predicciones...")

# Generar predicciones para test set
predicciones = modelo_fit.forecast(steps=len(test))

# Calcular métricas de error
mae = np.mean(np.abs(test.values - predicciones))
rmse = np.sqrt(np.mean((test.values - predicciones)**2))
mape = np.mean(np.abs((test.values - predicciones) / test.values)) * 100

print("\n📊 MÉTRICAS DE EVALUACIÓN:")
print(f"   MAE (Mean Absolute Error):  {mae:.2f} kg")
print(f"   RMSE (Root Mean Squared):   {rmse:.2f} kg")
print(f"   MAPE (% Error Promedio):    {mape:.2f}%")
print(f"\n   Interpretación:")
print(f"   → En promedio, el modelo se equivoca por {mae:.2f} kg")
print(f"   → Error porcentual promedio: {mape:.2f}%")

# Visualizar predicciones vs valores reales
plt.figure(figsize=(15, 6))

# Graficar train
plt.plot(train.index, train.values, label='Entrenamiento', color='blue', alpha=0.6)

# Graficar test real
plt.plot(test.index, test.values, label='Test (Real)', color='green', linewidth=2)

# Graficar predicciones
plt.plot(test.index, predicciones, label='Predicciones', color='red', linestyle='--', linewidth=2)

plt.title(f'Predicción de Demanda - {nombre_producto}', fontsize=14, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Cantidad (kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================================
# PASO 11: PREDICCIÓN FUTURA (PRÓXIMAS 4 SEMANAS)
# ============================================================================
"""
Ahora que validamos el modelo con test set, podemos:
1. Re-entrenar con TODOS los datos (train + test)
2. Predecir las próximas 4 semanas (28 días)

¿Por qué re-entrenar?
- Queremos usar toda la información disponible
- El modelo aprenderá de patrones más recientes
"""

print("\nPASO 11: Prediciendo próximas 4 semanas...")

# Re-entrenar con todos los datos
print("⏳ Re-entrenando modelo con datos completos...")
modelo_final = SARIMAX(
    df_diario['cantidad_kg'],
    order=order,
    seasonal_order=seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
)
modelo_final_fit = modelo_final.fit(disp=False)

# Predecir próximas 4 semanas (28 días)
forecast_dias = 28
forecast = modelo_final_fit.forecast(steps=forecast_dias)

# Crear fechas futuras
ultima_fecha = df_diario['fecha'].max()
fechas_futuras = pd.date_range(start=ultima_fecha + pd.Timedelta(days=1), periods=forecast_dias, freq='D')

# Crear DataFrame con predicciones
df_forecast = pd.DataFrame({
    'fecha': fechas_futuras,
    'cantidad_predicha_kg': forecast.values
})

print("\n📅 PREDICCIONES PARA PRÓXIMAS 4 SEMANAS:")
print("="*60)
print(df_forecast.to_string(index=False))
print("="*60)

# Calcular totales por semana
df_forecast['semana'] = df_forecast['fecha'].dt.isocalendar().week
resumen_semanal = df_forecast.groupby('semana')['cantidad_predicha_kg'].sum().reset_index()
resumen_semanal.columns = ['semana', 'total_kg']

print("\n📊 RESUMEN SEMANAL:")
for idx, row in resumen_semanal.iterrows():
    print(f"   Semana {idx+1}: {row['total_kg']:,.2f} kg")

# Visualización final
plt.figure(figsize=(15, 6))

# Últimos 60 días de datos históricos
ultimos_60 = df_diario.tail(60)
plt.plot(ultimos_60['fecha'], ultimos_60['cantidad_kg'],
         label='Datos Históricos', color='blue', linewidth=2)

# Predicciones futuras
plt.plot(df_forecast['fecha'], df_forecast['cantidad_predicha_kg'],
         label='Predicción (4 semanas)', color='red', linestyle='--', linewidth=2, marker='o')

plt.title(f'Predicción de Demanda - {nombre_producto} (Próximas 4 Semanas)',
          fontsize=14, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Cantidad (kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axvline(x=ultima_fecha, color='black', linestyle=':', label='Hoy')
plt.tight_layout()
plt.show()

print("\n✅ PROYECTO COMPLETADO")

# ============================================================================
# PASO 12: RECOMENDACIONES DE NEGOCIO
# ============================================================================
"""
¿Cómo usar estas predicciones en Comercial Joseco?

1. COMPRAS A PROVEEDORES:
   - Ordenar cantidad predicha + 10% buffer (productos perecederos)
   - Considerar lead time del proveedor (días de entrega)

2. GESTIÓN DE INVENTARIO:
   - Si predicción > inventario actual → comprar más
   - Si predicción < inventario actual → promociones/descuentos

3. PLANIFICACIÓN DE LOGÍSTICA:
   - Asignar rutas según demanda predicha por región
   - Reservar capacidad de transporte

4. EXPORTACIONES:
   - Planificar envíos a Texas según demanda predicha
   - Negociar precios con compradores USA
"""

print("\n" + "="*80)
print("💡 RECOMENDACIONES DE NEGOCIO")
print("="*80)

total_4_semanas = df_forecast['cantidad_predicha_kg'].sum()
promedio_dia = df_forecast['cantidad_predicha_kg'].mean()

print(f"\n🎯 Para {nombre_producto}:")
print(f"   → Demanda total próximas 4 semanas: {total_4_semanas:,.2f} kg")
print(f"   → Demanda promedio diaria: {promedio_dia:,.2f} kg")
print(f"\n📦 Recomendación de compra:")
print(f"   → Ordenar: {total_4_semanas * 1.1:,.2f} kg (incluye 10% buffer)")
print(f"   → Dividir en 4 entregas semanales para mantener frescura")

# ============================================================================
# PREGUNTAS DE ENTREVISTA PARA DATA SCIENTIST
# ============================================================================
"""
================================================================================
PREGUNTAS DE ENTREVISTA - PREDICCIÓN DE DEMANDA
================================================================================

PREGUNTA 1: ¿Qué es SARIMA y cuándo lo usarías?
--------------------------------------------------
RESPUESTA:
SARIMA (Seasonal AutoRegressive Integrated Moving Average) es un modelo estadístico
para series temporales que extiende ARIMA agregando componentes estacionales.

Componentes:
- AR (p): Autoregresivo - usa valores pasados
- I (d): Integrado - diferenciación para estacionariedad
- MA (q): Moving Average - usa errores pasados
- Seasonal (P,D,Q,s): Mismos componentes para patrón estacional

Cuándo usarlo:
✅ Tienes serie temporal con estacionalidad clara (ventas semanales, mensuales)
✅ Datos históricos suficientes (mínimo 2-3 ciclos estacionales)
✅ Necesitas interpretabilidad (entender componentes)
✅ Relación lineal entre variables

Cuándo NO usarlo:
❌ Múltiples variables exógenas importantes → usar SARIMAX o LSTM
❌ Relaciones no lineales complejas → usar ML (XGBoost, Neural Networks)
❌ Muy pocos datos históricos → usar métodos más simples


PREGUNTA 2: ¿Cómo validarías que tu modelo de predicción es bueno?
-------------------------------------------------------------------
RESPUESTA:
Validación multi-nivel:

1. MÉTRICAS CUANTITATIVAS:
   - MAE, RMSE, MAPE (depende del contexto de negocio)
   - Para inventario: MAE es preferible (penaliza igual sobre/sub estimación)
   - Para pricing: MAPE permite comparar entre productos

2. VALIDACIÓN TEMPORAL:
   - Train/Test split temporal (NO aleatorio)
   - Walk-forward validation (entrenar con ventana móvil)
   - Backtesting: simular predicciones en múltiples períodos pasados

3. ANÁLISIS DE RESIDUALES:
   - Residuales deben ser ruido blanco (no correlacionados)
   - Test Ljung-Box para autocorrelación
   - Gráfica Q-Q para normalidad

4. VALIDACIÓN DE NEGOCIO:
   - ¿El error es aceptable para la operación?
   - ¿Qué cuesta un falso positivo vs falso negativo?
   - Para perecederos: subestimar es peor (desabasto)


PREGUNTA 3: ¿Cómo manejarías datos faltantes en series temporales?
-------------------------------------------------------------------
RESPUESTA:
Estrategias según el contexto:

1. INTERPOLACIÓN LINEAL:
   - Para gaps pequeños (<5% datos)
   - Asume cambio gradual entre puntos conocidos
   - df.interpolate(method='linear')

2. FORWARD/BACKWARD FILL:
   - Si valor cambia poco (inventario, temperatura)
   - ffill(): usa último valor conocido
   - bfill(): usa siguiente valor conocido

3. IMPUTACIÓN ESTACIONAL:
   - Usar promedio del mismo día de semana
   - Útil para patrones semanales fuertes

4. MODELOS PREDICTIVOS:
   - KNN, MICE (Multiple Imputation)
   - Para gaps grandes o patrones complejos

5. NO HACER NADA:
   - Si datos faltantes tienen significado (ej: no hubo ventas ese día = 0)

En nuestro caso (Comercial Joseco):
- Días sin ventas → 0 (no es dato faltante, es ausencia de actividad)


PREGUNTA 4: ¿Qué harías si las predicciones de SARIMA no son buenas?
---------------------------------------------------------------------
RESPUESTA:
Plan de diagnóstico y mejora:

1. DIAGNÓSTICO:
   a) Revisar supuestos:
      - ¿Serie es realmente estacionaria?
      - ¿Hay outliers afectando el modelo?
      - ¿Cambio estructural (ej: pandemia)?

   b) Análisis de residuales:
      - Si hay patrón → modelo no captura algo importante
      - Usar plot_diagnostics() de statsmodels

2. MEJORAS EN SARIMA:
   a) Grid search de parámetros:
      - Probar combinaciones (p,d,q)(P,D,Q,s)
      - Usar AIC/BIC para seleccionar mejor

   b) SARIMAX (con variables exógenas):
      - Agregar variables externas (clima, promociones, días festivos)

3. MODELOS ALTERNATIVOS:
   a) Prophet (Facebook):
      - Mejor para múltiples estacionalidades
      - Maneja días festivos automáticamente

   b) LSTM (Deep Learning):
      - Si hay muchos datos (>10K observaciones)
      - Captura relaciones no lineales

   c) Ensemble:
      - Combinar SARIMA + ML
      - Promediar predicciones de múltiples modelos

4. INGENIERÍA DE FEATURES:
   - Crear variables: día de semana, mes, promociones, clima
   - Usar modelos de ML (XGBoost, Random Forest)


PREGUNTA 5: ¿Cómo explicarías el modelo a un stakeholder no técnico?
---------------------------------------------------------------------
RESPUESTA:
"Este modelo funciona como una calculadora inteligente que aprende de la historia.

Imagina que quieres predecir cuántos tomates venderemos la próxima semana:

1. MIRA EL PASADO:
   El modelo analiza nuestras ventas de los últimos 2 años y encuentra patrones:
   - 'Los lunes vendemos 20% más que los domingos'
   - 'En verano vendemos 30% más que en invierno'
   - 'Cuando el mes pasado vendimos mucho, este mes también'

2. APRENDE PATRONES:
   Identifica 3 cosas:
   - Tendencia: ¿Estamos creciendo o bajando?
   - Estacionalidad: ¿Qué días/meses vendemos más?
   - Variaciones: ¿Qué es normal vs inusual?

3. PREDICE:
   Combina estos patrones para decir: 'La próxima semana venderemos ~2,500 kg'

4. SE EQUIVOCA UN POCO:
   No es perfecto (se equivoca en promedio 15%), PERO:
   - Mejor que adivinar
   - Mejor que usar solo el promedio
   - Nos ayuda a no quedarnos sin producto o tener mucho desperdicio

BENEFICIO: Podemos comprar la cantidad correcta a proveedores, evitando:
- Perder ventas por falta de producto
- Tirar producto caducado
"

================================================================================
"""

print("\n" + "="*80)
print("📚 PREGUNTAS DE ENTREVISTA INCLUIDAS EN EL CÓDIGO")
print("="*80)
print("Ver sección final del código para 5 preguntas con respuestas detalladas")
print("="*80)
