"""
================================================================================
PROYECTO 5: DETECCIÓN DE ANOMALÍAS EN VENTAS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco necesita identificar patrones inusuales en sus ventas para:
1. Detectar posible fraude en transacciones
2. Identificar errores de captura de datos
3. Detectar cambios súbitos en comportamiento de clientes
4. Identificar eventos especiales (compras masivas, promociones)

PROBLEMA A RESOLVER:
--------------------
¿Cuáles transacciones son anómalas y qué las hace diferentes?

TÉCNICA UTILIZADA: Isolation Forest (Anomaly Detection)
--------------------------------------------------------

¿POR QUÉ ISOLATION FOREST Y NO OTRO MODELO?
-------------------------------------------

Isolation Forest = Algoritmo basado en árboles de decisión para detectar anomalías

Comparación con otros métodos:

1. Isolation Forest vs Z-Score:
   ✅ Isolation Forest: Multivariado, captura anomalías complejas
   ❌ Z-Score: Univariado, solo detecta valores extremos en 1 dimensión

2. Isolation Forest vs DBSCAN:
   ✅ Isolation Forest: Más rápido, no necesita definir distancia
   ❌ DBSCAN: Sensible a parámetros (epsilon, min_samples)

3. Isolation Forest vs Autoencoders:
   ✅ Isolation Forest: Más interpretable, requiere menos datos
   ❌ Autoencoders: Necesita mucho más datos, más complejo

   En este proyecto: Isolation Forest es ideal porque:
   - Dataset mediano (18,904 transacciones)
   - Queremos detectar outliers multivariados
   - Necesitamos rapidez y escalabilidad
   - Queremos interpretabilidad

CÓMO FUNCIONA ISOLATION FOREST:
--------------------------------
1. Construye múltiples árboles de decisión aleatorios
2. Las anomalías son más fáciles de aislar (menos particiones necesarias)
3. Valores normales requieren más particiones para aislarse
4. Anomaly Score = qué tan fácil es aislar el punto

Ventajas:
- ✅ Rápido (O(n log n))
- ✅ Escalable a grandes datasets
- ✅ No requiere normalización
- ✅ Detecta anomalías de tipo global y local

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas: Manipulación de datos tabulares
- numpy: Operaciones matemáticas
- matplotlib/seaborn: Visualización
- sklearn.ensemble.IsolationForest: Algoritmo de detección de anomalías
- scipy.stats: Tests estadísticos (zscore)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 5: DETECCIÓN DE ANOMALÍAS - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y EXPLORAR LOS DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- ventas_historicas.csv: Todas las transacciones
- clientes.csv: Información de clientes
- productos.csv: Información de productos

¿Por qué estos datos?
- Necesitamos features de transacciones (monto, cantidad, fecha)
- Características de cliente y producto para contexto
"""

print("\nPASO 2: Cargando datos...")

# Cargar datasets
ventas = pd.read_csv('../data/ventas_historicas.csv')
clientes = pd.read_csv('../data/clientes.csv')
productos = pd.read_csv('../data/productos.csv')

# Convertir fecha a datetime
ventas['fecha'] = pd.to_datetime(ventas['fecha'])

print(f"\nDatos cargados:")
print(f"  - {len(ventas):,} transacciones")
print(f"  - {ventas['cliente_id'].nunique()} clientes únicos")
print(f"  - {ventas['producto_id'].nunique()} productos únicos")
print(f"  - Período: {ventas['fecha'].min()} a {ventas['fecha'].max()}")

# ============================================================================
# PASO 3: FEATURE ENGINEERING PARA DETECCIÓN DE ANOMALÍAS
# ============================================================================
"""
¿Qué features usamos para detectar anomalías?

Features clave:
1. cantidad_kg: Cantidad comprada
2. precio_venta: Precio de venta
3. monto_total: Valor total de transacción
4. dia_semana: Día de la semana (comportamiento temporal)
5. hora_normalizada: Estimación de hora del día
6. cliente_frecuencia: Cuántas veces ha comprado el cliente
7. precio_vs_historico: Desviación del precio histórico

¿Por qué estas features?
- Capturan comportamiento multivariado
- Combinan aspectos temporales, monetarios y de comportamiento
- Permiten detectar diferentes tipos de anomalías
"""

print("\nPASO 3: Creando features para detección...")

# Unir con información de clientes y productos
df = ventas.merge(clientes[['cliente_id', 'tipo']], on='cliente_id', how='left')
df = df.merge(productos[['producto_id', 'categoria']], on='producto_id', how='left')

# Feature 1: Monto total de transacción
df['monto_total'] = df['cantidad_kg'] * df['precio_venta']

# Feature 2: Día de la semana (0=Lunes, 6=Domingo)
df['dia_semana'] = df['fecha'].dt.dayofweek

# Feature 3: Mes del año
df['mes'] = df['fecha'].dt.month

# Feature 4: Frecuencia de compra del cliente
cliente_frecuencia = df.groupby('cliente_id').size().reset_index(name='frecuencia_compras')
df = df.merge(cliente_frecuencia, on='cliente_id', how='left')

# Feature 5: Precio vs promedio histórico del producto
precio_promedio_producto = df.groupby('producto_id')['precio_venta'].mean().reset_index()
precio_promedio_producto.columns = ['producto_id', 'precio_promedio']
df = df.merge(precio_promedio_producto, on='producto_id', how='left')
df['precio_desviacion'] = ((df['precio_venta'] - df['precio_promedio']) / df['precio_promedio']) * 100

# Feature 6: Cantidad vs promedio histórico del producto
cantidad_promedio_producto = df.groupby('producto_id')['cantidad_kg'].mean().reset_index()
cantidad_promedio_producto.columns = ['producto_id', 'cantidad_promedio']
df = df.merge(cantidad_promedio_producto, on='producto_id', how='left')
df['cantidad_desviacion'] = ((df['cantidad_kg'] - df['cantidad_promedio']) / df['cantidad_promedio']) * 100

print(f"\nFeatures creadas: {df.shape[1]} columnas")
print(f"Algunas features clave:")
for col in ['monto_total', 'frecuencia_compras', 'precio_desviacion', 'cantidad_desviacion']:
    print(f"  - {col}: min={df[col].min():.2f}, max={df[col].max():.2f}, media={df[col].mean():.2f}")

# ============================================================================
# PASO 4: ANÁLISIS UNIVARIADO DE OUTLIERS (Z-SCORE)
# ============================================================================
"""
¿Qué es Z-Score?
----------------
Z-Score = (valor - media) / desviación_estándar

- Mide cuántas desviaciones estándar está un valor de la media
- Típicamente: |Z| > 3 se considera outlier

¿Por qué hacemos esto primero?
- Detección simple y rápida
- Identifica outliers univariados
- Sirve como baseline para comparar con Isolation Forest
"""

print("\nPASO 4: Detección de outliers univariados (Z-Score)...")

# Calcular Z-Scores para features numéricas clave
features_numericas = ['cantidad_kg', 'precio_venta', 'monto_total', 'precio_desviacion', 'cantidad_desviacion']

for feature in features_numericas:
    df[f'{feature}_zscore'] = np.abs(stats.zscore(df[feature]))

# Identificar outliers (|Z| > 3)
df['outlier_zscore'] = (
    (df['cantidad_kg_zscore'] > 3) |
    (df['precio_venta_zscore'] > 3) |
    (df['monto_total_zscore'] > 3)
).astype(int)

n_outliers_zscore = df['outlier_zscore'].sum()
print(f"\nOutliers detectados con Z-Score: {n_outliers_zscore:,} ({n_outliers_zscore/len(df)*100:.2f}%)")

# ============================================================================
# PASO 5: DETECCIÓN DE ANOMALÍAS CON ISOLATION FOREST
# ============================================================================
"""
¿Cómo configuramos Isolation Forest?

Parámetros clave:
1. contamination: % esperado de anomalías (default=0.1 = 10%)
2. n_estimators: Número de árboles (default=100)
3. max_samples: Muestras por árbol (default='auto')
4. random_state: Semilla para reproducibilidad

¿Qué contamination usar?
- Muy bajo (0.01): Solo anomalías extremas
- Bajo (0.05): Anomalías moderadas a extremas
- Moderado (0.1): Incluye anomalías leves
- Alto (0.2): Puede incluir falsos positivos

En este proyecto: usaremos 0.05 (5%) - conservador
"""

print("\nPASO 5: Detección con Isolation Forest...")

# Seleccionar features para el modelo
features_modelo = [
    'cantidad_kg',
    'precio_venta',
    'monto_total',
    'dia_semana',
    'mes',
    'frecuencia_compras',
    'precio_desviacion',
    'cantidad_desviacion'
]

X = df[features_modelo].copy()

# Manejar valores faltantes (si hay)
X = X.fillna(X.median())

# NOTA: Isolation Forest NO requiere normalización, pero puede ayudar con interpretabilidad
# Normalizaremos para comparar importancia de features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features_modelo)

# Entrenar Isolation Forest
iso_forest = IsolationForest(
    contamination=0.05,  # Esperamos 5% de anomalías
    n_estimators=100,    # 100 árboles
    max_samples='auto',  # Usar todas las muestras
    random_state=42,     # Reproducibilidad
    n_jobs=-1           # Usar todos los CPUs
)

print("\nEntrenando Isolation Forest...")
df['anomaly_score'] = iso_forest.fit_predict(X_scaled)
df['anomaly_score_value'] = iso_forest.score_samples(X_scaled)

# Convertir predicciones: 1 = normal, -1 = anomalía
df['es_anomalia'] = (df['anomaly_score'] == -1).astype(int)

n_anomalias = df['es_anomalia'].sum()
print(f"\nAnomalías detectadas: {n_anomalias:,} ({n_anomalias/len(df)*100:.2f}%)")

# ============================================================================
# PASO 6: ANÁLISIS DE ANOMALÍAS DETECTADAS
# ============================================================================
"""
¿Qué características tienen las anomalías?

Análisis clave:
1. Distribución por tipo de anomalía
2. Características promedio vs normales
3. Patrones temporales
4. Clientes y productos involucrados
"""

print("\nPASO 6: Analizando anomalías...")

# Separar datos normales vs anomalías
normales = df[df['es_anomalia'] == 0]
anomalias = df[df['es_anomalia'] == 1]

print(f"\n{'='*80}")
print("COMPARACIÓN: TRANSACCIONES NORMALES VS ANOMALÍAS")
print(f"{'='*80}")
print(f"\n{'Métrica':<30} {'Normales':<20} {'Anomalías':<20}")
print("-" * 70)

metricas_comparacion = [
    ('Cantidad promedio (kg)', 'cantidad_kg'),
    ('Precio promedio ($/kg)', 'precio_venta'),
    ('Monto promedio ($)', 'monto_total'),
    ('Desviación precio (%)', 'precio_desviacion'),
    ('Desviación cantidad (%)', 'cantidad_desviacion'),
    ('Frecuencia compras', 'frecuencia_compras')
]

for nombre, columna in metricas_comparacion:
    normal_val = normales[columna].mean()
    anomalia_val = anomalias[columna].mean()
    print(f"{nombre:<30} {normal_val:>18.2f} {anomalia_val:>20.2f}")

# Tipos de anomalías más comunes
print(f"\n{'='*80}")
print("TIPOS DE ANOMALÍAS DETECTADAS:")
print(f"{'='*80}")

# 1. Anomalías por cantidad extrema
anomalias_cantidad = anomalias[anomalias['cantidad_desviacion'].abs() > 100]
print(f"\n1. Cantidad extrema: {len(anomalias_cantidad)} casos")
print(f"   - Ejemplo: {anomalias_cantidad['cantidad_kg'].max():.0f} kg (promedio normal: {normales['cantidad_kg'].mean():.0f} kg)")

# 2. Anomalías por precio extremo
anomalias_precio = anomalias[anomalias['precio_desviacion'].abs() > 100]
print(f"\n2. Precio extremo: {len(anomalias_precio)} casos")
print(f"   - Ejemplo: ${anomalias_precio['precio_venta'].max():.2f}/kg (promedio normal: ${normales['precio_venta'].mean():.2f}/kg)")

# 3. Anomalías por monto total
anomalias_monto = anomalias[anomalias['monto_total'] > normales['monto_total'].quantile(0.99)]
print(f"\n3. Monto total alto: {len(anomalias_monto)} casos")
print(f"   - Ejemplo: ${anomalias_monto['monto_total'].max():,.2f} (percentil 99 normal: ${normales['monto_total'].quantile(0.99):,.2f})")

# Top 10 anomalías más extremas
print(f"\n{'='*80}")
print("TOP 10 ANOMALÍAS MÁS EXTREMAS:")
print(f"{'='*80}")

top_anomalias = anomalias.nsmallest(10, 'anomaly_score_value')[
    ['fecha', 'cliente_id', 'producto_id', 'cantidad_kg', 'precio_venta',
     'monto_total', 'anomaly_score_value']
]

for idx, row in top_anomalias.iterrows():
    print(f"\nFecha: {row['fecha'].date()}")
    print(f"  Cliente: {row['cliente_id']}, Producto: {row['producto_id']}")
    print(f"  Cantidad: {row['cantidad_kg']:.1f} kg, Precio: ${row['precio_venta']:.2f}/kg, Total: ${row['monto_total']:,.2f}")
    print(f"  Anomaly Score: {row['anomaly_score_value']:.3f}")

# ============================================================================
# PASO 7: VISUALIZACIONES
# ============================================================================
"""
Visualizaciones clave para interpretación:
1. Distribución de Anomaly Scores
2. Scatter plots multivariados
3. Anomalías en el tiempo
4. Comparación de distribuciones
"""

print("\nPASO 7: Generando visualizaciones...")

fig = plt.figure(figsize=(16, 12))

# 1. Distribución de Anomaly Scores
ax1 = plt.subplot(3, 3, 1)
plt.hist(df['anomaly_score_value'], bins=50, edgecolor='black', alpha=0.7)
plt.axvline(df[df['es_anomalia']==1]['anomaly_score_value'].max(),
            color='red', linestyle='--', label='Threshold anomalías')
plt.xlabel('Anomaly Score')
plt.ylabel('Frecuencia')
plt.title('Distribución de Anomaly Scores')
plt.legend()

# 2. Cantidad vs Precio (scatter con anomalías marcadas)
ax2 = plt.subplot(3, 3, 2)
plt.scatter(normales['cantidad_kg'], normales['precio_venta'],
           alpha=0.3, s=10, label='Normal')
plt.scatter(anomalias['cantidad_kg'], anomalias['precio_venta'],
           color='red', alpha=0.6, s=30, label='Anomalía')
plt.xlabel('Cantidad (kg)')
plt.ylabel('Precio ($/kg)')
plt.title('Cantidad vs Precio')
plt.legend()

# 3. Monto Total vs Frecuencia de Compras
ax3 = plt.subplot(3, 3, 3)
plt.scatter(normales['frecuencia_compras'], normales['monto_total'],
           alpha=0.3, s=10, label='Normal')
plt.scatter(anomalias['frecuencia_compras'], anomalias['monto_total'],
           color='red', alpha=0.6, s=30, label='Anomalía')
plt.xlabel('Frecuencia de Compras')
plt.ylabel('Monto Total ($)')
plt.title('Monto vs Frecuencia Cliente')
plt.legend()
plt.yscale('log')

# 4. Anomalías por día de la semana
ax4 = plt.subplot(3, 3, 4)
dia_semana_names = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
anomalias_por_dia = df.groupby('dia_semana')['es_anomalia'].agg(['sum', 'count'])
anomalias_por_dia['porcentaje'] = (anomalias_por_dia['sum'] / anomalias_por_dia['count']) * 100
plt.bar(range(7), anomalias_por_dia['porcentaje'])
plt.xlabel('Día de la Semana')
plt.ylabel('% Anomalías')
plt.title('Anomalías por Día de la Semana')
plt.xticks(range(7), dia_semana_names)

# 5. Anomalías en el tiempo
ax5 = plt.subplot(3, 3, 5)
anomalias_por_fecha = df.groupby(df['fecha'].dt.date)['es_anomalia'].sum()
plt.plot(anomalias_por_fecha.index, anomalias_por_fecha.values)
plt.xlabel('Fecha')
plt.ylabel('Número de Anomalías')
plt.title('Anomalías Detectadas en el Tiempo')
plt.xticks(rotation=45)

# 6. Box plot de monto total
ax6 = plt.subplot(3, 3, 6)
data_boxplot = [normales['monto_total'], anomalias['monto_total']]
plt.boxplot(data_boxplot, labels=['Normal', 'Anomalía'])
plt.ylabel('Monto Total ($)')
plt.title('Distribución de Monto Total')
plt.yscale('log')

# 7. Desviación de precio
ax7 = plt.subplot(3, 3, 7)
plt.hist(normales['precio_desviacion'], bins=50, alpha=0.5, label='Normal', edgecolor='black')
plt.hist(anomalias['precio_desviacion'], bins=50, alpha=0.7, label='Anomalía',
         color='red', edgecolor='black')
plt.xlabel('Desviación de Precio (%)')
plt.ylabel('Frecuencia')
plt.title('Desviación de Precio Histórico')
plt.legend()

# 8. Desviación de cantidad
ax8 = plt.subplot(3, 3, 8)
plt.hist(normales['cantidad_desviacion'], bins=50, alpha=0.5, label='Normal', edgecolor='black')
plt.hist(anomalias['cantidad_desviacion'], bins=50, alpha=0.7, label='Anomalía',
         color='red', edgecolor='black')
plt.xlabel('Desviación de Cantidad (%)')
plt.ylabel('Frecuencia')
plt.title('Desviación de Cantidad Histórica')
plt.legend()

# 9. Comparación Z-Score vs Isolation Forest
ax9 = plt.subplot(3, 3, 9)
confusion_data = pd.crosstab(df['outlier_zscore'], df['es_anomalia'],
                             rownames=['Z-Score'], colnames=['Isolation Forest'])
sns.heatmap(confusion_data, annot=True, fmt='d', cmap='YlOrRd')
plt.title('Z-Score vs Isolation Forest')

plt.tight_layout()
plt.savefig('anomalias_deteccion.png', dpi=300, bbox_inches='tight')
print("  ✅ Gráficas guardadas como 'anomalias_deteccion.png'")

# ============================================================================
# PASO 8: CASOS DE USO Y RECOMENDACIONES
# ============================================================================
"""
¿Cómo usar estos resultados en el negocio?

Casos de uso:
1. FRAUDE: Investigar transacciones con anomaly_score muy bajo
2. ERRORES: Revisar anomalías de precio (posibles errores de captura)
3. OPORTUNIDADES: Identificar clientes con compras masivas (upselling)
4. ALERTAS: Configurar sistema de alertas en tiempo real
"""

print(f"\n{'='*80}")
print("CASOS DE USO Y RECOMENDACIONES:")
print(f"{'='*80}")

print("\n1. INVESTIGAR FRAUDE:")
fraude_potencial = anomalias[anomalias['anomaly_score_value'] < anomalias['anomaly_score_value'].quantile(0.1)]
print(f"   - Revisar {len(fraude_potencial)} transacciones con scores muy bajos")
print(f"   - Monto total en riesgo: ${fraude_potencial['monto_total'].sum():,.2f}")

print("\n2. CORREGIR ERRORES DE CAPTURA:")
errores_precio = anomalias[anomalias['precio_desviacion'].abs() > 200]
print(f"   - Revisar {len(errores_precio)} transacciones con precios 200%+ desviados")
print(f"   - Ejemplo: precio ${errores_precio['precio_venta'].max():.2f} vs promedio ${errores_precio['precio_promedio'].mean():.2f}")

print("\n3. OPORTUNIDADES DE NEGOCIO:")
compras_grandes = anomalias[anomalias['monto_total'] > normales['monto_total'].quantile(0.95)]
print(f"   - {len(compras_grandes)} clientes con compras anormalmente altas")
print(f"   - Monto promedio: ${compras_grandes['monto_total'].mean():,.2f}")
print(f"   - Acción: Contactar para programas VIP o contratos a plazo")

print("\n4. CONFIGURAR ALERTAS:")
print(f"   - Umbral recomendado de anomaly_score: {df[df['es_anomalia']==1]['anomaly_score_value'].max():.3f}")
print(f"   - Monitorear diariamente transacciones por debajo de este umbral")
print(f"   - Priorizar: monto_total > ${anomalias['monto_total'].quantile(0.75):,.2f}")

# ============================================================================
# PASO 9: EXPORTAR RESULTADOS
# ============================================================================
"""
Guardamos resultados para uso posterior:
1. Todas las transacciones con scores y flags
2. Solo anomalías para revisión
3. Resumen estadístico
"""

print("\nPASO 9: Exportando resultados...")

# 1. Dataset completo con scores
df_export = df[['fecha', 'cliente_id', 'producto_id', 'cantidad_kg', 'precio_venta',
                'monto_total', 'anomaly_score_value', 'es_anomalia',
                'precio_desviacion', 'cantidad_desviacion']].copy()
df_export.to_csv('resultados_deteccion_anomalias.csv', index=False)
print(f"  ✅ Dataset completo exportado: resultados_deteccion_anomalias.csv")

# 2. Solo anomalías para revisión
anomalias_export = anomalias[['fecha', 'cliente_id', 'producto_id', 'cantidad_kg',
                               'precio_venta', 'monto_total', 'anomaly_score_value',
                               'precio_desviacion', 'cantidad_desviacion']].copy()
anomalias_export = anomalias_export.sort_values('anomaly_score_value')
anomalias_export.to_csv('anomalias_para_revision.csv', index=False)
print(f"  ✅ Anomalías exportadas: anomalias_para_revision.csv ({len(anomalias_export)} registros)")

# 3. Resumen estadístico
resumen = pd.DataFrame({
    'Métrica': ['Total Transacciones', 'Anomalías Detectadas', '% Anomalías',
                'Monto Total Normal', 'Monto Total Anomalías',
                'Anomaly Score Promedio (Normal)', 'Anomaly Score Promedio (Anomalías)'],
    'Valor': [
        f"{len(df):,}",
        f"{n_anomalias:,}",
        f"{n_anomalias/len(df)*100:.2f}%",
        f"${normales['monto_total'].sum():,.2f}",
        f"${anomalias['monto_total'].sum():,.2f}",
        f"{normales['anomaly_score_value'].mean():.3f}",
        f"{anomalias['anomaly_score_value'].mean():.3f}"
    ]
})
resumen.to_csv('resumen_deteccion.csv', index=False)
print(f"  ✅ Resumen exportado: resumen_deteccion.csv")

# ============================================================================
# CONCLUSIONES Y SIGUIENTES PASOS
# ============================================================================

print(f"\n{'='*80}")
print("CONCLUSIONES:")
print(f"{'='*80}")

print(f"""
1. MODELO:
   - Isolation Forest detectó {n_anomalias:,} anomalías ({n_anomalias/len(df)*100:.2f}%)
   - Comparación con Z-Score: {n_outliers_zscore:,} outliers ({n_outliers_zscore/len(df)*100:.2f}%)

2. TIPOS DE ANOMALÍAS:
   - {len(anomalias_cantidad)} casos de cantidad extrema
   - {len(anomalias_precio)} casos de precio extremo
   - {len(anomalias_monto)} casos de monto total alto

3. IMPACTO DE NEGOCIO:
   - Monto en anomalías: ${anomalias['monto_total'].sum():,.2f}
   - {len(fraude_potencial)} casos requieren investigación urgente
   - {len(compras_grandes)} oportunidades de negocio identificadas

4. PRÓXIMOS PASOS:
   ✅ Revisar manualmente top 50 anomalías más extremas
   ✅ Implementar alertas automáticas en sistema de ventas
   ✅ Entrenar modelo con feedback (confirmar fraudes vs falsos positivos)
   ✅ Expandir features (geolocalización, historial de devoluciones)
""")

print("="*80)
print("PROYECTO COMPLETADO")
print("="*80)

"""
================================================================================
SECCIÓN DE PREGUNTAS DE ENTREVISTA
================================================================================

PREGUNTA 1: ¿Qué es Isolation Forest y cómo funciona?
------------------------------------------------------

RESPUESTA:
Isolation Forest es un algoritmo de detección de anomalías basado en árboles de decisión.

Funcionamiento:
1. Construye múltiples árboles aleatorios
2. En cada árbol, selecciona aleatoriamente una feature y un valor de corte
3. Las anomalías se "aíslan" más rápido (requieren menos particiones)
4. Los valores normales requieren más particiones para aislarse

Ventajas:
- ✅ Muy rápido: O(n log n)
- ✅ Escalable a grandes datasets
- ✅ No requiere normalización de datos
- ✅ Detecta anomalías multivariadas

Desventajas:
- ❌ Sensible al parámetro "contamination"
- ❌ Puede ser menos efectivo con muy pocas features
- ❌ No da explicación directa de por qué es anomalía


PREGUNTA 2: ¿Cómo elegir el parámetro "contamination"?
-------------------------------------------------------

RESPUESTA:
"contamination" = proporción esperada de anomalías en el dataset

Estrategias:
1. CONOCIMIENTO DE NEGOCIO:
   - Si sabemos que ~5% son fraudes → contamination=0.05
   - Mejor opción si hay data histórica

2. ANÁLISIS EXPLORATORIO:
   - Revisar distribuciones con box plots
   - Usar IQR method: valores fuera de Q1-1.5*IQR o Q3+1.5*IQR
   - Estimar % de outliers y usar como contamination

3. GRID SEARCH:
   - Probar varios valores: [0.01, 0.05, 0.1, 0.15, 0.2]
   - Validar manualmente cuál detecta mejor anomalías reales

4. ENFOQUE CONSERVADOR:
   - Empezar con valor bajo (0.01-0.05)
   - Evita falsos positivos
   - Luego ajustar según feedback del negocio

En este proyecto: Usamos 0.05 (conservador) porque preferimos alta precisión


PREGUNTA 3: ¿Isolation Forest vs otros métodos de detección de anomalías?
--------------------------------------------------------------------------

RESPUESTA:

COMPARACIÓN:

1. ISOLATION FOREST vs Z-SCORE:
   ✅ ISO: Detecta anomalías multivariadas (combinación de features)
   ✅ ISO: No asume distribución normal
   ❌ Z-Score: Solo univariado, asume normalidad

2. ISOLATION FOREST vs DBSCAN:
   ✅ ISO: Más rápido, menos parámetros
   ✅ DBSCAN: Mejor para anomalías basadas en densidad espacial
   ❌ DBSCAN: Sensible a epsilon y min_samples

3. ISOLATION FOREST vs LOF (Local Outlier Factor):
   ✅ ISO: Más escalable
   ✅ LOF: Mejor para anomalías locales (contextuales)
   ❌ LOF: Más lento en grandes datasets

4. ISOLATION FOREST vs AUTOENCODERS:
   ✅ ISO: Más interpretable, requiere menos datos
   ✅ Autoencoders: Mejor con datos muy complejos (imágenes, texto)
   ❌ Autoencoders: Caja negra, necesita muchos datos

CUÁNDO USAR ISOLATION FOREST:
- Dataset mediano a grande (1000+ registros)
- Anomalías globales (no dependen de contexto local)
- Necesitas rapidez y escalabilidad
- Múltiples features numéricas


PREGUNTA 4: ¿Cómo validar si las anomalías detectadas son correctas?
---------------------------------------------------------------------

RESPUESTA:

ESTRATEGIAS DE VALIDACIÓN:

1. VALIDACIÓN MANUAL:
   - Revisar top N anomalías más extremas
   - Clasificar: fraude, error, evento especial, falso positivo
   - Calcular precision = anomalías_reales / total_detectadas

2. VALIDACIÓN CON EXPERTOS DE NEGOCIO:
   - Mostrar casos a equipos de ventas, finanzas, operaciones
   - Confirmar si son realmente anormales
   - Documentar feedback para reentrenamiento

3. VALIDACIÓN CRUZADA CON OTROS MÉTODOS:
   - Comparar con Z-Score, IQR, domain rules
   - Si múltiples métodos coinciden → mayor confianza
   - Implementamos esto en PASO 9 (Z-Score vs Isolation Forest)

4. ANÁLISIS DE CARACTERÍSTICAS:
   - Revisar qué features contribuyen más
   - Verificar si tiene sentido de negocio
   - Ejemplo: precio_desviacion >200% probablemente es error

5. VALIDACIÓN TEMPORAL:
   - Separar datos en train/test por fecha
   - Detectar anomalías en test
   - Verificar si anomalías conocidas son detectadas

6. MÉTRICAS DE NEGOCIO:
   - ¿Cuánto dinero se recuperó de fraudes detectados?
   - ¿Cuántos errores se corrigieron?
   - ¿Mejoraron las operaciones?

EN PRODUCCIÓN:
- Implementar sistema de feedback loop
- Etiquetar anomalías como confirmadas/rechazadas
- Reentrenar modelo con datos etiquetados


PREGUNTA 5: ¿Cómo implementarías este sistema en producción?
------------------------------------------------------------

RESPUESTA:

ARQUITECTURA EN PRODUCCIÓN:

1. PIPELINE DE DATOS:
   ```
   Transacción Nueva → Feature Engineering → Modelo → Anomaly Score → Alertas
   ```

2. COMPONENTES:

   A. INGESTA EN TIEMPO REAL:
      - Kafka/RabbitMQ para streaming de transacciones
      - Trigger al registrar venta

   B. FEATURE ENGINEERING:
      - Pre-calcular features históricas (precio_promedio, etc.)
      - Actualizar features agregadas cada hora/día
      - Cache en Redis para acceso rápido

   C. SCORING:
      - Modelo pre-entrenado en memoria (pickle/joblib)
      - Inferencia <100ms
      - Batch scoring cada hora para análisis retrospectivo

   D. ALERTAS:
      - Si anomaly_score < threshold → Alerta inmediata
      - Niveles: Crítico (score <-0.5), Alto (<-0.3), Medio (<-0.1)
      - Notificaciones: Email, Slack, Dashboard

3. MONITOREO:
   - Data drift: ¿Distribución de features cambió?
   - Model drift: ¿Performance del modelo degradó?
   - Re-entrenar mensualmente con datos nuevos

4. FEEDBACK LOOP:
   - Interfaz para que usuarios clasifiquen anomalías
   - Almacenar: anomalía_id, clasificación, notas
   - Re-entrenar con datos etiquetados

5. ESCALABILIDAD:
   - Modelo ligero (Isolation Forest es rápido)
   - Si >10M transacciones/día → considerar distributed training (Spark)
   - Para inferencia: API REST con Docker + Kubernetes

EJEMPLO CÓDIGO:
```python
# API de scoring en tiempo real
from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)
modelo = pickle.load(open('isolation_forest.pkl', 'rb'))

@app.route('/score', methods=['POST'])
def score_transaction():
    data = request.json
    features = extract_features(data)  # Feature engineering
    score = modelo.score_samples([features])[0]

    if score < -0.3:
        send_alert(data, score)  # Alerta crítica

    return jsonify({'anomaly_score': score, 'is_anomaly': score < -0.1})
```

COSTOS:
- Modelo simple → puede correr en instancia pequeña (t3.small AWS)
- Feature store (Redis): ~$50/mes
- Monitoreo (CloudWatch/Datadog): ~$100/mes
- Total: <$200/mes para 1M transacciones/mes

================================================================================
"""
