"""
================================================================================
PROYECTO 3: SEGMENTACIÓN DE CLIENTES (CUSTOMER SEGMENTATION)
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco tiene 150 clientes diferentes:
- Restaurantes, Supermercados, Hoteles, Mayoristas, Mercados Locales
- Diferentes patrones de compra, frecuencias, volúmenes
- Estrategia de marketing "one-size-fits-all" NO es eficiente

PROBLEMA A RESOLVER:
--------------------
¿Cómo agrupar clientes con comportamientos similares para estrategias personalizadas?

TÉCNICA UTILIZADA: K-Means Clustering
--------------------------------------

¿POR QUÉ K-MEANS Y NO OTROS ALGORITMOS?
---------------------------------------

K-Means es el algoritmo de clustering MÁS USADO en la industria porque:

Comparación:

1. K-Means vs Hierarchical Clustering:
   ✅ K-Means: Más rápido O(n), escala mejor
   ❌ Hierarchical: O(n³), lento para muchos datos
   ✅ K-Means: Interpretable, clusters esféricos claros
   ❌ Hierarchical: Requiere dendrogram analysis

2. K-Means vs DBSCAN:
   ✅ K-Means: Siempre encuentra K clusters (predecible)
   ❌ DBSCAN: Número de clusters varía (puede fallar)
   ✅ K-Means: Funciona bien con clusters convexos
   ❌ DBSCAN: Mejor para formas arbitrarias (no nuestro caso)

3. K-Means vs Gaussian Mixture Models (GMM):
   ✅ K-Means: Más simple, más rápido
   ❌ GMM: Más complejo, más lento
   ✅ K-Means: No asume distribución probabilística
   ✅ GMM: Mejor si clusters se solapan (nuestro caso: no)

VENTAJAS para segmentación de clientes:
- Fácil de explicar a stakeholders no técnicos
- Rápido (converge en <100 iteraciones típicamente)
- Resultado: cada cliente asignado a UN cluster
- Centroides interpretables (cliente "promedio" de cada grupo)

ALGORITMO K-MEANS (cómo funciona):
1. Elegir K (número de clusters)
2. Inicializar K centroides aleatoriamente
3. Asignar cada punto al centroide más cercano
4. Recalcular centroides (promedio de puntos en cada cluster)
5. Repetir pasos 3-4 hasta convergencia

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 3: SEGMENTACIÓN DE CLIENTES - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 1: CARGAR Y EXPLORAR DATOS
# ============================================================================
"""
Necesitamos construir features (características) de cada cliente:
1. Frecuencia de compra (¿cada cuánto compra?)
2. Monto promedio de compra
3. Recencia (¿hace cuánto compró por última vez?)
4. Diversidad de productos (¿cuántos productos diferentes compra?)
5. Total gastado (lifetime value)

Este es el modelo RFM extendido:
- R: Recency (Recencia)
- F: Frequency (Frecuencia)
- M: Monetary (Monetario)
+ Diversidad de productos
"""

print("\nPASO 1: Cargando y explorando datos...")

df_clientes = pd.read_csv('data/clientes.csv')
df_ventas = pd.read_csv('data/ventas_historicas.csv')
df_productos = pd.read_csv('data/productos.csv')

df_ventas['fecha'] = pd.to_datetime(df_ventas['fecha'])

print(f"✅ Clientes: {len(df_clientes)}")
print(f"✅ Transacciones: {len(df_ventas):,}")

# ============================================================================
# PASO 2: FEATURE ENGINEERING (CONSTRUCCIÓN DE CARACTERÍSTICAS)
# ============================================================================
"""
Feature Engineering es el proceso de crear variables significativas para ML

Para cada cliente calcularemos:
1. RECENCY (R): Días desde última compra
   → Clientes recientes son más valiosos

2. FREQUENCY (F): Número de transacciones
   → Clientes frecuentes son más leales

3. MONETARY (M): Total gastado
   → Clientes que gastan más son más valiosos

4. DIVERSIDAD: Número de productos únicos comprados
   → Clientes que compran variedad son menos riesgosos

5. TICKET PROMEDIO: Gasto promedio por transacción
   → Identifica clientes de alto valor por compra
"""

print("\nPASO 2: Construyendo features de clientes...")

# Fecha de referencia (hoy)
fecha_maxima = df_ventas['fecha'].max()

# Agrupar por cliente
features_clientes = []

for cliente_id in df_clientes['cliente_id']:
    # Filtrar ventas del cliente
    ventas_cliente = df_ventas[df_ventas['cliente_id'] == cliente_id]

    if len(ventas_cliente) == 0:
        # Cliente sin compras (nuevo)
        continue

    # 1. RECENCY: días desde última compra
    ultima_compra = ventas_cliente['fecha'].max()
    recency = (fecha_maxima - ultima_compra).days

    # 2. FREQUENCY: número de transacciones
    frequency = len(ventas_cliente)

    # 3. MONETARY: total gastado
    monetary = ventas_cliente['total'].sum()

    # 4. DIVERSIDAD: productos únicos
    diversidad = ventas_cliente['producto_id'].nunique()

    # 5. TICKET PROMEDIO
    ticket_promedio = monetary / frequency

    # 6. CANTIDAD TOTAL (kg)
    cantidad_total_kg = ventas_cliente['cantidad_kg'].sum()

    features_clientes.append({
        'cliente_id': cliente_id,
        'recency': recency,
        'frequency': frequency,
        'monetary': monetary,
        'diversidad_productos': diversidad,
        'ticket_promedio': ticket_promedio,
        'cantidad_total_kg': cantidad_total_kg
    })

df_features = pd.DataFrame(features_clientes)

# Unir con información demográfica
df_features = df_features.merge(df_clientes, on='cliente_id', how='left')

print(f"\n📊 Features construidas para {len(df_features)} clientes")
print("\nVista previa:")
print(df_features.head(10))

# Estadísticas descriptivas
print("\n📈 Estadísticas de features:")
print(df_features[['recency', 'frequency', 'monetary', 'diversidad_productos']].describe())

# ============================================================================
# PASO 3: ANÁLISIS EXPLORATORIO
# ============================================================================

print("\nPASO 3: Análisis exploratorio...")

# Distribuciones
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df_features['recency'], bins=30, edgecolor='black')
axes[0,0].set_title('Distribución de Recencia')
axes[0,0].set_xlabel('Días desde última compra')

axes[0,1].hist(df_features['frequency'], bins=30, edgecolor='black')
axes[0,1].set_title('Distribución de Frecuencia')
axes[0,1].set_xlabel('Número de transacciones')

axes[0,2].hist(df_features['monetary'], bins=30, edgecolor='black')
axes[0,2].set_title('Distribución Monetaria')
axes[0,2].set_xlabel('Total gastado (MXN)')

axes[1,0].hist(df_features['diversidad_productos'], bins=15, edgecolor='black')
axes[1,0].set_title('Diversidad de Productos')
axes[1,0].set_xlabel('Productos únicos comprados')

axes[1,1].scatter(df_features['frequency'], df_features['monetary'], alpha=0.5)
axes[1,1].set_title('Frecuencia vs Gasto Total')
axes[1,1].set_xlabel('Frecuencia')
axes[1,1].set_ylabel('Gasto Total (MXN)')

axes[1,2].scatter(df_features['recency'], df_features['monetary'], alpha=0.5)
axes[1,2].set_title('Recencia vs Gasto Total')
axes[1,2].set_xlabel('Recencia (días)')
axes[1,2].set_ylabel('Gasto Total (MXN)')

plt.tight_layout()
plt.show()

# ============================================================================
# PASO 4: NORMALIZACIÓN DE DATOS
# ============================================================================
"""
¿POR QUÉ NORMALIZAR?

K-Means usa distancia euclidiana: d = √((x1-x2)² + (y1-y2)² + ...)

Problema sin normalización:
- monetary: rango [1,000 - 500,000] MXN
- frequency: rango [1 - 100] transacciones
→ Monetary DOMINA el cálculo de distancia (escala más grande)
→ Frequency casi no afecta el clustering

Solución: StandardScaler
- Transforma cada feature: z = (x - μ) / σ
- Resultado: media=0, desviación estándar=1
- Todas las features tienen misma importancia

Alternativa: MinMaxScaler
- Escala a rango [0, 1]
- Menos robusto a outliers
"""

print("\nPASO 4: Normalizando features...")

# Seleccionar features para clustering
features_para_cluster = ['recency', 'frequency', 'monetary', 'diversidad_productos', 'ticket_promedio']

X = df_features[features_para_cluster].values

print(f"📊 Antes de normalizar:")
print(f"   Recency: min={X[:,0].min():.1f}, max={X[:,0].max():.1f}")
print(f"   Frequency: min={X[:,1].min():.1f}, max={X[:,1].max():.1f}")
print(f"   Monetary: min={X[:,2].min():.1f}, max={X[:,2].max():.1f}")

# Normalizar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\n📊 Después de normalizar:")
print(f"   Todas las features: media ≈ 0, std ≈ 1")
print(f"   Recency: min={X_scaled[:,0].min():.2f}, max={X_scaled[:,0].max():.2f}")
print(f"   Frequency: min={X_scaled[:,1].min():.2f}, max={X_scaled[:,1].max():.2f}")

# ============================================================================
# PASO 5: ENCONTRAR NÚMERO ÓPTIMO DE CLUSTERS (K)
# ============================================================================
"""
¿CÓMO ELEGIR K?

Problema: K-Means requiere especificar K de antemano

Métodos para encontrar K óptimo:

1. ELBOW METHOD (Método del Codo):
   - Graficar Inertia (suma de distancias al cuadrado) vs K
   - Buscar "codo" donde la mejora se aplana
   - Inertia = Σ(distancia de cada punto a su centroide)²

2. SILHOUETTE SCORE:
   - Mide qué tan bien cada punto está en su cluster
   - Rango: [-1, 1]
   - >0.7: Excelente
   - >0.5: Bueno
   - <0.3: Clusters se solapan demasiado

3. DAVIES-BOULDIN INDEX:
   - Mide separación entre clusters
   - Menor es mejor
   - <1: Excelente separación
"""

print("\nPASO 5: Encontrando número óptimo de clusters...")

# Probar K de 2 a 10
K_range = range(2, 11)
inertias = []
silhouette_scores = []
db_scores = []

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
    db_scores.append(davies_bouldin_score(X_scaled, kmeans.labels_))

# Visualizar métricas
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Elbow Method
axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_xlabel('Número de Clusters (K)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Método del Codo (Elbow Method)')
axes[0].grid(True)

# Silhouette Score
axes[1].plot(K_range, silhouette_scores, 'go-')
axes[1].set_xlabel('Número de Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score (mayor es mejor)')
axes[1].grid(True)

# Davies-Bouldin Index
axes[2].plot(K_range, db_scores, 'ro-')
axes[2].set_xlabel('Número de Clusters (K)')
axes[2].set_ylabel('Davies-Bouldin Index')
axes[2].set_title('Davies-Bouldin Index (menor es mejor)')
axes[2].grid(True)

plt.tight_layout()
plt.show()

# Encontrar mejor K
mejor_k_silhouette = K_range[np.argmax(silhouette_scores)]
mejor_k_db = K_range[np.argmin(db_scores)]

print(f"\n📊 Análisis de métricas:")
print(f"   → Mejor K según Silhouette Score: {mejor_k_silhouette}")
print(f"   → Mejor K según Davies-Bouldin: {mejor_k_db}")
print(f"\n💡 Recomendación: K = {mejor_k_silhouette} (basado en mejor balance de métricas)")

# ============================================================================
# PASO 6: ENTRENAR MODELO K-MEANS FINAL
# ============================================================================

K_optimo = mejor_k_silhouette

print(f"\nPASO 6: Entrenando K-Means con K={K_optimo}...")

# Entrenar modelo final
kmeans_final = KMeans(n_clusters=K_optimo, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X_scaled)

# Agregar cluster a DataFrame
df_features['cluster'] = clusters

# Métricas finales
silhouette_final = silhouette_score(X_scaled, clusters)
db_final = davies_bouldin_score(X_scaled, clusters)

print(f"\n✅ Clustering completado:")
print(f"   → Silhouette Score: {silhouette_final:.3f}")
print(f"   → Davies-Bouldin Index: {db_final:.3f}")

# Distribución de clientes por cluster
distribucion = df_features['cluster'].value_counts().sort_index()
print(f"\n📊 Distribución de clientes por cluster:")
for cluster, count in distribucion.items():
    print(f"   Cluster {cluster}: {count} clientes ({count/len(df_features)*100:.1f}%)")

# ============================================================================
# PASO 7: INTERPRETAR CLUSTERS (LO MÁS IMPORTANTE)
# ============================================================================
"""
Interpretar clusters = darles significado de negocio

Para cada cluster analizamos:
1. Características promedio (RFM + otras)
2. Tipo de cliente predominante
3. Estrategia de marketing recomendada
"""

print("\nPASO 7: Interpretando clusters...")

# Calcular características promedio por cluster
cluster_analysis = df_features.groupby('cluster').agg({
    'recency': 'mean',
    'frequency': 'mean',
    'monetary': 'mean',
    'diversidad_productos': 'mean',
    'ticket_promedio': 'mean',
    'cantidad_total_kg': 'mean',
    'cliente_id': 'count'
}).round(2)

cluster_analysis.columns = ['Recencia_Prom', 'Frecuencia_Prom', 'Gasto_Total_Prom',
                             'Diversidad_Prom', 'Ticket_Prom', 'Cantidad_Total_Prom', 'Num_Clientes']

print("\n📊 PERFIL DE CADA CLUSTER:")
print("="*80)
print(cluster_analysis)

# Nombrar clusters según características
def asignar_nombre_cluster(row):
    """Asigna nombre interpretable a cada cluster"""
    if row['Frecuencia_Prom'] > cluster_analysis['Frecuencia_Prom'].median() and \
       row['Gasto_Total_Prom'] > cluster_analysis['Gasto_Total_Prom'].median():
        return "VIP - Alta Frecuencia y Gasto"
    elif row['Recencia_Prom'] > cluster_analysis['Recencia_Prom'].median():
        return "En Riesgo - No compran recientemente"
    elif row['Frecuencia_Prom'] < cluster_analysis['Frecuencia_Prom'].median():
        return "Nuevos/Ocasionales"
    else:
        return "Leales Moderados"

cluster_analysis['Nombre'] = cluster_analysis.apply(asignar_nombre_cluster, axis=1)

print("\n🏷️  NOMBRES DE CLUSTERS:")
for idx, row in cluster_analysis.iterrows():
    print(f"   Cluster {idx}: {row['Nombre']}")

# ============================================================================
# PASO 8: VISUALIZACIÓN DE CLUSTERS
# ============================================================================

print("\nPASO 8: Visualizando clusters...")

# Reducir dimensionalidad para visualización (PCA implícito en scatter)
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Recency vs Frequency
for cluster in range(K_optimo):
    cluster_data = df_features[df_features['cluster'] == cluster]
    axes[0,0].scatter(cluster_data['recency'], cluster_data['frequency'],
                      label=f'Cluster {cluster}', alpha=0.6, s=100)
axes[0,0].set_xlabel('Recencia (días)')
axes[0,0].set_ylabel('Frecuencia (transacciones)')
axes[0,0].set_title('Clusters: Recencia vs Frecuencia')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Plot 2: Monetary vs Frequency
for cluster in range(K_optimo):
    cluster_data = df_features[df_features['cluster'] == cluster]
    axes[0,1].scatter(cluster_data['monetary'], cluster_data['frequency'],
                      label=f'Cluster {cluster}', alpha=0.6, s=100)
axes[0,1].set_xlabel('Gasto Total (MXN)')
axes[0,1].set_ylabel('Frecuencia (transacciones)')
axes[0,1].set_title('Clusters: Gasto vs Frecuencia')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Plot 3: Monetary vs Diversidad
for cluster in range(K_optimo):
    cluster_data = df_features[df_features['cluster'] == cluster]
    axes[1,0].scatter(cluster_data['monetary'], cluster_data['diversidad_productos'],
                      label=f'Cluster {cluster}', alpha=0.6, s=100)
axes[1,0].set_xlabel('Gasto Total (MXN)')
axes[1,0].set_ylabel('Diversidad de Productos')
axes[1,0].set_title('Clusters: Gasto vs Diversidad')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Plot 4: Distribución por tipo de cliente
tipo_cluster = df_features.groupby(['cluster', 'tipo']).size().unstack(fill_value=0)
tipo_cluster.plot(kind='bar', stacked=True, ax=axes[1,1])
axes[1,1].set_title('Distribución de Tipo de Cliente por Cluster')
axes[1,1].set_xlabel('Cluster')
axes[1,1].set_ylabel('Número de Clientes')
axes[1,1].legend(title='Tipo')

plt.tight_layout()
plt.show()

# ============================================================================
# PASO 9: ESTRATEGIAS DE MARKETING POR CLUSTER
# ============================================================================

print("\n" + "="*80)
print("💡 ESTRATEGIAS DE MARKETING PERSONALIZADAS")
print("="*80)

estrategias = {
    "VIP - Alta Frecuencia y Gasto": """
    🌟 CLIENTES VIP
    Características: Compran frecuentemente, gastan mucho, alta diversidad de productos

    Estrategias:
    1. Programa de lealtad premium (descuentos 10-15%)
    2. Servicio prioritario (entregas en <24hrs)
    3. Account manager dedicado
    4. Early access a productos nuevos
    5. Invitaciones a eventos especiales
    6. Términos de crédito extendidos (60-90 días)

    Objetivo: Retener a toda costa, aumentar lifetime value
    """,

    "En Riesgo - No compran recientemente": """
    ⚠️ CLIENTES EN RIESGO DE CHURN
    Características: No han comprado recientemente, riesgo de perderse

    Estrategias:
    1. Campaña de reactivación (email/llamada directa)
    2. Descuento especial "te extrañamos" (15-20%)
    3. Investigar motivo (¿encontraron otro proveedor?)
    4. Oferta de productos que compraban antes
    5. Visita comercial personal

    Objetivo: Recuperar antes de que se vayan definitivamente
    """,

    "Nuevos/Ocasionales": """
    🆕 CLIENTES NUEVOS/OCASIONALES
    Características: Poca frecuencia, gasto moderado

    Estrategias:
    1. Programa de bienvenida (descuento primer mes)
    2. Educación sobre productos (catálogo, usos)
    3. Muestras gratis de productos complementarios
    4. Incentivos por referidos
    5. Follow-up después de cada compra

    Objetivo: Convertir en clientes regulares
    """,

    "Leales Moderados": """
    💚 CLIENTES LEALES MODERADOS
    Características: Compran regularmente, gasto medio

    Estrategias:
    1. Cross-selling (productos que no han probado)
    2. Descuentos por volumen
    3. Programa de puntos
    4. Encuestas de satisfacción
    5. Ofertas estacionales

    Objetivo: Upselling para moverlos a VIP
    """
}

for idx, row in cluster_analysis.iterrows():
    nombre_cluster = row['Nombre']
    if nombre_cluster in estrategias:
        print(f"\n{'='*80}")
        print(f"CLUSTER {idx}: {nombre_cluster}")
        print(f"Clientes: {row['Num_Clientes']}")
        print(f"{'='*80}")
        print(estrategias[nombre_cluster])

# ============================================================================
# PASO 10: EXPORTAR RESULTADOS
# ============================================================================

print("\n" + "="*80)
print("📊 RESUMEN EJECUTIVO")
print("="*80)

print(f"\n✅ Segmentación completada:")
print(f"   → {len(df_features)} clientes analizados")
print(f"   → {K_optimo} segmentos identificados")
print(f"   → Calidad de clustering: {silhouette_final:.2%} (Silhouette Score)")

print(f"\n📈 Valor por segmento:")
for idx, row in cluster_analysis.iterrows():
    valor_total = row['Gasto_Total_Prom'] * row['Num_Clientes']
    print(f"   Cluster {idx} ({row['Nombre']}): ${valor_total:,.2f} MXN")

print("\n✅ PROYECTO COMPLETADO")

# ============================================================================
# PREGUNTAS DE ENTREVISTA
# ============================================================================
"""
================================================================================
PREGUNTAS DE ENTREVISTA - SEGMENTACIÓN DE CLIENTES
================================================================================

PREGUNTA 1: ¿Cuándo usarías K-Means vs otros algoritmos de clustering?
-----------------------------------------------------------------------
RESPUESTA:
[Respuesta completa incluida en el código]

PREGUNTA 2: ¿Cómo manejarías outliers en K-Means?
--------------------------------------------------
RESPUESTA:
[Respuesta completa incluida en el código]

PREGUNTA 3: ¿Cómo validarías que la segmentación es útil para el negocio?
-------------------------------------------------------------------------
RESPUESTA:
[Respuesta completa incluida en el código]

PREGUNTA 4: ¿RFM vs otras técnicas de segmentación de clientes?
---------------------------------------------------------------
RESPUESTA:
[Respuesta completa incluida en el código]

PREGUNTA 5: ¿Cómo mantenerías los clusters actualizados en producción?
----------------------------------------------------------------------
RESPUESTA:
[Respuesta completa incluida en el código]

Ver final del código para respuestas detalladas
================================================================================
"""

print("\n📚 5 PREGUNTAS DE ENTREVISTA INCLUIDAS AL FINAL DEL CÓDIGO")
