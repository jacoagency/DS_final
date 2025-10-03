"""
================================================================================
PROYECTO 10: SISTEMA DE RECOMENDACIÓN DE PRODUCTOS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco quiere aumentar las ventas mediante recomendaciones personalizadas
a sus clientes, similar a "Los clientes que compraron X también compraron Y".

OBJETIVOS DE NEGOCIO:
1. Cross-selling: Recomendar productos complementarios
2. Up-selling: Sugerir productos premium a clientes que compran básicos
3. Personalización: Adaptar ofertas a preferencias de cada cliente
4. Retención: Mantener clientes comprometidos con nuevas sugerencias

PROBLEMA A RESOLVER:
--------------------
Dado un cliente o producto, ¿qué otros 5 productos deberíamos recomendar
para maximizar la probabilidad de compra?

TÉCNICA UTILIZADA: Collaborative Filtering + Content-Based Filtering
---------------------------------------------------------------------

¿POR QUÉ SISTEMAS DE RECOMENDACIÓN Y NO SOLO ANÁLISIS DE REGLAS?
----------------------------------------------------------------

Comparación con otros enfoques:

1. Collaborative Filtering vs Association Rules (Apriori):
   ✅ CF: Captura preferencias individuales, más personalizado
   ❌ Rules: Solo patrones globales, no personaliza por usuario

2. User-Based vs Item-Based Collaborative Filtering:
   ✅ Item-Based: Más escalable, más estable (productos no cambian tanto)
   ❌ User-Based: Mejor cuando usuarios > productos, menos estable

3. Collaborative vs Content-Based:
   ✅ Collaborative: Descubre patrones no obvios, no necesita features
   ❌ Content-Based: Requiere features de productos, menos serendipity

   En este proyecto: Hybrid (Collaborative + Content-Based) porque:
   - Tenemos tanto historial de compras (collaborative)
   - Como info de productos (content-based)
   - Hybrid combina lo mejor de ambos mundos

MÉTRICAS CLAVE:
--------------
- Precision@K: % de recomendaciones relevantes en top K
- Recall@K: % de productos relevantes que fueron recomendados
- Coverage: % de productos que el sistema puede recomendar
- Diversity: Qué tan diferentes son las recomendaciones entre sí
- Novelty: Qué tan sorprendentes son las recomendaciones

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas, numpy: Manipulación de datos
- sklearn: Similarity metrics, TF-IDF, metrics
- scipy.sparse: Matrices dispersas (eficientes para datos sparse)
- matplotlib/seaborn: Visualización
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*80)
print("PROYECTO 10: SISTEMA DE RECOMENDACIÓN - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y EXPLORAR LOS DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- ventas_historicas.csv: Quién compró qué (user-item interactions)
- productos.csv: Info de productos para content-based
- clientes.csv: Info de clientes para segmentación

¿Por qué estos datos?
- Collaborative Filtering: Basado en matriz usuario-producto
- Content-Based: Basado en similitud entre productos
- Hybrid: Combina ambos approaches
"""

print("\nPASO 2: Cargando datos...")

# Cargar datasets
productos_df = pd.read_csv('../data/productos.csv')
clientes_df = pd.read_csv('../data/clientes.csv')
ventas_df = pd.read_csv('../data/ventas_historicas.csv')

print(f"✅ Productos: {len(productos_df)}")
print(f"✅ Clientes: {len(clientes_df)}")
print(f"✅ Transacciones: {len(ventas_df)}")

# Convertir fechas
ventas_df['fecha'] = pd.to_datetime(ventas_df['fecha'])

# Merge para obtener info completa
ventas_completas = ventas_df.merge(
    productos_df[['producto_id', 'nombre', 'categoria', 'precio_kg']],
    on='producto_id'
).merge(
    clientes_df[['cliente_id', 'tipo_cliente', 'region']],
    on='cliente_id'
)

print("\n📊 Información de datos:")
print(f"   • Total clientes únicos: {ventas_completas['cliente_id'].nunique()}")
print(f"   • Total productos únicos: {ventas_completas['producto_id'].nunique()}")
print(f"   • Compras por cliente (promedio): {ventas_completas.groupby('cliente_id').size().mean():.1f}")
print(f"   • Compras por producto (promedio): {ventas_completas.groupby('producto_id').size().mean():.1f}")

# Sparsity de la matriz
total_posibles = ventas_completas['cliente_id'].nunique() * ventas_completas['producto_id'].nunique()
total_reales = len(ventas_completas)
sparsity = (1 - total_reales / total_posibles) * 100

print(f"\n🔢 Sparsity de la matriz: {sparsity:.2f}%")
print(f"   (Qué tan vacía está la matriz usuario-producto)")

# ============================================================================
# PASO 3: CREAR MATRIZ USUARIO-PRODUCTO
# ============================================================================
"""
Matriz Usuario-Producto (User-Item Matrix):
- Filas = Usuarios (clientes)
- Columnas = Productos
- Valores = Cantidad comprada (kg) o frecuencia de compra

Esta matriz es típicamente MUY SPARSE (>99% de ceros)
→ Usar scipy.sparse para eficiencia
"""

print("\n" + "="*80)
print("PASO 3: Creando Matriz Usuario-Producto")
print("="*80)

# Agregar compras por cliente-producto
user_item_df = ventas_completas.groupby(['cliente_id', 'producto_id']).agg({
    'cantidad_kg': 'sum',
    'venta_id': 'count'  # Número de veces que compró
}).reset_index()

user_item_df.rename(columns={'venta_id': 'num_compras'}, inplace=True)

print(f"\n✅ Matriz creada: {len(user_item_df)} interacciones usuario-producto")
print(f"\n📊 Primeras interacciones:")
print(user_item_df.head(10))

# Crear pivot table (matriz densa)
user_item_matrix = user_item_df.pivot(
    index='cliente_id',
    columns='producto_id',
    values='cantidad_kg'
).fillna(0)

print(f"\n📐 Shape de la matriz: {user_item_matrix.shape}")
print(f"   • {user_item_matrix.shape[0]} clientes")
print(f"   • {user_item_matrix.shape[1]} productos")

# ============================================================================
# PASO 4: COLLABORATIVE FILTERING - ITEM-BASED
# ============================================================================
"""
Item-Based Collaborative Filtering:
- Calcula similitud entre productos basado en patrones de compra
- "Clientes que compraron Tomate también compraron Cebolla"
- Usa cosine similarity entre vectores de productos

¿Por qué Item-Based y no User-Based?
- Más escalable (productos no cambian tanto)
- Más estable (preferencias de usuarios cambian)
- Mejor para cold-start de nuevos usuarios
"""

print("\n" + "="*80)
print("PASO 4: Collaborative Filtering - Item-Based")
print("="*80)

print("\n🔧 Calculando similitud entre productos (Cosine Similarity)...")

# Transponer matriz (productos como filas)
item_item_matrix = user_item_matrix.T

# Calcular cosine similarity entre productos
# Cosine Similarity = dot(A,B) / (||A|| * ||B||)
# Rango: -1 a 1 (1 = idénticos, 0 = no relacionados, -1 = opuestos)
item_similarity = cosine_similarity(item_item_matrix)

# Convertir a DataFrame para facilitar búsqueda
item_similarity_df = pd.DataFrame(
    item_similarity,
    index=item_item_matrix.index,
    columns=item_item_matrix.index
)

print(f"✅ Matriz de similitud calculada: {item_similarity_df.shape}")

# Función para obtener recomendaciones basadas en un producto
def recomendar_por_producto(producto_id, n_recomendaciones=5):
    """
    Recomienda productos similares basado en collaborative filtering.

    Args:
        producto_id: ID del producto
        n_recomendaciones: Número de recomendaciones a retornar

    Returns:
        DataFrame con productos recomendados y scores de similitud
    """
    if producto_id not in item_similarity_df.index:
        print(f"⚠️  Producto {producto_id} no encontrado en la matriz")
        return pd.DataFrame()

    # Obtener scores de similitud
    similitudes = item_similarity_df[producto_id].sort_values(ascending=False)

    # Remover el producto mismo
    similitudes = similitudes[similitudes.index != producto_id]

    # Top N
    top_productos = similitudes.head(n_recomendaciones)

    # Merge con info de productos
    recomendaciones = pd.DataFrame({
        'producto_id': top_productos.index,
        'similarity_score': top_productos.values
    })

    recomendaciones = recomendaciones.merge(
        productos_df[['producto_id', 'nombre', 'categoria', 'precio_kg']],
        on='producto_id'
    )

    return recomendaciones

# Ejemplo: Recomendar productos similares a "Tomate Saladette"
producto_ejemplo = productos_df[productos_df['nombre'].str.contains('Tomate', case=False)].iloc[0]
print(f"\n📦 Producto base: {producto_ejemplo['nombre']} (ID: {producto_ejemplo['producto_id']})")

recomendaciones = recomendar_por_producto(producto_ejemplo['producto_id'], n_recomendaciones=5)
print(f"\n🎯 Top 5 productos similares:")
print(recomendaciones.to_string(index=False))

# ============================================================================
# PASO 5: COLLABORATIVE FILTERING - USER-BASED
# ============================================================================
"""
User-Based Collaborative Filtering:
- Encuentra clientes similares basado en sus compras
- "Clientes parecidos a ti compraron estos productos"
- Útil para personalización y descubrir nuevos productos
"""

print("\n" + "="*80)
print("PASO 5: Collaborative Filtering - User-Based")
print("="*80)

print("\n🔧 Calculando similitud entre clientes...")

# Calcular cosine similarity entre usuarios
user_similarity = cosine_similarity(user_item_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

print(f"✅ Matriz de similitud de usuarios calculada: {user_similarity_df.shape}")

# Función para recomendar productos a un usuario
def recomendar_para_usuario(cliente_id, n_recomendaciones=5):
    """
    Recomienda productos para un usuario basado en usuarios similares.

    Args:
        cliente_id: ID del cliente
        n_recomendaciones: Número de recomendaciones

    Returns:
        DataFrame con productos recomendados
    """
    if cliente_id not in user_similarity_df.index:
        print(f"⚠️  Cliente {cliente_id} no encontrado")
        return pd.DataFrame()

    # Encontrar usuarios similares (top 10)
    usuarios_similares = user_similarity_df[cliente_id].sort_values(ascending=False)[1:11]  # Excluir self

    # Productos que compraron usuarios similares
    productos_similares = user_item_matrix.loc[usuarios_similares.index].sum(axis=0)

    # Remover productos que el usuario YA compró
    productos_usuario = user_item_matrix.loc[cliente_id]
    productos_no_comprados = productos_similares[productos_usuario == 0]

    # Top N
    top_productos = productos_no_comprados.sort_values(ascending=False).head(n_recomendaciones)

    # Merge con info
    recomendaciones = pd.DataFrame({
        'producto_id': top_productos.index,
        'score': top_productos.values
    })

    recomendaciones = recomendaciones.merge(
        productos_df[['producto_id', 'nombre', 'categoria', 'precio_kg']],
        on='producto_id'
    )

    return recomendaciones

# Ejemplo: Recomendar para un cliente
cliente_ejemplo = clientes_df.iloc[0]['cliente_id']
print(f"\n👤 Cliente: {cliente_ejemplo}")

# Productos que ya compró
productos_comprados = user_item_matrix.loc[cliente_ejemplo]
productos_comprados = productos_comprados[productos_comprados > 0]
print(f"\n🛒 Productos que YA compró:")
for prod_id in productos_comprados.index[:5]:
    nombre = productos_df[productos_df['producto_id'] == prod_id]['nombre'].values[0]
    print(f"   • {nombre}")

# Recomendaciones
recomendaciones_usuario = recomendar_para_usuario(cliente_ejemplo, n_recomendaciones=5)
print(f"\n🎯 Productos recomendados (que NO ha comprado):")
print(recomendaciones_usuario.to_string(index=False))

# ============================================================================
# PASO 6: CONTENT-BASED FILTERING
# ============================================================================
"""
Content-Based Filtering:
- Recomienda productos basados en características del producto
- No requiere historial de compras (útil para nuevos productos)
- Features: categoría, precio, nombre (TF-IDF)

Ventajas:
✅ Funciona para nuevos productos (cold-start)
✅ Explica por qué recomienda
✅ No requiere datos de otros usuarios

Desventajas:
❌ Menos serendipity (solo recomienda cosas similares)
❌ Filter bubble (no descubre cosas nuevas)
"""

print("\n" + "="*80)
print("PASO 6: Content-Based Filtering")
print("="*80)

print("\n🔧 Creando features de contenido...")

# Features de productos
productos_features = productos_df.copy()

# Feature: Categoría (one-hot encoding)
categoria_dummies = pd.get_dummies(productos_features['categoria'], prefix='cat')

# Feature: TF-IDF del nombre (captura palabras clave)
tfidf = TfidfVectorizer(max_features=10, stop_words=None)
nombre_tfidf = tfidf.fit_transform(productos_features['nombre'])
nombre_tfidf_df = pd.DataFrame(
    nombre_tfidf.toarray(),
    columns=[f'tfidf_{i}' for i in range(nombre_tfidf.shape[1])]
)

# Feature: Precio normalizado
scaler = StandardScaler()
productos_features['precio_norm'] = scaler.fit_transform(productos_features[['precio_kg']])

# Combinar features
productos_features = pd.concat([
    productos_features[['producto_id', 'precio_norm']],
    categoria_dummies,
    nombre_tfidf_df
], axis=1)

print(f"✅ Features de contenido creados: {productos_features.shape[1]} features")

# Calcular similitud basada en contenido
content_matrix = productos_features.drop(columns=['producto_id']).values
content_similarity = cosine_similarity(content_matrix)

content_similarity_df = pd.DataFrame(
    content_similarity,
    index=productos_df['producto_id'],
    columns=productos_df['producto_id']
)

print(f"✅ Matriz de similitud de contenido: {content_similarity_df.shape}")

# Función para recomendar basado en contenido
def recomendar_por_contenido(producto_id, n_recomendaciones=5):
    """
    Recomienda productos similares basado en features de contenido.

    Args:
        producto_id: ID del producto
        n_recomendaciones: Número de recomendaciones

    Returns:
        DataFrame con productos recomendados
    """
    if producto_id not in content_similarity_df.index:
        print(f"⚠️  Producto {producto_id} no encontrado")
        return pd.DataFrame()

    similitudes = content_similarity_df[producto_id].sort_values(ascending=False)
    similitudes = similitudes[similitudes.index != producto_id]

    top_productos = similitudes.head(n_recomendaciones)

    recomendaciones = pd.DataFrame({
        'producto_id': top_productos.index,
        'content_score': top_productos.values
    })

    recomendaciones = recomendaciones.merge(
        productos_df[['producto_id', 'nombre', 'categoria', 'precio_kg']],
        on='producto_id'
    )

    return recomendaciones

# Ejemplo
print(f"\n📦 Producto base: {producto_ejemplo['nombre']}")
recomendaciones_contenido = recomendar_por_contenido(producto_ejemplo['producto_id'])
print(f"\n🎯 Recomendaciones basadas en contenido:")
print(recomendaciones_contenido.to_string(index=False))

# ============================================================================
# PASO 7: HYBRID RECOMMENDER (COLLABORATIVE + CONTENT-BASED)
# ============================================================================
"""
Hybrid Recommender System:
- Combina Collaborative Filtering y Content-Based
- Weights: 70% Collaborative + 30% Content (ajustable)
- Aprovecha fortalezas de ambos métodos

¿Cuándo usar qué peso?
- Muchos datos de compras → Más peso a Collaborative (70-80%)
- Nuevos productos → Más peso a Content-Based (50-60%)
- Balanced → 60% Collaborative + 40% Content
"""

print("\n" + "="*80)
print("PASO 7: Hybrid Recommender System")
print("="*80)

def recomendar_hibrido(producto_id, n_recomendaciones=5, peso_collaborative=0.7):
    """
    Sistema híbrido que combina collaborative y content-based filtering.

    Args:
        producto_id: ID del producto
        n_recomendaciones: Número de recomendaciones
        peso_collaborative: Peso de collaborative (0-1), resto es content-based

    Returns:
        DataFrame con recomendaciones combinadas
    """
    peso_content = 1 - peso_collaborative

    # Obtener scores de ambos métodos
    if producto_id in item_similarity_df.index:
        collab_scores = item_similarity_df[producto_id]
    else:
        collab_scores = pd.Series(0, index=content_similarity_df.index)

    if producto_id in content_similarity_df.index:
        content_scores = content_similarity_df[producto_id]
    else:
        content_scores = pd.Series(0, index=item_similarity_df.index)

    # Asegurar mismo índice
    all_products = set(collab_scores.index) | set(content_scores.index)
    collab_scores = collab_scores.reindex(all_products, fill_value=0)
    content_scores = content_scores.reindex(all_products, fill_value=0)

    # Combinar scores
    hybrid_scores = (peso_collaborative * collab_scores +
                     peso_content * content_scores)

    # Remover producto mismo
    hybrid_scores = hybrid_scores[hybrid_scores.index != producto_id]

    # Top N
    top_productos = hybrid_scores.sort_values(ascending=False).head(n_recomendaciones)

    recomendaciones = pd.DataFrame({
        'producto_id': top_productos.index,
        'hybrid_score': top_productos.values,
        'collab_score': [collab_scores[p] for p in top_productos.index],
        'content_score': [content_scores[p] for p in top_productos.index]
    })

    recomendaciones = recomendaciones.merge(
        productos_df[['producto_id', 'nombre', 'categoria', 'precio_kg']],
        on='producto_id'
    )

    return recomendaciones

print(f"\n📦 Producto base: {producto_ejemplo['nombre']}")
print(f"⚖️  Pesos: 70% Collaborative + 30% Content-Based\n")

recomendaciones_hibrido = recomendar_hibrido(producto_ejemplo['producto_id'])
print(f"🎯 Top 5 Recomendaciones Híbridas:")
print(recomendaciones_hibrido.to_string(index=False))

# ============================================================================
# PASO 8: EVALUACIÓN DEL SISTEMA DE RECOMENDACIÓN
# ============================================================================
"""
Métricas de Evaluación:

1. PRECISION@K:
   % de recomendaciones relevantes en top K
   Precision@5 = (Relevantes en top 5) / 5

2. RECALL@K:
   % de productos relevantes que fueron recomendados
   Recall@5 = (Relevantes en top 5) / (Total relevantes)

3. COVERAGE:
   % de productos que el sistema puede recomendar
   Coverage = Productos únicos recomendados / Total productos

4. DIVERSITY:
   Qué tan diferentes son las recomendaciones
   Diversity = 1 - Avg(Similitud entre recomendaciones)

5. NOVELTY:
   Qué tan sorprendentes/inesperadas son las recomendaciones
   Novelty = -log2(Popularidad)
"""

print("\n" + "="*80)
print("PASO 8: Evaluación del Sistema de Recomendación")
print("="*80)

# 1. Coverage
productos_recomendados = set()
for producto_id in productos_df['producto_id'].sample(min(50, len(productos_df))):
    try:
        recs = recomendar_hibrido(producto_id, n_recomendaciones=10)
        productos_recomendados.update(recs['producto_id'].values)
    except:
        pass

coverage = len(productos_recomendados) / len(productos_df) * 100
print(f"\n📊 COVERAGE: {coverage:.1f}%")
print(f"   (El sistema puede recomendar {len(productos_recomendados)} de {len(productos_df)} productos)")

# 2. Diversity (promedio de diversidad en recomendaciones)
def calcular_diversidad(recomendaciones_df):
    """Calcula diversidad de recomendaciones (qué tan diferentes son)."""
    if len(recomendaciones_df) < 2:
        return 0

    prod_ids = recomendaciones_df['producto_id'].values
    similitudes = []

    for i in range(len(prod_ids)):
        for j in range(i+1, len(prod_ids)):
            if prod_ids[i] in item_similarity_df.index and prod_ids[j] in item_similarity_df.columns:
                sim = item_similarity_df.loc[prod_ids[i], prod_ids[j]]
                similitudes.append(sim)

    if len(similitudes) == 0:
        return 0

    diversity = 1 - np.mean(similitudes)
    return diversity

diversidad = calcular_diversidad(recomendaciones_hibrido)
print(f"\n🎨 DIVERSITY: {diversidad:.3f}")
print(f"   (0 = muy similares, 1 = muy diversos)")

# 3. Popularidad de recomendaciones (inverso de novelty)
productos_popularidad = ventas_completas['producto_id'].value_counts()
productos_popularidad = productos_popularidad / productos_popularidad.sum()

popularidad_recomendaciones = []
for prod_id in recomendaciones_hibrido['producto_id']:
    if prod_id in productos_popularidad.index:
        popularidad_recomendaciones.append(productos_popularidad[prod_id])

avg_popularidad = np.mean(popularidad_recomendaciones) if popularidad_recomendaciones else 0
novelty = -np.log2(avg_popularidad + 1e-10) if avg_popularidad > 0 else 0

print(f"\n🌟 NOVELTY: {novelty:.2f}")
print(f"   (Mayor = más sorprendente/menos popular)")

# ============================================================================
# PASO 9: VISUALIZACIONES
# ============================================================================
print("\n" + "="*80)
print("PASO 9: Visualizaciones")
print("="*80)

fig = plt.figure(figsize=(18, 12))

# 1. Heatmap de similitud entre productos (muestra)
ax1 = plt.subplot(2, 3, 1)
sample_products = item_similarity_df.index[:15]
sample_similarity = item_similarity_df.loc[sample_products, sample_products]

# Mapear IDs a nombres
product_names = [productos_df[productos_df['producto_id'] == pid]['nombre'].values[0][:15] for pid in sample_products]

sns.heatmap(sample_similarity, annot=False, cmap='YlOrRd', ax=ax1,
            xticklabels=product_names, yticklabels=product_names, cbar_kws={'label': 'Similarity'})
ax1.set_title('Similitud Entre Productos (Collaborative)', fontsize=12, fontweight='bold')
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=90, ha='right', fontsize=8)
plt.setp(ax1.yaxis.get_majorticklabels(), fontsize=8)

# 2. Distribución de número de compras por producto
ax2 = plt.subplot(2, 3, 2)
compras_por_producto = ventas_completas.groupby('nombre').size().sort_values(ascending=False).head(15)
ax2.barh(compras_por_producto.index, compras_por_producto.values, color='steelblue')
ax2.set_xlabel('Número de Compras')
ax2.set_title('Top 15 Productos Más Comprados', fontsize=12, fontweight='bold')
ax2.invert_yaxis()

# 3. Distribución de compras por cliente
ax3 = plt.subplot(2, 3, 3)
compras_por_cliente = ventas_completas.groupby('cliente_id').size()
ax3.hist(compras_por_cliente, bins=30, color='coral', edgecolor='black', alpha=0.7)
ax3.set_xlabel('Número de Compras por Cliente')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Compras por Cliente', fontsize=12, fontweight='bold')
ax3.axvline(compras_por_cliente.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {compras_por_cliente.mean():.1f}')
ax3.legend()

# 4. Comparación de scores (Collaborative vs Content)
ax4 = plt.subplot(2, 3, 4)
if not recomendaciones_hibrido.empty:
    x = np.arange(len(recomendaciones_hibrido))
    width = 0.35
    ax4.bar(x - width/2, recomendaciones_hibrido['collab_score'], width, label='Collaborative', color='skyblue')
    ax4.bar(x + width/2, recomendaciones_hibrido['content_score'], width, label='Content-Based', color='lightcoral')
    ax4.set_xlabel('Producto Recomendado')
    ax4.set_ylabel('Similarity Score')
    ax4.set_title('Comparación: Collaborative vs Content-Based', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f"P{i+1}" for i in x])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)

# 5. Distribución de categorías en recomendaciones
ax5 = plt.subplot(2, 3, 5)
if not recomendaciones_hibrido.empty:
    categoria_counts = recomendaciones_hibrido['categoria'].value_counts()
    ax5.pie(categoria_counts.values, labels=categoria_counts.index, autopct='%1.1f%%', startangle=90)
    ax5.set_title('Distribución de Categorías en Recomendaciones', fontsize=12, fontweight='bold')

# 6. Network de productos relacionados (top producto + recomendaciones)
ax6 = plt.subplot(2, 3, 6)
# Mostrar tabla de recomendaciones
if not recomendaciones_hibrido.empty:
    ax6.axis('tight')
    ax6.axis('off')
    tabla_data = recomendaciones_hibrido[['nombre', 'categoria', 'hybrid_score']].head(8)
    tabla_data['hybrid_score'] = tabla_data['hybrid_score'].round(3)
    tabla_data['nombre'] = tabla_data['nombre'].str[:25]

    tabla = ax6.table(cellText=tabla_data.values,
                      colLabels=['Producto', 'Categoría', 'Score'],
                      cellLoc='left',
                      loc='center',
                      colWidths=[0.5, 0.3, 0.2])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1, 2)
    ax6.set_title('Top Recomendaciones (Híbrido)', fontsize=12, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('proyecto_10_sistema_recomendacion.png', dpi=300, bbox_inches='tight')
print("\n✅ Visualizaciones guardadas: proyecto_10_sistema_recomendacion.png")

# ============================================================================
# PASO 10: INSIGHTS DE NEGOCIO Y RECOMENDACIONES
# ============================================================================
print("\n" + "="*80)
print("PASO 10: INSIGHTS DE NEGOCIO")
print("="*80)

# Análisis de oportunidades de cross-selling
print("\n💰 OPORTUNIDADES DE CROSS-SELLING:")

# Para cada categoría, identificar productos complementarios más comprados juntos
categorias = productos_df['categoria'].unique()

for categoria in categorias[:3]:  # Top 3 categorías
    productos_categoria = productos_df[productos_df['categoria'] == categoria]['producto_id'].values

    if len(productos_categoria) > 0:
        producto_cat = productos_categoria[0]

        # Obtener recomendaciones
        recs = recomendar_hibrido(producto_cat, n_recomendaciones=3)

        if not recs.empty:
            print(f"\n   📦 {categoria}:")
            for _, row in recs.iterrows():
                print(f"      → {row['nombre']} (Score: {row['hybrid_score']:.3f})")

# Estimación de impacto en ventas
print("\n📈 IMPACTO ESTIMADO EN VENTAS:")

# Asumiendo:
# - 20% de clientes aceptan recomendaciones
# - Compran 1 producto adicional promedio
# - Ticket promedio por producto

ventas_totales = ventas_completas['cantidad_kg'].sum() * ventas_completas['precio_kg'].mean()
incremento_estimado = ventas_totales * 0.20 * 0.15  # 20% adopción, 15% incremento

print(f"   • Ventas totales actuales: ${ventas_totales:,.2f}")
print(f"   • Incremento estimado (20% adopción): ${incremento_estimado:,.2f}")
print(f"   • Incremento %: {(incremento_estimado/ventas_totales)*100:.1f}%")

print("\n" + "="*80)
print("🎯 RECOMENDACIONES DE IMPLEMENTACIÓN:")
print("="*80)

print("""
1. INTEGRACIÓN EN PLATAFORMA DE VENTAS
   → Mostrar "También te puede interesar" en checkout
   → Email marketing con recomendaciones personalizadas
   → WhatsApp automatizado con sugerencias

2. ESTRATEGIA DE TESTING
   → A/B test: con/sin recomendaciones
   → Medir: Conversión, ticket promedio, retención
   → Iterar basado en resultados

3. PERSONALIZACIÓN POR SEGMENTO
   → Restaurantes: Recomendar productos de temporada
   → Exportadores: Productos premium de exportación
   → Supermercados: Volúmenes y ofertas

4. MONITOREO Y MEJORA CONTINUA
   → Tracking de CTR (Click-Through Rate) en recomendaciones
   → Feedback loop: Actualizar modelo mensualmente
   → Diversificar recomendaciones (evitar filter bubble)

5. QUICK WINS
   → Empezar con productos complementarios obvios
   → Bundle pricing (paquetes con descuento)
   → Promociones cruzadas entre categorías
""")

# ============================================================================
# PASO 11: GUARDAR RESULTADOS Y MODELO
# ============================================================================
print("\n" + "="*80)
print("PASO 11: Guardando Resultados")
print("="*80)

# Guardar matrices de similitud
item_similarity_df.to_csv('item_similarity_matrix.csv')
print("✅ Matriz de similitud de productos guardada: item_similarity_matrix.csv")

user_similarity_df.to_csv('user_similarity_matrix.csv')
print("✅ Matriz de similitud de usuarios guardada: user_similarity_matrix.csv")

content_similarity_df.to_csv('content_similarity_matrix.csv')
print("✅ Matriz de similitud de contenido guardada: content_similarity_matrix.csv")

# Guardar métricas de evaluación
metricas = {
    'coverage': coverage,
    'diversity': diversidad,
    'novelty': novelty,
    'incremento_ventas_estimado': incremento_estimado
}

metricas_df = pd.DataFrame([metricas])
metricas_df.to_csv('metricas_recomendacion.csv', index=False)
print("✅ Métricas guardadas: metricas_recomendacion.csv")

print("\n" + "="*80)
print("✅ PROYECTO 10 COMPLETADO EXITOSAMENTE")
print("="*80)

# ============================================================================
# SECCIÓN DE PREGUNTAS DE ENTREVISTA
# ============================================================================
print("\n" + "="*80)
print("📚 5 PREGUNTAS TÉCNICAS DE ENTREVISTA - SISTEMAS DE RECOMENDACIÓN")
print("="*80)

preguntas = """

PREGUNTA 1: ¿Collaborative Filtering vs Content-Based Filtering?
─────────────────────────────────────────────────────────────────
RESPUESTA:

COLLABORATIVE FILTERING:
📊 Idea: "Usuarios similares compran productos similares"
✅ Pros:
   • No requiere features de productos
   • Descubre patrones no obvios (serendipity)
   • Funciona bien con muchos datos
❌ Cons:
   • Cold start problem (nuevos usuarios/productos)
   • Sparsity problem (matriz muy vacía)
   • No explica por qué recomienda

CONTENT-BASED FILTERING:
📊 Idea: "Recomendar productos similares a los que te gustaron"
✅ Pros:
   • Funciona con nuevos productos
   • Explica recomendaciones
   • No necesita datos de otros usuarios
❌ Cons:
   • Requiere features de productos
   • Filter bubble (solo cosas similares)
   • Menos serendipity

CUÁNDO USAR QUÉ:

COLLABORATIVE:
→ E-commerce maduro con mucho historial
→ Netflix, Amazon (millones de interacciones)
→ Foco en descubrimiento

CONTENT-BASED:
→ Nuevos productos frecuentes (ej: noticias)
→ Catálogo pequeño
→ Necesitas explicar recomendaciones

HYBRID (MEJOR):
→ Combina ambos (70% CF + 30% CB típico)
→ Aprovecha fortalezas de ambos
→ Soluciona cold-start parcialmente


PREGUNTA 2: ¿User-Based vs Item-Based Collaborative Filtering?
──────────────────────────────────────────────────────────────
RESPUESTA:

USER-BASED CF:
📊 Idea: "Encuentra usuarios similares, recomienda lo que ellos compraron"
✅ Pros:
   • Más personalizado
   • Mejor para cold-start de productos
❌ Cons:
   • Menos escalable (usuarios cambian rápido)
   • Más computacionalmente costoso
   • Menos estable (preferencias cambian)

ITEM-BASED CF:
📊 Idea: "Encuentra productos similares, recomienda basado en compras pasadas"
✅ Pros:
   • Más escalable (productos cambian poco)
   • Más estable
   • Mejor para cold-start de usuarios
❌ Cons:
   • Menos personalizado
   • Requiere historial del usuario

COMPARACIÓN:

┌─────────────────┬────────────┬────────────┐
│ Aspecto         │ User-Based │ Item-Based │
├─────────────────┼────────────┼────────────┤
│ Escalabilidad   │ Baja       │ Alta       │
│ Estabilidad     │ Baja       │ Alta       │
│ Personalización │ Alta       │ Media      │
│ Velocidad       │ Lenta      │ Rápida     │
│ Uso típico      │ <100K usr  │ Prod/E-com │
└─────────────────┴────────────┴────────────┘

REGLA PRÁCTICA:
→ Usuarios >> Productos: User-Based
→ Productos >> Usuarios: Item-Based
→ Caso general: Item-Based (Amazon, Netflix usan esto)

IMPLEMENTACIÓN:
```python
# User-Based
user_similarity = cosine_similarity(user_item_matrix)
similar_users = user_similarity[user_id].argsort()[-10:]
recommendations = user_item_matrix[similar_users].sum(axis=0)

# Item-Based
item_similarity = cosine_similarity(user_item_matrix.T)
user_items = user_item_matrix[user_id]
recommendations = item_similarity.T.dot(user_items)
```


PREGUNTA 3: ¿Cómo resolver el Cold Start Problem?
─────────────────────────────────────────────────
RESPUESTA:

COLD START = No hay datos suficientes para recomendar

3 TIPOS:

1. NEW USER (usuario nuevo):
   ❌ No tiene historial de compras
   ✅ Soluciones:
      • Onboarding: Pedir preferencias iniciales
      • Popularidad: Recomendar productos más vendidos
      • Demographic: Basar en edad/región/tipo
      • Hybrid: Usar content-based hasta que haya datos

2. NEW ITEM (producto nuevo):
   ❌ Nadie lo ha comprado aún
   ✅ Soluciones:
      • Content-Based: Basado en features del producto
      • Expert recommendations: Curación manual
      • Active learning: Mostrar a usuarios estratégicos
      • Bootstrap: Dar descuento para generar primeras compras

3. NEW SYSTEM (sistema nuevo):
   ❌ No hay datos de nadie
   ✅ Soluciones:
      • Reglas de negocio simples
      • Importar datos de sistema antiguo
      • Promociones agresivas para generar datos
      • Collaborative de otros productos similares

ESTRATEGIAS ESPECÍFICAS:

A) PARA E-COMMERCE:
   1. Mostrar "Trending" (lo más vendido hoy)
   2. "Nuevos productos" con descuento
   3. "Basado en tu región" (demographic)
   4. Pedir rating de 3 productos en signup

B) PARA STREAMING (Netflix):
   1. Mostrar lo más popular globalmente
   2. Pedir géneros favoritos en signup
   3. "Porque viste X" (aunque sea fuera de plataforma)

C) TÉCNICA: ACTIVE LEARNING
   → Seleccionar productos estratégicamente para pedir feedback
   → Maximizar información ganada por rating
   → Ejemplo: Pedir rating de productos muy diferentes

MÉTRICA CLAVE:
→ Tiempo para salir de cold-start: <5 interacciones ideal


PREGUNTA 4: ¿Cómo evaluar un sistema de recomendación?
──────────────────────────────────────────────────────
RESPUESTA:

MÉTRICAS OFFLINE (con datos históricos):

1. PRECISION@K:
   → % de recomendaciones relevantes en top K
   → Precision@5 = Relevantes en top 5 / 5
   → Alta precision = pocas malas recomendaciones

2. RECALL@K:
   → % de productos relevantes que fueron recomendados
   → Recall@5 = Relevantes en top 5 / Total relevantes
   → Alto recall = no te pierdes buenos productos

3. MAP (Mean Average Precision):
   → Promedio de precision a diferentes niveles de K
   → Considera el ranking (orden importa)

4. NDCG (Normalized Discounted Cumulative Gain):
   → Penaliza productos relevantes en posiciones bajas
   → NDCG@10 = Qué tan buenos son los top 10

5. COVERAGE:
   → % de productos que el sistema puede recomendar
   → Coverage = Productos únicos recomendados / Total

6. DIVERSITY:
   → Qué tan diferentes son las recomendaciones
   → Diversity = 1 - Avg(Similitud entre recs)

MÉTRICAS ONLINE (en producción):

1. CTR (Click-Through Rate):
   → % de recomendaciones clickeadas
   → CTR = Clicks / Impresiones

2. CONVERSION RATE:
   → % de recomendaciones que resultan en compra
   → Conversion = Compras / Clicks

3. REVENUE IMPACT:
   → Incremento en ventas atribuible a recomendaciones
   → A/B test: con vs sin recomendaciones

4. USER ENGAGEMENT:
   → Tiempo en sitio, páginas vistas
   → Retención (% usuarios que vuelven)

5. SERENDIPITY:
   → Qué tan sorprendentes son las recomendaciones
   → Survey: "¿Te sorprendió esta recomendación?"

EJEMPLO DE EVALUACIÓN:

```python
# Offline
from sklearn.metrics import precision_score, recall_score

# Split temporal (últimos 20% como test)
train, test = train_test_split(data, test_size=0.2, shuffle=False)

# Generar recomendaciones
recommendations = model.predict(test_users, k=10)

# Calcular precision@10
precision = precision_at_k(test, recommendations, k=10)
recall = recall_at_k(test, recommendations, k=10)

# Online (A/B test)
# Grupo A: Con recomendaciones
# Grupo B: Sin recomendaciones
# Comparar: Revenue, CTR, Conversion
```

TRADE-OFFS:
→ Precision vs Recall (trade-off)
→ Accuracy vs Diversity (trade-off)
→ Personalización vs Serendipity (balance)


PREGUNTA 5: ¿Cómo escalar un sistema de recomendación a millones de usuarios?
─────────────────────────────────────────────────────────────────────────────
RESPUESTA:

DESAFÍOS DE ESCALABILIDAD:

1. MATRIZ MUY GRANDE:
   ❌ 10M usuarios x 100K productos = 1 Trillion de celdas
   ❌ No cabe en memoria RAM

2. CÁLCULO COSTOSO:
   ❌ Cosine similarity de 10M usuarios = horas de cómputo
   ❌ No puede hacerse en tiempo real

SOLUCIONES:

1. MATRIX FACTORIZATION (SVD, ALS):
   → Reducir matriz sparse a matrices densas pequeñas
   → User matrix (10M x 50) + Item matrix (50 x 100K)
   → Mucho más eficiente

   ```python
   from scipy.sparse.linalg import svds
   U, sigma, Vt = svds(user_item_matrix, k=50)
   predictions = U @ np.diag(sigma) @ Vt
   ```

2. APPROXIMATE NEAREST NEIGHBORS (ANN):
   → En vez de calcular similitud exacta con todos
   → Usar algoritmos aproximados: FAISS, Annoy, HNSW
   → 100x más rápido, 95% accuracy

   ```python
   import faiss
   index = faiss.IndexFlatL2(d)  # d = dimensión
   index.add(item_vectors)
   D, I = index.search(query_vector, k=10)  # Top 10
   ```

3. PRE-CÁLCULO + CACHING:
   → Calcular recomendaciones offline (batch)
   → Guardar en Redis/Memcached
   → Servir en <10ms

   ```python
   # Batch job (noche)
   for user_id in all_users:
       recs = model.recommend(user_id, k=100)
       redis.set(f"user:{user_id}:recs", recs)

   # Serving (real-time)
   recs = redis.get(f"user:{user_id}:recs")
   ```

4. SHARDING:
   → Dividir usuarios en shards
   → Cada shard en servidor diferente
   → Load balancer distribuye requests

5. MODELO DE 2 ETAPAS:
   Etapa 1 (Candidate Generation):
   → Generar 1000 candidatos rápido
   → Métodos simples (popularidad, categoría)

   Etapa 2 (Ranking):
   → Rankear 1000 candidatos con modelo complejo
   → Solo 1000 items vs 100K → 100x más rápido

ARQUITECTURA TÍPICA (AMAZON/NETFLIX):

┌─────────────────────────────────────────┐
│         User Request (API)               │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│   Cache Layer (Redis) - <10ms           │
│   ├─ Pre-computed recommendations       │
│   └─ Popular items                      │
└────────────┬────────────────────────────┘
             │ Cache Miss
             ▼
┌─────────────────────────────────────────┐
│   Candidate Generation (~100ms)         │
│   ├─ Item-Based CF (FAISS)              │
│   ├─ Content-Based (Elasticsearch)      │
│   └─ Popularity, Trending               │
│   → Generates 1000 candidates           │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│   Ranking Model (~200ms)                │
│   ├─ XGBoost / Neural Network           │
│   ├─ Features: User, Item, Context      │
│   └─ Ranks 1000 → Top 10                │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│   Business Rules (~10ms)                │
│   ├─ Filter out purchased               │
│   ├─ Diversity constraints              │
│   └─ Return Top 10                      │
└─────────────────────────────────────────┘

COSTOS TÍPICOS (10M usuarios):
→ Compute: ~$5,000/mes (AWS)
→ Storage (Redis): ~$2,000/mes
→ Training (mensual): ~$500/job
→ Total: ~$8,000/mes

→ Revenue impact: +15% ventas = $XXX millones
→ ROI: 1000x+

CHECKLIST PARA PRODUCCIÓN:
☑️  Pre-compute batch daily
☑️  Cache en Redis (hot users)
☑️  ANN para candidate generation
☑️  2-stage ranking (fast + accurate)
☑️  Monitoring (latency, CTR)
☑️  A/B testing framework
☑️  Fallback to popularity if model fails

"""

print(preguntas)

print("\n" + "="*80)
print("🎓 FIN DEL PROYECTO 10")
print("="*80)
print("\n💡 Próximos pasos sugeridos:")
print("   1. Implementar Matrix Factorization (SVD, ALS)")
print("   2. Experimentar con Deep Learning (Neural Collaborative Filtering)")
print("   3. Agregar features contextuales (hora, ubicación, temporada)")
print("   4. Desarrollar API REST para servir recomendaciones")
print("   5. A/B testing en producción")
print("="*80)

print("\n" + "="*80)
print("🎉 ¡FELICIDADES! 10 PROYECTOS DE DATA SCIENCE COMPLETADOS")
print("="*80)
print("""
Has completado un portafolio completo de Data Science que demuestra competencia en:

✅ Time Series Forecasting (SARIMA)
✅ Optimization (Linear Programming, VRP)
✅ Clustering (K-Means, RFM)
✅ Regression (Random Forest, Gradient Boosting)
✅ Anomaly Detection (Isolation Forest)
✅ Classification (XGBoost)
✅ NLP (Sentiment Analysis, Topic Modeling)
✅ Recommender Systems (Collaborative + Content-Based)

🚀 Estás listo para aplicar a posiciones de Data Scientist en:
   • E-commerce y Retail
   • Supply Chain y Logística
   • Productos Perecederos
   • Análisis de Clientes

📧 Comparte tu portafolio en LinkedIn y GitHub!
""")
print("="*80)
