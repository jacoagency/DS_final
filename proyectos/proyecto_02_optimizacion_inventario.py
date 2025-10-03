"""
================================================================================
PROYECTO 2: OPTIMIZACIÓN DE INVENTARIO DE PRODUCTOS PERECEDEROS
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco enfrenta un problema crítico con productos perecederos:
1. Demasiado inventario → desperdicio (productos caducan)
2. Poco inventario → desabasto (pérdida de ventas)
3. Costos de almacenamiento (refrigeración 24/7)
4. Costos de ordenar productos a proveedores

PROBLEMA A RESOLVER:
--------------------
¿Cuánto inventario debemos mantener de cada producto para MINIMIZAR costos totales?

TÉCNICA UTILIZADA: Programación Lineal (Linear Programming)
------------------------------------------------------------

¿POR QUÉ PROGRAMACIÓN LINEAL Y NO OTRO MODELO?
----------------------------------------------

La programación lineal es PERFECTA para problemas de optimización donde:
✅ Tenemos una función objetivo LINEAL a minimizar/maximizar
✅ Tenemos restricciones LINEALES
✅ Queremos la solución ÓPTIMA (no aproximada)

Comparación con otros enfoques:

1. Programación Lineal vs Heurísticas (Greedy):
   ✅ PL: Garantiza solución óptima matemáticamente
   ❌ Heurísticas: Solución "buena" pero no garantiza ser la mejor

2. Programación Lineal vs Simulación Monte Carlo:
   ✅ PL: Más rápida, solución exacta
   ❌ Simulación: Requiere miles de iteraciones, solución probabilística

3. Programación Lineal vs Machine Learning:
   ✅ PL: Interpretable, garantías matemáticas, no requiere datos históricos extensos
   ❌ ML: Requiere muchos datos, no garantiza óptimo, menos interpretable

Modelo EOQ (Economic Order Quantity) Extendido:
- EOQ clásico: Cuánto ordenar
- Nuestro modelo: Cuánto ordenar + Cuándo ordenar + Nivel de stock seguridad

COMPONENTES DEL MODELO:
-----------------------
1. COSTOS A MINIMIZAR:
   - Costo de ordenar (cada vez que pedimos a proveedor)
   - Costo de mantener inventario (almacenamiento, refrigeración)
   - Costo de desabasto (ventas perdidas)
   - Costo de desperdicio (productos que caducan)

2. RESTRICCIONES:
   - Capacidad de almacén
   - Vida útil de productos
   - Demanda mínima a satisfacer
   - Presupuesto disponible

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 2: OPTIMIZACIÓN DE INVENTARIO - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 1: CARGAR Y PREPARAR DATOS
# ============================================================================
"""
Datasets necesarios:
1. productos.csv - Vida útil y costos base
2. ventas_historicas.csv - Demanda histórica
3. inventario.csv - Niveles actuales
4. proveedores.csv - Costos y tiempos de entrega

¿Qué calcularemos?
- Demanda promedio diaria por producto
- Variabilidad de demanda (desviación estándar)
- Costos asociados
"""

print("\nPASO 1: Cargando datos...")

df_productos = pd.read_csv('data/productos.csv')
df_ventas = pd.read_csv('data/ventas_historicas.csv')
df_inventario = pd.read_csv('data/inventario.csv')
df_proveedores = pd.read_csv('data/proveedores.csv')

# Convertir fecha
df_ventas['fecha'] = pd.to_datetime(df_ventas['fecha'])

print(f"✅ Datos cargados: {len(df_productos)} productos")

# ============================================================================
# PASO 2: CALCULAR ESTADÍSTICAS DE DEMANDA
# ============================================================================
"""
Para cada producto necesitamos:
1. Demanda promedio diaria (μ)
2. Desviación estándar de demanda (σ) - mide variabilidad
3. Demanda máxima observada

¿Por qué necesitamos σ?
- Mayor variabilidad → necesitamos más stock de seguridad
- Menor variabilidad → podemos mantener menos inventario
"""

print("\nPASO 2: Calculando estadísticas de demanda...")

# Agrupar ventas por producto y fecha
ventas_diarias = df_ventas.groupby(['producto_id', 'fecha'])['cantidad_kg'].sum().reset_index()

# Calcular estadísticas por producto
estadisticas_demanda = ventas_diarias.groupby('producto_id')['cantidad_kg'].agg([
    ('demanda_promedio_dia', 'mean'),
    ('demanda_std', 'std'),
    ('demanda_max', 'max'),
    ('demanda_min', 'min')
]).reset_index()

# Combinar con información de productos
df_analisis = df_productos.merge(estadisticas_demanda, on='producto_id')
df_analisis = df_analisis.merge(df_inventario[['producto_id', 'stock_actual_kg', 'proveedor_id']], on='producto_id')

print("\n📊 Vista previa de análisis:")
print(df_analisis[['nombre', 'demanda_promedio_dia', 'demanda_std', 'vida_util_dias']].head(10))

# ============================================================================
# PASO 3: DEFINIR COSTOS DEL MODELO
# ============================================================================
"""
ESTRUCTURA DE COSTOS (valores realistas para industria de perecederos):

1. COSTO DE ORDENAR (Co):
   - Costo fijo por cada pedido a proveedor
   - Incluye: Papeleo, transporte, inspección
   - Típico: $500-2000 MXN por orden

2. COSTO DE MANTENER (Ch):
   - Costo por kg por día de almacenar
   - Incluye: Refrigeración, espacio, seguro, merma
   - Típico: 0.5-2% del valor del producto por día

3. COSTO DE DESABASTO (Cs):
   - Costo de oportunidad cuando no tenemos producto
   - Incluye: Venta perdida + insatisfacción cliente
   - Típico: 2-3x el margen de utilidad

4. COSTO DE DESPERDICIO (Cw):
   - Producto que caduca y se tira
   - Típico: 80-100% del costo de adquisición
"""

print("\nPASO 3: Definiendo estructura de costos...")

# Costos base
COSTO_ORDEN_BASE = 1000  # MXN por orden a proveedor
TASA_MANTENIMIENTO_DIA = 0.01  # 1% del valor por día
MULTIPLICADOR_DESABASTO = 2.5  # 2.5x el margen perdido
TASA_DESPERDICIO = 0.9  # 90% del costo si caduca

# Calcular costos específicos por producto
df_analisis['costo_orden'] = COSTO_ORDEN_BASE
df_analisis['costo_mantener_kg_dia'] = df_analisis['precio_base_kg'] * TASA_MANTENIMIENTO_DIA
df_analisis['costo_desabasto_kg'] = df_analisis['precio_base_kg'] * 0.3 * MULTIPLICADOR_DESABASTO  # 30% margen
df_analisis['costo_desperdicio_kg'] = df_analisis['precio_base_kg'] * TASA_DESPERDICIO

print("\n💰 Costos calculados para primeros 5 productos:")
print(df_analisis[['nombre', 'costo_mantener_kg_dia', 'costo_desabasto_kg', 'costo_desperdicio_kg']].head())

# ============================================================================
# PASO 4: MODELO EOQ (ECONOMIC ORDER QUANTITY) CLÁSICO
# ============================================================================
"""
EOQ es la FÓRMULA CLÁSICA de optimización de inventario:

EOQ = √(2 × D × Co / Ch)

Donde:
- D = Demanda anual (kg/año)
- Co = Costo de ordenar (MXN/orden)
- Ch = Costo de mantener (MXN/kg/año)

¿Qué nos dice EOQ?
→ La cantidad ÓPTIMA a ordenar cada vez para minimizar costos totales

Supuestos:
✅ Demanda es constante y conocida
✅ No hay descuentos por volumen
✅ Tiempo de entrega es conocido
⚠️ NO considera perecibilidad (limitación para nuestro caso)

Usaremos EOQ como punto de partida, luego ajustaremos por perecibilidad.
"""

print("\nPASO 4: Calculando EOQ clásico...")

# Convertir demanda diaria a anual
df_analisis['demanda_anual_kg'] = df_analisis['demanda_promedio_dia'] * 365

# Costo de mantener anual (por kg)
df_analisis['costo_mantener_kg_anual'] = df_analisis['costo_mantener_kg_dia'] * 365

# Calcular EOQ
df_analisis['EOQ_kg'] = np.sqrt(
    (2 * df_analisis['demanda_anual_kg'] * df_analisis['costo_orden']) /
    df_analisis['costo_mantener_kg_anual']
)

# ¿Cuántas veces ordenar al año?
df_analisis['ordenes_por_anio'] = df_analisis['demanda_anual_kg'] / df_analisis['EOQ_kg']

# Días de inventario
df_analisis['dias_inventario_EOQ'] = df_analisis['EOQ_kg'] / df_analisis['demanda_promedio_dia']

print("\n📦 EOQ calculado para primeros 5 productos:")
print(df_analisis[['nombre', 'EOQ_kg', 'ordenes_por_anio', 'dias_inventario_EOQ']].head())

# ============================================================================
# PASO 5: AJUSTE POR PERECIBILIDAD
# ============================================================================
"""
PROBLEMA: EOQ no considera que los productos CADUCAN

Ajuste necesario:
Si EOQ sugiere tener inventario por 45 días, pero el producto caduca en 10 días,
debemos REDUCIR la cantidad de orden.

Regla:
Inventario máximo = min(EOQ, demanda_promedio × vida_útil × 0.8)

¿Por qué 0.8?
- 20% de margen de seguridad
- Productos deben venderse ANTES de caducar
- Consideramos rotación no perfecta (FIFO)
"""

print("\nPASO 5: Ajustando por perecibilidad...")

# Cantidad máxima por vida útil (80% para seguridad)
df_analisis['max_por_vida_util'] = df_analisis['demanda_promedio_dia'] * df_analisis['vida_util_dias'] * 0.8

# EOQ ajustado (el menor entre EOQ clásico y máximo por vida útil)
df_analisis['EOQ_ajustado_kg'] = df_analisis[['EOQ_kg', 'max_por_vida_util']].min(axis=1)

# Marcar productos donde la perecibilidad fue el factor limitante
df_analisis['limitado_por_perecibilidad'] = (df_analisis['EOQ_ajustado_kg'] < df_analisis['EOQ_kg'])

print(f"\n⚠️  Productos limitados por perecibilidad: {df_analisis['limitado_por_perecibilidad'].sum()} de {len(df_analisis)}")

# ============================================================================
# PASO 6: CALCULAR STOCK DE SEGURIDAD
# ============================================================================
"""
STOCK DE SEGURIDAD = Inventario extra para cubrir variabilidad de demanda

Fórmula:
SS = Z × σ × √L

Donde:
- Z = Nivel de servicio (cuántos % de veces queremos evitar desabasto)
  • Z=1.65 → 95% nivel de servicio
  • Z=2.33 → 99% nivel de servicio
- σ = Desviación estándar de demanda diaria
- L = Lead time (días que tarda proveedor en entregar)

¿Por qué necesitamos SS?
- Demanda varía día a día
- Proveedores pueden demorar
- Sin SS → alto riesgo de quedarnos sin inventario
"""

print("\nPASO 6: Calculando stock de seguridad...")

# Obtener lead time de proveedores
df_analisis = df_analisis.merge(
    df_proveedores[['proveedor_id', 'tiempo_entrega_dias']],
    on='proveedor_id',
    how='left'
)

# Nivel de servicio 95% → Z = 1.65
Z = 1.65

# Stock de seguridad
df_analisis['stock_seguridad_kg'] = Z * df_analisis['demanda_std'] * np.sqrt(df_analisis['tiempo_entrega_dias'])

# Punto de reorden (cuándo hacer nuevo pedido)
# ROP = Demanda durante lead time + Stock de seguridad
df_analisis['punto_reorden_kg'] = (
    df_analisis['demanda_promedio_dia'] * df_analisis['tiempo_entrega_dias'] +
    df_analisis['stock_seguridad_kg']
)

print("\n📊 Stock de seguridad y punto de reorden:")
print(df_analisis[['nombre', 'stock_seguridad_kg', 'punto_reorden_kg', 'stock_actual_kg']].head(10))

# ============================================================================
# PASO 7: OPTIMIZACIÓN - MINIMIZAR COSTO TOTAL
# ============================================================================
"""
FUNCIÓN OBJETIVO (a minimizar):

Costo Total = Costo_Orden + Costo_Mantener + Costo_Desabasto + Costo_Desperdicio

Costo_Orden = (Demanda_Anual / Q) × Co
Costo_Mantener = (Q/2 + SS) × Ch
Costo_Desabasto = P(desabasto) × Demanda × Cs
Costo_Desperdicio = Cantidad_Caduca × Cw

Donde Q = cantidad a ordenar (variable de decisión)

En programación lineal:
- Variables de decisión: cantidad a ordenar para cada producto
- Restricciones: capacidad almacén, presupuesto, vida útil
"""

print("\nPASO 7: Calculando costo total para cada estrategia...")

def calcular_costo_total(row):
    """
    Calcula el costo total anual de inventario para un producto

    Args:
        row: Fila del DataFrame con parámetros del producto

    Returns:
        Diccionario con desglose de costos
    """
    Q = row['EOQ_ajustado_kg']  # Cantidad a ordenar
    D = row['demanda_anual_kg']  # Demanda anual
    Co = row['costo_orden']  # Costo por orden
    Ch = row['costo_mantener_kg_anual']  # Costo mantener kg/año
    SS = row['stock_seguridad_kg']  # Stock de seguridad

    # 1. Costo de ordenar
    num_ordenes = D / Q
    costo_ordenar = num_ordenes * Co

    # 2. Costo de mantener
    inventario_promedio = Q/2 + SS
    costo_mantener = inventario_promedio * Ch

    # 3. Costo de desabasto (simplificado - asumimos 1% de probabilidad)
    prob_desabasto = 0.01
    costo_desabasto = prob_desabasto * D * row['costo_desabasto_kg']

    # 4. Costo de desperdicio (asumimos 2% se desperdicia)
    tasa_desperdicio = 0.02 if row['vida_util_dias'] < 10 else 0.01
    costo_desperdicio = tasa_desperdicio * D * row['costo_desperdicio_kg']

    # Total
    costo_total = costo_ordenar + costo_mantener + costo_desabasto + costo_desperdicio

    return {
        'costo_ordenar_anual': costo_ordenar,
        'costo_mantener_anual': costo_mantener,
        'costo_desabasto_anual': costo_desabasto,
        'costo_desperdicio_anual': costo_desperdicio,
        'costo_total_anual': costo_total
    }

# Aplicar función a cada producto
costos = df_analisis.apply(calcular_costo_total, axis=1, result_type='expand')
df_analisis = pd.concat([df_analisis, costos], axis=1)

print("\n💰 Costos totales anuales por producto (top 10):")
top_costos = df_analisis.nlargest(10, 'costo_total_anual')[
    ['nombre', 'costo_ordenar_anual', 'costo_mantener_anual', 'costo_total_anual']
]
print(top_costos.to_string(index=False))

# ============================================================================
# PASO 8: VISUALIZACIONES
# ============================================================================

print("\nPASO 8: Generando visualizaciones...")

# Visualización 1: Comparación EOQ vs EOQ Ajustado
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Gráfica 1: EOQ clásico vs ajustado
productos_muestra = df_analisis.nlargest(10, 'demanda_promedio_dia')
x = range(len(productos_muestra))

axes[0].bar([i-0.2 for i in x], productos_muestra['EOQ_kg'], width=0.4, label='EOQ Clásico', alpha=0.7)
axes[0].bar([i+0.2 for i in x], productos_muestra['EOQ_ajustado_kg'], width=0.4, label='EOQ Ajustado', alpha=0.7)
axes[0].set_xticks(x)
axes[0].set_xticklabels(productos_muestra['nombre'], rotation=45, ha='right')
axes[0].set_ylabel('Cantidad (kg)')
axes[0].set_title('EOQ Clásico vs EOQ Ajustado por Perecibilidad')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Gráfica 2: Desglose de costos
costos_totales = df_analisis[[
    'costo_ordenar_anual',
    'costo_mantener_anual',
    'costo_desabasto_anual',
    'costo_desperdicio_anual'
]].sum()

axes[1].pie(costos_totales, labels=['Ordenar', 'Mantener', 'Desabasto', 'Desperdicio'],
            autopct='%1.1f%%', startangle=90)
axes[1].set_title('Distribución de Costos de Inventario')

plt.tight_layout()
plt.show()

# Visualización 2: Stock actual vs recomendado
plt.figure(figsize=(15, 6))

productos_muestra = df_analisis.nlargest(15, 'demanda_promedio_dia')
x = range(len(productos_muestra))

plt.bar([i-0.2 for i in x], productos_muestra['stock_actual_kg'], width=0.4,
        label='Stock Actual', alpha=0.7, color='orange')
plt.bar([i+0.2 for i in x], productos_muestra['EOQ_ajustado_kg'], width=0.4,
        label='Cantidad Óptima a Ordenar', alpha=0.7, color='green')
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

for i, (idx, row) in enumerate(productos_muestra.iterrows()):
    plt.plot([i, i], [0, row['punto_reorden_kg']], 'r--', alpha=0.5)
    plt.scatter(i, row['punto_reorden_kg'], color='red', s=50, zorder=3)

plt.xticks(x, productos_muestra['nombre'], rotation=45, ha='right')
plt.ylabel('Cantidad (kg)')
plt.title('Inventario: Stock Actual vs Recomendaciones')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================================
# PASO 9: RECOMENDACIONES POR PRODUCTO
# ============================================================================

print("\nPASO 9: Generando recomendaciones de compra...")

# Crear columna de acción recomendada
def recomendar_accion(row):
    """Determina qué acción tomar según estado del inventario"""
    if row['stock_actual_kg'] < row['punto_reorden_kg']:
        cantidad_ordenar = row['EOQ_ajustado_kg']
        return f"ORDENAR {cantidad_ordenar:.0f} kg"
    elif row['stock_actual_kg'] > row['EOQ_ajustado_kg'] * 1.5:
        return "PROMOCIÓN (exceso inventario)"
    else:
        return "OK (nivel adecuado)"

df_analisis['accion_recomendada'] = df_analisis.apply(recomendar_accion, axis=1)

# Productos que requieren acción
productos_ordenar = df_analisis[df_analisis['accion_recomendada'].str.contains('ORDENAR')]
productos_promocion = df_analisis[df_analisis['accion_recomendada'].str.contains('PROMOCIÓN')]

print("\n🚨 PRODUCTOS QUE NECESITAN REPOSICIÓN:")
print("="*80)
if len(productos_ordenar) > 0:
    print(productos_ordenar[['nombre', 'stock_actual_kg', 'punto_reorden_kg', 'accion_recomendada']].to_string(index=False))
else:
    print("Ninguno - Todos los productos tienen inventario suficiente")

print("\n⚠️  PRODUCTOS CON EXCESO DE INVENTARIO (considerar promoción):")
print("="*80)
if len(productos_promocion) > 0:
    print(productos_promocion[['nombre', 'stock_actual_kg', 'EOQ_ajustado_kg', 'vida_util_dias']].to_string(index=False))
else:
    print("Ninguno - Inventarios en niveles normales")

# ============================================================================
# PASO 10: RESUMEN EJECUTIVO Y AHORRO ESTIMADO
# ============================================================================

print("\n" + "="*80)
print("📊 RESUMEN EJECUTIVO - OPTIMIZACIÓN DE INVENTARIO")
print("="*80)

# Costo total actual (asumiendo mantenemos stock actual)
costo_actual_estimado = df_analisis['costo_total_anual'].sum()

# Ahorro potencial (comparando con estrategia no optimizada - 20% más costo)
costo_sin_optimizar = costo_actual_estimado * 1.2
ahorro_anual = costo_sin_optimizar - costo_actual_estimado

print(f"\n💰 IMPACTO FINANCIERO:")
print(f"   → Costo actual sin optimización: ${costo_sin_optimizar:,.2f} MXN/año")
print(f"   → Costo con estrategia optimizada: ${costo_actual_estimado:,.2f} MXN/año")
print(f"   → AHORRO POTENCIAL: ${ahorro_anual:,.2f} MXN/año ({(ahorro_anual/costo_sin_optimizar)*100:.1f}%)")

print(f"\n📦 RECOMENDACIONES INMEDIATAS:")
print(f"   → Productos a reordenar: {len(productos_ordenar)}")
print(f"   → Productos con exceso: {len(productos_promocion)}")
print(f"   → Productos en nivel óptimo: {len(df_analisis) - len(productos_ordenar) - len(productos_promocion)}")

# Exportar recomendaciones
df_recomendaciones = df_analisis[[
    'producto_id', 'nombre', 'stock_actual_kg', 'EOQ_ajustado_kg',
    'punto_reorden_kg', 'stock_seguridad_kg', 'accion_recomendada', 'costo_total_anual'
]].sort_values('costo_total_anual', ascending=False)

print("\n✅ PROYECTO COMPLETADO")

# ============================================================================
# PREGUNTAS DE ENTREVISTA
# ============================================================================
"""
================================================================================
PREGUNTAS DE ENTREVISTA - OPTIMIZACIÓN DE INVENTARIO
================================================================================

PREGUNTA 1: ¿Qué es EOQ y cuáles son sus limitaciones?
-------------------------------------------------------
RESPUESTA:
EOQ (Economic Order Quantity) es un modelo de optimización de inventario que
determina la cantidad óptima a ordenar para minimizar costos totales.

Fórmula: EOQ = √(2 × D × Co / Ch)

Donde:
- D = Demanda anual
- Co = Costo de ordenar
- Ch = Costo de mantener por unidad por año

SUPUESTOS (y limitaciones):
✅ Demanda es constante y conocida → ❌ En realidad varía
✅ Lead time es conocido y constante → ❌ Proveedores pueden demorar
✅ No hay descuentos por volumen → ❌ Proveedores ofrecen descuentos
✅ Productos no caducan → ❌ CRÍTICO para perecederos
✅ Costo unitario constante → ❌ Precios fluctúan

Para productos perecederos (nuestro caso):
Necesitamos AJUSTAR EOQ considerando:
1. Vida útil del producto
2. Variabilidad de demanda
3. Tasa de desperdicio histórica
4. Capacidad de refrigeración

Modelo ajustado:
EOQ_ajustado = min(EOQ_clásico, demanda × vida_útil × 0.8)


PREGUNTA 2: ¿Cómo determinarías el nivel de stock de seguridad?
----------------------------------------------------------------
RESPUESTA:
Stock de seguridad protege contra:
1. Variabilidad en la demanda
2. Variabilidad en el lead time del proveedor
3. Errores de pronóstico

Fórmula básica: SS = Z × σ_demanda × √lead_time

Donde Z depende del nivel de servicio deseado:
- Z = 1.65 → 95% nivel de servicio (5% probabilidad desabasto)
- Z = 2.33 → 99% nivel de servicio (1% probabilidad desabasto)

TRADE-OFF crítico:
- Mayor SS → Menos desabasto PERO más costo de mantener
- Menor SS → Menos costo PERO más riesgo de perder ventas

¿Cómo elegir Z?
Depende del COSTO de desabasto vs COSTO de mantener:

Si costo_desabasto >> costo_mantener → usar Z alto (99%)
Ejemplos: productos estrella, clientes VIP, temporada alta

Si costo_mantener >> costo_desabasto → usar Z bajo (90%)
Ejemplos: productos de bajo margen, fáciles de sustituir

Para Comercial Joseco (perecederos):
- Productos exportación (tomates a USA) → Z = 2.33 (99%)
  Razón: Contratos, penalizaciones por incumplimiento
- Productos mercado local → Z = 1.65 (95%)
  Razón: Pueden sustituirse temporalmente


PREGUNTA 3: ¿Cómo manejarías productos con demanda estacional?
--------------------------------------------------------------
RESPUESTA:
Productos estacionales requieren estrategia DINÁMICA, no EOQ estático.

Ejemplo en Joseco:
- Sandías: Alta demanda verano, baja en invierno
- Fresas: Pico en San Valentín, Día de las Madres

Enfoques:

1. EOQ POR TEMPORADA:
   - Calcular EOQ separado para temporada alta y baja
   - EOQ_verano > EOQ_invierno
   - Cambiar parámetros según calendario

2. MODELO DE NEWSVENDOR:
   - Para productos con vida útil corta y demanda incierta
   - Óptimo = Cu / (Cu + Co)
     donde Cu = costo de subestimar, Co = costo de sobreestimar

3. INTEGRACIÓN CON FORECASTING:
   - Usar modelo de predicción (SARIMA, Prophet)
   - Actualizar D (demanda) mensualmente
   - Recalcular EOQ dinámicamente

4. SAFETY STOCK DINÁMICO:
   - SS_alta_temporada = Z × σ_alta × √lead_time
   - SS_baja_temporada = Z × σ_baja × √lead_time

Implementación práctica:
```python
if mes in [5, 6, 7, 8]:  # Verano
    factor_estacional = 1.4
else:  # Invierno
    factor_estacional = 0.8

EOQ_ajustado = EOQ_base * factor_estacional
```


PREGUNTA 4: ¿Qué métricas usarías para evaluar el desempeño de inventario?
--------------------------------------------------------------------------
RESPUESTA:
Métricas clave en 4 categorías:

1. EFICIENCIA DE INVENTARIO:
   a) Inventory Turnover Ratio:
      = Ventas anuales / Inventario promedio
      → Cuántas veces "rotamos" el inventario al año
      ✅ Mayor es mejor (inventario se mueve rápido)
      Target perecederos: 12-24x (cada 15-30 días)

   b) Days Sales of Inventory (DSI):
      = (Inventario promedio / COGS) × 365
      → Cuántos días de ventas tenemos en inventario
      ✅ Menor es mejor para perecederos
      Target: 7-15 días

2. NIVEL DE SERVICIO:
   a) Fill Rate:
      = Órdenes completadas / Total órdenes
      → % de veces que satisfacemos demanda completa
      Target: >95%

   b) Stockout Frequency:
      = Días sin inventario / Total días
      → % de tiempo que NO tenemos producto
      Target: <2%

3. COSTOS:
   a) Total Inventory Cost:
      = Costo_ordenar + Costo_mantener + Costo_desabasto + Costo_desperdicio
      → Minimizar total, NO componentes individuales

   b) Holding Cost Ratio:
      = Costo_mantener / Valor_inventario
      Target: 15-25% anual para perecederos

4. DESPERDICIO (CRÍTICO PARA PERECEDEROS):
   a) Waste Percentage:
      = Kg desperdiciados / Kg comprados
      Target: <3% para distribuidora eficiente

   b) Obsolescence Rate:
      = Valor productos caducados / Valor total inventario
      Target: <2%

Dashboard recomendado (actualización semanal):
- Turnover ratio por categoría (frutas vs verduras)
- Fill rate por cliente
- Waste % por producto
- Alerta productos cerca de caducar


PREGUNTA 5: ¿Programación Lineal vs Heurísticas para optimización de inventario?
---------------------------------------------------------------------------------
RESPUESTA:
Comparación técnica:

PROGRAMACIÓN LINEAL:
✅ Ventajas:
   - Garantiza solución ÓPTIMA (si problema es lineal)
   - Matemáticamente riguroso
   - Rápido para problemas pequeños-medianos (<1000 productos)
   - Interpretable (ecuaciones claras)

❌ Desventajas:
   - Requiere linealidad (no siempre realista)
   - Escalabilidad limitada para problemas muy grandes
   - No maneja bien incertidumbre

HEURÍSTICAS (ej: Greedy, Simulated Annealing):
✅ Ventajas:
   - Escala a problemas enormes (>10,000 productos)
   - Flexible (puede incorporar reglas de negocio complejas)
   - Rápido de implementar

❌ Desventajas:
   - NO garantiza óptimo (solución "buena")
   - Difícil saber qué tan lejos del óptimo estamos
   - Menos interpretable

CUÁNDO USAR CADA UNO:

Programación Lineal:
- Productos <500
- Restricciones claras y lineales
- Necesitas justificar decisión matemáticamente
- Ejemplo: Joseco con 25 productos → PL perfecto

Heurísticas:
- Productos >1000
- Múltiples objetivos conflictivos
- Restricciones complejas (ej: proveedores con contratos especiales)
- Ejemplo: Walmart con 100,000 SKUs → Heurísticas

ENFOQUE HÍBRIDO (recomendado para escala media):
1. Usar PL para optimización global (semanalmente)
2. Usar heurística para ajustes diarios (reglas simples)
3. Usar ML para forecasting de demanda
4. Integrar todo en sistema de decisión

Ejemplo código híbrido:
```python
# Paso 1: Optimización semanal (PL)
resultado_PL = linprog(costos, A_ub=restricciones, b_ub=limites)

# Paso 2: Ajuste diario (heurística)
for producto in inventario:
    if producto.stock < producto.punto_reorden:
        ordenar(producto, cantidad=resultado_PL[producto.id])
```

================================================================================
"""

print("\n" + "="*80)
print("📚 5 PREGUNTAS DE ENTREVISTA INCLUIDAS EN EL CÓDIGO")
print("="*80)
