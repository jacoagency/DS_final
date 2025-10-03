"""
================================================================================
PROYECTO 7: OPTIMIZACIÓN DE RUTAS DE DISTRIBUCIÓN
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco necesita optimizar sus rutas de distribución para:
1. Reducir costos de combustible y mantenimiento
2. Optimizar uso de flota de vehículos
3. Mejorar tiempos de entrega (productos perecederos)
4. Aumentar capacidad de entregas diarias

PROBLEMA A RESOLVER:
--------------------
Dado un conjunto de clientes a visitar:
- ¿Cuál es la ruta óptima para minimizar distancia/tiempo?
- ¿Cuántos vehículos necesitamos?
- ¿Qué clientes asignar a cada vehículo?

TÉCNICA UTILIZADA: Vehicle Routing Problem (VRP)
-------------------------------------------------

¿QUÉ ES EL VRP?
---------------

VRP = Vehicle Routing Problem (Problema de Ruteo de Vehículos)

Es una generalización del famoso "Traveling Salesman Problem" (TSP) pero con:
- Múltiples vehículos (no solo uno)
- Capacidad limitada de vehículos
- Múltiples restricciones (tiempo, ventanas de entrega)

TIPOS DE VRP:

1. CVRP (Capacitated VRP):
   - Vehículos con capacidad limitada
   - Lo más común en logística

2. VRPTW (VRP with Time Windows):
   - Clientes con horarios de entrega específicos
   - Común en entregas urbanas

3. MDVRP (Multi-Depot VRP):
   - Múltiples centros de distribución
   - Nuestro caso: solo 1 centro

En este proyecto: CVRP (Capacitated VRP)

¿POR QUÉ ES DIFÍCIL?
--------------------
- Problema NP-Hard (complejidad exponencial)
- 10 clientes = 3,628,800 combinaciones posibles
- 20 clientes = 2.4 x 10^18 combinaciones
- Solución exacta solo para <20 clientes

Solución: ALGORITMOS HEURÍSTICOS
- No garantizan óptimo global
- Encuentran soluciones "suficientemente buenas"
- Rápidos y escalables

ALGORITMOS USADOS EN ESTE PROYECTO:

1. **Nearest Neighbor** (Construcción inicial):
   - Empezar en depósito
   - Ir al cliente más cercano
   - Repetir hasta completar ruta
   - Complejidad: O(n²)

2. **2-opt** (Mejora iterativa):
   - Tomar 2 aristas de la ruta
   - Intercambiarlas si mejora la distancia
   - Repetir hasta no encontrar mejoras
   - Complejidad: O(n²) por iteración

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas/numpy: Manipulación de datos
- matplotlib/seaborn: Visualización
- scipy.spatial.distance: Cálculo de distancias
- itertools: Permutaciones y combinaciones
- random: Algoritmos estocásticos
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist, euclidean
from itertools import combinations
import random
import warnings
warnings.filterwarnings('ignore')

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PROYECTO 7: OPTIMIZACIÓN DE RUTAS - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: CARGAR Y PREPARAR DATOS
# ============================================================================
"""
¿Qué datos necesitamos?
- clientes.csv: Ubicaciones (lat, lon) y demanda (kg)
- transporte.csv: Histórico de rutas (para benchmarking)

Para este problema, necesitamos:
1. Coordenadas (lat, lon) de cada cliente
2. Demanda de cada cliente (kg)
3. Coordenadas del depósito (centro de distribución)
4. Capacidad de vehículos (kg)
"""

print("\nPASO 2: Cargando datos...")

# Cargar datos
clientes = pd.read_csv('../data/clientes.csv')
transporte = pd.read_csv('../data/transporte.csv')

print(f"\nDatos cargados:")
print(f"  - {len(clientes)} clientes")
print(f"  - {len(transporte):,} registros de transporte histórico")

# Filtrar clientes de una región específica para el ejemplo
# (En producción, optimizaríamos todas las regiones)
region_ejemplo = 'Chihuahua'
clientes_region = clientes[clientes['estado'] == region_ejemplo].copy()

print(f"\nFiltrando región: {region_ejemplo}")
print(f"  - {len(clientes_region)} clientes en {region_ejemplo}")

# Generar coordenadas sintéticas para clientes
# (En datos reales, usaríamos geocoding de direcciones)
np.random.seed(42)
clientes_region['lat'] = 28.6 + np.random.randn(len(clientes_region)) * 0.1  # Chihuahua ~28.6°N
clientes_region['lon'] = -106.0 + np.random.randn(len(clientes_region)) * 0.15  # Chihuahua ~106°W

# Generar demanda diaria promedio para cada cliente (kg)
clientes_region['demanda_diaria_kg'] = np.random.randint(50, 500, len(clientes_region))

# Depósito (centro de distribución)
DEPOSITO = {
    'cliente_id': 'DEPOSITO',
    'nombre': 'Centro Distribución Joseco',
    'lat': 28.6353,  # Centro de Chihuahua
    'lon': -106.0889,
    'demanda_diaria_kg': 0
}

print(f"\nDepósito ubicado en:")
print(f"  - Lat: {DEPOSITO['lat']}, Lon: {DEPOSITO['lon']}")

# ============================================================================
# PASO 3: PARÁMETROS DEL PROBLEMA VRP
# ============================================================================
"""
Parámetros clave del VRP:

1. CAPACIDAD DE VEHÍCULO:
   - Camión pequeño: 1000 kg
   - Camión mediano: 2000 kg
   - Camión grande: 5000 kg

2. COSTO POR KM:
   - Combustible: ~$0.50 USD/km
   - Desgaste: ~$0.20 USD/km
   - Total: ~$0.70 USD/km

3. TIEMPO PROMEDIO:
   - Velocidad promedio: 40 km/h en ciudad
   - Tiempo de descarga: 15 min por cliente

4. JORNADA LABORAL:
   - 8 horas por día
   - Máximo 320 km por ruta (8h * 40 km/h)
"""

print("\nPASO 3: Configurando parámetros VRP...")

# Parámetros
CAPACIDAD_VEHICULO = 2000  # kg
COSTO_POR_KM = 0.70        # USD
VELOCIDAD_PROMEDIO = 40     # km/h
TIEMPO_DESCARGA = 0.25      # horas (15 min)

print(f"\nParámetros configurados:")
print(f"  - Capacidad vehículo: {CAPACIDAD_VEHICULO} kg")
print(f"  - Costo por km: ${COSTO_POR_KM}/km")
print(f"  - Velocidad promedio: {VELOCIDAD_PROMEDIO} km/h")
print(f"  - Tiempo descarga: {TIEMPO_DESCARGA*60:.0f} min")

# Para el ejemplo, seleccionar subset de clientes (20 clientes)
# (En producción, optimizaríamos todos)
N_CLIENTES_EJEMPLO = 20
clientes_vrp = clientes_region.head(N_CLIENTES_EJEMPLO).copy()

print(f"\nClientes para optimización: {len(clientes_vrp)}")
print(f"Demanda total: {clientes_vrp['demanda_diaria_kg'].sum():,} kg")
print(f"Vehículos necesarios (mínimo): {np.ceil(clientes_vrp['demanda_diaria_kg'].sum() / CAPACIDAD_VEHICULO):.0f}")

# ============================================================================
# PASO 4: CALCULAR MATRIZ DE DISTANCIAS
# ============================================================================
"""
¿Qué es la matriz de distancias?

Matriz NxN donde cada elemento (i,j) = distancia entre punto i y punto j

Para este ejemplo, usamos distancia euclidiana:
  distancia = √((lat1 - lat2)² + (lon1 - lon2)²)

En producción, usaríamos:
- Google Maps Distance Matrix API
- OpenStreetMap con OSRM
- Considera rutas reales, tráfico, restricciones

Conversión de grados a km (aproximado):
- 1° latitud ≈ 111 km
- 1° longitud ≈ 111 * cos(latitud) km
"""

print("\nPASO 4: Calculando matriz de distancias...")

def calcular_distancia_km(lat1, lon1, lat2, lon2):
    """
    Calcula distancia entre dos puntos geográficos (aproximación simple)

    Fórmula: Distancia euclidiana con conversión a km
    """
    # Convertir diferencias de grados a km
    lat_km = (lat2 - lat1) * 111  # 1° lat ≈ 111 km
    lon_km = (lon2 - lon1) * 111 * np.cos(np.radians(lat1))  # Ajuste por latitud

    # Distancia euclidiana
    distancia = np.sqrt(lat_km**2 + lon_km**2)
    return distancia

# Crear lista de todos los puntos (depósito + clientes)
puntos = []
puntos.append(DEPOSITO)  # Índice 0 = depósito
for _, cliente in clientes_vrp.iterrows():
    puntos.append({
        'cliente_id': cliente['cliente_id'],
        'nombre': cliente['nombre'],
        'lat': cliente['lat'],
        'lon': cliente['lon'],
        'demanda_diaria_kg': cliente['demanda_diaria_kg']
    })

n_puntos = len(puntos)
print(f"Total de puntos (depósito + clientes): {n_puntos}")

# Calcular matriz de distancias
distancias = np.zeros((n_puntos, n_puntos))

for i in range(n_puntos):
    for j in range(n_puntos):
        if i != j:
            distancias[i][j] = calcular_distancia_km(
                puntos[i]['lat'], puntos[i]['lon'],
                puntos[j]['lat'], puntos[j]['lon']
            )

print(f"\nMatriz de distancias calculada: {distancias.shape}")
print(f"Distancia promedio entre puntos: {distancias[distancias > 0].mean():.2f} km")
print(f"Distancia máxima: {distancias.max():.2f} km")

# ============================================================================
# PASO 5: ALGORITMO NEAREST NEIGHBOR (CONSTRUCCIÓN INICIAL)
# ============================================================================
"""
NEAREST NEIGHBOR HEURISTIC
--------------------------

Algoritmo:
1. Empezar en depósito
2. Ir al cliente no visitado más cercano
3. Si vehículo lleno → regresar a depósito, iniciar nueva ruta
4. Repetir hasta visitar todos los clientes

Ventajas:
- ✅ Rápido: O(n²)
- ✅ Simple de implementar
- ✅ Solución factible garantizada

Desventajas:
- ❌ No garantiza óptimo
- ❌ Solución puede ser 20-50% peor que óptimo
- ❌ Sensible a punto de inicio
"""

print("\nPASO 5: Generando solución inicial (Nearest Neighbor)...")

def nearest_neighbor_vrp(distancias, demandas, capacidad, deposito=0):
    """
    Construye solución inicial usando Nearest Neighbor

    Args:
        distancias: Matriz de distancias
        demandas: Lista de demandas de cada cliente
        capacidad: Capacidad del vehículo
        deposito: Índice del depósito (default=0)

    Returns:
        rutas: Lista de rutas, cada ruta es lista de índices
        distancia_total: Distancia total de todas las rutas
    """
    n = len(distancias)
    visitados = set([deposito])  # Depósito ya "visitado"
    rutas = []
    distancia_total = 0

    while len(visitados) < n:
        # Iniciar nueva ruta desde depósito
        ruta_actual = [deposito]
        carga_actual = 0
        pos_actual = deposito

        while True:
            # Encontrar cliente no visitado más cercano
            mejor_cliente = None
            mejor_distancia = float('inf')

            for cliente in range(n):
                if cliente not in visitados:
                    # Verificar si cabe en el vehículo
                    if carga_actual + demandas[cliente] <= capacidad:
                        dist = distancias[pos_actual][cliente]
                        if dist < mejor_distancia:
                            mejor_distancia = dist
                            mejor_cliente = cliente

            # Si no hay más clientes que quepan, regresar a depósito
            if mejor_cliente is None:
                break

            # Agregar cliente a la ruta
            ruta_actual.append(mejor_cliente)
            visitados.add(mejor_cliente)
            carga_actual += demandas[mejor_cliente]
            distancia_total += mejor_distancia
            pos_actual = mejor_cliente

        # Cerrar ruta: regresar a depósito
        if len(ruta_actual) > 1:  # Solo si visitamos al menos 1 cliente
            distancia_total += distancias[pos_actual][deposito]
            ruta_actual.append(deposito)
            rutas.append(ruta_actual)

    return rutas, distancia_total

# Extraer demandas
demandas = [p['demanda_diaria_kg'] for p in puntos]

# Generar solución inicial
rutas_inicial, distancia_inicial = nearest_neighbor_vrp(distancias, demandas, CAPACIDAD_VEHICULO)

print(f"\nSolución inicial generada:")
print(f"  - Número de rutas: {len(rutas_inicial)}")
print(f"  - Distancia total: {distancia_inicial:.2f} km")
print(f"  - Costo total: ${distancia_inicial * COSTO_POR_KM:.2f}")

for i, ruta in enumerate(rutas_inicial, 1):
    carga = sum(demandas[cliente] for cliente in ruta if cliente != 0)
    distancia_ruta = sum(distancias[ruta[j]][ruta[j+1]] for j in range(len(ruta)-1))
    print(f"\n  Ruta {i}:")
    print(f"    - Clientes: {len(ruta) - 2}")  # -2 porque depósito aparece 2 veces
    print(f"    - Carga: {carga} kg ({carga/CAPACIDAD_VEHICULO*100:.1f}% capacidad)")
    print(f"    - Distancia: {distancia_ruta:.2f} km")

# ============================================================================
# PASO 6: ALGORITMO 2-OPT (MEJORA ITERATIVA)
# ============================================================================
"""
2-OPT HEURISTIC
---------------

¿Qué hace?
Toma 2 aristas de la ruta y las intercambia si mejora la distancia

Ejemplo:
Ruta original: 0 → 1 → 2 → 3 → 4 → 0

Tomar aristas (1,2) y (3,4):
  0 → 1 → 2 → 3 → 4 → 0

Intercambiar:
  0 → 1 → 3 → 2 → 4 → 0

Si nueva distancia < original → aceptar cambio

Algoritmo:
1. Para cada par de aristas en la ruta
2. Intercambiar y calcular nueva distancia
3. Si mejora → aceptar
4. Repetir hasta que no haya mejoras

Complejidad: O(n²) por iteración
Típicamente converge en 10-50 iteraciones
"""

print("\nPASO 6: Optimizando rutas con 2-opt...")

def calcular_distancia_ruta(ruta, distancias):
    """Calcula distancia total de una ruta"""
    return sum(distancias[ruta[i]][ruta[i+1]] for i in range(len(ruta)-1))

def two_opt(ruta, distancias):
    """
    Aplica 2-opt a una ruta para mejorarla

    Args:
        ruta: Lista de índices representando la ruta
        distancias: Matriz de distancias

    Returns:
        ruta_mejorada: Ruta optimizada
        mejora: True si hubo mejora, False si no
    """
    mejor_ruta = ruta.copy()
    mejor_distancia = calcular_distancia_ruta(mejor_ruta, distancias)
    mejora = False

    # Iterar sobre todos los pares de aristas
    for i in range(1, len(ruta) - 2):
        for j in range(i + 1, len(ruta) - 1):
            # Crear nueva ruta invirtiendo segmento entre i y j
            nueva_ruta = ruta.copy()
            nueva_ruta[i:j+1] = reversed(ruta[i:j+1])

            # Calcular distancia de nueva ruta
            nueva_distancia = calcular_distancia_ruta(nueva_ruta, distancias)

            # Si mejora, actualizar
            if nueva_distancia < mejor_distancia:
                mejor_ruta = nueva_ruta
                mejor_distancia = nueva_distancia
                mejora = True

    return mejor_ruta, mejora

def optimizar_rutas_2opt(rutas, distancias, max_iteraciones=100):
    """
    Optimiza todas las rutas usando 2-opt

    Args:
        rutas: Lista de rutas
        distancias: Matriz de distancias
        max_iteraciones: Máximo de iteraciones por ruta

    Returns:
        rutas_optimizadas: Rutas mejoradas
        distancia_total: Distancia total optimizada
    """
    rutas_optimizadas = []

    for idx, ruta in enumerate(rutas):
        print(f"\n  Optimizando ruta {idx + 1}...")
        ruta_actual = ruta.copy()
        iteracion = 0

        while iteracion < max_iteraciones:
            ruta_nueva, hubo_mejora = two_opt(ruta_actual, distancias)

            if hubo_mejora:
                ruta_actual = ruta_nueva
                iteracion += 1
            else:
                # No hay más mejoras, terminar
                break

        distancia_antes = calcular_distancia_ruta(ruta, distancias)
        distancia_despues = calcular_distancia_ruta(ruta_actual, distancias)
        mejora_pct = ((distancia_antes - distancia_despues) / distancia_antes) * 100

        print(f"    - Iteraciones: {iteracion}")
        print(f"    - Distancia antes: {distancia_antes:.2f} km")
        print(f"    - Distancia después: {distancia_despues:.2f} km")
        print(f"    - Mejora: {mejora_pct:.2f}%")

        rutas_optimizadas.append(ruta_actual)

    # Calcular distancia total
    distancia_total = sum(calcular_distancia_ruta(ruta, distancias) for ruta in rutas_optimizadas)

    return rutas_optimizadas, distancia_total

# Optimizar rutas
rutas_optimizadas, distancia_optimizada = optimizar_rutas_2opt(rutas_inicial, distancias)

print(f"\n{'='*80}")
print("COMPARACIÓN: INICIAL VS OPTIMIZADO")
print(f"{'='*80}")
print(f"Distancia inicial:    {distancia_inicial:.2f} km")
print(f"Distancia optimizada: {distancia_optimizada:.2f} km")
print(f"Mejora:               {distancia_inicial - distancia_optimizada:.2f} km ({(distancia_inicial - distancia_optimizada)/distancia_inicial*100:.2f}%)")
print(f"\nCosto inicial:        ${distancia_inicial * COSTO_POR_KM:.2f}")
print(f"Costo optimizado:     ${distancia_optimizada * COSTO_POR_KM:.2f}")
print(f"Ahorro:               ${(distancia_inicial - distancia_optimizada) * COSTO_POR_KM:.2f}")

# ============================================================================
# PASO 7: ANÁLISIS DE RESULTADOS
# ============================================================================

print(f"\n{'='*80}")
print("ANÁLISIS DETALLADO DE RUTAS OPTIMIZADAS:")
print(f"{'='*80}")

for i, ruta in enumerate(rutas_optimizadas, 1):
    print(f"\nRuta {i}:")
    print(f"  Secuencia: {' → '.join([puntos[idx]['cliente_id'] for idx in ruta])}")

    # Estadísticas
    clientes_ruta = [idx for idx in ruta if idx != 0]
    carga_total = sum(demandas[idx] for idx in clientes_ruta)
    distancia_ruta = calcular_distancia_ruta(ruta, distancias)
    tiempo_viaje = distancia_ruta / VELOCIDAD_PROMEDIO
    tiempo_descarga_total = len(clientes_ruta) * TIEMPO_DESCARGA
    tiempo_total = tiempo_viaje + tiempo_descarga_total

    print(f"  Clientes visitados: {len(clientes_ruta)}")
    print(f"  Carga total: {carga_total} kg ({carga_total/CAPACIDAD_VEHICULO*100:.1f}% capacidad)")
    print(f"  Distancia: {distancia_ruta:.2f} km")
    print(f"  Tiempo de viaje: {tiempo_viaje:.2f} horas")
    print(f"  Tiempo de descarga: {tiempo_descarga_total:.2f} horas")
    print(f"  Tiempo total: {tiempo_total:.2f} horas")
    print(f"  Costo: ${distancia_ruta * COSTO_POR_KM:.2f}")

# ============================================================================
# PASO 8: VISUALIZACIONES
# ============================================================================

print("\nPASO 8: Generando visualizaciones...")

fig = plt.figure(figsize=(16, 12))

# 1. Mapa de rutas optimizadas
ax1 = plt.subplot(2, 2, 1)

# Colores para cada ruta
colores = plt.cm.tab10(np.linspace(0, 1, len(rutas_optimizadas)))

for i, ruta in enumerate(rutas_optimizadas):
    # Extraer coordenadas
    lats = [puntos[idx]['lat'] for idx in ruta]
    lons = [puntos[idx]['lon'] for idx in ruta]

    # Dibujar ruta
    ax1.plot(lons, lats, 'o-', color=colores[i], linewidth=2,
             markersize=8, label=f'Ruta {i+1}', alpha=0.7)

# Marcar depósito
ax1.plot(DEPOSITO['lon'], DEPOSITO['lat'], 's', color='red',
         markersize=15, label='Depósito', zorder=10)

ax1.set_xlabel('Longitud')
ax1.set_ylabel('Latitud')
ax1.set_title('Rutas Optimizadas - Mapa')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# 2. Comparación inicial vs optimizado
ax2 = plt.subplot(2, 2, 2)
categorias = ['Inicial', 'Optimizado']
distancias_comp = [distancia_inicial, distancia_optimizada]
costos_comp = [d * COSTO_POR_KM for d in distancias_comp]

x = np.arange(len(categorias))
width = 0.35

bars1 = ax2.bar(x - width/2, distancias_comp, width, label='Distancia (km)', alpha=0.8)
ax2_twin = ax2.twinx()
bars2 = ax2_twin.bar(x + width/2, costos_comp, width, label='Costo ($)', alpha=0.8, color='orange')

ax2.set_xlabel('Solución')
ax2.set_ylabel('Distancia (km)', color='tab:blue')
ax2_twin.set_ylabel('Costo ($)', color='tab:orange')
ax2.set_title('Comparación: Inicial vs Optimizado')
ax2.set_xticks(x)
ax2.set_xticklabels(categorias)
ax2.legend(loc='upper left')
ax2_twin.legend(loc='upper right')

# Agregar valores en las barras
for bar in bars1:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom')

for bar in bars2:
    height = bar.get_height()
    ax2_twin.text(bar.get_x() + bar.get_width()/2., height,
                  f'${height:.1f}', ha='center', va='bottom')

# 3. Carga por ruta
ax3 = plt.subplot(2, 2, 3)
cargas = []
for ruta in rutas_optimizadas:
    clientes_ruta = [idx for idx in ruta if idx != 0]
    carga = sum(demandas[idx] for idx in clientes_ruta)
    cargas.append(carga)

ax3.bar(range(1, len(cargas) + 1), cargas, alpha=0.7, edgecolor='black')
ax3.axhline(y=CAPACIDAD_VEHICULO, color='r', linestyle='--',
            label=f'Capacidad ({CAPACIDAD_VEHICULO} kg)')
ax3.set_xlabel('Ruta')
ax3.set_ylabel('Carga (kg)')
ax3.set_title('Carga por Ruta')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# 4. Distancia y tiempo por ruta
ax4 = plt.subplot(2, 2, 4)
distancias_rutas = [calcular_distancia_ruta(ruta, distancias) for ruta in rutas_optimizadas]
tiempos_rutas = [d / VELOCIDAD_PROMEDIO for d in distancias_rutas]

x_rutas = range(1, len(rutas_optimizadas) + 1)
ax4.bar(x_rutas, distancias_rutas, alpha=0.7, label='Distancia (km)', edgecolor='black')
ax4_twin = ax4.twinx()
ax4_twin.plot(x_rutas, tiempos_rutas, 'ro-', linewidth=2,
              markersize=8, label='Tiempo (h)')

ax4.set_xlabel('Ruta')
ax4.set_ylabel('Distancia (km)', color='tab:blue')
ax4_twin.set_ylabel('Tiempo (horas)', color='tab:red')
ax4.set_title('Distancia y Tiempo por Ruta')
ax4.legend(loc='upper left')
ax4_twin.legend(loc='upper right')
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('optimizacion_rutas.png', dpi=300, bbox_inches='tight')
print("  ✅ Gráficas guardadas como 'optimizacion_rutas.png'")
plt.close()

# ============================================================================
# PASO 9: IMPACTO DE NEGOCIO
# ============================================================================

print(f"\n{'='*80}")
print("IMPACTO DE NEGOCIO:")
print(f"{'='*80}")

# Métricas diarias
ahorro_diario_km = distancia_inicial - distancia_optimizada
ahorro_diario_usd = ahorro_diario_km * COSTO_POR_KM
tiempo_inicial = distancia_inicial / VELOCIDAD_PROMEDIO
tiempo_optimizado = distancia_optimizada / VELOCIDAD_PROMEDIO
ahorro_tiempo = tiempo_inicial - tiempo_optimizado

print(f"\nMétricas Diarias:")
print(f"  - Ahorro en distancia: {ahorro_diario_km:.2f} km ({ahorro_diario_km/distancia_inicial*100:.2f}%)")
print(f"  - Ahorro en costo: ${ahorro_diario_usd:.2f}")
print(f"  - Ahorro en tiempo: {ahorro_tiempo:.2f} horas")

# Proyección mensual y anual
dias_operacion_mes = 26  # ~26 días hábiles
dias_operacion_anual = 312  # ~312 días hábiles (26*12)

ahorro_mensual = ahorro_diario_usd * dias_operacion_mes
ahorro_anual = ahorro_diario_usd * dias_operacion_anual

print(f"\nProyección Mensual ({dias_operacion_mes} días):")
print(f"  - Ahorro total: ${ahorro_mensual:,.2f}")
print(f"  - Km ahorrados: {ahorro_diario_km * dias_operacion_mes:,.2f} km")

print(f"\nProyección Anual ({dias_operacion_anual} días):")
print(f"  - Ahorro total: ${ahorro_anual:,.2f}")
print(f"  - Km ahorrados: {ahorro_diario_km * dias_operacion_anual:,.2f} km")

# Emisiones de CO2 (aproximado)
# Camión diesel: ~0.8 kg CO2 por km
co2_por_km = 0.8  # kg
reduccion_co2_anual = ahorro_diario_km * dias_operacion_anual * co2_por_km

print(f"\nImpacto Ambiental:")
print(f"  - Reducción CO2 anual: {reduccion_co2_anual:,.2f} kg ({reduccion_co2_anual/1000:.2f} toneladas)")

# ============================================================================
# PASO 10: EXPORTAR RESULTADOS
# ============================================================================

print("\nPASO 10: Exportando resultados...")

# 1. Rutas optimizadas en formato CSV
rutas_export = []
for i, ruta in enumerate(rutas_optimizadas, 1):
    for orden, idx in enumerate(ruta):
        rutas_export.append({
            'ruta_id': i,
            'orden_visita': orden,
            'cliente_id': puntos[idx]['cliente_id'],
            'nombre': puntos[idx]['nombre'],
            'lat': puntos[idx]['lat'],
            'lon': puntos[idx]['lon'],
            'demanda_kg': puntos[idx]['demanda_diaria_kg']
        })

df_rutas = pd.DataFrame(rutas_export)
df_rutas.to_csv('rutas_optimizadas.csv', index=False)
print("  ✅ Rutas exportadas: rutas_optimizadas.csv")

# 2. Resumen de optimización
resumen = {
    'Métrica': [
        'Clientes totales', 'Número de rutas', 'Distancia inicial (km)',
        'Distancia optimizada (km)', 'Mejora (%)', 'Ahorro diario ($)',
        'Ahorro mensual ($)', 'Ahorro anual ($)', 'Reducción CO2 anual (kg)'
    ],
    'Valor': [
        len(clientes_vrp), len(rutas_optimizadas), f'{distancia_inicial:.2f}',
        f'{distancia_optimizada:.2f}', f'{(ahorro_diario_km/distancia_inicial*100):.2f}',
        f'{ahorro_diario_usd:.2f}', f'{ahorro_mensual:.2f}', f'{ahorro_anual:.2f}',
        f'{reduccion_co2_anual:.2f}'
    ]
}

df_resumen = pd.DataFrame(resumen)
df_resumen.to_csv('resumen_optimizacion.csv', index=False)
print("  ✅ Resumen exportado: resumen_optimizacion.csv")

print("="*80)
print("PROYECTO COMPLETADO")
print("="*80)

"""
================================================================================
SECCIÓN DE PREGUNTAS DE ENTREVISTA
================================================================================

PREGUNTA 1: ¿Qué es el Vehicle Routing Problem y por qué es difícil?
--------------------------------------------------------------------

RESPUESTA:

VEHICLE ROUTING PROBLEM (VRP)
-----------------------------

Definición:
- Dado un conjunto de clientes con ubicaciones y demandas
- Y una flota de vehículos con capacidad limitada
- Encontrar rutas óptimas que minimicen distancia/costo

Variantes:
1. CVRP (Capacitated): Vehículos con límite de carga
2. VRPTW (Time Windows): Horarios de entrega específicos
3. MDVRP (Multi-Depot): Múltiples centros de distribución
4. VRPPD (Pickup-Delivery): Recoger y entregar en misma ruta

¿POR QUÉ ES DIFÍCIL?

1. COMPLEJIDAD COMPUTACIONAL:
   - Problema NP-Hard
   - Número de soluciones posibles crece exponencialmente

   Ejemplo:
   - 10 clientes: 10! = 3,628,800 combinaciones
   - 20 clientes: 20! = 2.4 × 10^18 combinaciones
   - 30 clientes: 30! = 2.7 × 10^32 combinaciones

2. MÚLTIPLES OBJETIVOS CONFLICTIVOS:
   - Minimizar distancia
   - Minimizar número de vehículos
   - Balancear carga entre vehículos
   - Cumplir ventanas de tiempo
   - Respetar capacidades

3. RESTRICCIONES REALES:
   - Jornadas laborales limitadas
   - Tráfico variable
   - Tipos de vehículos diferentes
   - Restricciones de acceso (peso, tamaño)
   - Prioridades de clientes

ENFOQUES DE SOLUCIÓN:

1. EXACTOS (solo para <20 clientes):
   - Branch and Bound
   - Programación Lineal Entera
   - Garantizan óptimo global
   - Muy lentos para problemas grandes

2. HEURÍSTICOS (para cualquier tamaño):
   - Nearest Neighbor
   - Savings Algorithm
   - Sweep Algorithm
   - No garantizan óptimo
   - Rápidos y prácticos

3. METAHEURÍSTICOS (mejor balance):
   - Algoritmos Genéticos
   - Simulated Annealing
   - Tabu Search
   - Soluciones muy buenas (5-10% del óptimo)

En la práctica: Usamos heurísticos + metaheurísticos


PREGUNTA 2: Explica el algoritmo Nearest Neighbor para VRP
-----------------------------------------------------------

RESPUESTA:

NEAREST NEIGHBOR (NN) ALGORITHM
-------------------------------

Concepto: Constructivo, greedy (codicioso)

ALGORITMO PASO A PASO:

1. INICIALIZACIÓN:
   - Empezar en el depósito
   - Vehículo vacío (carga = 0)

2. CONSTRUCCIÓN DE RUTA:
   while quedan clientes sin visitar:
       a) Encontrar cliente no visitado MÁS CERCANO
       b) Verificar si cabe en vehículo (carga + demanda ≤ capacidad)
       c) Si cabe:
          - Agregar a ruta
          - Actualizar carga
          - Ir a ese cliente
       d) Si no cabe:
          - Regresar a depósito
          - Iniciar nueva ruta con nuevo vehículo

3. CIERRE:
   - Última ruta regresa a depósito
   - FIN

PSEUDOCÓDIGO:
```python
def nearest_neighbor(clientes, capacidad):
    rutas = []
    visitados = set()

    while len(visitados) < len(clientes):
        ruta = [DEPOSITO]
        carga = 0
        pos = DEPOSITO

        while True:
            # Buscar más cercano no visitado que quepa
            mejor = None
            mejor_dist = infinito

            for cliente in clientes:
                if cliente not in visitados:
                    if carga + cliente.demanda <= capacidad:
                        dist = distancia(pos, cliente)
                        if dist < mejor_dist:
                            mejor = cliente
                            mejor_dist = dist

            if mejor is None:
                break  # No hay más clientes que quepan

            # Agregar a ruta
            ruta.append(mejor)
            visitados.add(mejor)
            carga += mejor.demanda
            pos = mejor

        ruta.append(DEPOSITO)  # Regresar
        rutas.append(ruta)

    return rutas
```

VENTAJAS:
- ✅ Muy rápido: O(n²)
- ✅ Simple de implementar
- ✅ Siempre encuentra solución factible
- ✅ Buen punto de partida para optimización

DESVENTAJAS:
- ❌ No garantiza óptimo (típicamente 20-50% peor)
- ❌ Miope (decisiones locales, no ve big picture)
- ❌ Sensible al orden de construcción

MEJORAS POSIBLES:
1. Multi-start: Probar desde diferentes clientes iniciales
2. Farthest Insertion: Empezar con más lejano (en vez de cercano)
3. Combinación con 2-opt para optimizar después


PREGUNTA 3: ¿Qué es el algoritmo 2-opt y cómo mejora las rutas?
---------------------------------------------------------------

RESPUESTA:

2-OPT ALGORITHM
--------------

Concepto: Mejora iterativa, local search

¿QUÉ HACE?
Toma 2 aristas de una ruta y las "cruza" para ver si mejora

VISUALIZACIÓN:

Ruta original:
  1 → 2 → 3 → 4 → 5 → 1

Seleccionar aristas (2,3) y (4,5):
  1 → 2 ╲  ╱ 4 → 5 → 1
         ╳
  1 → 2 ╱  ╲ 3 → 5 → 1

Nueva ruta:
  1 → 2 → 4 → 3 → 5 → 1
         (invertido segmento)

ALGORITMO:

```python
def two_opt(ruta, distancias):
    mejorado = True

    while mejorado:
        mejorado = False

        for i in range(1, len(ruta) - 2):
            for j in range(i + 1, len(ruta) - 1):
                # Calcular distancia actual
                dist_actual = (
                    distancias[ruta[i-1]][ruta[i]] +
                    distancias[ruta[j]][ruta[j+1]]
                )

                # Calcular distancia con intercambio
                dist_nueva = (
                    distancias[ruta[i-1]][ruta[j]] +
                    distancias[ruta[i]][ruta[j+1]]
                )

                # Si mejora, hacer intercambio
                if dist_nueva < dist_actual:
                    ruta[i:j+1] = reversed(ruta[i:j+1])
                    mejorado = True

    return ruta
```

EJEMPLO NUMÉRICO:

Ruta: A → B → C → D → A
Distancias:
  A-B: 10, B-C: 20, C-D: 15, D-A: 10
  Total: 55 km

Probar intercambio (B,C) y (C,D):
  A → C → B → D → A
  A-C: 25, C-B: 20, B-D: 12, D-A: 10
  Total: 67 km
  → NO mejora, rechazar

Probar intercambio (A,B) y (D,A):
  A → D → C → B → A
  A-D: 10, D-C: 15, C-B: 20, B-A: 10
  Total: 55 km
  → Igual, no cambiar

VENTAJAS:
- ✅ Simple de implementar
- ✅ Efectivo (típica mejora 10-30%)
- ✅ Garantiza solución no peor que inicial
- ✅ Rápido: O(n²) por iteración

DESVENTAJAS:
- ❌ Puede quedar atrapado en óptimo local
- ❌ No explora cambios grandes (solo 2 aristas)
- ❌ No cambia clientes entre rutas diferentes

VARIANTES MEJORADAS:
1. 3-opt: Intercambia 3 aristas (más lento, mejor resultado)
2. Or-opt: Reubica secuencias de 1-3 clientes
3. Variable Neighborhood Search: Combina múltiples operadores


PREGUNTA 4: ¿Cómo extenderías esto a un problema real más complejo?
-------------------------------------------------------------------

RESPUESTA:

EXTENSIONES PARA PROBLEMAS REALES:

1. TIME WINDOWS (Ventanas de Tiempo):
-----------------------------------
   Problema: Clientes solo reciben entre 8am-12pm

   Solución:
   - Agregar restricción de tiempo a cada cliente
   - Modificar Nearest Neighbor: considerar tiempo de llegada
   - Penalizar soluciones que violan ventanas

   ```python
   class Cliente:
       def __init__(self):
           self.ventana_inicio = 8.0  # 8am
           self.ventana_fin = 12.0    # 12pm

   def es_factible(cliente, tiempo_llegada):
       return (cliente.ventana_inicio <=
               tiempo_llegada <=
               cliente.ventana_fin)
   ```

2. MÚLTIPLES DEPÓSITOS:
---------------------
   Problema: 3 centros de distribución diferentes

   Solución:
   - Clustering de clientes por depósito más cercano
   - Resolver VRP independiente por cluster
   - O usar algoritmo de asignación (Assignment Problem)

3. FLOTA HETEROGÉNEA:
------------------
   Problema: Camiones de diferentes tamaños y costos

   - Pequeño: 1000 kg, $0.50/km
   - Mediano: 2000 kg, $0.70/km
   - Grande: 5000 kg, $1.00/km

   Solución:
   - Primero asignar vehículos (preferir más económico)
   - Luego optimizar rutas por tipo

4. PICKUP AND DELIVERY:
---------------------
   Problema: Recoger productos vacíos en mismo viaje

   Solución:
   - Agregar constraint: pickup antes de delivery
   - Modificar capacidad: considerar carga+recogida

5. TRÁFICO DINÁMICO:
------------------
   Problema: Distancias varían por hora del día

   Solución:
   - Usar matriz de distancias time-dependent
   - Re-optimizar rutas en tiempo real
   - Integrar APIs (Google Maps, Waze)

   ```python
   def distancia_time_dependent(origen, destino, hora):
       # Consultar API de tráfico
       factor_trafico = get_traffic_factor(hora)
       dist_base = distancia_euclidiana(origen, destino)
       return dist_base * factor_trafico
   ```

6. DEMANDA ESTOCÁSTICA:
---------------------
   Problema: No sabemos exactamente cuánto pedirá cada cliente

   Solución:
   - Usar demanda esperada + buffer (safety stock)
   - Simulated Annealing con escenarios probabilísticos

7. INTEGRACIÓN CON SISTEMAS REALES:
---------------------------------

   A. ENTRADA DE DATOS:
      - Integrar con ERP (pedidos del día)
      - Geocoding de direcciones (Google Maps API)
      - Actualización automática cada mañana

   B. OPTIMIZACIÓN:
      - Ejecutar algoritmo en la noche (pre-planificación)
      - O en tiempo real (si hay cambios)

   C. SALIDA:
      - Exportar rutas a GPS de conductores
      - App móvil con secuencia de clientes
      - Dashboard de monitoreo en tiempo real

   ```python
   # Pipeline completo
   def pipeline_diario():
       # 1. Obtener pedidos del día
       pedidos = fetch_from_erp()

       # 2. Geocodificar direcciones
       clientes_geo = geocode(pedidos)

       # 3. Optimizar rutas
       rutas = optimize_vrp(clientes_geo)

       # 4. Asignar a conductores
       asignar_conductores(rutas)

       # 5. Exportar a GPS
       export_to_gps(rutas)

       # 6. Notificar a conductores
       send_notifications(conductores)
   ```

HERRAMIENTAS RECOMENDADAS:
- OR-Tools (Google): Librería de optimización
- VROOM: Open-source VRP solver
- GraphHopper: Routing con datos reales
- OSRM: Open Source Routing Machine


PREGUNTA 5: ¿Cómo medirías el éxito de este proyecto en producción?
-------------------------------------------------------------------

RESPUESTA:

MÉTRICAS DE ÉXITO:

1. MÉTRICAS OPERACIONALES:
------------------------

   A. DISTANCIA:
      - KPI: Km totales por día
      - Target: Reducción 15-30% vs baseline
      - Medición: GPS tracking

   B. TIEMPO:
      - KPI: Horas de ruta por día
      - Target: <8h por vehículo
      - Medición: Timestamp inicio/fin

   C. UTILIZACIÓN DE FLOTA:
      - KPI: % capacidad utilizada
      - Target: >80% carga promedio
      - Medición: Peso real vs capacidad

   D. ADHERENCIA A RUTA:
      - KPI: % de secuencia seguida correctamente
      - Target: >90%
      - Medición: Comparar ruta planeada vs real

2. MÉTRICAS FINANCIERAS:
-----------------------

   A. COSTO POR ENTREGA:
      - KPI: $ por cliente atendido
      - Target: Reducción 20%
      - Cálculo: (combustible + mantenimiento + salarios) / clientes

   B. ROI:
      - KPI: Retorno de inversión
      - Target: Positivo en 6 meses
      - Cálculo: (Ahorros - Costo implementación) / Costo

   C. AHORRO MENSUAL:
      - KPI: Ahorro en combustible
      - Target: $X,XXX/mes
      - Medición: Comparar consumo antes/después

3. MÉTRICAS DE CALIDAD:
---------------------

   A. ENTREGAS A TIEMPO:
      - KPI: % entregas en ventana de tiempo
      - Target: >95%
      - Medición: Timestamp de entrega

   B. SATISFACCIÓN DE CLIENTES:
      - KPI: NPS (Net Promoter Score)
      - Target: >8/10
      - Medición: Encuestas post-entrega

   C. ERRORES DE RUTA:
      - KPI: Clientes no visitados
      - Target: <2%
      - Medición: Excepciones reportadas

4. MÉTRICAS AMBIENTALES:
-----------------------

   A. EMISIONES CO2:
      - KPI: Toneladas CO2 evitadas
      - Target: Reducción 20%
      - Cálculo: Km ahorrados × 0.8 kg CO2/km

DASHBOARD DE MONITOREO:

```
┌─────────────────────────────────────────┐
│     OPTIMIZACIÓN DE RUTAS - MÉTRICAS    │
├─────────────────────────────────────────┤
│ Operacional                             │
│  • Km hoy: 450 km (-15% vs ayer)       │
│  • Tiempo promedio: 7.2h/vehículo       │
│  • Utilización: 85% capacidad           │
│                                         │
│ Financiero                              │
│  • Ahorro hoy: $315 USD                 │
│  • Ahorro mes: $8,190 USD               │
│  • ROI acumulado: 145%                  │
│                                         │
│ Calidad                                 │
│  • Entregas a tiempo: 97%               │
│  • Satisfacción: 8.5/10                 │
│  • Errores: 0 hoy                       │
└─────────────────────────────────────────┘
```

VALIDACIÓN A/B TESTING:

Fase 1 (Piloto - 1 mes):
- 50% de flota usa rutas optimizadas
- 50% usa rutas tradicionales
- Comparar métricas

Fase 2 (Scale - 3 meses):
- Si piloto exitoso → 100% adopción
- Monitoreo continuo

ALERTAS AUTOMÁTICAS:

```python
def monitorear_metricas():
    if distancia_hoy > distancia_baseline:
        alert("⚠️ Rutas hoy peores que baseline")

    if utilizacion < 0.7:
        alert("⚠️ Baja utilización de flota")

    if entregas_tarde > 0.05:
        alert("⚠️ >5% entregas fuera de tiempo")
```

REPORTE MENSUAL:

1. Executive Summary:
   - Ahorros totales ($)
   - Km reducidos
   - ROI acumulado

2. Detalle Operacional:
   - Gráficas de tendencias
   - Comparación mes a mes
   - Top/Bottom rutas

3. Mejoras Identificadas:
   - Oportunidades de optimización
   - Nuevos clientes a agregar
   - Cambios en demanda

4. Próximos Pasos:
   - Plan de mejora continua

================================================================================
"""
