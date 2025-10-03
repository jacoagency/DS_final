"""
GENERADOR DE DATASETS SINTÉTICOS PARA COMERCIAL JOSECO
========================================================

Este script genera datos sintéticos REALISTAS para una distribuidora de frutas y verduras
que opera en el norte de México y exporta tomates a Texas, USA.

DATASETS A GENERAR:
1. ventas_historicas.csv - Ventas diarias de productos (2 años de historia)
2. inventario.csv - Niveles de inventario actuales
3. clientes.csv - Base de datos de clientes
4. productos.csv - Catálogo de productos
5. exportaciones.csv - Historial de exportaciones a USA
6. clima.csv - Datos climáticos que afectan producción
7. precios_mercado.csv - Fluctuaciones de precios
8. transporte.csv - Datos de logística y distribución
9. calidad.csv - Control de calidad de productos
10. proveedores.csv - Información de proveedores
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configurar semilla para reproducibilidad
np.random.seed(42)
random.seed(42)

print("Generando datasets sintéticos para Comercial Joseco...")
print("=" * 70)

# ============================================================================
# 1. PRODUCTOS.CSV - Catálogo de productos
# ============================================================================
print("\n[1/10] Generando productos.csv...")

productos = pd.DataFrame({
    'producto_id': range(1, 26),
    'nombre': [
        # Frutas
        'Manzana Red Delicious', 'Naranja Valencia', 'Plátano Cavendish',
        'Uva Verde', 'Sandía', 'Melón Cantaloupe', 'Papaya Maradol',
        'Limón Persa', 'Aguacate Hass', 'Fresa',
        # Verduras
        'Tomate Saladette', 'Tomate Bola', 'Cebolla Blanca', 'Papa Blanca',
        'Zanahoria', 'Lechuga Romana', 'Lechuga Iceberg', 'Chile Jalapeño',
        'Chile Serrano', 'Calabaza',
        # Otros
        'Brócoli', 'Coliflor', 'Pepino', 'Espinaca', 'Cilantro'
    ],
    'categoria': [
        'Fruta', 'Fruta', 'Fruta', 'Fruta', 'Fruta', 'Fruta', 'Fruta',
        'Fruta', 'Fruta', 'Fruta',
        'Verdura', 'Verdura', 'Verdura', 'Verdura', 'Verdura', 'Verdura',
        'Verdura', 'Verdura', 'Verdura', 'Verdura',
        'Verdura', 'Verdura', 'Verdura', 'Verdura', 'Hierba'
    ],
    'precio_base_kg': [
        # Precios base por kg en MXN (varían en el tiempo)
        35, 18, 22, 45, 8, 15, 12, 20, 65, 80,
        25, 22, 15, 18, 12, 25, 22, 30, 35, 10,
        35, 30, 15, 40, 25
    ],
    'vida_util_dias': [
        # Días de vida útil después de cosecha
        14, 21, 7, 10, 14, 10, 7, 30, 10, 5,
        10, 10, 30, 45, 30, 7, 7, 14, 14, 14,
        7, 7, 10, 5, 3
    ],
    'exportable': [
        # Si el producto se exporta a USA
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0
    ]
})

productos.to_csv('data/productos.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(productos)} productos")

# ============================================================================
# 2. CLIENTES.CSV - Base de datos de clientes
# ============================================================================
print("\n[2/10] Generando clientes.csv...")

# Estados del norte de México
estados_norte = ['Chihuahua', 'Sonora', 'Coahuila', 'Nuevo León',
                 'Tamaulipas', 'Durango', 'Sinaloa', 'Baja California']

# Ciudades principales por estado
ciudades_por_estado = {
    'Chihuahua': ['Chihuahua', 'Juárez'],
    'Sonora': ['Hermosillo', 'Nogales', 'Obregón'],
    'Coahuila': ['Saltillo', 'Torreón', 'Monclova'],
    'Nuevo León': ['Monterrey', 'San Pedro', 'Guadalupe'],
    'Tamaulipas': ['Matamoros', 'Reynosa', 'Tampico'],
    'Durango': ['Durango', 'Gómez Palacio'],
    'Sinaloa': ['Culiacán', 'Mazatlán', 'Los Mochis'],
    'Baja California': ['Tijuana', 'Mexicali', 'Ensenada']
}

clientes_data = []
for i in range(1, 151):  # 150 clientes
    estado = random.choice(estados_norte)
    ciudad = random.choice(ciudades_por_estado[estado])
    tipo = random.choice(['Restaurante', 'Supermercado', 'Hotel',
                          'Mayorista', 'Mercado Local'])

    clientes_data.append({
        'cliente_id': i,
        'nombre': f'Cliente {i}',
        'tipo': tipo,
        'ciudad': ciudad,
        'estado': estado,
        'segmento': random.choice(['Premium', 'Standard', 'Básico']),
        'credito_dias': random.choice([0, 15, 30, 45, 60]),  # Días de crédito
        'fecha_registro': (datetime.now() - timedelta(days=random.randint(30, 730))).strftime('%Y-%m-%d')
    })

clientes = pd.DataFrame(clientes_data)
clientes.to_csv('data/clientes.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(clientes)} clientes")

# ============================================================================
# 3. PROVEEDORES.CSV - Información de proveedores
# ============================================================================
print("\n[3/10] Generando proveedores.csv...")

proveedores = pd.DataFrame({
    'proveedor_id': range(1, 31),
    'nombre': [f'Proveedor {i}' for i in range(1, 31)],
    'estado': [random.choice(estados_norte + ['Sinaloa', 'Michoacán', 'Jalisco'])
               for _ in range(30)],
    'especialidad': [random.choice(['Frutas', 'Verduras', 'Mixto']) for _ in range(30)],
    'calificacion': np.random.uniform(3.5, 5.0, 30).round(1),
    'tiempo_entrega_dias': np.random.randint(1, 5, 30),
    'precio_competitivo': np.random.choice(['Alto', 'Medio', 'Bajo'], 30)
})

proveedores.to_csv('data/proveedores.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(proveedores)} proveedores")

# ============================================================================
# 4. VENTAS_HISTORICAS.CSV - 2 años de ventas diarias
# ============================================================================
print("\n[4/10] Generando ventas_historicas.csv (esto tomará un momento)...")

# Generar fechas para 2 años
fecha_inicio = datetime.now() - timedelta(days=730)
fechas = [fecha_inicio + timedelta(days=x) for x in range(730)]

ventas_data = []
venta_id = 1

for fecha in fechas:
    # Número de transacciones por día (más en fines de semana)
    num_transacciones = random.randint(15, 30) if fecha.weekday() < 5 else random.randint(25, 45)

    for _ in range(num_transacciones):
        producto_id = random.randint(1, 25)
        cliente_id = random.randint(1, 150)

        # Obtener precio base del producto
        precio_base = productos[productos['producto_id'] == producto_id]['precio_base_kg'].values[0]

        # Variación de precio ±15% (fluctuación de mercado)
        precio_unitario = precio_base * np.random.uniform(0.85, 1.15)

        # Cantidad vendida (kg) - varía según tipo de cliente y producto
        cantidad_kg = np.random.uniform(50, 500)

        # Total de venta
        total = precio_unitario * cantidad_kg

        # Estacionalidad: más ventas en temporada alta
        mes = fecha.month
        if mes in [5, 6, 7, 8]:  # Temporada alta en verano
            cantidad_kg *= 1.3
            total *= 1.3

        ventas_data.append({
            'venta_id': venta_id,
            'fecha': fecha.strftime('%Y-%m-%d'),
            'producto_id': producto_id,
            'cliente_id': cliente_id,
            'cantidad_kg': round(cantidad_kg, 2),
            'precio_unitario': round(precio_unitario, 2),
            'total': round(total, 2),
            'descuento_aplicado': round(np.random.uniform(0, 0.1), 2)  # 0-10% descuento
        })

        venta_id += 1

ventas = pd.DataFrame(ventas_data)
ventas.to_csv('data/ventas_historicas.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generadas {len(ventas)} transacciones de venta")

# ============================================================================
# 5. EXPORTACIONES.CSV - Historial de exportaciones a USA (principalmente tomates)
# ============================================================================
print("\n[5/10] Generando exportaciones.csv...")

exportaciones_data = []
exportacion_id = 1

# Generar exportaciones para los últimos 2 años
for fecha in fechas:
    # 2-4 exportaciones por semana (principalmente tomates)
    if fecha.weekday() in [1, 3, 5]:  # Lunes, Miércoles, Viernes
        num_exportaciones = random.randint(1, 2)

        for _ in range(num_exportaciones):
            # 90% tomates, 10% chile jalapeño
            producto_id = 11 if random.random() < 0.6 else (12 if random.random() < 0.3 else 18)

            # Cantidad en kg (exportaciones grandes)
            cantidad_kg = np.random.uniform(5000, 15000)

            # Precio de exportación (30% más que precio local)
            precio_base = productos[productos['producto_id'] == producto_id]['precio_base_kg'].values[0]
            precio_exportacion = precio_base * 1.3 * np.random.uniform(0.9, 1.1)

            # Destino en Texas
            destino = random.choice(['Houston, TX', 'Dallas, TX', 'San Antonio, TX',
                                    'Austin, TX', 'El Paso, TX', 'McAllen, TX'])

            # Costo de transporte
            costo_transporte = cantidad_kg * np.random.uniform(0.5, 1.2)

            exportaciones_data.append({
                'exportacion_id': exportacion_id,
                'fecha': fecha.strftime('%Y-%m-%d'),
                'producto_id': producto_id,
                'cantidad_kg': round(cantidad_kg, 2),
                'precio_unitario_usd': round(precio_exportacion / 18, 2),  # Convertir a USD
                'destino': destino,
                'costo_transporte': round(costo_transporte, 2),
                'aduanas_dias': random.randint(1, 3),  # Días en aduanas
                'estado': random.choice(['Completada', 'Completada', 'Completada', 'Demorada'])
            })

            exportacion_id += 1

exportaciones = pd.DataFrame(exportaciones_data)
exportaciones.to_csv('data/exportaciones.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generadas {len(exportaciones)} exportaciones")

# ============================================================================
# 6. INVENTARIO.CSV - Niveles actuales de inventario
# ============================================================================
print("\n[6/10] Generando inventario.csv...")

inventario_data = []
for producto_id in range(1, 26):
    # Stock actual en kg
    stock_actual = np.random.uniform(500, 5000)

    # Stock mínimo (punto de reorden)
    stock_minimo = stock_actual * 0.3

    # Stock máximo (capacidad)
    stock_maximo = stock_actual * 2.5

    # Días desde última reposición
    dias_ultima_reposicion = random.randint(1, 15)

    inventario_data.append({
        'producto_id': producto_id,
        'stock_actual_kg': round(stock_actual, 2),
        'stock_minimo_kg': round(stock_minimo, 2),
        'stock_maximo_kg': round(stock_maximo, 2),
        'ubicacion_almacen': random.choice(['A1', 'A2', 'B1', 'B2', 'C1', 'C2']),
        'temperatura_c': np.random.uniform(4, 8),  # Temperatura de refrigeración
        'dias_ultima_reposicion': dias_ultima_reposicion,
        'proveedor_id': random.randint(1, 30)
    })

inventario = pd.DataFrame(inventario_data)
inventario.to_csv('data/inventario.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generado inventario para {len(inventario)} productos")

# ============================================================================
# 7. CLIMA.CSV - Datos climáticos que afectan producción
# ============================================================================
print("\n[7/10] Generando clima.csv...")

clima_data = []
for fecha in fechas:
    # Temperatura varía según la estación
    mes = fecha.month
    if mes in [12, 1, 2]:  # Invierno
        temp_promedio = np.random.uniform(10, 20)
    elif mes in [3, 4, 5]:  # Primavera
        temp_promedio = np.random.uniform(20, 30)
    elif mes in [6, 7, 8]:  # Verano
        temp_promedio = np.random.uniform(28, 40)
    else:  # Otoño
        temp_promedio = np.random.uniform(18, 28)

    # Precipitación
    precipitacion = np.random.exponential(5) if mes in [6, 7, 8, 9] else np.random.exponential(2)

    clima_data.append({
        'fecha': fecha.strftime('%Y-%m-%d'),
        'temperatura_promedio_c': round(temp_promedio, 1),
        'temperatura_min_c': round(temp_promedio - np.random.uniform(5, 10), 1),
        'temperatura_max_c': round(temp_promedio + np.random.uniform(5, 10), 1),
        'precipitacion_mm': round(precipitacion, 1),
        'humedad_relativa': round(np.random.uniform(30, 80), 1),
        'viento_kmh': round(np.random.uniform(5, 25), 1),
        'evento_extremo': random.choice([None, None, None, None, 'Helada', 'Tormenta', 'Granizo']) if random.random() < 0.05 else None
    })

clima = pd.DataFrame(clima_data)
clima.to_csv('data/clima.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(clima)} registros climáticos")

# ============================================================================
# 8. PRECIOS_MERCADO.CSV - Fluctuaciones de precios de mercado
# ============================================================================
print("\n[8/10] Generando precios_mercado.csv...")

precios_data = []
for fecha in fechas:
    for producto_id in range(1, 26):
        # Precio base del producto
        precio_base = productos[productos['producto_id'] == producto_id]['precio_base_kg'].values[0]

        # Fluctuación de precio basada en:
        # 1. Estacionalidad (±20%)
        # 2. Oferta/demanda (±15%)
        # 3. Ruido aleatorio (±10%)

        mes = fecha.month
        variacion_estacional = 0

        # Frutas más caras en invierno
        if producto_id <= 10 and mes in [11, 12, 1, 2]:
            variacion_estacional = 0.15

        # Verduras más caras en verano (menos producción)
        if producto_id > 10 and mes in [6, 7, 8]:
            variacion_estacional = 0.12

        variacion_mercado = np.random.uniform(-0.15, 0.15)
        ruido = np.random.uniform(-0.1, 0.1)

        precio_mercado = precio_base * (1 + variacion_estacional + variacion_mercado + ruido)

        precios_data.append({
            'fecha': fecha.strftime('%Y-%m-%d'),
            'producto_id': producto_id,
            'precio_mercado': round(precio_mercado, 2),
            'variacion_porcentual': round((variacion_estacional + variacion_mercado + ruido) * 100, 2)
        })

precios_mercado = pd.DataFrame(precios_data)
precios_mercado.to_csv('data/precios_mercado.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(precios_mercado)} registros de precios")

# ============================================================================
# 9. TRANSPORTE.CSV - Datos de logística y distribución
# ============================================================================
print("\n[9/10] Generando transporte.csv...")

transporte_data = []
transporte_id = 1

for fecha in fechas:
    # 3-6 rutas de distribución por día
    num_rutas = random.randint(3, 6)

    for _ in range(num_rutas):
        # Seleccionar estado destino
        estado = random.choice(estados_norte)
        ciudad = random.choice(ciudades_por_estado[estado])

        # Distancia en km (entre 50 y 800 km)
        distancia_km = np.random.uniform(50, 800)

        # Costo por km
        costo_por_km = np.random.uniform(8, 12)

        # Carga en kg
        carga_kg = np.random.uniform(1000, 8000)

        # Tiempo de entrega (horas)
        tiempo_entrega = (distancia_km / 60) + np.random.uniform(1, 3)  # 60 km/h promedio + tiempo carga

        transporte_data.append({
            'transporte_id': transporte_id,
            'fecha': fecha.strftime('%Y-%m-%d'),
            'ciudad_destino': ciudad,
            'estado_destino': estado,
            'distancia_km': round(distancia_km, 2),
            'carga_kg': round(carga_kg, 2),
            'costo_total': round(distancia_km * costo_por_km, 2),
            'tiempo_entrega_horas': round(tiempo_entrega, 1),
            'tipo_vehiculo': random.choice(['Camión 3.5 ton', 'Camión 5 ton', 'Trailer']),
            'estado_entrega': random.choice(['A tiempo', 'A tiempo', 'A tiempo', 'Demorado', 'Incidencia'])
        })

        transporte_id += 1

transporte = pd.DataFrame(transporte_data)
transporte.to_csv('data/transporte.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generados {len(transporte)} registros de transporte")

# ============================================================================
# 10. CALIDAD.CSV - Control de calidad de productos
# ============================================================================
print("\n[10/10] Generando calidad.csv...")

calidad_data = []
calidad_id = 1

for fecha in fechas:
    # 5-10 inspecciones de calidad por día
    num_inspecciones = random.randint(5, 10)

    for _ in range(num_inspecciones):
        producto_id = random.randint(1, 25)

        # Factores de calidad (escala 0-10)
        apariencia = np.random.uniform(6, 10)
        frescura = np.random.uniform(6, 10)
        tamano_uniforme = np.random.uniform(5, 10)
        sin_defectos = np.random.uniform(6, 10)

        # Calificación promedio
        calificacion = (apariencia + frescura + tamano_uniforme + sin_defectos) / 4

        # Resultado de inspección
        if calificacion >= 8.5:
            resultado = 'Excelente'
        elif calificacion >= 7.0:
            resultado = 'Bueno'
        elif calificacion >= 6.0:
            resultado = 'Aceptable'
        else:
            resultado = 'Rechazado'

        calidad_data.append({
            'inspeccion_id': calidad_id,
            'fecha': fecha.strftime('%Y-%m-%d'),
            'producto_id': producto_id,
            'proveedor_id': random.randint(1, 30),
            'lote': f'L{random.randint(1000, 9999)}',
            'cantidad_inspeccionada_kg': round(np.random.uniform(100, 1000), 2),
            'apariencia': round(apariencia, 1),
            'frescura': round(frescura, 1),
            'tamano_uniforme': round(tamano_uniforme, 1),
            'sin_defectos': round(sin_defectos, 1),
            'calificacion_total': round(calificacion, 1),
            'resultado': resultado,
            'inspector': random.choice(['Inspector A', 'Inspector B', 'Inspector C'])
        })

        calidad_id += 1

calidad = pd.DataFrame(calidad_data)
calidad.to_csv('data/calidad.csv', index=False, encoding='utf-8-sig')
print(f"✅ Generadas {len(calidad)} inspecciones de calidad")

# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "=" * 70)
print("✅ GENERACIÓN COMPLETA - Resumen de datasets:")
print("=" * 70)
print(f"1. productos.csv          : {len(productos):,} productos")
print(f"2. clientes.csv           : {len(clientes):,} clientes")
print(f"3. proveedores.csv        : {len(proveedores):,} proveedores")
print(f"4. ventas_historicas.csv  : {len(ventas):,} transacciones")
print(f"5. exportaciones.csv      : {len(exportaciones):,} exportaciones")
print(f"6. inventario.csv         : {len(inventario):,} productos en stock")
print(f"7. clima.csv              : {len(clima):,} registros climáticos")
print(f"8. precios_mercado.csv    : {len(precios_mercado):,} registros de precios")
print(f"9. transporte.csv         : {len(transporte):,} envíos")
print(f"10. calidad.csv           : {len(calidad):,} inspecciones")
print("=" * 70)
print("\nTodos los archivos CSV han sido guardados en la carpeta 'data/'")
print("Estos datos están listos para ser utilizados en los 10 proyectos de Data Science")
