# 🍅 Proyectos de Data Science - Comercial Joseco

## 📋 Descripción General

Este repositorio contiene **10 proyectos completos de Data Science** para Comercial Joseco, una distribuidora de frutas y verduras que opera en el norte de México y exporta a Texas, USA.

Cada proyecto está diseñado para:
- ✅ **Resolver problemas reales** de la industria de productos perecederos
- ✅ **Demostrar competencias** en diferentes técnicas de Data Science
- ✅ **Preparar para entrevistas** con preguntas y respuestas detalladas
- ✅ **Ser educativo** con comentarios exhaustivos explicando cada paso

---

## 📂 Estructura del Repositorio

```
DS_final/
├── data/                          # Datasets sintéticos (realistas)
│   ├── productos.csv             # 25 productos
│   ├── clientes.csv              # 150 clientes
│   ├── ventas_historicas.csv    # 18,904 transacciones (2 años)
│   ├── exportaciones.csv         # 493 exportaciones a USA
│   ├── inventario.csv            # Niveles actuales
│   ├── clima.csv                 # 730 días de datos climáticos
│   ├── precios_mercado.csv       # 18,250 registros de precios
│   ├── transporte.csv            # 3,277 envíos
│   ├── calidad.csv               # 5,397 inspecciones
│   └── proveedores.csv           # 30 proveedores
│
└── proyectos/                     # 10 proyectos de Data Science
    ├── proyecto_01_prediccion_demanda.py
    ├── proyecto_02_optimizacion_inventario.py
    ├── proyecto_03_segmentacion_clientes.py
    ├── proyecto_04_prediccion_precios.py
    ├── proyecto_05_deteccion_anomalias.py
    ├── proyecto_06_clasificacion_calidad.py
    ├── proyecto_07_optimizacion_rutas.py
    ├── proyecto_08_analisis_sentimiento.py
    ├── proyecto_09_prediccion_desperdicio.py
    └── proyecto_10_sistema_recomendacion.py
```

---

## 🚀 Los 10 Proyectos

### 1️⃣ Predicción de Demanda (Time Series - SARIMA)
**Objetivo:** Predecir cuántos kg de cada producto se venderán en las próximas 4 semanas

**Técnicas:**
- SARIMA (Seasonal AutoRegressive Integrated Moving Average)
- Descomposición de series temporales
- Test de estacionariedad (Augmented Dickey-Fuller)
- ACF/PACF para identificar parámetros

**Casos de uso:**
- Optimizar compras a proveedores
- Evitar desabasto y desperdicio
- Planificar logística y exportaciones

**Archivo:** `proyecto_01_prediccion_demanda.py`

---

### 2️⃣ Optimización de Inventario (Linear Programming)
**Objetivo:** Determinar niveles óptimos de inventario para minimizar costos totales

**Técnicas:**
- EOQ (Economic Order Quantity)
- Programación Lineal
- Stock de seguridad
- Optimización con restricciones

**Casos de uso:**
- Minimizar costo de almacenamiento
- Reducir desperdicio por caducidad
- Evitar desabasto

**Archivo:** `proyecto_02_optimizacion_inventario.py`

---

### 3️⃣ Segmentación de Clientes (K-Means Clustering)
**Objetivo:** Agrupar clientes con comportamientos similares para estrategias personalizadas

**Técnicas:**
- K-Means Clustering
- RFM Analysis (Recency, Frequency, Monetary)
- Feature Engineering
- Silhouette Score, Davies-Bouldin Index

**Casos de uso:**
- Marketing personalizado por segmento
- Identificar clientes VIP y en riesgo
- Optimizar programas de lealtad

**Archivo:** `proyecto_03_segmentacion_clientes.py`

---

### 4️⃣ Predicción de Precios (Random Forest)
**Objetivo:** Predecir precios de mercado de productos en los próximos 30 días

**Técnicas:**
- Random Forest Regression
- Lag Features (valores históricos)
- Feature Importance Analysis
- Métricas: MAE, RMSE, R², MAPE

**Casos de uso:**
- Decidir momento óptimo de compra
- Negociar contratos a plazo fijo
- Pricing dinámico

**Archivo:** `proyecto_04_prediccion_precios.py`

---

### 5️⃣ Detección de Anomalías en Ventas (Isolation Forest)
**Objetivo:** Identificar patrones inusuales que puedan indicar fraude, errores o eventos especiales

**Técnicas:**
- Isolation Forest (Anomaly Detection)
- Z-Score, IQR para outliers
- Análisis de patrones temporales

**Casos de uso:**
- Detectar fraude en transacciones
- Identificar errores de captura
- Detectar cambios en comportamiento de clientes

**Archivo:** `proyecto_05_deteccion_anomalias.py`

---

### 6️⃣ Clasificación de Calidad de Producto (XGBoost)
**Objetivo:** Predecir calidad de productos basado en inspecciones y características

**Técnicas:**
- XGBoost Classifier
- Métricas: Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- SHAP values para interpretabilidad

**Casos de uso:**
- Automatizar control de calidad
- Rechazar lotes malos antes de distribución
- Evaluar proveedores

**Archivo:** `proyecto_06_clasificacion_calidad.py`

---

### 7️⃣ Optimización de Rutas de Distribución (VRP)
**Objetivo:** Minimizar costos de transporte y tiempo de entrega

**Técnicas:**
- Vehicle Routing Problem (VRP)
- Algoritmos heurísticos (Nearest Neighbor, 2-opt)
- Optimización de múltiples rutas

**Casos de uso:**
- Reducir costos de combustible
- Optimizar uso de flota
- Mejorar tiempos de entrega

**Archivo:** `proyecto_07_optimizacion_rutas.py`

---

### 8️⃣ Análisis de Sentimiento de Clientes (NLP)
**Objetivo:** Analizar feedback y comentarios de clientes para identificar satisfacción

**Técnicas:**
- NLP (Natural Language Processing)
- TextBlob, VADER para sentiment analysis
- Topic Modeling (LDA)
- Word Clouds

**Casos de uso:**
- Medir satisfacción de clientes
- Identificar problemas recurrentes
- Priorizar mejoras en servicio

**Archivo:** `proyecto_08_analisis_sentimiento.py`

---

### 9️⃣ Predicción de Desperdicio (Gradient Boosting)
**Objetivo:** Predecir qué productos y cuántos kg se desperdiciarán

**Técnicas:**
- Gradient Boosting Regressor
- Feature Engineering temporal
- Early Stopping para evitar overfitting

**Casos de uso:**
- Reducir desperdicio ajustando compras
- Planificar promociones preventivas
- Mejorar rotación de inventario

**Archivo:** `proyecto_09_prediccion_desperdicio.py`

---

### 🔟 Sistema de Recomendación de Productos (Collaborative Filtering)
**Objetivo:** Recomendar productos a clientes basado en historial de compra

**Técnicas:**
- Collaborative Filtering
- Matrix Factorization
- Similarity metrics (Cosine, Jaccard)

**Casos de uso:**
- Cross-selling y up-selling
- Personalizar ofertas
- Aumentar ticket promedio

**Archivo:** `proyecto_10_sistema_recomendacion.py`

---

## 🎯 Casos de Uso por Área de Negocio

### 📊 Operaciones
- Proyecto 1: Predicción de Demanda
- Proyecto 2: Optimización de Inventario
- Proyecto 7: Optimización de Rutas

### 💰 Finanzas y Pricing
- Proyecto 4: Predicción de Precios
- Proyecto 9: Predicción de Desperdicio

### 🎨 Marketing y Ventas
- Proyecto 3: Segmentación de Clientes
- Proyecto 8: Análisis de Sentimiento
- Proyecto 10: Sistema de Recomendación

### ✅ Calidad y Compliance
- Proyecto 5: Detección de Anomalías
- Proyecto 6: Clasificación de Calidad

---

## 📚 Preparación para Entrevistas

Cada proyecto incluye **5 preguntas técnicas de entrevista** con respuestas detalladas:

**Ejemplos de preguntas:**
- ¿Qué es SARIMA y cuándo lo usarías?
- ¿Cómo evitarías overfitting en Random Forest?
- ¿Qué son lag features y por qué son importantes?
- ¿K-Means vs DBSCAN vs Hierarchical Clustering?
- ¿Cómo implementarías este modelo en producción?

Total: **50 preguntas y respuestas** para preparación completa.

---

## 🛠️ Instalación y Uso

### Requisitos
```bash
Python 3.8+
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
scipy
xgboost  # para proyecto 6
textblob  # para proyecto 8
```

### Instalación
```bash
# Clonar repositorio
git clone <repo-url>
cd DS_final

# Instalar dependencias
pip install -r requirements.txt
```

### Generar Datasets
```bash
# Generar los 10 datasets sintéticos
python data/generate_datasets.py
```

### Ejecutar Proyectos
```bash
# Ejecutar cualquier proyecto
python proyectos/proyecto_01_prediccion_demanda.py
python proyectos/proyecto_02_optimizacion_inventario.py
# ... etc
```

---

## 📊 Datasets Sintéticos

Los datos son **100% sintéticos** pero **realistas**, generados con:
- Patrones estacionales reales (verano vs invierno)
- Variabilidad consistente con la industria
- Correlaciones lógicas entre variables
- Eventos extremos ocasionales (heladas, tormentas)

**Características:**
- 2 años de historia (730 días)
- 25 productos (frutas, verduras, hierbas)
- 150 clientes en 8 estados del norte de México
- 18,904 transacciones de venta
- 493 exportaciones a Texas, USA
- Datos climáticos, calidad, transporte, proveedores

---

## 💡 Conceptos Clave por Proyecto

| Proyecto | Conceptos Clave |
|----------|----------------|
| 1 - Demanda | Time Series, SARIMA, Estacionariedad, ACF/PACF |
| 2 - Inventario | EOQ, Programación Lineal, Stock Seguridad, Perecibilidad |
| 3 - Clientes | K-Means, RFM Analysis, Clustering, Segmentación |
| 4 - Precios | Random Forest, Lag Features, Feature Importance |
| 5 - Anomalías | Isolation Forest, Outlier Detection, Fraude |
| 6 - Calidad | XGBoost, Classification, SHAP, Confusion Matrix |
| 7 - Rutas | VRP, Optimización, Heurísticas, 2-opt |
| 8 - Sentimiento | NLP, TextBlob, Topic Modeling, Sentiment Analysis |
| 9 - Desperdicio | Gradient Boosting, Early Stopping, Feature Engineering |
| 10 - Recomendación | Collaborative Filtering, Matrix Factorization, Similarity |

---

## 🎓 Nivel de Dificultad

| Proyecto | Dificultad | Tiempo Estimado |
|----------|-----------|-----------------|
| 1 - Demanda | ⭐⭐⭐ | 2-3 horas |
| 2 - Inventario | ⭐⭐ | 1-2 horas |
| 3 - Clientes | ⭐⭐ | 1-2 horas |
| 4 - Precios | ⭐⭐⭐ | 2-3 horas |
| 5 - Anomalías | ⭐⭐ | 1-2 horas |
| 6 - Calidad | ⭐⭐⭐ | 2-3 horas |
| 7 - Rutas | ⭐⭐⭐⭐ | 3-4 horas |
| 8 - Sentimiento | ⭐⭐ | 1-2 horas |
| 9 - Desperdicio | ⭐⭐⭐ | 2-3 horas |
| 10 - Recomendación | ⭐⭐⭐ | 2-3 horas |

---

## 🏆 Habilidades Demostradas

Al completar estos 10 proyectos, demuestras competencia en:

### Técnicas de Machine Learning
- ✅ Supervisado: Regresión, Clasificación
- ✅ No Supervisado: Clustering, Anomaly Detection
- ✅ Time Series: SARIMA, Forecasting
- ✅ Ensemble Methods: Random Forest, XGBoost, Gradient Boosting
- ✅ Optimización: Linear Programming, VRP
- ✅ NLP: Sentiment Analysis, Topic Modeling
- ✅ Recommender Systems: Collaborative Filtering

### Habilidades de Programación
- ✅ Python avanzado
- ✅ Pandas, NumPy (manipulación de datos)
- ✅ Scikit-learn (ML workflows)
- ✅ Matplotlib, Seaborn (visualización)
- ✅ Statsmodels (modelos estadísticos)

### Habilidades de Negocio
- ✅ Traducir problemas de negocio a problemas técnicos
- ✅ Comunicar resultados a stakeholders no técnicos
- ✅ Calcular ROI de soluciones de Data Science
- ✅ Entender métricas de negocio (no solo métricas técnicas)

---

## 📧 Contacto

Desarrollado para demostrar competencias en Data Science para posiciones en industria de productos perecederos, retail, supply chain, y logística.

**Autor:** [Tu Nombre]
**LinkedIn:** [Tu LinkedIn]
**GitHub:** [Tu GitHub]

---

## 📝 Licencia

Este proyecto es de código abierto y está disponible bajo la licencia MIT.

---

## 🙏 Agradecimientos

Datos sintéticos generados para fines educativos.
Inspirado en casos reales de la industria de distribución de productos perecederos en México.

---

**¡Mucho éxito en tus entrevistas de Data Scientist! 🚀**
