"""
================================================================================
PROYECTO 8: ANÁLISIS DE SENTIMIENTO DE CLIENTES (NLP)
================================================================================

CONTEXTO DE NEGOCIO:
-------------------
Comercial Joseco recibe feedback constante de sus clientes vía email, WhatsApp,
y redes sociales. Analizar manualmente miles de comentarios es imposible.

Necesitamos:
1. Identificar clientes satisfechos vs insatisfechos automáticamente
2. Detectar temas recurrentes (quejas comunes, elogios)
3. Priorizar áreas de mejora basadas en sentimiento negativo
4. Medir satisfacción general por segmento de cliente

PROBLEMA A RESOLVER:
--------------------
¿Cómo podemos analizar automáticamente miles de comentarios de clientes
para identificar patrones de satisfacción y áreas de mejora?

TÉCNICA UTILIZADA: Natural Language Processing (NLP) - Sentiment Analysis
--------------------------------------------------------------------------

¿POR QUÉ NLP/SENTIMENT ANALYSIS Y NO OTRO MODELO?
--------------------------------------------------

Comparación con otros enfoques:

1. NLP/TextBlob vs Encuestas Estructuradas:
   ✅ NLP: Analiza feedback abierto, captura emociones naturales
   ❌ Encuestas: Limitadas a preguntas predefinidas, sesgo de respuesta

2. NLP/VADER vs Reglas Manuales:
   ✅ VADER: Captura sarcasmo, emojis, contexto
   ❌ Reglas: No escalan, no capturan matices

3. TextBlob vs BERT (Deep Learning):
   ✅ TextBlob: Más rápido, no requiere GPU, más interpretable
   ❌ BERT: Necesita más datos y recursos computacionales

   En este proyecto: TextBlob + VADER son ideales porque:
   - Tenemos comentarios cortos (no novelas)
   - Queremos resultados interpretables
   - No necesitamos GPU ni millones de ejemplos

COMPONENTES DE SENTIMENT ANALYSIS:
-----------------------------------
1. Polaridad: Score de -1 (muy negativo) a +1 (muy positivo)
2. Subjetividad: Score de 0 (muy objetivo) a 1 (muy subjetivo)
3. Topic Modeling: Identificar temas recurrentes (LDA)
4. Word Clouds: Visualizar palabras más frecuentes por sentimiento

MÉTRICAS CLAVE:
--------------
- % de comentarios positivos/negativos/neutrales
- Palabras más frecuentes por categoría
- Temas principales (topics)
- Evolución temporal del sentimiento

================================================================================
"""

# ============================================================================
# PASO 1: IMPORTAR LIBRERÍAS NECESARIAS
# ============================================================================
"""
Explicación de cada librería:
- pandas, numpy: Manipulación de datos
- textblob: Análisis de sentimiento simple y efectivo
- vaderSentiment: Análisis específico para redes sociales (emojis, slang)
- sklearn: Topic modeling (LDA), vectorización (TfidfVectorizer)
- wordcloud: Visualización de palabras frecuentes
- matplotlib/seaborn: Gráficos
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# NLP libraries
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    print("⚠️  TextBlob no instalado. Instalar con: pip install textblob")
    TEXTBLOB_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    print("⚠️  VADER no instalado. Instalar con: pip install vaderSentiment")
    VADER_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from wordcloud import WordCloud
import re
from collections import Counter

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*80)
print("PROYECTO 8: ANÁLISIS DE SENTIMIENTO DE CLIENTES - COMERCIAL JOSECO")
print("="*80)

# ============================================================================
# PASO 2: GENERAR DATOS SINTÉTICOS DE FEEDBACK DE CLIENTES
# ============================================================================
"""
Como no tenemos comentarios reales de clientes, generaremos datos sintéticos
realistas basados en escenarios comunes en distribución de productos perecederos.

Categorías de feedback:
- Positivo: Elogios sobre calidad, servicio, frescura
- Negativo: Quejas sobre entregas, calidad, precios
- Neutral: Comentarios informativos o preguntas
"""

print("\nPASO 2: Generando datos sintéticos de feedback de clientes...")

# Cargar datos de clientes
clientes_df = pd.read_csv('../data/clientes.csv')

# Comentarios sintéticos realistas (en español)
comentarios_positivos = [
    "Excelente calidad de los productos, siempre frescos y deliciosos",
    "Muy buen servicio, la entrega llegó a tiempo y en perfecto estado",
    "Los tomates están increíbles, mejor calidad que en otros proveedores",
    "Precios justos y productos de primera calidad. Muy recomendable",
    "El aguacate llegó en punto perfecto de maduración. Excelente!",
    "Llevamos años comprando aquí y nunca nos han fallado",
    "Las fresas son las mejores que he probado, muy dulces",
    "Atención al cliente de 10, siempre responden rápido",
    "Los chiles están perfectos, frescos y con buen tamaño",
    "Muy contentos con la calidad de las naranjas este mes"
]

comentarios_negativos = [
    "La entrega llegó 3 horas tarde y varios productos ya estaban maltratados",
    "El precio subió mucho este mes sin previo aviso",
    "Calidad muy irregular, algunos productos buenos y otros malos",
    "El empaque llegó roto y varios tomates se perdieron",
    "Muy mala atención del repartidor, mal educado",
    "Los productos no coinciden con lo que pedimos",
    "Demasiado caro comparado con la competencia",
    "La lechuga llegó marchita, no duró ni dos días",
    "Esperé más de una semana para que me respondieran",
    "Los aguacates llegaron todos duros como piedra"
]

comentarios_neutrales = [
    "¿Tienen disponibilidad de jitomate orgánico?",
    "Necesito cotización para 500 kg de cebolla",
    "¿Cuál es el horario de atención los sábados?",
    "Me gustaría información sobre descuentos por volumen",
    "¿Hacen entregas en Nuevo León?",
    "Quisiera saber si manejan productos orgánicos certificados",
    "¿Qué formas de pago aceptan?",
    "Necesito factura del pedido del mes pasado",
    "¿Tienen programa de lealtad o descuentos?",
    "¿Cuál es el monto mínimo de compra?"
]

# Generar dataset de feedback
np.random.seed(42)
n_comentarios = 500

# Distribución realista: 50% positivo, 30% negativo, 20% neutral
sentimientos = np.random.choice(
    ['positivo', 'negativo', 'neutral'],
    size=n_comentarios,
    p=[0.50, 0.30, 0.20]
)

comentarios = []
for sent in sentimientos:
    if sent == 'positivo':
        comentarios.append(np.random.choice(comentarios_positivos))
    elif sent == 'negativo':
        comentarios.append(np.random.choice(comentarios_negativos))
    else:
        comentarios.append(np.random.choice(comentarios_neutrales))

# Crear DataFrame
feedback_df = pd.DataFrame({
    'cliente_id': np.random.choice(clientes_df['cliente_id'].values, n_comentarios),
    'fecha': pd.date_range(start='2024-01-01', periods=n_comentarios, freq='D')[:n_comentarios],
    'comentario': comentarios,
    'sentimiento_real': sentimientos,  # Para validación
    'canal': np.random.choice(['WhatsApp', 'Email', 'Facebook', 'Google'], n_comentarios, p=[0.4, 0.3, 0.2, 0.1])
})

# Merge con info de clientes
feedback_df = feedback_df.merge(
    clientes_df[['cliente_id', 'tipo_cliente', 'region']],
    on='cliente_id',
    how='left'
)

print(f"✅ {len(feedback_df)} comentarios generados")
print(f"\nDistribución real de sentimientos:")
print(feedback_df['sentimiento_real'].value_counts())
print(f"\nPrimeros comentarios:")
print(feedback_df[['fecha', 'comentario', 'sentimiento_real']].head(10))

# ============================================================================
# PASO 3: ANÁLISIS DE SENTIMIENTO CON TEXTBLOB
# ============================================================================
"""
TextBlob es una librería simple pero poderosa para NLP en Python.
Proporciona dos métricas principales:
1. Polarity: -1 (muy negativo) a +1 (muy positivo)
2. Subjectivity: 0 (muy objetivo) a 1 (muy subjetivo)

¿Cómo funciona?
- Usa un diccionario de palabras con scores de sentimiento
- Considera modificadores (muy, poco, demasiado)
- Maneja negaciones (no es bueno → negativo)
"""

print("\n" + "="*80)
print("PASO 3: Análisis de Sentimiento con TextBlob")
print("="*80)

if TEXTBLOB_AVAILABLE:
    def analizar_sentimiento_textblob(texto):
        """
        Analiza el sentimiento de un texto usando TextBlob.

        Returns:
            dict con polarity, subjectivity, clasificación
        """
        try:
            # Crear objeto TextBlob
            blob = TextBlob(texto)

            # Obtener métricas
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity

            # Clasificar sentimiento
            if polarity > 0.1:
                clasificacion = 'positivo'
            elif polarity < -0.1:
                clasificacion = 'negativo'
            else:
                clasificacion = 'neutral'

            return {
                'polarity': polarity,
                'subjectivity': subjectivity,
                'clasificacion': clasificacion
            }
        except:
            return {
                'polarity': 0,
                'subjectivity': 0,
                'clasificacion': 'neutral'
            }

    # Aplicar análisis
    sentimiento_results = feedback_df['comentario'].apply(analizar_sentimiento_textblob)

    feedback_df['polarity'] = sentimiento_results.apply(lambda x: x['polarity'])
    feedback_df['subjectivity'] = sentimiento_results.apply(lambda x: x['subjectivity'])
    feedback_df['sentimiento_textblob'] = sentimiento_results.apply(lambda x: x['clasificacion'])

    print("\n📊 Resultados TextBlob:")
    print(feedback_df[['comentario', 'polarity', 'subjectivity', 'sentimiento_textblob']].head(10))

    # Comparar con sentimiento real
    from sklearn.metrics import classification_report, confusion_matrix

    print("\n📈 Matriz de Confusión (TextBlob vs Real):")
    cm = confusion_matrix(
        feedback_df['sentimiento_real'],
        feedback_df['sentimiento_textblob'],
        labels=['positivo', 'neutral', 'negativo']
    )
    print(pd.DataFrame(
        cm,
        index=['Real: Positivo', 'Real: Neutral', 'Real: Negativo'],
        columns=['Pred: Positivo', 'Pred: Neutral', 'Pred: Negativo']
    ))

    print("\n📊 Classification Report:")
    print(classification_report(
        feedback_df['sentimiento_real'],
        feedback_df['sentimiento_textblob'],
        labels=['positivo', 'neutral', 'negativo']
    ))
else:
    print("⚠️  TextBlob no disponible. Saltando este análisis.")

# ============================================================================
# PASO 4: ANÁLISIS DE SENTIMIENTO CON VADER
# ============================================================================
"""
VADER (Valence Aware Dictionary and sEntiment Reasoner) está optimizado para:
- Redes sociales
- Textos cortos
- Emojis, mayúsculas, signos de exclamación
- Slang y lenguaje informal

Proporciona 4 scores:
- positive: % de palabras positivas
- negative: % de palabras negativas
- neutral: % de palabras neutrales
- compound: Score compuesto (-1 a +1)
"""

print("\n" + "="*80)
print("PASO 4: Análisis de Sentimiento con VADER")
print("="*80)

if VADER_AVAILABLE:
    analyzer = SentimentIntensityAnalyzer()

    def analizar_sentimiento_vader(texto):
        """
        Analiza el sentimiento usando VADER.

        Returns:
            dict con scores de VADER
        """
        try:
            scores = analyzer.polarity_scores(texto)

            # Clasificar basado en compound score
            if scores['compound'] >= 0.05:
                clasificacion = 'positivo'
            elif scores['compound'] <= -0.05:
                clasificacion = 'negativo'
            else:
                clasificacion = 'neutral'

            scores['clasificacion'] = clasificacion
            return scores
        except:
            return {
                'neg': 0,
                'neu': 1,
                'pos': 0,
                'compound': 0,
                'clasificacion': 'neutral'
            }

    # Aplicar análisis VADER
    vader_results = feedback_df['comentario'].apply(analizar_sentimiento_vader)

    feedback_df['vader_neg'] = vader_results.apply(lambda x: x['neg'])
    feedback_df['vader_neu'] = vader_results.apply(lambda x: x['neu'])
    feedback_df['vader_pos'] = vader_results.apply(lambda x: x['pos'])
    feedback_df['vader_compound'] = vader_results.apply(lambda x: x['compound'])
    feedback_df['sentimiento_vader'] = vader_results.apply(lambda x: x['clasificacion'])

    print("\n📊 Resultados VADER:")
    print(feedback_df[['comentario', 'vader_compound', 'sentimiento_vader']].head(10))

    print("\n📈 Matriz de Confusión (VADER vs Real):")
    cm_vader = confusion_matrix(
        feedback_df['sentimiento_real'],
        feedback_df['sentimiento_vader'],
        labels=['positivo', 'neutral', 'negativo']
    )
    print(pd.DataFrame(
        cm_vader,
        index=['Real: Positivo', 'Real: Neutral', 'Real: Negativo'],
        columns=['Pred: Positivo', 'Pred: Neutral', 'Pred: Negativo']
    ))
else:
    print("⚠️  VADER no disponible. Saltando este análisis.")

# ============================================================================
# PASO 5: EXTRACCIÓN DE PALABRAS CLAVE Y TOPICS
# ============================================================================
"""
Topic Modeling permite descubrir temas ocultos en grandes colecciones de textos.

Usaremos LDA (Latent Dirichlet Allocation):
- Identifica grupos de palabras que co-ocurren (topics)
- Cada documento es una mezcla de topics
- Cada topic es una mezcla de palabras

Aplicaciones:
- Identificar quejas recurrentes
- Descubrir áreas de mejora
- Priorizar acciones de servicio al cliente
"""

print("\n" + "="*80)
print("PASO 5: Topic Modeling (LDA) y Palabras Clave")
print("="*80)

# Preprocesar texto
def limpiar_texto(texto):
    """Limpia y preprocesa texto para NLP."""
    # Convertir a minúsculas
    texto = texto.lower()
    # Remover caracteres especiales
    texto = re.sub(r'[^a-záéíóúñü\s]', '', texto)
    # Remover espacios múltiples
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

feedback_df['comentario_limpio'] = feedback_df['comentario'].apply(limpiar_texto)

# Stopwords en español (palabras comunes a excluir)
stopwords_es = [
    'el', 'la', 'de', 'que', 'y', 'a', 'en', 'un', 'ser', 'se', 'no', 'haber',
    'por', 'con', 'su', 'para', 'como', 'estar', 'tener', 'le', 'lo', 'todo',
    'pero', 'más', 'hacer', 'o', 'poder', 'decir', 'este', 'ir', 'otro', 'ese',
    'si', 'me', 'ya', 'ver', 'porque', 'dar', 'cuando', 'él', 'muy', 'sin',
    'vez', 'mucho', 'saber', 'qué', 'sobre', 'mi', 'alguno', 'mismo', 'yo',
    'también', 'hasta', 'año', 'dos', 'querer', 'entre', 'así', 'primero',
    'desde', 'grande', 'eso', 'ni', 'nos', 'llegar', 'pasar', 'tiempo', 'ella',
    'sí', 'día', 'uno', 'bien', 'poco', 'deber', 'entonces', 'poner', 'cosa',
    'tanto', 'hombre', 'parecer', 'nuestro', 'tan', 'donde', 'ahora', 'parte',
    'después', 'vida', 'quedar', 'siempre', 'creer', 'hablar', 'llevar', 'dejar',
    'nada', 'cada', 'seguir', 'menos', 'nuevo', 'encontrar', 'algo', 'solo',
    'decir', 'trabajar', 'llamar', 'venir', 'pensar', 'salir', 'volver', 'tomar',
    'conocer', 'vivir', 'sentir', 'tratar', 'mirar', 'contar', 'empezar', 'esperar',
    'buscar', 'existir', 'entrar', 'trabajar', 'escribir', 'perder', 'producir'
]

# TF-IDF Vectorization
print("\n🔍 Extrayendo palabras más importantes (TF-IDF)...")
tfidf = TfidfVectorizer(
    max_features=100,
    stop_words=stopwords_es,
    ngram_range=(1, 2)  # Unigrams y bigrams
)
tfidf_matrix = tfidf.fit_transform(feedback_df['comentario_limpio'])
feature_names = tfidf.get_feature_names_out()

# Top palabras por sentimiento
for sentimiento in ['positivo', 'negativo', 'neutral']:
    comentarios_sent = feedback_df[feedback_df['sentimiento_real'] == sentimiento]['comentario_limpio']

    if len(comentarios_sent) > 0:
        tfidf_sent = TfidfVectorizer(max_features=20, stop_words=stopwords_es)
        tfidf_matrix_sent = tfidf_sent.fit_transform(comentarios_sent)

        # Obtener scores promedio
        scores = np.asarray(tfidf_matrix_sent.mean(axis=0)).flatten()
        top_indices = scores.argsort()[-10:][::-1]
        top_words = [tfidf_sent.get_feature_names_out()[i] for i in top_indices]

        print(f"\n📝 Top 10 palabras en comentarios {sentimiento.upper()}:")
        print(", ".join(top_words))

# Topic Modeling con LDA
print("\n🎯 Identificando Topics con LDA...")
n_topics = 3
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    max_iter=20
)

# CountVectorizer para LDA (requiere counts, no TF-IDF)
count_vectorizer = CountVectorizer(
    max_features=100,
    stop_words=stopwords_es
)
count_matrix = count_vectorizer.fit_transform(feedback_df['comentario_limpio'])

lda.fit(count_matrix)

# Mostrar topics
print(f"\n📚 {n_topics} Topics identificados:")
feature_names_lda = count_vectorizer.get_feature_names_out()

for topic_idx, topic in enumerate(lda.components_):
    top_words_idx = topic.argsort()[-10:][::-1]
    top_words = [feature_names_lda[i] for i in top_words_idx]
    print(f"\nTopic {topic_idx + 1}: {', '.join(top_words)}")

# ============================================================================
# PASO 6: VISUALIZACIONES
# ============================================================================
print("\n" + "="*80)
print("PASO 6: Visualizaciones de Sentimiento")
print("="*80)

# Crear figura con múltiples subplots
fig = plt.figure(figsize=(18, 12))

# 1. Distribución de Sentimientos
ax1 = plt.subplot(2, 3, 1)
sentiment_counts = feedback_df['sentimiento_real'].value_counts()
ax1.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
        colors=['#2ecc71', '#95a5a6', '#e74c3c'])
ax1.set_title('Distribución de Sentimientos', fontsize=14, fontweight='bold')

# 2. Sentimiento por Canal
ax2 = plt.subplot(2, 3, 2)
sentiment_canal = pd.crosstab(feedback_df['canal'], feedback_df['sentimiento_real'], normalize='index') * 100
sentiment_canal.plot(kind='bar', stacked=True, ax=ax2, color=['#2ecc71', '#95a5a6', '#e74c3c'])
ax2.set_title('Sentimiento por Canal de Comunicación', fontsize=14, fontweight='bold')
ax2.set_xlabel('Canal')
ax2.set_ylabel('Porcentaje (%)')
ax2.legend(title='Sentimiento', bbox_to_anchor=(1.05, 1))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

# 3. Sentimiento por Tipo de Cliente
ax3 = plt.subplot(2, 3, 3)
sentiment_tipo = pd.crosstab(feedback_df['tipo_cliente'], feedback_df['sentimiento_real'], normalize='index') * 100
sentiment_tipo.plot(kind='bar', ax=ax3, color=['#2ecc71', '#95a5a6', '#e74c3c'])
ax3.set_title('Sentimiento por Tipo de Cliente', fontsize=14, fontweight='bold')
ax3.set_xlabel('Tipo de Cliente')
ax3.set_ylabel('Porcentaje (%)')
ax3.legend(title='Sentimiento')
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

# 4. Distribución de Polarity Scores
if TEXTBLOB_AVAILABLE:
    ax4 = plt.subplot(2, 3, 4)
    for sent, color in zip(['positivo', 'neutral', 'negativo'], ['#2ecc71', '#95a5a6', '#e74c3c']):
        data = feedback_df[feedback_df['sentimiento_real'] == sent]['polarity']
        ax4.hist(data, alpha=0.6, label=sent, bins=20, color=color)
    ax4.set_title('Distribución de Polarity Scores (TextBlob)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Polarity Score')
    ax4.set_ylabel('Frecuencia')
    ax4.legend()
    ax4.axvline(x=0, color='black', linestyle='--', alpha=0.5)

# 5. Evolución temporal del sentimiento
ax5 = plt.subplot(2, 3, 5)
feedback_df_temporal = feedback_df.copy()
feedback_df_temporal['mes'] = pd.to_datetime(feedback_df_temporal['fecha']).dt.to_period('M')
sentiment_temporal = feedback_df_temporal.groupby(['mes', 'sentimiento_real']).size().unstack(fill_value=0)

if not sentiment_temporal.empty:
    sentiment_temporal.plot(kind='area', ax=ax5, alpha=0.7, color=['#2ecc71', '#95a5a6', '#e74c3c'])
    ax5.set_title('Evolución Temporal del Sentimiento', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Mes')
    ax5.set_ylabel('Número de Comentarios')
    ax5.legend(title='Sentimiento')

# 6. Subjectivity vs Polarity
if TEXTBLOB_AVAILABLE:
    ax6 = plt.subplot(2, 3, 6)
    colors_map = {'positivo': '#2ecc71', 'neutral': '#95a5a6', 'negativo': '#e74c3c'}
    for sent in ['positivo', 'neutral', 'negativo']:
        data = feedback_df[feedback_df['sentimiento_real'] == sent]
        ax6.scatter(data['polarity'], data['subjectivity'],
                   alpha=0.6, label=sent, color=colors_map[sent], s=50)
    ax6.set_title('Polarity vs Subjectivity', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Polarity (Negativo ← → Positivo)')
    ax6.set_ylabel('Subjectivity (Objetivo ← → Subjetivo)')
    ax6.legend()
    ax6.axvline(x=0, color='black', linestyle='--', alpha=0.3)
    ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('proyecto_08_analisis_sentimiento.png', dpi=300, bbox_inches='tight')
print("\n✅ Gráfico guardado: proyecto_08_analisis_sentimiento.png")

# Word Clouds
print("\n📊 Generando Word Clouds...")
fig_wc = plt.figure(figsize=(18, 6))

for idx, sentimiento in enumerate(['positivo', 'negativo', 'neutral'], 1):
    ax = plt.subplot(1, 3, idx)

    # Combinar todos los comentarios del sentimiento
    texto_combinado = ' '.join(feedback_df[feedback_df['sentimiento_real'] == sentimiento]['comentario_limpio'])

    if texto_combinado:
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            stopwords=set(stopwords_es),
            colormap='viridis',
            max_words=50
        ).generate(texto_combinado)

        ax.imshow(wordcloud, interpolation='bilinear')
        ax.set_title(f'Word Cloud - Comentarios {sentimiento.upper()}', fontsize=14, fontweight='bold')
        ax.axis('off')

plt.tight_layout()
plt.savefig('proyecto_08_wordclouds.png', dpi=300, bbox_inches='tight')
print("✅ Word Clouds guardados: proyecto_08_wordclouds.png")

# ============================================================================
# PASO 7: INSIGHTS DE NEGOCIO
# ============================================================================
print("\n" + "="*80)
print("PASO 7: INSIGHTS DE NEGOCIO")
print("="*80)

# Calcular métricas clave
total_comentarios = len(feedback_df)
pct_positivo = (feedback_df['sentimiento_real'] == 'positivo').sum() / total_comentarios * 100
pct_negativo = (feedback_df['sentimiento_real'] == 'negativo').sum() / total_comentarios * 100
pct_neutral = (feedback_df['sentimiento_real'] == 'neutral').sum() / total_comentarios * 100

print(f"\n📊 MÉTRICAS GENERALES:")
print(f"   • Total de comentarios analizados: {total_comentarios}")
print(f"   • Comentarios positivos: {pct_positivo:.1f}%")
print(f"   • Comentarios negativos: {pct_negativo:.1f}%")
print(f"   • Comentarios neutrales: {pct_neutral:.1f}%")

if TEXTBLOB_AVAILABLE:
    polarity_avg = feedback_df['polarity'].mean()
    subjectivity_avg = feedback_df['subjectivity'].mean()
    print(f"\n📈 SCORES PROMEDIO (TextBlob):")
    print(f"   • Polarity promedio: {polarity_avg:.3f}")
    print(f"   • Subjectivity promedio: {subjectivity_avg:.3f}")

# Sentimiento por canal
print(f"\n📱 SENTIMIENTO POR CANAL:")
canal_sentiment = pd.crosstab(feedback_df['canal'], feedback_df['sentimiento_real'], normalize='index') * 100
for canal in canal_sentiment.index:
    pos = canal_sentiment.loc[canal, 'positivo'] if 'positivo' in canal_sentiment.columns else 0
    print(f"   • {canal}: {pos:.1f}% positivo")

# Tipo de cliente más satisfecho
print(f"\n👥 SATISFACCIÓN POR TIPO DE CLIENTE:")
tipo_sentiment = pd.crosstab(feedback_df['tipo_cliente'], feedback_df['sentimiento_real'], normalize='index') * 100
for tipo in tipo_sentiment.index:
    pos = tipo_sentiment.loc[tipo, 'positivo'] if 'positivo' in tipo_sentiment.columns else 0
    print(f"   • {tipo}: {pos:.1f}% positivo")

print("\n" + "="*80)
print("🎯 RECOMENDACIONES DE NEGOCIO:")
print("="*80)

print("""
1. PRIORIZAR ATENCIÓN EN CANALES CON MÁS NEGATIVIDAD
   → Implementar respuesta automática rápida
   → Asignar personal dedicado a resolver quejas

2. PROGRAMA DE MEJORA BASADO EN TEMAS NEGATIVOS
   → Analizar topics negativos más frecuentes
   → Crear plan de acción por cada tema identificado

3. MONITOREO EN TIEMPO REAL
   → Dashboard con sentiment analysis en vivo
   → Alertas automáticas para comentarios muy negativos

4. REPLICAR BUENAS PRÁCTICAS
   → Identificar qué genera comentarios positivos
   → Escalar esas prácticas a toda la operación

5. SEGMENTACIÓN DE ESTRATEGIA
   → Personalizar comunicación por tipo de cliente
   → Ofrecer canales preferidos según perfil
""")

# ============================================================================
# PASO 8: GUARDAR RESULTADOS
# ============================================================================
print("\n" + "="*80)
print("PASO 8: Guardando Resultados")
print("="*80)

# Guardar dataset procesado
output_file = 'resultados_sentimiento.csv'
feedback_df.to_csv(output_file, index=False)
print(f"\n✅ Resultados guardados en: {output_file}")

# Resumen ejecutivo
resumen = {
    'total_comentarios': total_comentarios,
    'pct_positivo': pct_positivo,
    'pct_negativo': pct_negativo,
    'pct_neutral': pct_neutral,
}

if TEXTBLOB_AVAILABLE:
    resumen['polarity_avg'] = polarity_avg
    resumen['subjectivity_avg'] = subjectivity_avg

resumen_df = pd.DataFrame([resumen])
resumen_df.to_csv('resumen_sentimiento.csv', index=False)
print(f"✅ Resumen ejecutivo guardado en: resumen_sentimiento.csv")

print("\n" + "="*80)
print("✅ PROYECTO 8 COMPLETADO EXITOSAMENTE")
print("="*80)

# ============================================================================
# SECCIÓN DE PREGUNTAS DE ENTREVISTA
# ============================================================================
print("\n" + "="*80)
print("📚 5 PREGUNTAS TÉCNICAS DE ENTREVISTA - SENTIMENT ANALYSIS")
print("="*80)

preguntas = """

PREGUNTA 1: ¿Qué es Sentiment Analysis y cuándo lo usarías?
─────────────────────────────────────────────────────────────
RESPUESTA:
Sentiment Analysis es una técnica de NLP (Natural Language Processing) que identifica
y extrae opiniones subjetivas de texto.

CUÁNDO USARLO:
✅ Análisis de reviews de clientes a gran escala
✅ Monitoreo de redes sociales (brand sentiment)
✅ Análisis de encuestas abiertas
✅ Detección de crisis de reputación
✅ Priorización de tickets de soporte

NO USARLO CUANDO:
❌ Los textos son muy técnicos/objetivos (ej: manuales)
❌ El volumen de datos es muy pequeño (< 100 textos)
❌ Se necesita entender causa raíz, no solo sentimiento


PREGUNTA 2: ¿Diferencias entre TextBlob, VADER y BERT para Sentiment Analysis?
──────────────────────────────────────────────────────────────────────────────
RESPUESTA:

TEXTBLOB:
✅ Pros: Simple, rápido, bueno para textos formales
❌ Cons: No entiende sarcasmo, emojis, slang
📊 Uso: Análisis de emails, reviews formales

VADER (Valence Aware Dictionary):
✅ Pros: Optimizado para redes sociales, entiende emojis/mayúsculas
❌ Cons: Solo en inglés (sin entrenar custom), basado en reglas
📊 Uso: Twitter, Facebook, WhatsApp, comentarios informales

BERT (Deep Learning):
✅ Pros: Máxima precisión, entiende contexto profundo
❌ Cons: Requiere GPU, muchos datos de entrenamiento, más lento
📊 Uso: Casos complejos con grandes volúmenes y recursos

EN PRODUCCIÓN:
→ Empezar con VADER/TextBlob (rápido, simple)
→ Si accuracy < 70%, considerar BERT + fine-tuning


PREGUNTA 3: ¿Cómo manejarías el desbalance de clases en sentiment analysis?
──────────────────────────────────────────────────────────────────────────
RESPUESTA:

PROBLEMA:
Generalmente hay más comentarios neutrales/positivos que negativos.
Pero los negativos son MÁS IMPORTANTES para el negocio.

SOLUCIONES:

1. RESAMPLING:
   • Oversampling de clase minoritaria (SMOTE)
   • Undersampling de clase mayoritaria
   • Combinación de ambos

2. CLASS WEIGHTS:
   • Penalizar más los errores en clase minoritaria
   • sklearn: class_weight='balanced'
   • Custom weights basado en costo de negocio

3. STRATIFIED SAMPLING:
   • Train/test split que mantenga proporciones
   • Cross-validation estratificado

4. ENSEMBLE METHODS:
   • Entrenar múltiples modelos en diferentes subsets
   • Combinar predicciones

5. THRESHOLD TUNING:
   • Ajustar umbral de clasificación
   • Priorizar recall sobre precision si es crítico detectar negativos

MÉTRICA CLAVE:
→ NO usar accuracy con desbalance
→ Usar F1-score, Precision-Recall, ROC-AUC


PREGUNTA 4: ¿Qué es Topic Modeling y cómo se diferencia de Sentiment Analysis?
─────────────────────────────────────────────────────────────────────────────
RESPUESTA:

SENTIMENT ANALYSIS:
→ Responde: "¿Qué SIENTE el cliente?" (positivo/negativo/neutral)

TOPIC MODELING:
→ Responde: "¿De QUÉ está hablando el cliente?" (temas)

TÉCNICAS DE TOPIC MODELING:

1. LDA (Latent Dirichlet Allocation):
   • Asume que cada documento es mezcla de topics
   • Cada topic es mezcla de palabras
   • No supervisado (encuentra topics automáticamente)

2. NMF (Non-Negative Matrix Factorization):
   • Más rápido que LDA
   • Mejor para textos cortos

3. BERTopic:
   • Usa embeddings de BERT
   • Mejor calidad de topics
   • Más lento

CASO DE USO COMBINADO:
1. Topic Modeling → Identificar temas (ej: "entrega", "calidad", "precio")
2. Sentiment Analysis → Medir sentimiento POR TEMA
   → Resultado: "Entrega tiene 70% negativo, Calidad tiene 90% positivo"


PREGUNTA 5: ¿Cómo implementarías un sistema de Sentiment Analysis en producción?
───────────────────────────────────────────────────────────────────────────────
RESPUESTA:

ARQUITECTURA EN PRODUCCIÓN:

1. DATA PIPELINE:
   ├── Ingesta: API/Webhook que recibe comentarios en tiempo real
   ├── Preprocesamiento: Limpieza, tokenización, normalización
   ├── Cache: Redis para evitar procesar duplicados
   └── Queue: RabbitMQ/Kafka para manejar picos de tráfico

2. MODELO:
   ├── Serving: Flask/FastAPI expone endpoint /predict
   ├── Versionado: MLflow para tracking de modelos
   ├── A/B Testing: Comparar VADER vs BERT en producción
   └── Fallback: Si modelo falla, usar baseline (reglas simples)

3. MONITOREO:
   ├── Latency: P95 < 100ms por predicción
   ├── Accuracy: Validar contra muestra humana (monthly)
   ├── Drift Detection: Alertar si distribución cambia
   └── Logs: Centralizar en ELK Stack

4. ESCALABILIDAD:
   ├── Containerización: Docker + Kubernetes
   ├── Load Balancer: NGINX
   ├── Auto-scaling: Basado en queue depth
   └── Cache: Cachear predicciones frecuentes

5. FEEDBACK LOOP:
   ├── Capturar correcciones de usuarios
   ├── Re-entrenar modelo mensualmente
   ├── Active Learning: Priorizar casos difíciles
   └── Dashboard: Mostrar métricas en tiempo real

COSTOS TÍPICOS:
→ TextBlob/VADER: ~$50/mes (serverless)
→ BERT: ~$500/mes (GPU instance)

ROI:
→ Automatizar análisis de 10,000 comentarios/mes
→ Ahorro de ~80 horas/mes de trabajo manual
→ Break-even en 1-2 meses

"""

print(preguntas)

print("\n" + "="*80)
print("🎓 FIN DEL PROYECTO 8")
print("="*80)
print("\n💡 Próximos pasos sugeridos:")
print("   1. Experimentar con otros algoritmos (BERT, DistilBERT)")
print("   2. Crear dashboard interactivo con Streamlit/Dash")
print("   3. Implementar análisis multilingüe")
print("   4. Integrar con CRM para acción automática")
print("="*80)
