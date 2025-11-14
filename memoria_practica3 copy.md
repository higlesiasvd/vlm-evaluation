# Memoria Práctica 3: Evaluación de Vision-Language Models

## Sistemas Interactivos Inteligentes

## Hugo Iglesias Pombo

## 1. Introducción

Este documento presenta la evaluación comparativa de dos Vision-Language Models (VLMs) del estado del arte para la tarea de image captioning. Los modelos seleccionados pertenecen a la familia BLIP (Bootstrapping Language-Image Pre-training) de Salesforce Research, específicamente BLIP-Base y BLIP-2 con arquitectura OPT-2.7B.

El objetivo principal de esta práctica es analizar el rendimiento de diferentes VLMs en la generación automática de descripciones textuales a partir de imágenes, evaluando tanto la calidad de las predicciones mediante métricas objetivas como su viabilidad para uso en aplicaciones reales considerando tiempos de inferencia.

## 2. Selección de Modelos

### 2.1 BLIP-Base

BLIP-Base es un modelo de 224 millones de parámetros diseñado para tareas de visión-lenguaje. Utiliza una arquitectura encoder-decoder que combina un vision transformer para procesar imágenes con un language model para generar texto.

**Justificación de selección:**

- Modelo ligero y eficiente, adecuado para hardware con recursos limitados
- Arquitectura probada y estable sin problemas de compatibilidad
- Tiempo de inferencia rápido, crítico para aplicaciones interactivas
- Amplia adopción en la comunidad académica e industrial

### 2.2 BLIP-2 OPT-2.7B

BLIP-2 representa una evolución significativa sobre BLIP original, incorporando 2.7 mil millones de parámetros. Utiliza un módulo Q-Former que conecta eficientemente un frozen image encoder con un frozen language model (OPT-2.7B).

**Justificación de selección:**

- Mejora sustancial en capacidades de comprensión visual-lingüística
- Arquitectura modular que permite aprovechar LLMs preentrenados
- Balance entre rendimiento y recursos computacionales
- Compatible con aceleración por hardware Apple Silicon (MPS)

## 3. Dataset y Metodología

### 3.1 Composición del Dataset

El dataset utilizado consta de 20 imágenes distribuidas uniformemente en 4 categorías:

- **Urban Scenes** (5 imágenes): Escenas urbanas incluyendo calles, edificios, estaciones de metro
- **Nature** (5 imágenes): Paisajes naturales como montañas, bosques, lagos y océanos
- **World Cuisine** (5 imágenes): Fotografías de platos de diferentes culturas culinarias
- **Wildlife** (5 imágenes): Animales en sus hábitats naturales

Cada imagen está acompañada de una descripción de referencia creada manualmente que sirve como ground truth para la evaluación.

### 3.2 Configuración Experimental

**Hardware:**

- MacBook Pro con chip Apple M4
- GPU Apple Silicon con soporte MPS (Metal Performance Shaders)
- 16 núcleos de procesamiento neural

**Software:**

- PyTorch con soporte para MPS
- Transformers 4.37.0+
- Precisión float16 para optimización de memoria y velocidad

**Parámetros de generación:**

- Máximo de tokens: 50
- Temperatura: Por defecto del modelo
- Sin beam search (generación greedy)

## 4. Métricas de Evaluación

### 4.1 ROUGE-L

ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation - Longest Common Subsequence) mide la subsecuencia común más larga entre la predicción y la referencia. Esta métrica evalúa la similitud léxica y el orden de las palabras, proporcionando un valor entre 0 y 1 donde valores superiores indican mayor similitud.

**Ventajas:**

- No requiere coincidencias exactas de n-gramas
- Captura fluidez y estructura de las oraciones
- Relativamente permisiva con variaciones lingüísticas

### 4.2 BERTScore

BERTScore utiliza embeddings contextuales de BERT (RoBERTa-large) para medir similitud semántica entre predicción y referencia. Calcula precisión, recall y F1-score en el espacio de embeddings.

**Ventajas:**

- Captura significado más allá de coincidencias léxicas exactas
- Robusta ante paráfrasis y sinónimos
- Correlaciona mejor con juicios humanos de calidad

## 5. Resultados Experimentales

### 5.1 Métricas Globales

| Métrica         | BLIP-Base | BLIP-2 | Diferencia       |
| ---------------- | --------- | ------ | ---------------- |
| ROUGE-L          | 0.3729    | 0.4801 | +0.1072 (+28.7%) |
| BERTScore        | 0.8979    | 0.9262 | +0.0283 (+3.2%)  |
| Tiempo medio (s) | 0.37      | 0.48   | +0.11 (+29.7%)   |
| Tiempo total (s) | 7.48      | 9.65   | +2.17 (+29.0%)   |

BLIP-2 supera consistentemente a BLIP-Base en ambas métricas de calidad, con mejoras del 28.7% en ROUGE-L y 3.2% en BERTScore. Sin embargo, esta mejora viene acompañada de un incremento del 29.7% en tiempo de inferencia medio.

### 5.2 Análisis por Categoría

#### Wildlife (Mejor Desempeño)

| Modelo    | ROUGE-L | BERTScore |
| --------- | ------- | --------- |
| BLIP-Base | 0.5547  | 0.9413    |
| BLIP-2    | 0.5797  | 0.9470    |

La categoría Wildlife presenta los mejores resultados en ambos modelos. Las descripciones de animales son generalmente más directas y estructuradas, facilitando la coincidencia léxica y semántica. Ejemplo representativo:

- **Referencia:** "A majestic lion resting in the African savanna"
- **BLIP-2:** "lion in the savannah at sunset"
- **BLIP-Base:** "a lion laying in the grass at sunset"

Ambas predicciones capturan los elementos esenciales (león, savanna/grass, sunset) aunque con diferente nivel de detalle.

#### World Cuisine (Peor Desempeño)

| Modelo    | ROUGE-L | BERTScore |
| --------- | ------- | --------- |
| BLIP-Base | 0.2451  | 0.8299    |
| BLIP-2    | 0.4471  | 0.9121    |

World Cuisine presenta el desempeño más bajo, especialmente para BLIP-Base. Esta categoría muestra la mayor mejora relativa de BLIP-2 (+82.4% en ROUGE-L). Se detectaron patrones de repetición en BLIP-Base:

- **Referencia:** "A plate of fresh sushi rolls with soy sauce"
- **BLIP-Base:** "su su su su su su su su su su su su..." (repetición)
- **BLIP-2:** "sushi rolls with vegetables and chopsticks on a plate"

Este comportamiento de repetición sugiere limitaciones del modelo base en vocabulario especializado culinario.

#### Urban Scenes

| Modelo    | ROUGE-L | BERTScore |
| --------- | ------- | --------- |
| BLIP-Base | 0.3544  | 0.9164    |
| BLIP-2    | 0.4561  | 0.9289    |

Desempeño intermedio con mejora del 28.7% de BLIP-2. Las escenas urbanas presentan complejidad variable según el número de elementos.

#### Nature

| Modelo    | ROUGE-L | BERTScore |
| --------- | ------- | --------- |
| BLIP-Base | 0.3376  | 0.9041    |
| BLIP-2    | 0.4375  | 0.9168    |

Resultados consistentes con mejora del 29.6% de BLIP-2. Los paisajes naturales son bien capturados por ambos modelos.

### 5.3 Variabilidad por Categoría

La variación de ROUGE-L entre la mejor (Wildlife: 0.5547) y peor categoría (World Cuisine: 0.2451) es de 0.3096 para BLIP-Base, indicando sensibilidad significativa al tipo de contenido visual. BLIP-2 reduce esta brecha a 0.1326, demostrando mayor robustez.

## 6. Análisis Cualitativo subjetivo

### 6.1 Patrones de Éxito

Ambos modelos muestran fortalezas en:

1. **Identificación de objetos principales:** Reconocimiento consistente de elementos centrales (animales, edificios, comida)
2. **Comprensión de contexto básico:** Detección de ubicaciones generales (ciudad, naturaleza, interior)
3. **Atributos visuales simples:** Colores, tamaños relativos, condiciones de iluminación

### 6.2 Limitaciones Detectadas

**BLIP-Base:**

- Repetición de tokens en vocabulario especializado (comida, términos técnicos)
- Descripciones más genéricas y menos detalladas
- Dificultad con escenas complejas multi-objeto

**BLIP-2:**

- Ocasionalmente añade detalles no presentes en la imagen (ej: "new york city" sin evidencia visual)
- Mayor latencia de inferencia
- Descripciones más largas que pueden incluir información redundante

**Ambos modelos:**

- Dificultad con conceptos culturales específicos (tipos de comida internacional)
- Limitación en descripciones de estados emocionales o abstractos
- Tendencia a descripciones objetivas sin interpretación

## 7. Viabilidad para Tiempo Real

### 7.1 Análisis de Latencia

Con aceleración GPU (MPS), ambos modelos logran tiempos de inferencia inferiores a 0.5 segundos por imagen:

- **BLIP-Base:** 0.37s (viable para tiempo real estricto)
- **BLIP-2:** 0.48s (viable para tiempo real estricto)

Estos resultados posicionan ambos modelos como viables para aplicaciones interactivas donde se requiere respuesta inmediata, como:

- Asistentes para personas con discapacidad visual
- Sistemas de moderación de contenido en tiempo real
- Aplicaciones de realidad aumentada con descripción de entorno

### 7.2 Consideraciones de Hardware

**Hardware Actual (M4 con MPS):**

- Suficiente para aplicaciones de usuario único
- Procesamiento batch limitado por memoria
- Ideal para prototipos y demostraciones

**Escalabilidad para Producción:**
Para sistemas multi-usuario o procesamiento batch intensivo se recomendaría:

- GPUs dedicadas
- Cuantización adicional para mayor throughput
- Implementación de caching para consultas frecuentes

## 8. Justificación de Decisiones Técnicas

### 8.1 Elección de Métricas

Se seleccionaron ROUGE-L y BERTScore por:

1. **Complementariedad:** ROUGE-L evalúa similitud léxica mientras BERTScore captura similitud semántica
2. **Adecuación a la tarea:** Ambas son estándar en evaluación de image captioning
3. **Interpretabilidad:** Valores normalizados 0-1 facilitan comparación
4. **Menor exigencia que BLEU:** BLEU tiende a ser excesivamente estricto con variaciones lingüísticas naturales

### 8.2 Uso de float16

La precisión float16 proporciona:

- Reducción del 50% en uso de memoria
- Aceleración significativa en GPUs modernas (incluido MPS)
- Pérdida de precisión numérica despreciable para inferencia

### 9. Limitaciones del Estudio

1. **Tamaño del dataset:** 20 imágenes proporcionan indicaciones pero no son estadísticamente concluyentes
2. **Sesgo de categorías:** Distribución uniforme no refleja distribuciones reales de uso
3. **Configuración de generación:** No se exploraron estrategias alternativas (beam search, nucleus sampling)
4. **Prompt engineering:** Se utilizó prompt por defecto sin optimización específica por categoría

## 10. Conclusiones

### 10.1 Rendimiento de Modelos

BLIP-2 demuestra superioridad clara en calidad de generación, con mejoras sustanciales en ROUGE-L (+28.7%) y BERTScore (+3.2%) respecto a BLIP-Base. El incremento en tiempo de inferencia (+29.7%) es aceptable dado el contexto de uso en hardware con aceleración GPU.

### 10.2 Viabilidad Práctica

Ambos modelos son viables para aplicaciones en tiempo real en hardware moderno. La elección entre ellos depende del balance deseado entre calidad y velocidad:

- **BLIP-Base:** Recomendado para aplicaciones donde velocidad es crítica y recursos limitados
- **BLIP-2:** Recomendado cuando calidad de descripción es prioritaria y se dispone de GPU

### 10.3 Variabilidad por Dominio

El rendimiento varía significativamente según el dominio visual, con Wildlife mostrando mejores resultados y World Cuisine presentando mayores desafíos. Esto sugiere la necesidad de fine-tuning específico por dominio para aplicaciones especializadas.

### 10.4 Recomendaciones

Para trabajo futuro se recomienda:

1. Expandir dataset a mayor tamaño y diversidad
2. Incluir evaluación humana mediante estudios de preferencia
3. Explorar técnicas de prompt engineering específicas por categoría
4. Considerar fine-tuning en dominios específicos para mejorar vocabulario especializado

### 10.5 Respuesta a Preguntas de la Práctica

**¿Qué modelos VLM se escogieron y por qué?**
BLIP-Base y BLIP-2 por su estabilidad, documentación extensa, compatibilidad con hardware Apple Silicon y diferentes balances entre eficiencia y calidad.

**¿Los modelos responden como esperado al prompt y a las imágenes?**
Sí, ambos modelos generan descripciones coherentes y relevantes. BLIP-2 proporciona mayor detalle mientras BLIP-Base es más conciso.

**¿Qué métricas se usaron y por qué?**
ROUGE-L y BERTScore por su complementariedad, adecuación a image captioning e interpretabilidad.

**¿Qué clases funcionaron mejor y cuáles peor?**
Wildlife obtuvo mejores resultados (estructura clara, vocabulario específico). World Cuisine fue más desafiante (vocabulario cultural, patrones de repetición en BLIP-Base).

**¿Son las métricas representativas del rendimiento?**
Sí, proporcionan indicadores cuantitativos robustos. Sin embargo, evaluación humana complementaria es esencial en este caso para capturar aspectos cualitativos, como así se ha constatado.

**¿Qué limitaciones se encontraron?**
Patrones de repetición en BLIP-Base para vocabulario especializado, alucinaciones ocasionales en BLIP-2, y sensibilidad al dominio visual.

**¿El tiempo de inferencia afecta la usabilidad?**
No, ambos modelos operan en menos de 0.5s con aceleración MPS, haciéndolos viables para tiempo real. No se requiere hardware especializado más allá de GPU integrada moderna.
