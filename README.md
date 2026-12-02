# TP3 - Análisis de sentimientos

## Objetivo

Analizar y clasificar el sentimiento en tweets, comparando diferentes técnicas de procesamiento de lenguaje natural (NLP).

Se utilizó el dataset Sentiment140 con 1.600.000 tweets, clasificados en dos categorías: negativo y positivo.

## Etapas

- Discovery y análisis exploratorio de los datos.
- Limpieza y preprocesamiento de los textos.
- Entrenamiento y optimización de modelos supervisados.
- Evaluación de TextBlob.
- Clasificación mediante un LLM utilizando la API de Groq.
- Ampliación de la evaluación del LLM al TEST completo utilizando GPU en Kaggle.
- Comparación de resultados, errores y tiempos de ejecución.

## Principales hallazgos de Discovery

Durante el análisis exploratorio se trabajó con una muestra balanceada de 100.000 tweets.

Principales hallazgos:

- Registros duplicados, identificadores repetidos y textos con sentimientos contradictorios.
- Posibles problemas de codificación de caracteres.
- No se observaron grandes diferencias en la longitud de los tweets según su sentimiento.
- Las menciones fueron más frecuentes en los tweets positivos (54,87 %) que en los negativos (37,66 %).
- Las negaciones fueron más frecuentes en los tweets negativos (29,86 %) que en los positivos (13,73 %).
- También se encontraron diferencias en la presencia de URLs según el sentimiento.

Estos análisis permitieron conocer mejor los datos y orientar las decisiones de preprocesamiento.

## Preprocesamiento

A partir de los resultados de Discovery se tomaron las siguientes decisiones:

- Eliminar textos duplicados, textos vacíos y textos con etiquetas de sentimiento contradictorias.
- Normalizar los textos y eliminar URLs y menciones.
- Conservar el contenido de los hashtags.
- Conservar las negaciones y evitar la eliminación generalizada de stopwords, dado que pueden modificar el sentido de una expresión.
- Identificar posibles problemas de codificación sin eliminar automáticamente los registros afectados.
- Utilizar TweetTokenizer de NLTK para el análisis exploratorio de los textos.

Se decidió conservar los tweets con posibles problemas de codificación porque estos no necesariamente impiden interpretar el sentimiento. Por ejemplo, se encontraron tweets que contienen expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento puede interpretarse independientemente de los problemas de codificación presentes en el resto del texto.

Durante el preprocesamiento también se detectaron textos que, luego de la limpieza, resultaban idénticos pero tenían sentimientos diferentes. Algunos ejemplos fueron "hug", "agreed", "at home" y "aww".

Se decidió eliminar estos casos contradictorios debido a que no se contaba con información suficiente para determinar su sentimiento sin recurrir al contexto original.

| Dataset | Cantidad de tweets | Porcentaje |
|---|---:|---:|
| Original | 1.600.000 | 100 % |
| Eliminados | 62.860 | 3,93 % |
| Preprocesado | 1.537.140 | 96,07 % |

Se verificó que el dataset generado coincide exactamente con el utilizado posteriormente en Modelado.

## Organización

El trabajo se organizó en seis notebooks principales y una notebook adicional destinada a ampliar la evaluación del LLM al TEST completo.

- [01 - Discovery](notebooks/TP3_01_Discovery.ipynb): Análisis exploratorio del dataset.
- [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb): Limpieza y preparación de los datos.
- [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb): Entrenamiento y optimización de Naive Bayes y Regresión Logística. Análisis retrospectivo de los problemas de codificación.
- [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb): Análisis y clasificación mediante polaridad.
- [05 - LLM](notebooks/TP3_05_LLM.ipynb): Clasificación mediante GPT-OSS 20B utilizando la API de Groq.
- **05B - LLM Testeo Completo:** Evaluación ampliada de GPT-OSS 20B mediante llama.cpp y GPU en Kaggle. Actualmente en ejecución.
- [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb): Comparación de métricas, errores y recursos computacionales.

## Modelado y evaluación

Para el modelado definitivo se utilizó la totalidad del dataset obtenido después del preprocesamiento, respetando la separación entre entrenamiento y evaluación.

| Partición | Cantidad de tweets |
|---|---:|
| Dataset preprocesado | 1.537.140 |
| TRAIN (70 %) | 1.075.998 |
| TEST (30 %) | 461.142 |

Durante la optimización de hiperparámetros se utilizó una partición interna de validación obtenida del TRAIN.

Una vez seleccionadas las configuraciones finales, los modelos supervisados fueron entrenados utilizando la totalidad del TRAIN.

### Configuraciones finales

| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |
|---|---|---:|---|---|
| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |
| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |

## Resultados

### Evaluación sobre el TEST completo

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 81,16 % | 81,16 % |
| Bag of Words + Naive Bayes | 79,57 % | 79,57 % |
| TextBlob | 62,31 % | 62,18 % |
| LLM GPT-OSS 20B (Kaggle) | En evaluación | En evaluación |

### Comparación de los cuatro modelos

En una primera etapa, debido a los tiempos de ejecución y las limitaciones de la API de Groq, se utilizó una misma muestra estratificada de 1.000 tweets del TEST para comparar los cuatro modelos.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| LLM GPT-OSS 20B (Groq) | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

Posteriormente se inició una evaluación ampliada del LLM con el objetivo de clasificar la totalidad de los 461.142 tweets del TEST y realizar una comparación de los cuatro modelos sobre el mismo conjunto de datos.

## Ampliación de la evaluación del LLM

### Motivación

La evaluación inicial mediante la API de Groq permitió incorporar un LLM a la comparación de modelos, aunque las restricciones de acceso gratuito limitaron la cantidad de tweets evaluados.

Para superar esta limitación se investigaron alternativas que permitieran ejecutar el modelo sin depender de una API externa de inferencia ni incurrir en costos monetarios adicionales.

Se decidió utilizar los recursos gratuitos de GPU disponibles en Kaggle y ejecutar GPT-OSS 20B mediante llama.cpp.

El objetivo es evaluar el LLM sobre la totalidad del TEST, utilizando los mismos textos preprocesados y los mismos identificadores empleados en la evaluación de los otros tres modelos.

### Configuración del entorno

| Parámetro | Configuración |
|---|---|
| Modelo | GPT-OSS 20B |
| Repositorio del modelo | ggml-org/gpt-oss-20b-GGUF |
| Formato | GGUF |
| Cuantización | MXFP4 |
| Tamaño del modelo | 11,28 GiB |
| Motor de inferencia | llama.cpp |
| Entorno de ejecución | Kaggle |
| GPU | 2 NVIDIA Tesla T4 |
| Temperatura | 0 |
| Nivel de razonamiento | Low |
| Tokens máximos de salida | 512 |
| Tokens máximos de reintento | Hasta 768, según el contexto disponible |
| Cantidad máxima de intentos | 2 |
| Contexto por slot | 1.024 tokens |

Se mantuvo el mismo prompt utilizado en la evaluación mediante Groq, solicitando al modelo que clasifique cada tweet como NEGATIVE o POSITIVE, considerando el contexto, las negaciones, el sarcasmo, el lenguaje informal y los sentimientos mixtos.

Las respuestas fueron convertidas a las etiquetas originales del dataset:

- NEGATIVE: 0.
- POSITIVE: 4.

Se decidió generar nuevamente todas las predicciones mediante este entorno, incluyendo los tweets previamente evaluados con Groq, para evitar combinar resultados obtenidos mediante diferentes motores de inferencia.

### Pruebas de rendimiento

Antes de iniciar el procesamiento completo se realizaron diferentes pruebas para determinar cómo aprovechar los recursos disponibles.

Se evaluaron distintas cantidades de solicitudes simultáneas y dos configuraciones principales:

- Una instancia del modelo distribuida entre ambas GPU.
- Dos instancias independientes del modelo, utilizando una GPU para cada instancia.

Sobre una misma muestra de 1.000 tweets se obtuvieron los siguientes resultados:

| Configuración | Tiempo | Tweets por segundo | Respuestas válidas |
|---|---:|---:|---:|
| Una instancia distribuida entre dos GPU | 251,12 s | 3,98 | 999 |
| Dos instancias independientes | 235,61 s | 4,24 | 1.000 |

Se seleccionó la segunda configuración debido a su mayor rendimiento y a la obtención de respuestas válidas para todos los tweets de la prueba.

También se compararon las predicciones de ambas configuraciones. Sobre los 999 tweets con respuestas válidas en ambos casos, se observó una coincidencia del 96,90 %.

Este resultado permitió observar que diferentes configuraciones de inferencia pueden producir diferencias en las respuestas, incluso utilizando el mismo modelo base, prompt y temperatura.

La coincidencia entre configuraciones no constituye una medida de Accuracy, ya que en esta prueba se compararon las predicciones entre sí y no con las etiquetas reales.

### Configuración seleccionada

| Parámetro | Configuración |
|---|---:|
| Instancias independientes | 2 |
| GPU por instancia | 1 |
| Slots por instancia | 16 |
| Trabajadores concurrentes | 64 |
| Tamaño de lote | 128 tweets |
| Duración prevista por bloque | 6 horas |
| Guardado local | Aproximadamente cada 1.000 predicciones |
| Respaldo persistente | Cada 30 minutos |
| Margen previsto para finalizar el bloque | 5 minutos |

### Procesamiento y recuperación de resultados

Debido al volumen de datos y a las limitaciones de duración de las sesiones de Kaggle, se implementó un mecanismo de procesamiento por bloques.

Este mecanismo permite:

- Procesar solicitudes concurrentes utilizando ambas GPU.
- Validar las respuestas obtenidas.
- Realizar reintentos cuando el modelo no devuelve una respuesta válida.
- Guardar las predicciones acumuladas en archivos Parquet.
- Actualizar periódicamente un dataset privado de Kaggle.
- Descargar nuevamente los respaldos y verificar que coincidan exactamente con los resultados locales.
- Recuperar el procesamiento desde una nueva sesión sin repetir las predicciones válidas.
- Mantener pendientes los tweets que no pudieron clasificarse correctamente después de los reintentos.

Durante las pruebas se observó que la creación de una nueva versión del dataset no garantiza su disponibilidad inmediata para descargar. Por este motivo se incorporó un mecanismo de espera y verificación de los respaldos persistentes.

También se estableció una detención preventiva cuando más del 10 % de las respuestas de un lote resultan inválidas.

### Estado de avance

**Última actualización: 02/12/2026. Primer bloque completado.**

| Indicador | Resultado |
|---|---:|
| Total de tweets del TEST | 461.142 |
| Predicciones válidas iniciales | 1.100 |
| Predicciones nuevas del primer bloque | 83.322 |
| Predicciones válidas acumuladas | 84.422 |
| Predicciones pendientes | 376.720 |
| Avance acumulado | 18,31 % |
| Duración del primer bloque | 5 h 55 min 33 s |
| Rendimiento efectivo | 3,91 tweets/s |
| Respaldos persistentes durante el bloque | 12 |
| Predicciones respaldadas y verificadas | 84.422 |
| Costo monetario directo del procesamiento | USD 0 |

El primer bloque finalizó correctamente y se verificó la integridad de todas las predicciones acumuladas.

El rendimiento efectivo fue ligeramente inferior al obtenido durante las pruebas iniciales, debido a que el procesamiento completo también contempla guardados, reintentos y verificaciones de los respaldos.

A partir del rendimiento observado, se estimó un tiempo restante de procesamiento de aproximadamente 26 horas y 47 minutos, sin considerar los tiempos de inicialización de nuevas sesiones.

La finalización de esta evaluación depende de la disponibilidad de recursos gratuitos de GPU en Kaggle.

Los resultados de esta ampliación serán incorporados a la comparación final una vez completado el procesamiento y verificadas las predicciones sobre la totalidad del TEST.

## Principales hallazgos de Modelado

- La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos supervisados en más de 10 puntos porcentuales.
- Regresión Logística obtuvo los mejores resultados entre los tres modelos evaluados sobre el TEST completo y en la comparación inicial de los cuatro modelos sobre 1.000 tweets.
- Más del 95 % del tiempo de vectorización y entrenamiento final de los modelos supervisados correspondió a la vectorización.
- TextBlob presentó dificultades para clasificar tweets con polaridad igual a cero.
- En la muestra evaluada mediante Groq, el LLM logró clasificar correctamente 114 tweets en los que Regresión Logística falló. A su vez, Regresión Logística clasificó correctamente 123 tweets en los que falló el LLM.
- En 52 de los 1.000 tweets evaluados fallaron los cuatro modelos. En algunos de estos casos se observaron sentimientos mixtos, sarcasmo, ambigüedad y posibles inconsistencias en las etiquetas.
- La ejecución del LLM mediante dos GPU independientes permitió mejorar el rendimiento respecto de la configuración que distribuía una única instancia del modelo entre ambas GPU.
- La utilización de checkpoints y respaldos persistentes permitió organizar la evaluación del LLM en diferentes sesiones, evitando repetir las predicciones ya realizadas.

Estos resultados permitieron observar las fortalezas y limitaciones de cada alternativa, más allá de las métricas generales de clasificación.

## Análisis retrospectivo de los problemas de codificación

Luego del modelado se profundizó el análisis de los posibles problemas de codificación sobre la totalidad del dataset preprocesado, revisando la decisión inicial de conservar estos registros.

### Detección e impacto

- Se identificaron 9.739 tweets con posibles problemas de codificación, equivalentes al 0,63 % del dataset preprocesado.
- De estos registros, 2.945 pertenecían al TEST.
- Los tres modelos evaluados presentaron un menor rendimiento en los registros afectados.
- Naive Bayes y Regresión Logística presentaron una disminución superior a 10 puntos porcentuales en el reconocimiento de sentimientos negativos.
- También se identificaron textos en otros idiomas y casos de pérdida parcial de información.

### Reparación de los textos

Se evaluó la reparación mediante la biblioteca `ftfy`.

| Resultado | Tweets | Porcentaje |
|---|---:|---:|
| Textos modificados | 9.717 | 99,77 % |
| Textos sin modificaciones | 22 | 0,23 % |
| Sin indicios residuales | 9.388 | 96,40 % |
| Con indicios residuales | 351 | 3,60 % |

La reparación permitió recuperar caracteres, nombres propios, símbolos y expresiones que podían aportar información sobre el sentimiento.

Sin embargo, la ausencia de indicios residuales no garantiza que el texto haya sido recuperado completamente.

### Impacto de la reparación sobre las predicciones

Se realizaron nuevas predicciones sobre los mismos 2.945 tweets afectados del TEST, manteniendo los modelos, vectorizadores y procedimiento de limpieza originales.

| Modelo | Accuracy original | Accuracy reparado | Diferencia |
|---|---:|---:|---:|
| Naive Bayes | 75,21 % | 74,57 % | -0,65 pp |
| Regresión Logística | 76,37 % | 76,30 % | -0,07 pp |
| TextBlob | 59,22 % | 59,69 % | +0,48 pp |

También se analizaron los cambios individuales en las predicciones.

| Modelo | Errores corregidos | Nuevos errores | Balance |
|---|---:|---:|---:|
| Naive Bayes | 58 | 77 | -19 |
| Regresión Logística | 58 | 60 | -2 |
| TextBlob | 54 | 40 | +14 |

Se observó que mejorar la representación del texto no necesariamente mejora el rendimiento de un modelo previamente entrenado.

Una posible explicación es que los modelos supervisados hayan aprendido asociaciones con términos que presentan problemas de codificación, mientras que TextBlob no fue entrenado sobre nuestro dataset.

Se decidió conservar el dataset y los resultados originales. El experimento se realizó durante la inferencia, por lo que no permite determinar qué resultados se obtendrían entrenando nuevamente los modelos con los textos reparados.

## Ejecución

- Desarrollado utilizando Python, Google Colab y Kaggle.
- Se guardaron los resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir los procesos de entrenamiento y clasificación.
- La notebook 06 puede ejecutarse directamente recuperando los resultados de la comparación inicial desde GitHub, sin necesidad de entrenar los modelos, acceder a Google Drive o realizar consultas a Groq.
- Las notebooks de procesamiento y modelado completo requieren los datos y archivos intermedios guardados en Google Drive.
- La notebook 05B utiliza llama.cpp, el modelo GPT-OSS 20B en formato GGUF y dos GPU Tesla T4 disponibles en Kaggle.
- Para la evaluación ampliada del LLM se utilizan datasets privados de Kaggle, tanto para recuperar los textos del TEST como para almacenar las predicciones acumuladas.
- El procesamiento del LLM puede continuar en diferentes sesiones mediante la recuperación del último respaldo persistente.

## Conclusiones

- Regresión Logística presentó los mejores resultados en las comparaciones completadas hasta el momento, con un bajo tiempo de inferencia.
- El LLM obtuvo resultados similares en la evaluación inicial de 1.000 tweets, aunque con un mayor tiempo de ejecución.
- Se observó complementariedad entre los modelos, ya que algunos lograron clasificar correctamente tweets en los que otros fallaron.
- Las decisiones de preprocesamiento pueden afectar tanto la calidad de los datos como el rendimiento de los modelos.
- La reparación de los problemas de codificación durante la inferencia no produjo una mejora generalizada en las métricas.
- La comparación permitió analizar no solamente las métricas de clasificación, sino también los errores, los tiempos de ejecución y los recursos necesarios para cada alternativa.
- La utilización de recursos gratuitos de GPU permitió ampliar la evaluación del LLM sin depender de las restricciones de una API externa de inferencia.
- Las pruebas de rendimiento permitieron seleccionar una configuración que aprovecha ambas GPU de manera independiente.
- La implementación de checkpoints y respaldos persistentes permitió realizar un procesamiento de larga duración y recuperar los resultados entre diferentes sesiones.

La evaluación del LLM sobre el TEST completo permitirá determinar si los resultados observados en la muestra inicial se mantienen al ampliar la cantidad de tweets evaluados.

## Limitaciones y posibles mejoras

- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.
- Incorporar la reparación de caracteres antes de la limpieza y evaluar su impacto mediante un nuevo entrenamiento.
- Analizar la presencia de tweets en otros idiomas y su influencia sobre los resultados.
- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.
- Explorar estrategias que aprovechen la complementariedad observada entre los modelos.
- Completar la evaluación del LLM sobre los 461.142 tweets del TEST.
- Actualizar la comparación de métricas, errores y tiempos de ejecución una vez finalizada la evaluación ampliada.
- Analizar las posibles diferencias entre las predicciones obtenidas mediante Groq y llama.cpp sobre los mismos tweets.
- Realizar pruebas estadísticas para determinar la relevancia de las diferencias observadas entre los modelos.
- Considerar las limitaciones de disponibilidad de GPU y duración de las sesiones gratuitas de Kaggle.
- Tener en cuenta las diferencias de hardware, concurrencia y modalidad de ejecución al comparar los tiempos de inferencia de los modelos.
