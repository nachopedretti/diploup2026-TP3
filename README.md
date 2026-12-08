# TP3 - Análisis de sentimientos

## Objetivo

Empecé con Discovery y EDA sin haber elegido todavía una de las opciones de desarrollo del TP. A medida que fui analizando los tweets positivos y negativos, las palabras más frecuentes y las características de los textos, fui orientando el trabajo hacia el análisis de sentimientos.

Trabajé con un dataset original de 1.600.000 tweets y cuatro alternativas de clasificación:

- Bag of Words + Naive Bayes.
- TF-IDF + Regresión Logística.
- TextBlob.
- LLM GPT-OSS 20B.

Además de comparar las métricas de clasificación, me interesaba entender qué tipo de errores cometía cada modelo, cuánto tiempo requería su ejecución y qué diferencias existían entre las distintas alternativas.

## Organización del trabajo

Dividí inicialmente el trabajo en seis notebooks para separar las distintas etapas, facilitar su ejecución y evitar repetir procesos de limpieza, entrenamiento y clasificación.

Posteriormente incorporé una séptima notebook para completar la evaluación del LLM sobre la totalidad del TEST.

| Notebook | Contenido |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Discovery y análisis exploratorio de los datos. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza, tratamiento de duplicados y preparación del dataset. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento, experimentación, optimización y evaluación sobre TRAIN y TEST. Análisis retrospectivo de los problemas de codificación. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Clasificación mediante polaridad y evaluación sobre TRAIN y TEST completos. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación inicial mediante GPT-OSS 20B utilizando Groq. |
| [05B - LLM Testeo Completo](notebooks/TP3_05B_LLM_Testeo_Completo.ipynb) | Evaluación del LLM mediante llama.cpp y dos GPU en Kaggle. Procesamiento del 100 % del TEST. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Comparación de métricas, aciertos, errores, tiempos de ejecución y recursos sobre los conjuntos completos. |

## 01 - Discovery y EDA

Para esta primera etapa trabajé inicialmente con una muestra balanceada de 100.000 tweets. Posteriormente amplié el análisis a la totalidad del dataset original de 1.600.000 tweets.

Antes de empezar con la limpieza, quería conocer las características del dataset y entender qué información podía resultar relevante para el análisis de sentimientos.

Durante esta etapa analicé:

- Estructura y distribución de los datos.
- Registros duplicados e identificadores repetidos.
- Textos iguales con etiquetas de sentimiento diferentes.
- Longitud de los tweets.
- Frecuencia de palabras por sentimiento.
- Presencia de menciones, URLs y negaciones.
- Posibles problemas de codificación de caracteres.

Para el análisis de los textos utilicé TweetTokenizer de NLTK.

### Principales hallazgos

No encontré grandes diferencias en la longitud de los tweets positivos y negativos, pero sí en algunas características de los textos.

Sobre el dataset completo obtuve los siguientes resultados:

| Característica | Positivos | Negativos |
|---|---:|---:|
| Presencia de menciones | 54,71 % | 37,61 % |
| Presencia de negaciones | 13,67 % | 29,80 % |

También encontré diferencias en la presencia de URLs y en la frecuencia de determinadas palabras.

Palabras como "love" y "good" predominaban en los tweets positivos, mientras que "not" y "no" tenían mayor presencia en los negativos.

Estos resultados me llevaron a prestar especial atención a las negaciones durante el preprocesamiento y a revisar qué información convenía eliminar o conservar.

## 02 - Preprocesamiento

Una de las primeras dificultades que encontré fue que tweets que originalmente eran diferentes quedaban iguales después de la limpieza. Otros quedaban vacíos o solamente con signos.

Esto me llevó a revisar si estaba eliminando demasiada información y qué impacto podía tener la limpieza sobre el análisis de sentimientos.

### Decisiones de preprocesamiento

- Eliminar textos duplicados y vacíos.
- Eliminar textos idénticos con etiquetas de sentimiento diferentes.
- Normalizar los textos y pasarlos a minúsculas.
- Eliminar URLs y menciones.
- Eliminar el símbolo # de los hashtags, conservando la palabra.
- Conservar las negaciones.
- Evitar la eliminación generalizada de stopwords.
- Conservar inicialmente los textos con posibles problemas de codificación.

Si bien las menciones y URLs presentaban diferencias entre los sentimientos, decidí eliminarlas del texto. Quedó como posible mejora evaluar su incorporación como características adicionales.

### Duplicados y sentimientos contradictorios

Después de la limpieza encontré nuevos duplicados y textos idénticos con sentimientos diferentes.

Algunos ejemplos fueron:

- "hug"
- "agreed"
- "at home"
- "aww"

En estos casos no tenía información suficiente para determinar cuál era el sentimiento correcto sin recurrir al contexto original.

También me preocupaba que un mismo texto limpio pudiera aparecer tanto en TRAIN como en TEST, generando problemas de data leakage.

Finalmente, decidí eliminar los duplicados y los textos con etiquetas contradictorias antes de realizar la división del dataset.

### Problemas de codificación

Decidí no eliminar automáticamente los tweets con posibles problemas de codificación porque estos no necesariamente impedían interpretar el sentimiento.

Encontré ejemplos que contenían expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento podía interpretarse a pesar de los problemas presentes en otras partes del texto.

Esta fue una de las decisiones que retomé después del modelado para evaluar su impacto sobre los resultados.

### Dataset resultante

| Dataset | Cantidad de tweets | Porcentaje |
|---|---:|---:|
| Original | 1.600.000 | 100 % |
| Eliminados | 62.860 | 3,93 % |
| Preprocesado | 1.537.140 | 96,07 % |

Ejecuté nuevamente el preprocesamiento sobre la totalidad del dataset y verifiqué que el dataset generado coincidiera exactamente con el utilizado posteriormente en Modelado.

## 03 - Modelado supervisado

Para esta etapa trabajé con Naive Bayes y Regresión Logística, utilizando Bag of Words y TF-IDF como técnicas de representación de los textos.

### División del dataset

Para el modelado definitivo utilicé la totalidad del dataset preprocesado.

| Partición | Cantidad de tweets |
|---|---:|
| Dataset preprocesado | 1.537.140 |
| TRAIN (70 %) | 1.075.998 |
| TEST (30 %) | 461.142 |

Mantuve la división original entre TRAIN y TEST.

Durante la optimización utilicé una división interna del TRAIN para validar las distintas configuraciones.

| División interna de TRAIN | Cantidad de tweets |
|---|---:|
| Entrenamiento | 860.798 |
| Validación | 215.200 |
| Total TRAIN | 1.075.998 |

Una vez seleccionadas las configuraciones finales, volví a entrenar ambos modelos utilizando la totalidad del TRAIN.

Tengo que aclarar que durante las primeras etapas de experimentación también consulté resultados sobre TEST. Por este motivo, no puedo considerar al TEST como un conjunto completamente independiente de todas las decisiones tomadas durante el desarrollo.

### Experimentación y optimización

Durante el modelado fui modificando las configuraciones iniciales para evaluar el impacto de:

- El tamaño del vocabulario.
- La incorporación de bigramas.
- Las técnicas de vectorización.
- Los hiperparámetros de cada modelo.

### Configuraciones finales

| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |
|---|---|---:|---|---|
| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |
| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |

La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos en más de 10 puntos porcentuales respecto de las configuraciones iniciales.

### Evaluación final sobre TRAIN y TEST

| Modelo | Accuracy TRAIN | Accuracy TEST | F1 Macro TRAIN | F1 Macro TEST |
|---|---:|---:|---:|---:|
| TF-IDF + Regresión Logística | 82,23 % | 81,16 % | 82,23 % | 81,16 % |
| Bag of Words + Naive Bayes | 81,02 % | 79,57 % | 81,02 % | 79,57 % |

La diferencia de Accuracy entre TRAIN y TEST fue de aproximadamente 1,07 puntos porcentuales para Regresión Logística y 1,45 para Naive Bayes.

Además de las métricas, analicé los tiempos de vectorización, entrenamiento e inferencia.

Uno de los resultados que me llamó la atención fue que más del 95 % del tiempo de vectorización y entrenamiento final correspondió a la vectorización.

Guardé las predicciones de ambos modelos sobre TRAIN y TEST para utilizarlas posteriormente en la comparación final.

## 04 - TextBlob

Como alternativa a los modelos supervisados, utilicé TextBlob para clasificar los tweets a partir de su polaridad, sin necesidad de realizar un entrenamiento sobre el dataset.

Para poder comparar los resultados, utilicé los mismos conjuntos de TRAIN y TEST empleados en el modelado supervisado.

| Conjunto | Cantidad de tweets | Accuracy | F1 Macro |
|---|---:|---:|---:|
| TRAIN | 1.075.998 | 62,36 % | 62,22 % |
| TEST | 461.142 | 62,31 % | 62,18 % |

Una de las dificultades que encontré fue la clasificación de los tweets con polaridad igual a cero.

Dado que el problema planteado es una clasificación binaria, estos casos requieren una decisión adicional para asignarles uno de los dos sentimientos.

Decidí asignar el sentimiento positivo a los tweets con polaridad mayor a cero y el negativo a los restantes.

Los resultados fueron inferiores a los obtenidos con los modelos supervisados, aunque prácticamente no encontré diferencias de rendimiento entre TRAIN y TEST.

## 05 - LLM

Para la clasificación mediante un LLM utilicé GPT-OSS 20B a través de la API de Groq.

Debido a los tiempos de ejecución y las limitaciones de acceso a la API, inicialmente trabajé con una muestra estratificada de 1.000 tweets del TEST.

La idea fue utilizar exactamente los mismos tweets para comparar las predicciones de los cuatro modelos.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| GPT-OSS 20B | 78,70 % | 78,70 % |

El resultado obtenido fue cercano al de Regresión Logística sobre la misma muestra, aunque con mayores tiempos de ejecución y recursos necesarios para realizar las predicciones.

### 05B - Evaluación del LLM sobre el TEST completo

Luego de perder parte del trabajo realizado anteriormente, retomé el procesamiento del LLM en Kaggle con el objetivo de ampliar la evaluación a la totalidad del TEST.

Utilicé GPT-OSS 20B mediante llama.cpp, con una versión cuantizada del modelo y dos GPU Tesla T4.

Durante esta etapa experimenté con diferentes configuraciones de inferencia para reducir los tiempos de ejecución y aprovechar los recursos disponibles.

Implementé un procesamiento por bloques, con guardados intermedios y respaldos, que me permitió recuperar los resultados ante interrupciones y reinicios del entorno.

Mantuve el mismo modelo y prompt, pero debido al cambio en el motor de inferencia y la utilización de una versión cuantizada decidí realizar nuevamente las predicciones, sin combinar los resultados de Groq con los de Kaggle.

En la primera entrega había logrado procesar 351.645 tweets, correspondientes al 76,26 % del TEST.

Una vez renovada la cuota de GPU de Kaggle, retomé el procesamiento y logré completar la totalidad del conjunto.

| Indicador | Resultado |
|---|---:|
| Total de tweets del TEST | 461.142 |
| Tweets procesados | 461.142 |
| Clasificaciones válidas | 461.127 |
| Respuestas inválidas | 15 |
| Tweets pendientes de procesamiento | 0 |
| Porcentaje procesado | 100 % |
| Porcentaje de clasificaciones válidas | 99,9967 % |
| Tokens registrados | 97.288.464 |

Durante la finalización del procesamiento encontré tweets para los cuales el LLM no devolvía una clasificación válida.

Decidí conservar estos casos como respuestas inválidas en lugar de asignarles arbitrariamente un sentimiento.

Para la comparación definitiva consideré estos 15 casos como no acertados.

La evaluación del LLM sobre TRAIN completo quedó pendiente debido al tiempo de procesamiento requerido y a las limitaciones de los recursos disponibles antes de la entrega.

## 06 - Comparación de modelos

### Evaluación definitiva sobre TRAIN y TEST

| Modelo | Accuracy TRAIN | Accuracy TEST | F1 Macro TRAIN | F1 Macro TEST |
|---|---:|---:|---:|---:|
| TF-IDF + Regresión Logística | 82,23 % | 81,16 % | 82,23 % | 81,16 % |
| Bag of Words + Naive Bayes | 81,02 % | 79,57 % | 81,02 % | 79,57 % |
| GPT-OSS 20B | Pendiente | 78,33 % | Pendiente | 78,28 % |
| TextBlob | 62,36 % | 62,31 % | 62,22 % | 62,18 % |

Regresión Logística obtuvo los mejores resultados tanto en TRAIN como en TEST.

Naive Bayes también obtuvo buenos resultados y logró superar al LLM en la evaluación sobre TEST completo.

TextBlob presentó las métricas más bajas, aunque prácticamente no encontré diferencias entre sus resultados de TRAIN y TEST.

Además de Accuracy y F1 Macro, en la notebook de comparación final analicé Precision Macro, Recall Macro y las matrices de confusión de los modelos.

Al analizar las matrices de confusión sobre TEST, observé que Naive Bayes obtuvo el mejor resultado al identificar sentimientos negativos, mientras que el LLM se destacó en los positivos.

### Comparación inicial de los cuatro modelos sobre 1.000 tweets

Conservo esta comparación como parte del trabajo inicial realizado mediante Groq.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

La diferencia entre Regresión Logística y el LLM fue de solamente 0,90 puntos porcentuales de Accuracy sobre la muestra común.

Al revisar algunos de los 52 tweets en los que fallaron los cuatro modelos, encontré casos de:

- Sentimientos mixtos.
- Sarcasmo.
- Ambigüedad.
- Posibles inconsistencias en las etiquetas originales.

Esto me permitió observar que modelos con métricas similares no necesariamente clasifican correctamente los mismos textos.

Mantengo esta comparación separada de la evaluación definitiva porque las predicciones del LLM fueron obtenidas bajo diferentes condiciones de ejecución.

### Aciertos y errores entre los modelos

Además de comparar las métricas de clasificación, me interesaba entender si los modelos se equivocaban en los mismos tweets.

Sobre TEST completo obtuve los siguientes resultados:

| Comparación | Cantidad de tweets |
|---|---:|
| Aciertos del LLM en errores de Regresión Logística | 44.389 |
| Aciertos de Regresión Logística en casos no acertados por el LLM | 57.428 |
| Casos no acertados por los cuatro modelos | 23.218 |
| Aciertos compartidos por los cuatro modelos | 210.773 |
| Tweets donde al menos un modelo acierta | 437.924 |

Uno de los resultados que más me llamó la atención fue que el LLM logró acertar en el 51,09 % de los errores de Regresión Logística.

También analicé los tweets que solamente uno de los cuatro modelos logró clasificar correctamente.

| Modelo | Aciertos exclusivos |
|---|---:|
| GPT-OSS 20B | 17.133 |
| TextBlob | 12.020 |
| Regresión Logística | 5.111 |
| Naive Bayes | 3.727 |

A pesar de ocupar el tercer lugar en las métricas generales, el LLM fue el modelo con mayor cantidad de aciertos exclusivos.

También me llamó la atención el aporte de TextBlob, que logró clasificar correctamente 12.020 tweets en los que los otros tres modelos no acertaron.

Si considero los cuatro modelos, al menos uno logra acertar en el 94,97 % de los tweets de TEST.

Si considero solamente Regresión Logística y el LLM, este porcentaje es del 90,79 %.

Estos porcentajes representan valores máximos teóricos y no el rendimiento de un modelo combinado que haya implementado durante el trabajo.

### Recursos utilizados por el LLM

| Indicador | Resultado |
|---|---:|
| Tokens totales registrados | 97.288.464 |
| Tokens de entrada promedio por tweet | 173,59 |
| Tokens de salida promedio por tweet | 37,38 |
| Tokens totales promedio por tweet | 210,97 |
| Tiempo promedio de procesamiento por tweet | 11,14 segundos |
| Tweets con un intento registrado | 460.889 |
| Tweets con dos intentos registrados | 253 |
| Total de solicitudes registradas | 461.395 |

El procesamiento en paralelo con dos GPU permitió reducir los tiempos totales de ejecución.

La suma de los tiempos individuales de respuesta no equivale al tiempo real de procesamiento debido a la ejecución en paralelo.

También tengo que considerar que el consumo registrado no incluye las solicitudes descartadas durante las ejecuciones anteriores ni las pruebas realizadas durante el desarrollo.

Los tiempos de procesamiento de los cuatro modelos fueron obtenidos bajo diferentes condiciones de ejecución, por lo que no representan una comparación directa bajo las mismas condiciones de hardware.

## Análisis retrospectivo de los problemas de codificación

Después del modelado retomé una de las decisiones que había tomado durante el preprocesamiento: conservar los tweets con posibles problemas de codificación.

Quería entender si había sido una buena decisión, qué cantidad de textos estaban afectados y si reparar los caracteres podía mejorar las predicciones.

### Detección e impacto

Profundicé el análisis sobre la totalidad del dataset preprocesado.

- Identifiqué 9.739 tweets con posibles problemas de codificación, que representaban el 0,63 % del dataset preprocesado.
- De estos registros, 2.945 pertenecían al TEST.
- Los tres modelos evaluados presentaron un menor rendimiento sobre los textos afectados.
- Naive Bayes y Regresión Logística presentaron una disminución superior a 10 puntos porcentuales en el reconocimiento de sentimientos negativos.

También encontré textos en otros idiomas y casos en los que parte de la información original parecía haberse perdido.

### Reparación de los textos

Para intentar recuperar los caracteres utilicé la biblioteca `ftfy`.

| Resultado | Tweets | Porcentaje |
|---|---:|---:|
| Textos modificados | 9.717 | 99,77 % |
| Textos sin modificaciones | 22 | 0,23 % |
| Sin indicios residuales | 9.388 | 96,40 % |
| Con indicios residuales | 351 | 3,60 % |

La reparación permitió recuperar caracteres, nombres propios, símbolos y expresiones que podían aportar información sobre el sentimiento.

De todas formas, la ausencia de indicios residuales no garantiza que se haya recuperado completamente el texto original.

### Evaluación del impacto sobre los modelos

Para evaluar si la reparación mejoraba las predicciones, volví a clasificar los mismos 2.945 tweets afectados del TEST.

Mantuve los modelos, los vectorizadores y el procedimiento de limpieza originales, modificando únicamente los textos mediante la reparación.

| Modelo | Accuracy original | Accuracy reparado | Diferencia |
|---|---:|---:|---:|
| Naive Bayes | 75,21 % | 74,57 % | -0,65 pp |
| Regresión Logística | 76,37 % | 76,30 % | -0,07 pp |
| TextBlob | 59,22 % | 59,69 % | +0,48 pp |

Además de comparar las métricas, analicé individualmente las predicciones para entender cuántos errores se corregían y cuántos errores nuevos aparecían.

| Modelo | Errores corregidos | Nuevos errores | Balance |
|---|---:|---:|---:|
| Naive Bayes | 58 | 77 | -19 |
| Regresión Logística | 58 | 60 | -2 |
| TextBlob | 54 | 40 | +14 |

### Interpretación de los resultados

Inicialmente esperaba que recuperar información de los textos pudiera mejorar las predicciones. Sin embargo, los resultados mostraron que esto no necesariamente ocurre cuando se trabaja con modelos previamente entrenados.

Una posible explicación es que los modelos supervisados hayan aprendido asociaciones con palabras o caracteres que presentaban problemas de codificación durante el entrenamiento.

TextBlob, en cambio, no fue entrenado sobre este dataset.

Finalmente, decidí conservar el dataset y los resultados originales. Queda pendiente evaluar qué sucedería si la reparación se realizara desde el inicio y se volvieran a entrenar los modelos.

## Ejecución y organización de los archivos

Desarrollé el trabajo utilizando Python, Google Colab y Kaggle.

Guardé los datasets procesados, modelos, vectorizadores y resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir procesos que requieren mucho tiempo de ejecución.

Utilicé GitHub para compartir el código y los resultados, Google Drive para almacenar los archivos de mayor tamaño y Kaggle para realizar el procesamiento del LLM mediante GPU.

Los resultados se encuentran disponibles en la carpeta [datos/resultados](datos/resultados/).

### Predicciones y métricas definitivas

| Archivo | Contenido |
|---|---|
| `predicciones_train_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TRAIN. |
| `predicciones_test_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TEST. |
| `predicciones_train_textblob.parquet` | Predicciones de TextBlob sobre TRAIN. |
| `predicciones_test_textblob.parquet` | Predicciones de TextBlob sobre TEST. |
| `predicciones_test_llm.parquet` | Resultados del LLM sobre TEST completo. |
| `metricas_tres_modelos_train_test.csv` | Métricas de Naive Bayes, Regresión Logística y TextBlob. |
| `metricas_textblob_train_test.csv` | Métricas de TextBlob sobre ambos conjuntos. |
| `metricas_llm_test.csv` | Métricas del LLM sobre TEST. |
| `consumo_llm_test.csv` | Consumo de recursos del LLM. |
| `resultados_llm_invalidos.parquet` | Respuestas inválidas del LLM. |

### Resultados de la comparación definitiva

| Archivo | Contenido |
|---|---|
| `metricas_comparacion_definitiva.csv` | Métricas de clasificación sobre TRAIN y TEST. |
| `brechas_train_test.csv` | Diferencias de rendimiento entre TRAIN y TEST. |
| `coincidencias_tres_modelos_train_test.csv` | Coincidencias de los tres modelos evaluados sobre ambos conjuntos. |
| `aciertos_errores_exclusivos_final.csv` | Aciertos y errores exclusivos de cada modelo. |
| `coincidencias_lr_llm_final.csv` | Comparación de aciertos y errores entre Regresión Logística y el LLM. |
| `consumo_llm_final.csv` | Estadísticas de consumo del LLM. |
| `intentos_llm_final.csv` | Cantidad de intentos registrados. |

También conservé los archivos generados durante las etapas anteriores del trabajo, incluyendo los resultados de la muestra inicial y de la evaluación parcial del LLM.

### Ejecución de la notebook de comparación final

Verifiqué que la notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de acceder a Google Drive, volver a entrenar los modelos ni realizar nuevas consultas al LLM.

Para ejecutarla:

1. Abrir la notebook 06 en Google Colab.
2. Utilizar un entorno de ejecución con CPU.
3. Mantener la variable `USAR_GITHUB = True`.
4. Ejecutar todas las celdas.

La notebook recupera los archivos necesarios, verifica las predicciones, calcula las métricas, genera los gráficos y guarda los resultados de la comparación.

La notebook 05B conserva las ejecuciones realizadas en Kaggle durante las distintas sesiones de procesamiento del LLM.

## Conclusiones

Regresión Logística fue la alternativa que mejores resultados obtuvo en las evaluaciones realizadas.

Me llamó la atención que los modelos supervisados, con una representación relativamente sencilla de los textos, obtuvieran mejores resultados generales que el LLM sobre TEST completo.

Sin embargo, el LLM logró acertar en más de la mitad de los errores de Regresión Logística y fue el modelo con mayor cantidad de aciertos exclusivos. Esto me lleva a considerar la posibilidad de combinar ambos modelos.

TextBlob, a pesar de obtener las métricas más bajas, también logró acertar en una cantidad importante de tweets en los que los demás modelos se equivocaron.

También pude observar la importancia de las decisiones tomadas durante Discovery y Preprocesamiento. El análisis retrospectivo de los problemas de codificación fue un ejemplo de cómo mejorar la representación de los textos no necesariamente mejora las predicciones.

Otro de los desafíos fue realizar la evaluación del LLM sobre una cantidad tan grande de datos. Logré completar el procesamiento de TEST utilizando los recursos gratuitos disponibles en Kaggle, con un consumo registrado superior a los 97 millones de tokens.

Si tuviera que elegir uno de los cuatro modelos para implementar una solución a este problema, elegiría Regresión Logística por la combinación de rendimiento, tiempo de procesamiento y recursos necesarios.

## Limitaciones y posibles mejoras

A medida que fui avanzando en el trabajo surgieron nuevos puntos que me gustaría seguir analizando:

- Completar la evaluación del LLM sobre TRAIN.
- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.
- Reparar los textos antes de la limpieza y volver a entrenar los modelos para evaluar su impacto.
- Analizar la presencia de tweets en otros idiomas.
- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.
- Explorar otras formas de representar los textos mediante embeddings.
- Investigar diferentes formas de combinar los modelos.
- Realizar pruebas estadísticas para evaluar las diferencias observadas entre los modelos.
- Comparar los tiempos de procesamiento bajo condiciones similares.
- Revisar manualmente tweets con posibles inconsistencias o ambigüedades en sus etiquetas.

También tengo que considerar que durante las primeras etapas del desarrollo consulté resultados sobre TEST. Si bien posteriormente utilicé una división interna de TRAIN para la optimización, esta es una limitación metodológica del trabajo.

## Estado del trabajo al momento de la entrega

Completé el entrenamiento de los modelos supervisados utilizando la totalidad del TRAIN y la evaluación de Naive Bayes, Regresión Logística y TextBlob sobre TRAIN y TEST completos.

En el caso del LLM, logré procesar los 461.142 tweets de TEST, obteniendo 461.127 clasificaciones válidas y 15 respuestas inválidas.

| Modelo | TRAIN | TEST |
|---|---|---|
| Naive Bayes | Completo | Completo |
| Regresión Logística | Completo | Completo |
| TextBlob | Completo | Completo |
| GPT-OSS 20B | Pendiente | Completo |

Actualicé las notebooks, las métricas, las predicciones y los resultados de la comparación final.

Los resultados definitivos quedaron guardados y verificados.

La evaluación del LLM sobre TRAIN completo quedó pendiente debido al tiempo de procesamiento requerido y a las limitaciones de los recursos disponibles antes de la entrega.# TP3 - Análisis de sentimientos

## Objetivo

Empecé con Discovery y EDA sin haber elegido todavía una de las opciones de desarrollo del TP. A medida que fui analizando los tweets positivos y negativos, las palabras más frecuentes y las características de los textos, fui orientando el trabajo hacia el análisis de sentimientos.

Trabajé con un dataset original de 1.600.000 tweets y cuatro alternativas de clasificación:

- Bag of Words + Naive Bayes.
- TF-IDF + Regresión Logística.
- TextBlob.
- LLM GPT-OSS 20B.

Además de comparar las métricas de clasificación, me interesaba entender qué tipo de errores cometía cada modelo, cuánto tiempo requería su ejecución y qué diferencias existían entre las distintas alternativas.

## Organización del trabajo

Dividí inicialmente el trabajo en seis notebooks para separar las distintas etapas, facilitar su ejecución y evitar repetir procesos de limpieza, entrenamiento y clasificación.

Posteriormente incorporé una séptima notebook para completar la evaluación del LLM sobre la totalidad del TEST.

| Notebook | Contenido |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Discovery y análisis exploratorio de los datos. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza, tratamiento de duplicados y preparación del dataset. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento, experimentación, optimización y evaluación sobre TRAIN y TEST. Análisis retrospectivo de los problemas de codificación. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Clasificación mediante polaridad y evaluación sobre TRAIN y TEST completos. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación inicial mediante GPT-OSS 20B utilizando Groq. |
| [05B - LLM Testeo Completo](notebooks/TP3_05B_LLM_Testeo_Completo.ipynb) | Evaluación del LLM mediante llama.cpp y dos GPU en Kaggle. Procesamiento del 100 % del TEST. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Comparación de métricas, aciertos, errores, tiempos de ejecución y recursos sobre los conjuntos completos. |

## 01 - Discovery y EDA

Para esta primera etapa trabajé inicialmente con una muestra balanceada de 100.000 tweets. Posteriormente amplié el análisis a la totalidad del dataset original de 1.600.000 tweets.

Antes de empezar con la limpieza, quería conocer las características del dataset y entender qué información podía resultar relevante para el análisis de sentimientos.

Durante esta etapa analicé:

- Estructura y distribución de los datos.
- Registros duplicados e identificadores repetidos.
- Textos iguales con etiquetas de sentimiento diferentes.
- Longitud de los tweets.
- Frecuencia de palabras por sentimiento.
- Presencia de menciones, URLs y negaciones.
- Posibles problemas de codificación de caracteres.

Para el análisis de los textos utilicé TweetTokenizer de NLTK.

### Principales hallazgos

No encontré grandes diferencias en la longitud de los tweets positivos y negativos, pero sí en algunas características de los textos.

Sobre el dataset completo obtuve los siguientes resultados:

| Característica | Positivos | Negativos |
|---|---:|---:|
| Presencia de menciones | 54,71 % | 37,61 % |
| Presencia de negaciones | 13,67 % | 29,80 % |

También encontré diferencias en la presencia de URLs y en la frecuencia de determinadas palabras.

Palabras como "love" y "good" predominaban en los tweets positivos, mientras que "not" y "no" tenían mayor presencia en los negativos.

Estos resultados me llevaron a prestar especial atención a las negaciones durante el preprocesamiento y a revisar qué información convenía eliminar o conservar.

## 02 - Preprocesamiento

Una de las primeras dificultades que encontré fue que tweets que originalmente eran diferentes quedaban iguales después de la limpieza. Otros quedaban vacíos o solamente con signos.

Esto me llevó a revisar si estaba eliminando demasiada información y qué impacto podía tener la limpieza sobre el análisis de sentimientos.

### Decisiones de preprocesamiento

- Eliminar textos duplicados y vacíos.
- Eliminar textos idénticos con etiquetas de sentimiento diferentes.
- Normalizar los textos y pasarlos a minúsculas.
- Eliminar URLs y menciones.
- Eliminar el símbolo # de los hashtags, conservando la palabra.
- Conservar las negaciones.
- Evitar la eliminación generalizada de stopwords.
- Conservar inicialmente los textos con posibles problemas de codificación.

Si bien las menciones y URLs presentaban diferencias entre los sentimientos, decidí eliminarlas del texto. Quedó como posible mejora evaluar su incorporación como características adicionales.

### Duplicados y sentimientos contradictorios

Después de la limpieza encontré nuevos duplicados y textos idénticos con sentimientos diferentes.

Algunos ejemplos fueron:

- "hug"
- "agreed"
- "at home"
- "aww"

En estos casos no tenía información suficiente para determinar cuál era el sentimiento correcto sin recurrir al contexto original.

También me preocupaba que un mismo texto limpio pudiera aparecer tanto en TRAIN como en TEST, generando problemas de data leakage.

Finalmente, decidí eliminar los duplicados y los textos con etiquetas contradictorias antes de realizar la división del dataset.

### Problemas de codificación

Decidí no eliminar automáticamente los tweets con posibles problemas de codificación porque estos no necesariamente impedían interpretar el sentimiento.

Encontré ejemplos que contenían expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento podía interpretarse a pesar de los problemas presentes en otras partes del texto.

Esta fue una de las decisiones que retomé después del modelado para evaluar su impacto sobre los resultados.

### Dataset resultante

| Dataset | Cantidad de tweets | Porcentaje |
|---|---:|---:|
| Original | 1.600.000 | 100 % |
| Eliminados | 62.860 | 3,93 % |
| Preprocesado | 1.537.140 | 96,07 % |

Ejecuté nuevamente el preprocesamiento sobre la totalidad del dataset y verifiqué que el dataset generado coincidiera exactamente con el utilizado posteriormente en Modelado.

## 03 - Modelado supervisado

Para esta etapa trabajé con Naive Bayes y Regresión Logística, utilizando Bag of Words y TF-IDF como técnicas de representación de los textos.

### División del dataset

Para el modelado definitivo utilicé la totalidad del dataset preprocesado.

| Partición | Cantidad de tweets |
|---|---:|
| Dataset preprocesado | 1.537.140 |
| TRAIN (70 %) | 1.075.998 |
| TEST (30 %) | 461.142 |

Mantuve la división original entre TRAIN y TEST.

Durante la optimización utilicé una división interna del TRAIN para validar las distintas configuraciones.

| División interna de TRAIN | Cantidad de tweets |
|---|---:|
| Entrenamiento | 860.798 |
| Validación | 215.200 |
| Total TRAIN | 1.075.998 |

Una vez seleccionadas las configuraciones finales, volví a entrenar ambos modelos utilizando la totalidad del TRAIN.

Tengo que aclarar que durante las primeras etapas de experimentación también consulté resultados sobre TEST. Por este motivo, no puedo considerar al TEST como un conjunto completamente independiente de todas las decisiones tomadas durante el desarrollo.

### Experimentación y optimización

Durante el modelado fui modificando las configuraciones iniciales para evaluar el impacto de:

- El tamaño del vocabulario.
- La incorporación de bigramas.
- Las técnicas de vectorización.
- Los hiperparámetros de cada modelo.

### Configuraciones finales

| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |
|---|---|---:|---|---|
| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |
| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |

La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos en más de 10 puntos porcentuales respecto de las configuraciones iniciales.

### Evaluación final sobre TRAIN y TEST

| Modelo | Accuracy TRAIN | Accuracy TEST | F1 Macro TRAIN | F1 Macro TEST |
|---|---:|---:|---:|---:|
| TF-IDF + Regresión Logística | 82,23 % | 81,16 % | 82,23 % | 81,16 % |
| Bag of Words + Naive Bayes | 81,02 % | 79,57 % | 81,02 % | 79,57 % |

La diferencia de Accuracy entre TRAIN y TEST fue de aproximadamente 1,07 puntos porcentuales para Regresión Logística y 1,45 para Naive Bayes.

Además de las métricas, analicé los tiempos de vectorización, entrenamiento e inferencia.

Uno de los resultados que me llamó la atención fue que más del 95 % del tiempo de vectorización y entrenamiento final correspondió a la vectorización.

Guardé las predicciones de ambos modelos sobre TRAIN y TEST para utilizarlas posteriormente en la comparación final.

## 04 - TextBlob

Como alternativa a los modelos supervisados, utilicé TextBlob para clasificar los tweets a partir de su polaridad, sin necesidad de realizar un entrenamiento sobre el dataset.

Para poder comparar los resultados, utilicé los mismos conjuntos de TRAIN y TEST empleados en el modelado supervisado.

| Conjunto | Cantidad de tweets | Accuracy | F1 Macro |
|---|---:|---:|---:|
| TRAIN | 1.075.998 | 62,36 % | 62,22 % |
| TEST | 461.142 | 62,31 % | 62,18 % |

Una de las dificultades que encontré fue la clasificación de los tweets con polaridad igual a cero.

Dado que el problema planteado es una clasificación binaria, estos casos requieren una decisión adicional para asignarles uno de los dos sentimientos.

Decidí asignar el sentimiento positivo a los tweets con polaridad mayor a cero y el negativo a los restantes.

Los resultados fueron inferiores a los obtenidos con los modelos supervisados, aunque prácticamente no encontré diferencias de rendimiento entre TRAIN y TEST.

## 05 - LLM

Para la clasificación mediante un LLM utilicé GPT-OSS 20B a través de la API de Groq.

Debido a los tiempos de ejecución y las limitaciones de acceso a la API, inicialmente trabajé con una muestra estratificada de 1.000 tweets del TEST.

La idea fue utilizar exactamente los mismos tweets para comparar las predicciones de los cuatro modelos.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| GPT-OSS 20B | 78,70 % | 78,70 % |

El resultado obtenido fue cercano al de Regresión Logística sobre la misma muestra, aunque con mayores tiempos de ejecución y recursos necesarios para realizar las predicciones.

### 05B - Evaluación del LLM sobre el TEST completo

Luego de perder parte del trabajo realizado anteriormente, retomé el procesamiento del LLM en Kaggle con el objetivo de ampliar la evaluación a la totalidad del TEST.

Utilicé GPT-OSS 20B mediante llama.cpp, con una versión cuantizada del modelo y dos GPU Tesla T4.

Durante esta etapa experimenté con diferentes configuraciones de inferencia para reducir los tiempos de ejecución y aprovechar los recursos disponibles.

Implementé un procesamiento por bloques, con guardados intermedios y respaldos, que me permitió recuperar los resultados ante interrupciones y reinicios del entorno.

Mantuve el mismo modelo y prompt, pero debido al cambio en el motor de inferencia y la utilización de una versión cuantizada decidí realizar nuevamente las predicciones, sin combinar los resultados de Groq con los de Kaggle.

En la primera entrega había logrado procesar 351.645 tweets, correspondientes al 76,26 % del TEST.

Una vez renovada la cuota de GPU de Kaggle, retomé el procesamiento y logré completar la totalidad del conjunto.

| Indicador | Resultado |
|---|---:|
| Total de tweets del TEST | 461.142 |
| Tweets procesados | 461.142 |
| Clasificaciones válidas | 461.127 |
| Respuestas inválidas | 15 |
| Tweets pendientes de procesamiento | 0 |
| Porcentaje procesado | 100 % |
| Porcentaje de clasificaciones válidas | 99,9967 % |
| Tokens registrados | 97.288.464 |

Durante la finalización del procesamiento encontré tweets para los cuales el LLM no devolvía una clasificación válida.

Decidí conservar estos casos como respuestas inválidas en lugar de asignarles arbitrariamente un sentimiento.

Para la comparación definitiva consideré estos 15 casos como no acertados.

La evaluación del LLM sobre TRAIN completo quedó pendiente debido al tiempo de procesamiento requerido y a las limitaciones de los recursos disponibles antes de la entrega.

## 06 - Comparación de modelos

### Evaluación definitiva sobre TRAIN y TEST

| Modelo | Accuracy TRAIN | Accuracy TEST | F1 Macro TRAIN | F1 Macro TEST |
|---|---:|---:|---:|---:|
| TF-IDF + Regresión Logística | 82,23 % | 81,16 % | 82,23 % | 81,16 % |
| Bag of Words + Naive Bayes | 81,02 % | 79,57 % | 81,02 % | 79,57 % |
| GPT-OSS 20B | Pendiente | 78,33 % | Pendiente | 78,28 % |
| TextBlob | 62,36 % | 62,31 % | 62,22 % | 62,18 % |

Regresión Logística obtuvo los mejores resultados tanto en TRAIN como en TEST.

Naive Bayes también obtuvo buenos resultados y logró superar al LLM en la evaluación sobre TEST completo.

TextBlob presentó las métricas más bajas, aunque prácticamente no encontré diferencias entre sus resultados de TRAIN y TEST.

Además de Accuracy y F1 Macro, en la notebook de comparación final analicé Precision Macro, Recall Macro y las matrices de confusión de los modelos.

Al analizar las matrices de confusión sobre TEST, observé que Naive Bayes obtuvo el mejor resultado al identificar sentimientos negativos, mientras que el LLM se destacó en los positivos.

### Comparación inicial de los cuatro modelos sobre 1.000 tweets

Conservo esta comparación como parte del trabajo inicial realizado mediante Groq.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

La diferencia entre Regresión Logística y el LLM fue de solamente 0,90 puntos porcentuales de Accuracy sobre la muestra común.

Al revisar algunos de los 52 tweets en los que fallaron los cuatro modelos, encontré casos de:

- Sentimientos mixtos.
- Sarcasmo.
- Ambigüedad.
- Posibles inconsistencias en las etiquetas originales.

Esto me permitió observar que modelos con métricas similares no necesariamente clasifican correctamente los mismos textos.

Mantengo esta comparación separada de la evaluación definitiva porque las predicciones del LLM fueron obtenidas bajo diferentes condiciones de ejecución.

### Aciertos y errores entre los modelos

Además de comparar las métricas de clasificación, me interesaba entender si los modelos se equivocaban en los mismos tweets.

Sobre TEST completo obtuve los siguientes resultados:

| Comparación | Cantidad de tweets |
|---|---:|
| Aciertos del LLM en errores de Regresión Logística | 44.389 |
| Aciertos de Regresión Logística en casos no acertados por el LLM | 57.428 |
| Casos no acertados por los cuatro modelos | 23.218 |
| Aciertos compartidos por los cuatro modelos | 210.773 |
| Tweets donde al menos un modelo acierta | 437.924 |

Uno de los resultados que más me llamó la atención fue que el LLM logró acertar en el 51,09 % de los errores de Regresión Logística.

También analicé los tweets que solamente uno de los cuatro modelos logró clasificar correctamente.

| Modelo | Aciertos exclusivos |
|---|---:|
| GPT-OSS 20B | 17.133 |
| TextBlob | 12.020 |
| Regresión Logística | 5.111 |
| Naive Bayes | 3.727 |

A pesar de ocupar el tercer lugar en las métricas generales, el LLM fue el modelo con mayor cantidad de aciertos exclusivos.

También me llamó la atención el aporte de TextBlob, que logró clasificar correctamente 12.020 tweets en los que los otros tres modelos no acertaron.

Si considero los cuatro modelos, al menos uno logra acertar en el 94,97 % de los tweets de TEST.

Si considero solamente Regresión Logística y el LLM, este porcentaje es del 90,79 %.

Estos porcentajes representan valores máximos teóricos y no el rendimiento de un modelo combinado que haya implementado durante el trabajo.

### Recursos utilizados por el LLM

| Indicador | Resultado |
|---|---:|
| Tokens totales registrados | 97.288.464 |
| Tokens de entrada promedio por tweet | 173,59 |
| Tokens de salida promedio por tweet | 37,38 |
| Tokens totales promedio por tweet | 210,97 |
| Tiempo promedio de procesamiento por tweet | 11,14 segundos |
| Tweets con un intento registrado | 460.889 |
| Tweets con dos intentos registrados | 253 |
| Total de solicitudes registradas | 461.395 |

El procesamiento en paralelo con dos GPU permitió reducir los tiempos totales de ejecución.

La suma de los tiempos individuales de respuesta no equivale al tiempo real de procesamiento debido a la ejecución en paralelo.

También tengo que considerar que el consumo registrado no incluye las solicitudes descartadas durante las ejecuciones anteriores ni las pruebas realizadas durante el desarrollo.

Los tiempos de procesamiento de los cuatro modelos fueron obtenidos bajo diferentes condiciones de ejecución, por lo que no representan una comparación directa bajo las mismas condiciones de hardware.

## Análisis retrospectivo de los problemas de codificación

Después del modelado retomé una de las decisiones que había tomado durante el preprocesamiento: conservar los tweets con posibles problemas de codificación.

Quería entender si había sido una buena decisión, qué cantidad de textos estaban afectados y si reparar los caracteres podía mejorar las predicciones.

### Detección e impacto

Profundicé el análisis sobre la totalidad del dataset preprocesado.

- Identifiqué 9.739 tweets con posibles problemas de codificación, que representaban el 0,63 % del dataset preprocesado.
- De estos registros, 2.945 pertenecían al TEST.
- Los tres modelos evaluados presentaron un menor rendimiento sobre los textos afectados.
- Naive Bayes y Regresión Logística presentaron una disminución superior a 10 puntos porcentuales en el reconocimiento de sentimientos negativos.

También encontré textos en otros idiomas y casos en los que parte de la información original parecía haberse perdido.

### Reparación de los textos

Para intentar recuperar los caracteres utilicé la biblioteca `ftfy`.

| Resultado | Tweets | Porcentaje |
|---|---:|---:|
| Textos modificados | 9.717 | 99,77 % |
| Textos sin modificaciones | 22 | 0,23 % |
| Sin indicios residuales | 9.388 | 96,40 % |
| Con indicios residuales | 351 | 3,60 % |

La reparación permitió recuperar caracteres, nombres propios, símbolos y expresiones que podían aportar información sobre el sentimiento.

De todas formas, la ausencia de indicios residuales no garantiza que se haya recuperado completamente el texto original.

### Evaluación del impacto sobre los modelos

Para evaluar si la reparación mejoraba las predicciones, volví a clasificar los mismos 2.945 tweets afectados del TEST.

Mantuve los modelos, los vectorizadores y el procedimiento de limpieza originales, modificando únicamente los textos mediante la reparación.

| Modelo | Accuracy original | Accuracy reparado | Diferencia |
|---|---:|---:|---:|
| Naive Bayes | 75,21 % | 74,57 % | -0,65 pp |
| Regresión Logística | 76,37 % | 76,30 % | -0,07 pp |
| TextBlob | 59,22 % | 59,69 % | +0,48 pp |

Además de comparar las métricas, analicé individualmente las predicciones para entender cuántos errores se corregían y cuántos errores nuevos aparecían.

| Modelo | Errores corregidos | Nuevos errores | Balance |
|---|---:|---:|---:|
| Naive Bayes | 58 | 77 | -19 |
| Regresión Logística | 58 | 60 | -2 |
| TextBlob | 54 | 40 | +14 |

### Interpretación de los resultados

Inicialmente esperaba que recuperar información de los textos pudiera mejorar las predicciones. Sin embargo, los resultados mostraron que esto no necesariamente ocurre cuando se trabaja con modelos previamente entrenados.

Una posible explicación es que los modelos supervisados hayan aprendido asociaciones con palabras o caracteres que presentaban problemas de codificación durante el entrenamiento.

TextBlob, en cambio, no fue entrenado sobre este dataset.

Finalmente, decidí conservar el dataset y los resultados originales. Queda pendiente evaluar qué sucedería si la reparación se realizara desde el inicio y se volvieran a entrenar los modelos.

## Ejecución y organización de los archivos

Desarrollé el trabajo utilizando Python, Google Colab y Kaggle.

Guardé los datasets procesados, modelos, vectorizadores y resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir procesos que requieren mucho tiempo de ejecución.

Utilicé GitHub para compartir el código y los resultados, Google Drive para almacenar los archivos de mayor tamaño y Kaggle para realizar el procesamiento del LLM mediante GPU.

Los resultados se encuentran disponibles en la carpeta [datos/resultados](datos/resultados/).

### Predicciones y métricas definitivas

| Archivo | Contenido |
|---|---|
| `predicciones_train_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TRAIN. |
| `predicciones_test_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TEST. |
| `predicciones_train_textblob.parquet` | Predicciones de TextBlob sobre TRAIN. |
| `predicciones_test_textblob.parquet` | Predicciones de TextBlob sobre TEST. |
| `predicciones_test_llm.parquet` | Resultados del LLM sobre TEST completo. |
| `metricas_tres_modelos_train_test.csv` | Métricas de Naive Bayes, Regresión Logística y TextBlob. |
| `metricas_textblob_train_test.csv` | Métricas de TextBlob sobre ambos conjuntos. |
| `metricas_llm_test.csv` | Métricas del LLM sobre TEST. |
| `consumo_llm_test.csv` | Consumo de recursos del LLM. |
| `resultados_llm_invalidos.parquet` | Respuestas inválidas del LLM. |

### Resultados de la comparación definitiva

| Archivo | Contenido |
|---|---|
| `metricas_comparacion_definitiva.csv` | Métricas de clasificación sobre TRAIN y TEST. |
| `brechas_train_test.csv` | Diferencias de rendimiento entre TRAIN y TEST. |
| `coincidencias_tres_modelos_train_test.csv` | Coincidencias de los tres modelos evaluados sobre ambos conjuntos. |
| `aciertos_errores_exclusivos_final.csv` | Aciertos y errores exclusivos de cada modelo. |
| `coincidencias_lr_llm_final.csv` | Comparación de aciertos y errores entre Regresión Logística y el LLM. |
| `consumo_llm_final.csv` | Estadísticas de consumo del LLM. |
| `intentos_llm_final.csv` | Cantidad de intentos registrados. |

También conservé los archivos generados durante las etapas anteriores del trabajo, incluyendo los resultados de la muestra inicial y de la evaluación parcial del LLM.

### Ejecución de la notebook de comparación final

Verifiqué que la notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de acceder a Google Drive, volver a entrenar los modelos ni realizar nuevas consultas al LLM.

Para ejecutarla:

1. Abrir la notebook 06 en Google Colab.
2. Utilizar un entorno de ejecución con CPU.
3. Mantener la variable `USAR_GITHUB = True`.
4. Ejecutar todas las celdas.

La notebook recupera los archivos necesarios, verifica las predicciones, calcula las métricas, genera los gráficos y guarda los resultados de la comparación.

La notebook 05B conserva las ejecuciones realizadas en Kaggle durante las distintas sesiones de procesamiento del LLM.

## Conclusiones

Regresión Logística fue la alternativa que mejores resultados obtuvo en las evaluaciones realizadas.

Me llamó la atención que los modelos supervisados, con una representación relativamente sencilla de los textos, obtuvieran mejores resultados generales que el LLM sobre TEST completo.

Sin embargo, el LLM logró acertar en más de la mitad de los errores de Regresión Logística y fue el modelo con mayor cantidad de aciertos exclusivos. Esto me lleva a considerar la posibilidad de combinar ambos modelos.

TextBlob, a pesar de obtener las métricas más bajas, también logró acertar en una cantidad importante de tweets en los que los demás modelos se equivocaron.

También pude observar la importancia de las decisiones tomadas durante Discovery y Preprocesamiento. El análisis retrospectivo de los problemas de codificación fue un ejemplo de cómo mejorar la representación de los textos no necesariamente mejora las predicciones.

Otro de los desafíos fue realizar la evaluación del LLM sobre una cantidad tan grande de datos. Logré completar el procesamiento de TEST utilizando los recursos gratuitos disponibles en Kaggle, con un consumo registrado superior a los 97 millones de tokens.

Si tuviera que elegir uno de los cuatro modelos para implementar una solución a este problema, elegiría Regresión Logística por la combinación de rendimiento, tiempo de procesamiento y recursos necesarios.

## Limitaciones y posibles mejoras

A medida que fui avanzando en el trabajo surgieron nuevos puntos que me gustaría seguir analizando:

- Completar la evaluación del LLM sobre TRAIN.
- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.
- Reparar los textos antes de la limpieza y volver a entrenar los modelos para evaluar su impacto.
- Analizar la presencia de tweets en otros idiomas.
- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.
- Explorar otras formas de representar los textos mediante embeddings.
- Investigar diferentes formas de combinar los modelos.
- Realizar pruebas estadísticas para evaluar las diferencias observadas entre los modelos.
- Comparar los tiempos de procesamiento bajo condiciones similares.
- Revisar manualmente tweets con posibles inconsistencias o ambigüedades en sus etiquetas.

También tengo que considerar que durante las primeras etapas del desarrollo consulté resultados sobre TEST. Si bien posteriormente utilicé una división interna de TRAIN para la optimización, esta es una limitación metodológica del trabajo.

## Estado del trabajo al momento de la entrega

Completé el entrenamiento de los modelos supervisados utilizando la totalidad del TRAIN y la evaluación de Naive Bayes, Regresión Logística y TextBlob sobre TRAIN y TEST completos.

En el caso del LLM, logré procesar los 461.142 tweets de TEST, obteniendo 461.127 clasificaciones válidas y 15 respuestas inválidas.

| Modelo | TRAIN | TEST |
|---|---|---|
| Naive Bayes | Completo | Completo |
| Regresión Logística | Completo | Completo |
| TextBlob | Completo | Completo |
| GPT-OSS 20B | Pendiente | Completo |

Actualicé las notebooks, las métricas, las predicciones y los resultados de la comparación final.

Los resultados definitivos quedaron guardados y verificados.

La evaluación del LLM sobre TRAIN completo quedó pendiente debido al tiempo de procesamiento requerido y a las limitaciones de los recursos disponibles antes de la entrega.
