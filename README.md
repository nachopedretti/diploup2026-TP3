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
**Posteriormente incorporé una séptima notebook para avanzar con la evaluación del LLM sobre la totalidad del TEST.
**
| Notebook | Contenido |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Discovery y análisis exploratorio de los datos. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza, tratamiento de duplicados y preparación del dataset. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento, experimentación y optimización de los modelos supervisados. Análisis retrospectivo de los problemas de codificación. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Clasificación mediante polaridad y evaluación de resultados. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación mediante GPT-OSS 20B. |
| [05B - LLM Testeo Completo](notebooks/TP3_05B_LLM_Testeo_Completo.ipynb) | Evaluación del LLM mediante llama.cpp y dos GPU en Kaggle. Procesado el 76,26 % del TEST. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Comparación de métricas, errores, tiempos de ejecución y recursos. |

## 01 - Discovery y EDA

Para esta primera etapa trabajé con una muestra balanceada de 100.000 tweets.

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

No encontré grandes diferencias en la longitud de los tweets positivos y negativos, pero sí diferencias en algunas características de los textos.

| Característica | Positivos | Negativos |
|---|---:|---:|
| Presencia de menciones | 54,87 % | 37,66 % |
| Presencia de negaciones | 13,73 % | 29,86 % |

También encontré diferencias en la presencia de URLs y en la frecuencia de determinadas palabras.

Palabras como "love" y "good" predominaban en los tweets positivos, mientras que "not" y "no" tenían mayor presencia en los negativos.

Estos resultados me llevaron a prestar especial atención a las negaciones durante el preprocesamiento y a revisar qué información convenía eliminar o conservar.

## 02 - Preprocesamiento

Empecé eliminando las menciones a usuarios, las URLs y el símbolo # de los hashtags, conservando la palabra. También pasé los textos a minúsculas.

Una de las primeras dificultades que encontré fue que tweets que originalmente eran diferentes quedaban iguales después de la limpieza. Otros quedaban vacíos o solamente con signos.

Esto me llevó a revisar si estaba eliminando demasiada información y qué impacto podía tener la limpieza sobre el análisis de sentimientos.

### Decisiones de preprocesamiento

- Eliminar textos duplicados y vacíos.
- Eliminar textos idénticos con etiquetas de sentimiento diferentes.
- Normalizar los textos.
- Eliminar URLs y menciones.
- Conservar el contenido de los hashtags.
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

Después del preprocesamiento conservé el 96,07 % del dataset original.

También verifiqué que el dataset generado coincidiera exactamente con el utilizado posteriormente en Modelado.

## 03 - Modelado supervisado

Para esta etapa trabajé con Naive Bayes y Regresión Logística, utilizando Bag of Words y TF-IDF como técnicas de representación de los textos.

### División del dataset

Para el modelado definitivo utilicé la totalidad del dataset preprocesado.

| Partición | Cantidad de tweets |
|---|---:|
| Dataset preprocesado | 1.537.140 |
| TRAIN (70 %) | 1.075.998 |
| TEST (30 %) | 461.142 |

Durante la optimización utilicé una partición interna de validación obtenida del TRAIN, evitando utilizar el TEST para seleccionar las configuraciones finales.

### Experimentación y optimización

Durante el modelado fui modificando las configuraciones iniciales para evaluar el impacto de:

- El tamaño del vocabulario.
- La incorporación de bigramas.
- Las técnicas de vectorización.
- Los hiperparámetros de cada modelo.

Me interesaba entender cuánto podía mejorar el rendimiento de los modelos modificando la representación de los textos y sus parámetros, sin cambiar el dataset utilizado.

### Configuraciones finales

| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |
|---|---|---:|---|---|
| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |
| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |

Una vez seleccionadas las configuraciones finales, volví a entrenar ambos modelos utilizando la totalidad del TRAIN.

La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos en más de 10 puntos porcentuales respecto de las configuraciones iniciales.

### Evaluación final

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 81,16 % | 81,16 % |
| Bag of Words + Naive Bayes | 79,57 % | 79,57 % |

Además de las métricas, analicé los tiempos de vectorización, entrenamiento e inferencia.

Uno de los resultados que me llamó la atención fue que más del 95 % del tiempo de vectorización y entrenamiento final correspondió a la vectorización.

## 04 - TextBlob

Como alternativa a los modelos supervisados, utilicé TextBlob para clasificar los tweets a partir de su polaridad, sin necesidad de realizar un entrenamiento sobre el dataset.

Para poder comparar los resultados, utilicé los mismos 461.142 tweets del TEST.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TextBlob | 62,31 % | 62,18 % |

Una de las dificultades que encontré fue la clasificación de los tweets con polaridad igual a cero.

Dado que el problema planteado es una clasificación binaria, estos casos requieren una decisión adicional para asignarles uno de los dos sentimientos.

Los resultados fueron inferiores a los obtenidos con los modelos supervisados.

## 05 - LLM

Para la clasificación mediante un LLM utilicé GPT-OSS 20B a través de la API de Groq.

Debido a los tiempos de ejecución y las limitaciones de acceso a la API, inicialmente trabajé con una muestra estratificada de 1.000 tweets del TEST.

La idea fue utilizar exactamente los mismos tweets para comparar las predicciones de los cuatro modelos.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| GPT-OSS 20B | 78,70 % | 78,70 % |

El resultado obtenido fue cercano al de Regresión Logística sobre la misma muestra, aunque con mayores tiempos de ejecución y recursos necesarios para realizar las predicciones.

Actualmente estoy trabajando en la ampliación de esta evaluación sobre la totalidad del TEST.

### 05B - Evaluación del LLM sobre el TEST completo

Luego de perder parte del trabajo realizado anteriormente, retomé el procesamiento del LLM en Kaggle con el objetivo de cumplir con la consigna de trabajar con la totalidad de los datos.

Utilicé GPT-OSS 20B mediante llama.cpp, con una versión cuantizada del modelo y dos GPU Tesla T4.

Durante esta etapa experimenté con diferentes configuraciones de inferencia para reducir los tiempos de ejecución y aprovechar los recursos disponibles.

Implementé un procesamiento por bloques, con guardados intermedios y respaldos persistentes, que me permitió recuperar los resultados ante interrupciones y reinicios del entorno.

Mantuve el mismo modelo y prompt, pero debido al cambio en el motor de inferencia decidí realizar nuevamente las predicciones, sin combinar los resultados de Groq con los de Kaggle.

| Indicador | Resultado |
|---|---:|
| Total de tweets del TEST | 461.142 |
| Tweets procesados | 351.645 |
| Tweets pendientes | 109.497 |
| Porcentaje procesado | 76,26 % |
| Tokens registrados | 74.050.606 |

Al momento de la entrega agoté la cuota gratuita de GPU de Kaggle. Incorporé los resultados obtenidos a la comparación final y completaré el procesamiento cuando se renueve la cuota.

## 06 - Comparación de modelos

Para la comparación tuve en cuenta no solamente las métricas generales, sino también los errores individuales, los tiempos de ejecución y los recursos necesarios para cada alternativa.

### Evaluación sobre el TEST completo

Cantidad de tweets evaluados: 461.142.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 81,16 % | 81,16 % |
| Bag of Words + Naive Bayes | 79,57 % | 79,57 % |
| TextBlob | 62,31 % | 62,18 % |
| GPT-OSS 20B | Pendiente | Pendiente |

### Comparación de los cuatro modelos

Cantidad de tweets evaluados: 1.000.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

Regresión Logística obtuvo los mejores resultados en ambas evaluaciones realizadas.

Sin embargo, la diferencia entre Regresión Logística y el LLM fue de solamente 0,90 puntos porcentuales sobre la muestra común.

### Análisis de errores y complementariedad

Además de comparar el Accuracy y F1 Macro, me interesaba entender si los modelos se equivocaban en los mismos tweets.

| Comparación | Cantidad de tweets |
|---|---:|
| Aciertos del LLM en errores de Regresión Logística | 114 |
| Aciertos de Regresión Logística en errores del LLM | 123 |
| Errores compartidos por los cuatro modelos | 52 |

Si bien Regresión Logística obtuvo un mejor resultado general, el LLM pudo clasificar correctamente 114 tweets en los que este modelo falló.

Al revisar algunos de los 52 tweets en los que fallaron los cuatro modelos, encontré casos de:

- Sentimientos mixtos.
- Sarcasmo.
- Ambigüedad.
- Posibles inconsistencias en las etiquetas originales.

Esto me permitió observar que modelos con métricas similares no necesariamente clasifican correctamente los mismos textos.

También abre la posibilidad de seguir trabajando sobre estrategias que aprovechen la complementariedad entre los modelos.

## Análisis retrospectivo de los problemas de codificación

Después del modelado retomé una de las decisiones que había tomado durante el preprocesamiento: conservar los tweets con posibles problemas de codificación.

Quería entender si había sido una buena decisión, qué cantidad de textos estaban afectados y si reparar los caracteres podía mejorar las predicciones.

### Comparación de los cuatro modelos sobre 351.645 tweets

A partir de las predicciones obtenidas en Kaggle, pude realizar una nueva comparación de los cuatro modelos sobre el 76,26 % del TEST.

Antes de comparar los resultados, analicé la distribución de sentimientos y la longitud de los tweets procesados y pendientes. No encontré diferencias importantes respecto del TEST completo en estas características.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 81,26 % | 81,26 % |
| Bag of Words + Naive Bayes | 79,62 % | 79,62 % |
| GPT-OSS 20B | 78,36 % | 78,30 % |
| TextBlob | 62,30 % | 62,17 % |

Regresión Logística sigue siendo el modelo con mejor desempeño general. A diferencia de la comparación inicial de 1.000 tweets, Naive Bayes supera al LLM.

Al analizar las matrices de confusión, observé que Naive Bayes obtiene el mejor resultado al identificar sentimientos negativos, mientras que el LLM se destaca en los positivos.

### Análisis de errores sobre los 351.645 tweets

| Comparación | Cantidad de tweets |
|---|---:|
| Aciertos del LLM en errores de Regresión Logística | 33.626 |
| Aciertos de Regresión Logística en errores del LLM | 43.837 |
| Errores compartidos por los cuatro modelos | 17.634 |
| Aciertos compartidos por los cuatro modelos | 160.924 |
| Aciertos exclusivos del LLM | 13.006 |

Uno de los resultados que más me llamó la atención fue que el LLM logró resolver el 51,03 % de los errores de Regresión Logística.

Además, fue el modelo con mayor cantidad de aciertos exclusivos, a pesar de ocupar el tercer lugar en las métricas generales.

Estos resultados me llevan a considerar la posibilidad de trabajar con estrategias que aprovechen la complementariedad entre los modelos.

La evaluación del LLM todavía es parcial. También debe tenerse en cuenta el cambio en el entorno de inferencia respecto de la comparación inicial realizada mediante Groq.

### Detección e impacto

Profundicé el análisis sobre la totalidad del dataset preprocesado.

- Identifiqué 9.739 tweets con posibles problemas de codificación.
- Estos representaban el 0,63 % del dataset preprocesado.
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

Finalmente, decidí conservar el dataset y los resultados originales.

El análisis me permitió revisar una decisión tomada durante el preprocesamiento, aunque queda pendiente evaluar qué sucedería si la reparación se realizara desde el inicio y se volvieran a entrenar los modelos.

## Ejecución y organización de los archivos

Desarrollé el trabajo principalmente utilizando Python y Google Colab.

A medida que fui avanzando, guardé los datasets procesados, modelos, vectorizadores y resultados intermedios en archivos Parquet, CSV, JSON y Joblib.

Esto me permitió separar las distintas etapas y recuperar resultados sin tener que repetir procesos que requieren mucho tiempo de ejecución.

Utilicé GitHub para compartir el código y los resultados necesarios para reproducir parte del trabajo, y Google Drive para almacenar los datasets y archivos de mayor tamaño.

La notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de:

- Volver a procesar el dataset completo.
- Entrenar nuevamente los modelos.
- Acceder a Google Drive.
- Realizar nuevas consultas a la API de Groq.

## Conclusiones

- Regresión Logística fue la alternativa que mejores resultados obtuvo en las tres evaluaciones realizadas: sobre el TEST completo con los tres primeros modelos, sobre la muestra de 1.000 tweets y sobre los 351.645 tweets procesados por el LLM.

- Me llamó la atención que los modelos supervisados, con una representación relativamente sencilla de los textos, obtuvieran mejores resultados generales que el LLM.

- Sin embargo, **el LLM logró resolver más de la mitad de los errores de Regresión Logística** y fue el modelo con **mayor cantidad de aciertos exclusivos.**

- Cada modelo tiene diferentes fortalezas y limitaciones, y que pueden existir oportunidades para aprovechar la complementariedad entre sus predicciones.

También pude observar la importancia de las decisiones tomadas durante Discovery y Preprocesamiento, y cómo estas pueden afectar las etapas posteriores del trabajo.

El análisis retrospectivo de los problemas de codificación fue un ejemplo de esto. Mejorar la representación de los textos no produjo necesariamente una mejora en las predicciones, lo que me llevó a conservar los resultados originales y plantear un nuevo experimento como posible mejora.

Otra de las dificultades del trabajo fue realizar la evaluación del LLM sobre una cantidad tan grande de datos. Logré procesar más de 74 millones de tokens utilizando recursos gratuitos, aunque no pude completar la totalidad del TEST antes de la entrega.

## Limitaciones y posibles mejoras

A medida que fui avanzando en el trabajo surgieron nuevos puntos que me gustaría seguir analizando:

- Completar la clasificación de los 109.497 tweets pendientes del LLM y actualizar la comparación sobre el 100 % del TEST.- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.
- Reparar los textos antes de la limpieza y volver a entrenar los modelos para evaluar su impacto.
- Analizar la presencia de tweets en otros idiomas.
- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.
- Explorar estrategias que aprovechen la complementariedad entre los modelos.
- Realizar pruebas estadísticas para evaluar las diferencias observadas entre los modelos.

## Estado del trabajo al momento de la entrega 

- Completé el entrenamiento de los modelos supervisados utilizando la totalidad del TRAIN y la evaluación de Naive Bayes, Regresión Logística y TextBlob sobre los 461.142 tweets del TEST.

- También completé la comparación inicial de los cuatro modelos sobre 1.000 tweets y posteriormente logré realizar la comparación sobre 351.645 tweets.

- Me queda pendiente clasificar el 23,74 % restante del TEST mediante el LLM debido al agotamiento de la cuota de GPU de Kaggle.

- Los resultados obtenidos quedaron guardados y verificados, por lo que podré continuar el procesamiento sin repetir las predicciones realizadas.

Una vez renovada la cuota, completaré los tweets pendientes y actualizaré los resultados finales.
