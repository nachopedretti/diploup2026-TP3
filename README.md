
# TP3 - Análisis de sentimientos

## Objetivo

El objetivo del trabajo es analizar y clasificar el sentimiento de los tweets del dataset Sentiment140, comparando diferentes técnicas de procesamiento de lenguaje natural (NLP).

El dataset original contiene 1.600.000 tweets clasificados en dos categorías: negativo y positivo.

Empecé con Discovery y EDA sin haber elegido todavía una de las opciones de desarrollo del TP. A medida que fui analizando los tweets, las palabras más frecuentes y las diferencias entre los sentimientos positivos y negativos, fui orientando el trabajo hacia el análisis de sentimientos.

## Estado actual del trabajo

Durante los últimos días tuve dificultades con la ejecución del LLM mediante la API de Groq y perdí gran parte del trabajo que había realizado para ampliar las predicciones sobre el TEST.

Actualmente estoy trabajando con una alternativa utilizando llama.cpp y los recursos gratuitos de GPU de Kaggle para poder completar la evaluación del LLM sobre la totalidad del TEST.

La comparación de los cuatro modelos sobre una muestra de 1.000 tweets está completa, al igual que la evaluación de los modelos supervisados y TextBlob sobre el TEST completo.

Mi intención es terminar de procesar el TEST con el LLM, actualizar la comparación y completar la entrega con todos los resultados.

## Organización del trabajo

Dividí el trabajo en seis notebooks para organizar las distintas etapas y evitar tener que repetir procesos de limpieza, entrenamiento y clasificación cada vez que necesitaba realizar un nuevo análisis.

| Notebook | Contenido |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Análisis exploratorio del dataset. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza y preparación de los datos. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento y optimización de Naive Bayes y Regresión Logística. Análisis retrospectivo de los problemas de codificación. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Clasificación mediante polaridad. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación mediante GPT-OSS 20B. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Comparación de resultados, errores y tiempos de ejecución. |

## Discovery y EDA

Para el análisis exploratorio trabajé con una muestra balanceada de 100.000 tweets.

Me interesaba conocer las características de los textos y entender qué diferencias existían entre los tweets positivos y negativos antes de tomar decisiones sobre la limpieza y el modelado.

Los principales hallazgos fueron:

- Registros duplicados, identificadores repetidos y textos iguales con sentimientos diferentes.
- Posibles problemas de codificación de caracteres.
- No encontré grandes diferencias en la longitud de los tweets según su sentimiento.
- Las menciones fueron más frecuentes en los tweets positivos (54,87 %) que en los negativos (37,66 %).
- Las negaciones fueron más frecuentes en los tweets negativos (29,86 %) que en los positivos (13,73 %).
- También encontré diferencias en la presencia de URLs según el sentimiento.

Para el análisis exploratorio de los textos utilicé TweetTokenizer de NLTK.

Estos resultados me sirvieron para orientar las decisiones de preprocesamiento.

## Preprocesamiento

Empecé eliminando las menciones a usuarios, las URLs y el símbolo # de los hashtags, conservando la palabra. También pasé los textos a minúsculas.

Una de las dificultades que encontré fue que tweets que originalmente eran diferentes quedaban iguales después de la limpieza. Otros quedaban vacíos o solamente con signos.

Esto me llevó a revisar si estaba eliminando demasiada información y si esa información podía ser relevante para el análisis de sentimientos.

Finalmente, tomé las siguientes decisiones:

- Eliminar textos duplicados y textos vacíos.
- Eliminar textos idénticos con etiquetas de sentimiento diferentes.
- Eliminar URLs y menciones.
- Conservar el contenido de los hashtags.
- Conservar las negaciones.
- No eliminar de manera generalizada las stopwords.
- Conservar los textos con posibles problemas de codificación.

Decidí conservar las negaciones y no eliminar todas las stopwords porque podían modificar el sentido de una expresión.

### Textos con sentimientos contradictorios

Después de la limpieza encontré textos idénticos que tenían etiquetas de sentimiento diferentes.

Algunos ejemplos fueron:

- "hug"
- "agreed"
- "at home"
- "aww"

En estos casos no tenía información suficiente para determinar el sentimiento sin recurrir al contexto original.

Decidí eliminar estos registros y los duplicados para evitar también que un mismo texto limpio pudiera aparecer tanto en TRAIN como en TEST, generando problemas de data leakage.

### Problemas de codificación

En esta primera etapa decidí no eliminar automáticamente los tweets con posibles problemas de codificación.

Encontré ejemplos que contenían expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento podía interpretarse a pesar de los problemas de codificación presentes en otras partes del texto.

Después del modelado retomé este análisis para evaluar si había sido una buena decisión conservar estos registros.

### Resultado del preprocesamiento

| Dataset | Cantidad de tweets | Porcentaje |
|---|---:|---:|
| Original | 1.600.000 | 100 % |
| Eliminados | 62.860 | 3,93 % |
| Preprocesado | 1.537.140 | 96,07 % |

Finalmente, verifiqué que el dataset generado en Preprocesamiento coincidiera exactamente con el utilizado en Modelado.

## Modelado

Para el análisis de sentimientos trabajé con cuatro alternativas:

- Bag of Words + Naive Bayes.
- TF-IDF + Regresión Logística.
- TextBlob.
- LLM GPT-OSS 20B.

La idea fue comparar no solamente las métricas de clasificación, sino también los errores, los tiempos de ejecución y los recursos necesarios para cada alternativa.

### División del dataset

Para el modelado definitivo utilicé la totalidad del dataset preprocesado.

| Partición | Cantidad de tweets |
|---|---:|
| Dataset preprocesado | 1.537.140 |
| TRAIN (70 %) | 1.075.998 |
| TEST (30 %) | 461.142 |

Durante la optimización de hiperparámetros utilicé una partición interna de validación obtenida del TRAIN.

Una vez seleccionadas las configuraciones finales, volví a entrenar los modelos supervisados utilizando la totalidad del TRAIN.

### Configuraciones finales

| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |
|---|---|---:|---|---|
| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |
| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |

La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos supervisados en más de 10 puntos porcentuales.

## Resultados

### Evaluación sobre el TEST completo

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 81,16 % | 81,16 % |
| Bag of Words + Naive Bayes | 79,57 % | 79,57 % |
| TextBlob | 62,31 % | 62,18 % |
| LLM GPT-OSS 20B | Pendiente | Pendiente |

### Comparación de los cuatro modelos

Debido a los tiempos de ejecución y las limitaciones de la API de Groq, inicialmente trabajé con una muestra estratificada de 1.000 tweets del TEST.

Utilicé los mismos tweets para evaluar los cuatro modelos y poder comparar sus predicciones.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| LLM GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

### Principales hallazgos

- Regresión Logística obtuvo los mejores resultados en las dos evaluaciones realizadas.
- El LLM obtuvo resultados cercanos a Regresión Logística sobre la muestra de 1.000 tweets.
- Más del 95 % del tiempo de vectorización y entrenamiento final de los modelos supervisados correspondió a la vectorización.
- TextBlob presentó dificultades para clasificar tweets con polaridad igual a cero.

### Análisis de errores

Además de comparar las métricas generales, me interesaba entender si los modelos se equivocaban en los mismos tweets.

Sobre la muestra de 1.000 tweets encontré los siguientes resultados:

| Comparación | Cantidad de tweets |
|---|---:|
| Tweets que clasificó correctamente el LLM y en los que falló Regresión Logística | 114 |
| Tweets que clasificó correctamente Regresión Logística y en los que falló el LLM | 123 |
| Tweets en los que fallaron los cuatro modelos | 52 |

Al revisar algunos de los errores compartidos encontré sentimientos mixtos, sarcasmo, ambigüedad y posibles inconsistencias en las etiquetas originales.

Me pareció interesante observar que, aunque dos modelos tengan métricas similares, no necesariamente clasifican correctamente los mismos textos.

## Análisis retrospectivo de los problemas de codificación

Una vez terminado el modelado, volví sobre una de las decisiones que había tomado durante el preprocesamiento: conservar los tweets con posibles problemas de codificación.

Quería entender cuántos registros estaban afectados, si estos problemas tenían un impacto sobre las predicciones y si reparar los textos podía mejorar los resultados.

### Detección e impacto

- Identifiqué 9.739 tweets con posibles problemas de codificación, equivalentes al 0,63 % del dataset preprocesado.
- De estos registros, 2.945 pertenecían al TEST.
- Los tres modelos evaluados presentaron un menor rendimiento en los registros afectados.
- Naive Bayes y Regresión Logística presentaron una disminución superior a 10 puntos porcentuales en el reconocimiento de sentimientos negativos.
- También encontré textos en otros idiomas y casos de pérdida parcial de información.

### Reparación de los textos

Para intentar recuperar los caracteres utilicé la biblioteca `ftfy`.

| Resultado | Tweets | Porcentaje |
|---|---:|---:|
| Textos modificados | 9.717 | 99,77 % |
| Textos sin modificaciones | 22 | 0,23 % |
| Sin indicios residuales | 9.388 | 96,40 % |
| Con indicios residuales | 351 | 3,60 % |

La reparación permitió recuperar caracteres, nombres propios, símbolos y expresiones que podían aportar información sobre el sentimiento.

De todas formas, que un texto no presente indicios residuales de problemas de codificación no significa necesariamente que haya recuperado toda su información original.

### Impacto sobre las predicciones

Para evaluar si la reparación mejoraba los resultados, volví a realizar las predicciones sobre los mismos 2.945 tweets afectados del TEST, utilizando los modelos y vectorizadores originales.

| Modelo | Accuracy original | Accuracy reparado | Diferencia |
|---|---:|---:|---:|
| Naive Bayes | 75,21 % | 74,57 % | -0,65 pp |
| Regresión Logística | 76,37 % | 76,30 % | -0,07 pp |
| TextBlob | 59,22 % | 59,69 % | +0,48 pp |

También comparé individualmente las predicciones para entender cuántos errores se corregían y cuántos errores nuevos aparecían.

| Modelo | Errores corregidos | Nuevos errores | Balance |
|---|---:|---:|---:|
| Naive Bayes | 58 | 77 | -19 |
| Regresión Logística | 58 | 60 | -2 |
| TextBlob | 54 | 40 | +14 |

Lo que me pareció interesante de este análisis es que, aunque la reparación permitió mejorar la representación de los textos, esto no necesariamente mejoró las predicciones.

Una posible explicación es que los modelos supervisados hayan aprendido asociaciones con palabras o caracteres que presentaban problemas de codificación durante el entrenamiento.

TextBlob, en cambio, no fue entrenado sobre este dataset.

Decidí conservar el dataset y los resultados originales, ya que este análisis se realizó durante la inferencia y no permite determinar qué pasaría si volviera a entrenar los modelos utilizando los textos reparados desde el inicio.

## Ampliación de la evaluación del LLM

Uno de los puntos que todavía estoy trabajando es la clasificación de los 461.142 tweets del TEST mediante GPT-OSS 20B.

Inicialmente trabajé con la API de Groq, pero las limitaciones de ejecución y las dificultades que tuve durante los últimos días me llevaron a buscar una alternativa.

Actualmente estoy trabajando con llama.cpp y Kaggle para aprovechar los recursos gratuitos de GPU disponibles.

Para evitar volver a perder el trabajo realizado, implementé un procesamiento por bloques con guardados intermedios y respaldos persistentes. Esto me permite continuar la clasificación en distintas sesiones sin tener que repetir las predicciones ya realizadas.

Una vez terminado el procesamiento, voy a actualizar las métricas, los tiempos de ejecución, el análisis de errores y la comparación de los cuatro modelos sobre el TEST completo.

## Ejecución de las notebooks

El trabajo fue desarrollado principalmente en Python y Google Colab. Para la ampliación de la evaluación del LLM también estoy utilizando Kaggle.

Fui guardando los resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir procesos que requieren mucho tiempo de ejecución.

- Las notebooks de procesamiento y modelado completo requieren los datos y archivos intermedios guardados en Google Drive.
- La notebook del LLM contempla la clasificación mediante la API de Groq.
- La notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de volver a entrenar los modelos, acceder a Google Drive o realizar consultas a Groq.

## Conclusiones

Hasta el momento, Regresión Logística fue el modelo que mejores resultados obtuvo, con un bajo tiempo de inferencia.

El LLM obtuvo resultados similares sobre la muestra de 1.000 tweets, aunque con un mayor tiempo de ejecución.

Más allá de las métricas generales, me pareció interesante analizar los errores individuales y observar que los modelos pueden complementarse, ya que algunos clasifican correctamente tweets en los que otros fallan.

También pude observar cómo las decisiones tomadas durante el preprocesamiento pueden afectar el rendimiento de los modelos.

El análisis retrospectivo de los problemas de codificación me permitió revisar una decisión que había tomado al comienzo del trabajo. Si bien pude recuperar parte de la información de los textos, esto no se tradujo necesariamente en mejores predicciones.

Queda pendiente completar la evaluación del LLM sobre el TEST completo para poder ampliar estas conclusiones.

## Limitaciones y posibles mejoras

A lo largo del trabajo fueron surgiendo algunos puntos que me gustaría seguir analizando:

- Completar la evaluación del LLM sobre la totalidad del TEST.
- Unificar los criterios utilizados para detectar problemas de codificación en Discovery y Preprocesamiento.
- Reparar los problemas de codificación antes de la limpieza y volver a entrenar los modelos para evaluar su impacto.
- Analizar los tweets en otros idiomas y su influencia sobre los resultados.
- Evaluar si la incorporación de características adicionales, como negaciones, menciones y URLs, permite mejorar las predicciones.
- Explorar alternativas que permitan aprovechar la complementariedad entre los modelos.
- Realizar pruebas estadísticas para evaluar si las diferencias observadas entre los modelos son significativas.
