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
- Comparación de resultados, errores y tiempos de ejecución.

Luego del preprocesamiento se obtuvieron 1.537.140 registros, utilizados para las etapas de modelado y evaluación.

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

- Eliminar textos duplicados y textos con etiquetas de sentimiento contradictorias.
- Normalizar los textos y eliminar URLs y menciones.
- Conservar el contenido de los hashtags.
- Conservar las negaciones y evitar la eliminación generalizada de stopwords, dado que pueden modificar el sentido de una expresión.
- Identificar posibles problemas de codificación sin eliminar automáticamente los registros afectados. (Se elijió dejarlos, por que no necesariamente impiden interpretar el sentimiento de una frase) Por ejemplo, se encontraron tweets que contienen expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento puede interpretarse independientemente de los problemas de codificación presentes en el resto del texto.
- Utilizar TweetTokenizer de NLTK para el análisis exploratorio de los textos.

Luego del preprocesamiento se conservaron 1.537.140 tweets, aproximadamente el 96,07 % del dataset original.

Se verificó que el dataset generado coincide exactamente con el utilizado posteriormente en Modelado.

Durante el preprocesamiento se detectaron textos que, luego de la limpieza, resultaban idénticos pero tenían sentimientos diferentes. Algunos ejemplos fueron "hug", "agreed", "at home" y "aww".

Se decidió eliminar estos casos contradictorios debido a que no se contaba con información suficiente para determinar su sentimiento sin recurrir al contexto original.

## Organización

Se dividió en seis notebooks para facilitar su ejecución y evitar repetir procesos que no son necesarios.
- [01 - Discovery](notebooks/TP3_01_Discovery.ipynb): Análisis exploratorio del dataset.
- [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb): Limpieza y preparación de los datos.
- [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb): Entrenamiento y optimización de Naive Bayes y Regresión Logística.
- [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb): Análisis y clasificación mediante polaridad.
- [05 - LLM](notebooks/TP3_05_LLM.ipynb):Clasificación mediante GPT-OSS 20B.
- [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb): Comparación de métricas, errores y recursos computacionales.

## Resultados

Para realizar una comparación entre los cuatro modelos se utilizó una misma muestra de 1.000 tweets del conjunto de TEST.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| LLM GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

## Principales hallazgos de Modelado

- La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos supervisados en más de 10 puntos porcentuales.
- Regresión Logística obtuvo los mejores resultados tanto en el TEST completo como en la comparación final de los cuatro modelos.
- Más del 95 % del tiempo de preparación y entrenamiento de los modelos supervisados correspondió a la vectorización.
- TextBlob presentó dificultades para clasificar tweets con polaridad igual a cero.
- El LLM logró clasificar correctamente 114 tweets en los que Regresión Logística falló.
- En 52 de los 1.000 tweets evaluados fallaron los cuatro modelos. En algunos de estos casos se observaron sentimientos mixtos, sarcasmo, ambigüedad y posibles inconsistencias en las etiquetas.

Estos resultados permitieron observar las fortalezas y limitaciones de cada alternativa, más allá de las métricas generales de clasificación.

## Ejecución

- Desarrollado utilizando Python y Google Colab.
- Se guardaron los resultados intermedios en archivos Parquet, CSV y JSON para evitar repetir los procesos de entrenamiento y clasificación.
- La notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de entrenar los modelos, acceder a Google Drive o realizar consultas a Groq.
- Las notebooks de procesamiento y modelado completo requieren los datos y archivos intermedios guardados en Google Drive.

## Conclusiones

- Regresión Logística presentó los mejores resultados en la comparación final, con un bajo tiempo de inferencia.

- El LLM obtuvo resultados similares, aunque con un mayor tiempo de ejecución. También se observó que los diferentes modelos logran clasificar correctamente tweets en los que otros modelos fallan.

- La comparación permitió analizar no solamente las métricas de clasificación, sino también los errores, los tiempos de ejecución y los recursos necesarios para cada alternativa.
