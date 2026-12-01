# TP3 - Análisis de sentimientos

## Objetivo

El objetivo de este trabajo es analizar y clasificar el sentimiento expresado en tweets, comparando diferentes técnicas de procesamiento de lenguaje natural (NLP).

Para ello se utiliza el dataset Sentiment140, compuesto por 1.600.000 tweets clasificados en dos categorías: negativo y positivo.

## Metodología

El trabajo se dividió en diferentes etapas:

- Discovery y análisis exploratorio de los datos.
- Limpieza y preprocesamiento de los textos.
- Entrenamiento y optimización de modelos supervisados.
- Evaluación de TextBlob.
- Clasificación mediante un LLM utilizando la API de Groq.
- Comparación de resultados, errores y tiempos de ejecución.

Luego del preprocesamiento se obtuvieron 1.537.140 registros, utilizados para las etapas de modelado y evaluación.

## Organización del trabajo

El proyecto se dividió en seis notebooks para facilitar su ejecución y evitar repetir procesos innecesariamente.

| Notebook | Descripción |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Análisis exploratorio del dataset. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza y preparación de los datos. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento y optimización de Naive Bayes y Regresión Logística. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Análisis y clasificación mediante polaridad. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación mediante GPT-OSS 20B. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Comparación de métricas, errores y recursos computacionales. |

## Resultados

Para realizar una comparación entre los cuatro modelos se utilizó una misma muestra de 1.000 tweets del conjunto de TEST.

| Modelo | Accuracy | F1 Macro |
|---|---:|---:|
| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |
| LLM GPT-OSS 20B | 78,70 % | 78,70 % |
| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |
| TextBlob | 62,80 % | 62,66 % |

## Ejecución

El trabajo fue desarrollado utilizando Python y Google Colab.

Se guardaron los resultados intermedios en archivos Parquet, CSV y JSON para evitar repetir los procesos de entrenamiento y clasificación.

La notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de entrenar los modelos, acceder a Google Drive o realizar consultas a Groq.

Las notebooks correspondientes al procesamiento y modelado completo requieren los datos y archivos intermedios almacenados en Google Drive.

## Conclusiones

Regresión Logística presentó los mejores resultados en la comparación final, con un bajo tiempo de inferencia.

El LLM obtuvo resultados similares, aunque con un mayor tiempo de ejecución. También se observó que los diferentes modelos logran clasificar correctamente tweets en los que otros modelos fallan.

La comparación permitió analizar no solamente las métricas de clasificación, sino también los errores, los tiempos de ejecución y los recursos necesarios para cada alternativa.
