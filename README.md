\# TP3 - Análisis de sentimientos\
\
\## Objetivo\
\
Analizar y clasificar el sentimiento en tweets, comparando diferentes técnicas de procesamiento de lenguaje natural (NLP).\
\
Se utilizó el dataset Sentiment140 con 1.600.000 tweets, clasificados en dos categorías: negativo y positivo.\
\
\## Etapas\
\
\- Discovery y análisis exploratorio de los datos.\
\- Limpieza y preprocesamiento de los textos.\
\- Entrenamiento y optimización de modelos supervisados.\
\- Evaluación de TextBlob.\
\- Clasificación mediante un LLM utilizando la API de Groq.\
\- Comparación de resultados, errores y tiempos de ejecución.\
\
\## Principales hallazgos de Discovery\
\
Durante el análisis exploratorio se trabajó con una muestra balanceada de 100.000 tweets.\
\
Principales hallazgos:\
\
\- Registros duplicados, identificadores repetidos y textos con sentimientos contradictorios.\
\- Posibles problemas de codificación de caracteres.\
\- No se observaron grandes diferencias en la longitud de los tweets según su sentimiento.\
\- Las menciones fueron más frecuentes en los tweets positivos (54,87 %) que en los negativos (37,66 %).\
\- Las negaciones fueron más frecuentes en los tweets negativos (29,86 %) que en los positivos (13,73 %).\
\- También se encontraron diferencias en la presencia de URLs según el sentimiento.\
\
Estos análisis permitieron conocer mejor los datos y orientar las decisiones de preprocesamiento.\
\
\## Preprocesamiento\
\
A partir de los resultados de Discovery se tomaron las siguientes decisiones:\
\
\- Eliminar textos duplicados, textos vacíos y textos con etiquetas de sentimiento contradictorias.\
\- Normalizar los textos y eliminar URLs y menciones.\
\- Conservar el contenido de los hashtags.\
\- Conservar las negaciones y evitar la eliminación generalizada de stopwords, dado que pueden modificar el sentido de una expresión.\
\- Identificar posibles problemas de codificación sin eliminar automáticamente los registros afectados.\
\- Utilizar TweetTokenizer de NLTK para el análisis exploratorio de los textos.\
\
Se decidió conservar los tweets con posibles problemas de codificación porque estos no necesariamente impiden interpretar el sentimiento. Por ejemplo, se encontraron tweets que contienen expresiones como "Hope you like it!" o "Feeling v poorly.", cuyo sentimiento puede interpretarse independientemente de los problemas de codificación presentes en el resto del texto.\
\
Durante el preprocesamiento también se detectaron textos que, luego de la limpieza, resultaban idénticos pero tenían sentimientos diferentes. Algunos ejemplos fueron "hug", "agreed", "at home" y "aww".\
\
Se decidió eliminar estos casos contradictorios debido a que no se contaba con información suficiente para determinar su sentimiento sin recurrir al contexto original.\
\
\| Dataset | Cantidad de tweets | Porcentaje |\
\|---|---:|---:|\
\| Original | 1.600.000 | 100 % |\
\| Eliminados | 62.860 | 3,93 % |\
\| Preprocesado | 1.537.140 | 96,07 % |\
\
Se verificó que el dataset generado coincide exactamente con el utilizado posteriormente en Modelado.\
\
\## Organización\
\
El trabajo se dividió en seis notebooks para facilitar su ejecución y evitar repetir procesos que no son necesarios.\
\
\- [01 - Discovery]\(notebooks/TP3_01_Discovery.ipynb): Análisis exploratorio del dataset.\
\- [02 - Preprocessing]\(notebooks/TP3_02_Preprocessing.ipynb): Limpieza y preparación de los datos.\
\- [03 - Modelado Supervisado]\(notebooks/TP3_03_Modelado_Supervisado.ipynb): Entrenamiento y optimización de Naive Bayes y Regresión Logística. Análisis retrospectivo de los problemas de codificación.\
\- [04 - TextBlob]\(notebooks/TP3_04_TextBlob.ipynb): Análisis y clasificación mediante polaridad.\
\- [05 - LLM]\(notebooks/TP3_05_LLM.ipynb): Clasificación mediante GPT-OSS 20B.\
\- [06 - Comparación Final]\(notebooks/TP3_06_Comparacion_Final.ipynb): Comparación de métricas, errores y recursos computacionales.\
\
\## Modelado y evaluación\
\
Para el modelado definitivo se utilizó la totalidad del dataset obtenido después del preprocesamiento.\
\
\| Partición | Cantidad de tweets |\
\|---|---:|\
\| Dataset preprocesado | 1.537.140 |\
\| TRAIN (70 %) | 1.075.998 |\
\| TEST (30 %) | 461.142 |\
\
Durante la optimización de hiperparámetros se utilizó una partición interna de validación obtenida del TRAIN.\
\
Una vez seleccionadas las configuraciones finales, los modelos supervisados fueron entrenados utilizando la totalidad del TRAIN.\
\
\### Configuraciones finales\
\
\| Modelo | Vectorización | Vocabulario máximo | N-gramas | Hiperparámetro |\
\|---|---|---:|---|---|\
\| Naive Bayes | Bag of Words | 150.000 | (1, 2) | Alpha = 5 |\
\| Regresión Logística | TF-IDF | 100.000 | (1, 2) | C = 0,75 |\
\
\## Resultados\
\
\### Evaluación sobre el TEST completo\
\
\| Modelo | Accuracy | F1 Macro |\
\|---|---:|---:|\
\| TF-IDF + Regresión Logística | 81,16 % | 81,16 % |\
\| Bag of Words + Naive Bayes | 79,57 % | 79,57 % |\
\| TextBlob | 62,31 % | 62,18 % |\
\
\### Comparación de los cuatro modelos\
\
Debido a los tiempos de ejecución y las limitaciones de la API de Groq, se utilizó una misma muestra estratificada de 1.000 tweets del TEST para comparar los cuatro modelos.\
\
\| Modelo | Accuracy | F1 Macro |\
\|---|---:|---:|\
\| TF-IDF + Regresión Logística | 79,60 % | 79,60 % |\
\| LLM GPT-OSS 20B | 78,70 % | 78,70 % |\
\| Bag of Words + Naive Bayes | 77,30 % | 77,29 % |\
\| TextBlob | 62,80 % | 62,66 % |\
\

### Ampliación de la evaluación del LLM (en desarrollo)

Con el objetivo de realizar una comparación de los cuatro modelos sobre la totalidad del TEST, actualmente se está trabajando en una alternativa de ejecución de GPT-OSS 20B mediante llama.cpp, utilizando los recursos gratuitos de GPU disponibles en Kaggle.

Esta alternativa busca superar las limitaciones de acceso de la API de Groq y ampliar la evaluación del LLM de 1.000 a 461.142 tweets.

Debido al volumen de datos y a los recursos computacionales necesarios, se implementó un mecanismo de procesamiento por bloques, con guardados intermedios y respaldos persistentes que permiten continuar la clasificación en diferentes sesiones sin repetir las predicciones ya realizadas.

La evaluación se encuentra en proceso. Una vez finalizada, se actualizarán las métricas, el análisis de errores, los tiempos de ejecución y la comparación final de los cuatro modelos.

Hasta entonces, los resultados presentados corresponden a las evaluaciones completadas originalmente.
\## Principales hallazgos de Modelado\
\
\- La ampliación del vocabulario, la incorporación de bigramas y la optimización de hiperparámetros permitieron mejorar el Accuracy de ambos modelos supervisados en más de 10 puntos porcentuales.\
\- Regresión Logística obtuvo los mejores resultados tanto en el TEST completo como en la comparación final de los cuatro modelos.\
\- Más del 95 % del tiempo de vectorización y entrenamiento final de los modelos supervisados correspondió a la vectorización.\
\- TextBlob presentó dificultades para clasificar tweets con polaridad igual a cero.\
\- El LLM logró clasificar correctamente 114 tweets en los que Regresión Logística falló. A su vez, Regresión Logística clasificó correctamente 123 tweets en los que falló el LLM.\
\- En 52 de los 1.000 tweets evaluados fallaron los cuatro modelos. En algunos de estos casos se observaron sentimientos mixtos, sarcasmo, ambigüedad y posibles inconsistencias en las etiquetas.\
\
Estos resultados permitieron observar las fortalezas y limitaciones de cada alternativa, más allá de las métricas generales de clasificación.\
\
\## Análisis retrospectivo de los problemas de codificación\
\
Luego del modelado se profundizó el análisis de los posibles problemas de codificación sobre la totalidad del dataset preprocesado, revisando la decisión inicial de conservar estos registros.\
\
\### Detección e impacto\
\
\- Se identificaron 9.739 tweets con posibles problemas de codificación, equivalentes al 0,63 % del dataset preprocesado.\
\- De estos registros, 2.945 pertenecían al TEST.\
\- Los tres modelos evaluados presentaron un menor rendimiento en los registros afectados.\
\- Naive Bayes y Regresión Logística presentaron una disminución superior a 10 puntos porcentuales en el reconocimiento de sentimientos negativos.\
\- También se identificaron textos en otros idiomas y casos de pérdida parcial de información.\
\
\### Reparación de los textos\
\
Se evaluó la reparación mediante la biblioteca \`ftfy\`.\
\
\| Resultado | Tweets | Porcentaje |\
\|---|---:|---:|\
\| Textos modificados | 9.717 | 99,77 % |\
\| Textos sin modificaciones | 22 | 0,23 % |\
\| Sin indicios residuales | 9.388 | 96,40 % |\
\| Con indicios residuales | 351 | 3,60 % |\
\
La reparación permitió recuperar caracteres, nombres propios, símbolos y expresiones que podían aportar información sobre el sentimiento.\
\
Sin embargo, la ausencia de indicios residuales no garantiza que el texto haya sido recuperado completamente.\
\
\### Impacto de la reparación sobre las predicciones\
\
Se realizaron nuevas predicciones sobre los mismos 2.945 tweets afectados del TEST, manteniendo los modelos, vectorizadores y procedimiento de limpieza originales.\
\
\| Modelo | Accuracy original | Accuracy reparado | Diferencia |\
\|---|---:|---:|---:|\
\| Naive Bayes | 75,21 % | 74,57 % | -0,65 pp |\
\| Regresión Logística | 76,37 % | 76,30 % | -0,07 pp |\
\| TextBlob | 59,22 % | 59,69 % | +0,48 pp |\
\
También se analizaron los cambios individuales en las predicciones.\
\
\| Modelo | Errores corregidos | Nuevos errores | Balance |\
\|---|---:|---:|---:|\
\| Naive Bayes | 58 | 77 | -19 |\
\| Regresión Logística | 58 | 60 | -2 |\
\| TextBlob | 54 | 40 | +14 |\
\
Se observó que mejorar la representación del texto no necesariamente mejora el rendimiento de un modelo previamente entrenado.\
\
Una posible explicación es que los modelos supervisados hayan aprendido asociaciones con términos que presentan problemas de codificación, mientras que TextBlob no fue entrenado sobre nuestro dataset.\
\
Se decidió conservar el dataset y los resultados originales. El experimento se realizó durante la inferencia, por lo que no permite determinar qué resultados se obtendrían entrenando nuevamente los modelos con los textos reparados.\
\
\## Ejecución\
\
\- Desarrollado utilizando Python y Google Colab.\
\- Se guardaron los resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir los procesos de entrenamiento y clasificación.\
\- La notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de entrenar los modelos, acceder a Google Drive o realizar consultas a Groq.\
\- Las notebooks de procesamiento y modelado completo requieren los datos y archivos intermedios guardados en Google Drive.\
\
\## Conclusiones\
\
\- Regresión Logística presentó los mejores resultados en la comparación final, con un bajo tiempo de inferencia.\
\- El LLM obtuvo resultados similares, aunque con un mayor tiempo de ejecución.\
\- Se observó complementariedad entre los modelos, ya que algunos lograron clasificar correctamente tweets en los que otros fallaron.\
\- Las decisiones de preprocesamiento pueden afectar tanto la calidad de los datos como el rendimiento de los modelos.\
\- La reparación de los problemas de codificación durante la inferencia no produjo una mejora generalizada en las métricas.\
\- La comparación permitió analizar no solamente las métricas de clasificación, sino también los errores, los tiempos de ejecución y los recursos necesarios para cada alternativa.comparación permitió analizar\
\
\## Limitaciones y posibles mejoras\
\
\- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.\
\- Incorporar la reparación de caracteres antes de la limpieza y evaluar su impacto mediante un nuevo entrenamiento.\
\- Analizar la presencia de tweets en otros idiomas y su influencia sobre los resultados.\
\- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.\
\- Explorar estrategias que aprovechen la complementariedad observada entre los modelos.\
\- Ampliar la evaluación del LLM y realizar pruebas estadísticas para determinar la relevancia de las diferencias observadas.\
