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

Posteriormente incorporé dos notebooks adicionales para completar la evaluación del LLM sobre la totalidad de TEST y TRAIN.

| Notebook | Contenido |
|---|---|
| [01 - Discovery](notebooks/TP3_01_Discovery.ipynb) | Discovery y análisis exploratorio de los datos. |
| [02 - Preprocessing](notebooks/TP3_02_Preprocessing.ipynb) | Limpieza, tratamiento de duplicados y preparación del dataset. |
| [03 - Modelado Supervisado](notebooks/TP3_03_Modelado_Supervisado.ipynb) | Entrenamiento, experimentación, optimización y evaluación sobre TRAIN y TEST. Análisis retrospectivo de los problemas de codificación. |
| [04 - TextBlob](notebooks/TP3_04_TextBlob.ipynb) | Clasificación mediante polaridad y evaluación sobre TRAIN y TEST completos. |
| [05 - LLM](notebooks/TP3_05_LLM.ipynb) | Clasificación inicial mediante GPT-OSS 20B utilizando Groq. |
| [05B - LLM Testeo Completo](notebooks/TP3_05B_LLM_Testeo_Completo.ipynb) | Evaluación del LLM mediante llama.cpp y dos GPU en Kaggle. Procesamiento del 100 % del TEST. |
| [05C - LLM Train Completo](notebooks/TP3_05C_LLM_Train_Completo.ipynb) | Experimentación con llama.cpp y vLLM utilizando una GPU RTX 5090 en Vast.ai. Procesamiento del 100 % del TRAIN. |
| [06 - Comparación Final](notebooks/TP3_06_Comparacion_Final.ipynb) | Evaluación y comparación definitiva de los cuatro modelos sobre TRAIN y TEST completos. Análisis de métricas, aciertos, errores, tiempos de procesamiento y recursos. |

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

Una vez completado el procesamiento de TEST, decidí continuar con la evaluación del LLM sobre TRAIN utilizando otros recursos que me permitieran reducir los tiempos de procesamiento.

### 05C - Evaluación del LLM sobre el TRAIN completo

Para completar la evaluación del LLM sobre TRAIN necesitaba procesar otros 1.075.998 tweets.

Teniendo en cuenta los tiempos de procesamiento obtenidos en Kaggle, decidí alquilar una GPU NVIDIA RTX 5090 de 32 GB mediante Vast.ai.

Inicialmente continué trabajando con llama.cpp, realizando seis pruebas con diferentes configuraciones para evaluar el impacto de la cantidad de solicitudes simultáneas y otros parámetros de inferencia.

La mejor configuración me permitió procesar aproximadamente 14,40 tweets por segundo. Sin embargo, con esta velocidad todavía necesitaba más de 20 horas para completar el procesamiento de TRAIN.

Esto me llevó a investigar otras alternativas y decidí probar vLLM como motor de inferencia, manteniendo GPT-OSS 20B y el mismo prompt de clasificación.

Realicé nuevas pruebas sobre muestras de 1.000 y 10.000 tweets.

| Motor de inferencia | Tweets de la prueba | Tweets por segundo | Tiempo estimado para TRAIN completo |
|---|---:|---:|---:|
| llama.cpp | 1.000 | 14,40 | 20,76 horas |
| vLLM | 1.000 | 97,69 | 3,06 horas |
| vLLM | 10.000 | 150,28 | 1,99 horas |

Con vLLM logré aumentar más de diez veces la velocidad de procesamiento respecto de la mejor configuración que había obtenido con llama.cpp utilizando la misma GPU.

También comparé las predicciones obtenidas mediante ambos motores de inferencia sobre los mismos 1.000 tweets.

| Indicador | Resultado |
|---|---:|
| Accuracy con llama.cpp | 79,20 % |
| Accuracy con vLLM | 80,30 % |
| Coincidencia entre las predicciones | 95,10 % |

Estos resultados me permitieron continuar con vLLM para completar la evaluación.

Implementé nuevamente un procesamiento por bloques, con guardados intermedios y respaldos periódicos en Kaggle, para evitar perder los resultados ante posibles interrupciones.

Finalmente, logré completar el procesamiento de TRAIN.

| Indicador | Resultado |
|---|---:|
| Total de tweets de TRAIN | 1.075.998 |
| Tweets procesados | 1.075.998 |
| Clasificaciones válidas | 1.075.872 |
| Respuestas inválidas | 126 |
| Tweets pendientes de procesamiento | 0 |
| Porcentaje procesado | 100 % |
| Porcentaje de clasificaciones válidas | 99,9883 % |
| Tokens registrados | 227.162.843 |

El procesamiento de los 1.065.998 tweets restantes, luego de la prueba inicial de 10.000 tweets, requirió aproximadamente 1 hora y 58 minutos.

Al igual que en TEST, decidí conservar las respuestas inválidas y considerarlas como casos no acertados para la comparación definitiva.

### Resultado del procesamiento completo del LLM

| Indicador | TRAIN | TEST | Total |
|---|---:|---:|---:|
| Tweets procesados | 1.075.998 | 461.142 | 1.537.140 |
| Clasificaciones válidas | 1.075.872 | 461.127 | 1.536.999 |
| Respuestas inválidas | 126 | 15 | 141 |
| Porcentaje procesado | 100 % | 100 % | 100 % |
| Tokens registrados | 227.162.843 | 97.288.464 | 324.451.307 |

De esta manera, logré completar la evaluación del LLM sobre la totalidad del dataset preprocesado.

Tengo que considerar que, si bien mantuve el mismo modelo y prompt, utilicé diferentes motores de inferencia, formatos del modelo, configuraciones y hardware para realizar las evaluaciones sobre TRAIN y TEST.

## 06 - Comparación de modelos

### Evaluación definitiva sobre TRAIN y TEST

| Modelo | Accuracy TRAIN | Accuracy TEST | F1 Macro TRAIN | F1 Macro TEST |
|---|---:|---:|---:|---:|
| TF-IDF + Regresión Logística | 82,23 % | 81,16 % | 82,23 % | 81,16 % |
| Bag of Words + Naive Bayes | 81,02 % | 79,57 % | 81,02 % | 79,57 % |
| GPT-OSS 20B | 78,39 % | 78,33 % | 78,37 % | 78,28 % |
| TextBlob | 62,36 % | 62,31 % | 62,22 % | 62,18 % |

Regresión Logística obtuvo los mejores resultados tanto en TRAIN como en TEST.

Naive Bayes también obtuvo buenos resultados y logró superar al LLM en ambos conjuntos.

TextBlob presentó las métricas más bajas, aunque prácticamente no encontré diferencias entre sus resultados de TRAIN y TEST.

El orden de los cuatro modelos se mantuvo en ambos conjuntos.

### Diferencias de rendimiento entre TRAIN y TEST

| Modelo | Diferencia de Accuracy | Diferencia de F1 Macro |
|---|---:|---:|
| Regresión Logística | 1,07 pp | 1,07 pp |
| Naive Bayes | 1,45 pp | 1,45 pp |
| GPT-OSS 20B | 0,06 pp | 0,09 pp |
| TextBlob | 0,05 pp | 0,04 pp |

Las diferencias fueron relativamente pequeñas en los cuatro modelos.

En el caso de los modelos supervisados, estas diferencias me permiten observar que el rendimiento obtenido sobre TRAIN se mantiene relativamente cercano al de TEST, aunque esto por sí solo no me permite descartar la existencia de sobreajuste.

En el caso de TextBlob y GPT-OSS 20B, tengo que considerar que no fueron entrenados específicamente sobre TRAIN.

Además de Accuracy y F1 Macro, en la notebook de comparación final analicé Precision Macro, Recall Macro y las matrices de confusión de los modelos sobre ambos conjuntos.

Al analizar las matrices de confusión, observé que Naive Bayes obtuvo el mejor resultado al identificar sentimientos negativos tanto en TRAIN como en TEST. Para los sentimientos positivos, Regresión Logística obtuvo el mejor resultado sobre TRAIN y el LLM sobre TEST.

Para calcular las métricas definitivas del LLM consideré las 141 respuestas inválidas como casos no acertados, manteniendo la totalidad de los registros de cada conjunto.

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

Sobre TRAIN y TEST completos obtuve los siguientes resultados:

| Comparación | TRAIN | TEST |
|---|---:|---:|
| Aciertos del LLM en errores de Regresión Logística | 96.396 | 44.389 |
| Aciertos de Regresión Logística en casos no acertados por el LLM | 137.655 | 57.428 |
| Casos no acertados por los cuatro modelos | 51.819 | 23.218 |
| Aciertos compartidos por los cuatro modelos | 499.551 | 210.773 |
| Tweets donde al menos un modelo acierta | 1.024.179 | 437.924 |

Uno de los resultados que más me llamó la atención fue que el LLM logró acertar en el 50,41 % de los errores de Regresión Logística sobre TRAIN y en el 51,09 % sobre TEST.

También analicé los tweets que solamente uno de los cuatro modelos logró clasificar correctamente.

| Modelo | Aciertos exclusivos TRAIN | Aciertos exclusivos TEST |
|---|---:|---:|
| GPT-OSS 20B | 36.214 | 17.133 |
| TextBlob | 25.814 | 12.020 |
| Regresión Logística | 11.874 | 5.111 |
| Naive Bayes | 9.075 | 3.727 |

A pesar de ocupar el tercer lugar en las métricas generales, el LLM fue el modelo con mayor cantidad de aciertos exclusivos en ambos conjuntos.

También me llamó la atención el aporte de TextBlob, que logró clasificar correctamente 25.814 tweets de TRAIN y 12.020 de TEST en los que los otros tres modelos no acertaron.

### Aporte del LLM a los otros tres modelos

| Indicador | TRAIN | TEST |
|---|---:|---:|
| Tweets donde fallan los otros tres modelos | 88.033 | 40.351 |
| Tweets recuperados por el LLM | 36.214 | 17.133 |
| Porcentaje recuperado | 41,14 % | 42,46 % |
| Tweets donde fallan los cuatro modelos | 51.819 | 23.218 |

En total, el LLM logró clasificar correctamente 53.347 tweets en los que fallaron Naive Bayes, Regresión Logística y TextBlob.

### Aciertos de al menos un modelo

| Modelos considerados | TRAIN | TEST |
|---|---:|---:|
| Los cuatro modelos | 95,18 % | 94,97 % |
| Regresión Logística y GPT-OSS 20B | 91,19 % | 90,79 % |

Me parece interesante que estos comportamientos se mantienen en ambos conjuntos.

Estos resultados me llevan a pensar que podría ser interesante investigar alguna forma de combinar los modelos.

De todas formas, estos porcentajes representan valores máximos teóricos y no el rendimiento de un modelo combinado que haya implementado durante el trabajo.

### Tiempos de procesamiento sobre la muestra común

Durante la comparación inicial también analicé los tiempos necesarios para clasificar los mismos 1.000 tweets.

| Modelo | Tiempo registrado |
|---|---:|
| Naive Bayes | 0,059 segundos |
| Regresión Logística | 0,051 segundos |
| TextBlob | 0,640 segundos |
| GPT-OSS 20B mediante Groq | 455,079 segundos |

En los modelos supervisados incluí los tiempos de vectorización y predicción.

En el caso del LLM, el valor corresponde al tiempo acumulado de las solicitudes realizadas mediante Groq y no necesariamente al tiempo real transcurrido.

Estas mediciones corresponden a la comparación inicial sobre la muestra de 1.000 tweets y no a la evaluación definitiva sobre los conjuntos completos.

### Recursos utilizados por el LLM

| Indicador | TRAIN | TEST |
|---|---:|---:|
| Tokens totales registrados | 227.162.843 | 97.288.464 |
| Tokens de entrada promedio por tweet | 173,58 | 173,59 |
| Tokens de salida promedio por tweet | 37,54 | 37,38 |
| Tokens totales promedio por tweet | 211,12 | 210,97 |
| Tiempo promedio registrado por tweet | 0,81 segundos | 11,14 segundos |
| Tweets con un intento registrado | 1.075.428 | 460.889 |
| Tweets con dos intentos registrados | 570 | 253 |
| Total de solicitudes registradas | 1.076.568 | 461.395 |

El procesamiento completo de TRAIN y TEST representó un consumo registrado de 324.451.307 tokens y 1.537.963 solicitudes.

El procesamiento en paralelo con dos GPU en Kaggle y la utilización de vLLM con una GPU RTX 5090 en Vast.ai me permitieron reducir los tiempos totales de ejecución.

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
- Los tres modelos evaluados en este análisis presentaron un menor rendimiento sobre los textos afectados.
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

Este análisis fue realizado de manera retrospectiva y no lo considero una evaluación independiente de las decisiones tomadas durante el desarrollo.

## Ejecución y organización de los archivos

Desarrollé el trabajo utilizando Python, Google Colab, Kaggle y Vast.ai.

Guardé los datasets procesados, modelos, vectorizadores y resultados intermedios en archivos Parquet, CSV, JSON y Joblib para evitar repetir procesos que requieren mucho tiempo de ejecución.

Utilicé GitHub para compartir el código y los resultados, Google Drive para almacenar los archivos de mayor tamaño, Kaggle para realizar el procesamiento del LLM sobre TEST y Vast.ai para completar el procesamiento sobre TRAIN.

También utilicé Kaggle para realizar respaldos periódicos de los resultados obtenidos durante el procesamiento en Vast.ai.

Los resultados se encuentran disponibles en la carpeta [datos/resultados](datos/resultados/).

### Predicciones y métricas definitivas

| Archivo | Contenido |
|---|---|
| `predicciones_train_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TRAIN. |
| `predicciones_test_supervisados.parquet` | Predicciones de Naive Bayes y Regresión Logística sobre TEST. |
| `predicciones_train_textblob.parquet` | Predicciones de TextBlob sobre TRAIN. |
| `predicciones_test_textblob.parquet` | Predicciones de TextBlob sobre TEST. |
| `predicciones_train_llm.parquet` | Resultados del LLM sobre TRAIN completo. |
| `predicciones_test_llm.parquet` | Resultados del LLM sobre TEST completo. |
| `metricas_tres_modelos_train_test.csv` | Métricas de Naive Bayes, Regresión Logística y TextBlob. |
| `metricas_textblob_train_test.csv` | Métricas de TextBlob sobre ambos conjuntos. |
| `metricas_llm_train.csv` | Métricas del LLM sobre TRAIN. |
| `metricas_llm_test.csv` | Métricas del LLM sobre TEST. |
| `consumo_llm_train.csv` | Consumo de recursos del LLM sobre TRAIN. |
| `consumo_llm_test.csv` | Consumo de recursos del LLM sobre TEST. |
| `resultados_llm_train_invalidos.parquet` | Respuestas inválidas del LLM sobre TRAIN. |
| `resultados_llm_invalidos.parquet` | Respuestas inválidas del LLM sobre TEST. |

### Resultados de la comparación definitiva

| Archivo | Contenido |
|---|---|
| `metricas_comparacion_definitiva.csv` | Métricas de clasificación de los cuatro modelos sobre TRAIN y TEST. |
| `brechas_train_test.csv` | Diferencias de rendimiento entre TRAIN y TEST. |
| `coincidencias_tres_modelos_train_test.csv` | Coincidencias entre Naive Bayes, Regresión Logística y TextBlob sobre ambos conjuntos. |
| `aporte_llm_train_test.csv` | Aporte del LLM en los tweets donde fallan los otros tres modelos. |
| `aciertos_errores_exclusivos_final.csv` | Aciertos y errores exclusivos de cada modelo sobre ambos conjuntos. |
| `coincidencias_lr_llm_final.csv` | Comparación de aciertos y errores entre Regresión Logística y el LLM sobre TRAIN y TEST. |
| `consumo_llm_final.csv` | Estadísticas de consumo del LLM sobre ambos conjuntos. |
| `intentos_llm_final.csv` | Cantidad de intentos registrados sobre TRAIN y TEST. |

También conservé los archivos generados durante las etapas anteriores del trabajo, incluyendo los resultados de la muestra inicial y de la evaluación parcial del LLM.

### Ejecución de la notebook de comparación final

Verifiqué que la notebook 06 puede ejecutarse directamente recuperando los resultados desde GitHub, sin necesidad de acceder a Google Drive, volver a entrenar los modelos ni realizar nuevas consultas al LLM.

Para ejecutarla:

1. Abrir la notebook 06 en Google Colab.
2. Utilizar un entorno de ejecución con CPU.
3. Mantener la variable `USAR_GITHUB = True`.
4. Ejecutar todas las celdas.

La notebook recupera los 24 archivos necesarios, verifica las predicciones, calcula las métricas, genera los gráficos y guarda los ocho archivos CSV correspondientes a los resultados de la comparación definitiva.

Una vez incorporadas las últimas modificaciones, volví a ejecutar la notebook desde un entorno limpio de Colab y verifiqué que los ocho archivos guardados coincidieran con los resultados obtenidos durante la ejecución.

La notebook 05B conserva las ejecuciones realizadas en Kaggle durante las distintas sesiones de procesamiento del LLM sobre TEST.

La notebook 05C conserva las pruebas realizadas en Vast.ai con llama.cpp y vLLM, la ejecución del procesamiento completo de TRAIN, los guardados intermedios, los respaldos y la evaluación de los resultados.

Estas dos notebooks documentan procesos realizados en diferentes sesiones y entornos de ejecución. Para reproducir la comparación final no es necesario repetir el procesamiento completo del LLM.

## Conclusiones

Regresión Logística fue la alternativa que mejores resultados obtuvo en las evaluaciones realizadas sobre TRAIN y TEST.

Me llamó la atención que los modelos supervisados, con una representación relativamente sencilla de los textos, obtuvieran mejores resultados generales que el LLM sobre ambos conjuntos completos.

Sin embargo, el LLM logró acertar en más de la mitad de los errores de Regresión Logística tanto en TRAIN como en TEST y fue el modelo con mayor cantidad de aciertos exclusivos. Esto me lleva a considerar la posibilidad de combinar ambos modelos.

TextBlob, a pesar de obtener las métricas más bajas, también logró acertar en una cantidad importante de tweets en los que los demás modelos se equivocaron.

También pude observar la importancia de las decisiones tomadas durante Discovery y Preprocesamiento. El análisis retrospectivo de los problemas de codificación fue un ejemplo de cómo mejorar la representación de los textos no necesariamente mejora las predicciones.

Otro de los desafíos fue realizar la evaluación del LLM sobre una cantidad tan grande de datos.

Logré completar el procesamiento de TEST utilizando los recursos gratuitos disponibles en Kaggle, con un consumo registrado superior a los 97 millones de tokens.

Para completar el procesamiento de TRAIN recurrí a una GPU RTX 5090 en Vast.ai. Las diferentes pruebas realizadas y la incorporación de vLLM me permitieron aumentar más de diez veces la velocidad de procesamiento respecto de la mejor configuración obtenida con llama.cpp en esa misma GPU.

Finalmente, logré completar la evaluación del LLM sobre los 1.537.140 tweets del dataset preprocesado, con un consumo registrado superior a los 324 millones de tokens.

Si tuviera que elegir uno de los cuatro modelos para implementar una solución a este problema, elegiría Regresión Logística por la combinación de rendimiento, tiempo de procesamiento y recursos necesarios.

## Limitaciones y posibles mejoras

Durante el desarrollo identifiqué diferentes limitaciones:

- Presencia de lenguaje informal, errores ortográficos y posibles problemas de codificación.
- Existencia de sarcasmo, ironía, negaciones y sentimientos mixtos.
- Falta de contexto en algunos tweets.
- Posibles inconsistencias o ambigüedades en las etiquetas originales del dataset.
- Necesidad de asignar un sentimiento positivo o negativo a textos que podrían expresar neutralidad.
- Restricciones de cuota de Groq y de disponibilidad de GPU en Kaggle.
- Necesidad de recurrir a recursos adicionales en Vast.ai para completar el procesamiento del LLM.
- Existencia de 141 respuestas inválidas del LLM.
- Diferencias en los motores de inferencia, formatos del modelo, configuraciones y hardware utilizados para evaluar el LLM sobre TRAIN y TEST.
- Falta de mediciones realizadas bajo las mismas condiciones para comparar los tiempos de procesamiento y el consumo de memoria de todos los modelos.

A medida que fui avanzando en el trabajo surgieron nuevos puntos que me gustaría seguir analizando:

- Unificar los criterios de detección de problemas de codificación utilizados en Discovery y Preprocesamiento.
- Reparar los textos antes de la limpieza y volver a entrenar los modelos para evaluar su impacto.
- Analizar la presencia de tweets en otros idiomas.
- Evaluar la incorporación de características adicionales, como negaciones, menciones y URLs.
- Explorar otras formas de representar los textos mediante embeddings.
- Incorporar modelos preentrenados específicos para el análisis de sentimientos en redes sociales.
- Investigar diferentes formas de combinar los modelos.
- Analizar cómo identificar los casos en los que los modelos tienen menor seguridad en sus predicciones.
- Utilizar el LLM solamente en aquellos casos en los que los modelos supervisados presentan menor seguridad, buscando reducir los recursos necesarios.
- Realizar pruebas estadísticas para evaluar las diferencias observadas entre los modelos.
- Comparar los tiempos de procesamiento bajo condiciones similares.
- Revisar manualmente tweets con posibles inconsistencias o ambigüedades en sus etiquetas.
- Continuar explorando diferentes configuraciones de vLLM y otros modelos de lenguaje para reducir los tiempos de procesamiento y el consumo de recursos.

También tengo que considerar que durante las primeras etapas del desarrollo consulté resultados sobre TEST. Si bien posteriormente utilicé una división interna de TRAIN para la optimización, esta es una limitación metodológica del trabajo.

Un tweet de TEST también fue utilizado para diagnosticar una respuesta truncada del LLM, sin utilizar su etiqueta para ajustar el prompt.

Parte del análisis exploratorio fue ampliado retrospectivamente durante el desarrollo.

Estas aclaraciones son importantes para interpretar correctamente el alcance de los resultados obtenidos.

## Estado del trabajo al momento de la entrega

Completé el entrenamiento de los modelos supervisados utilizando la totalidad del TRAIN y la evaluación de los cuatro modelos sobre TRAIN y TEST completos.

En el caso del LLM, logré procesar los 1.537.140 tweets del dataset preprocesado, obteniendo 1.536.999 clasificaciones válidas y 141 respuestas inválidas.

| Modelo | TRAIN | TEST |
|---|---|---|
| Naive Bayes | Completo | Completo |
| Regresión Logística | Completo | Completo |
| TextBlob | Completo | Completo |
| GPT-OSS 20B | Completo | Completo |

| Indicador | Resultado |
|---|---:|
| Dataset original | 1.600.000 tweets |
| Dataset preprocesado | 1.537.140 tweets |
| TRAIN | 1.075.998 tweets |
| TEST | 461.142 tweets |
| Modelos evaluados sobre ambos conjuntos | 4 |
| Notebooks | 8 |
| Tweets pendientes de procesamiento del LLM | 0 |
| Cobertura de procesamiento del LLM | 100 % |
| Cobertura de clasificación válida del LLM | 99,9908 % |

Actualicé las notebooks, las métricas, las predicciones y los resultados de la comparación final.

Los resultados definitivos quedaron guardados y verificados.

La notebook de comparación final fue ejecutada nuevamente desde un entorno limpio para verificar que pudiera recuperar los archivos necesarios desde GitHub y reproducir los resultados sin necesidad de volver a entrenar los modelos ni ejecutar el LLM.

De esta manera, completé el entrenamiento de los modelos supervisados y la evaluación y comparación de las cuatro alternativas sobre la totalidad del dataset preprocesado.
