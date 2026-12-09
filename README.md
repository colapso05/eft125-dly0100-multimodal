# EFT125 · DLY0100 · Sistema multimodal imagen + texto

Evaluación Final Transversal de **Deep Learning**. Sistema que integra **Fashion-MNIST** (imágenes de
prendas) e **IMDB** (reseñas) en dos etapas: modelos independientes que extraen representaciones y una
fusión que decide.

- Cuaderno ejecutado: `notebooks/EFT125_DLY0100_Multimodal.ipynb` (18 celdas de código, todas con salida).
- Datos: `data/raw/Fashion/` (idx originales) y `data/raw/IMDB Dataset.csv`.
- Figuras: `images/fig_01` a `fig_08`.

## 1. La decisión metodológica que hay que declarar

Fashion-MNIST e IMDB **no están emparejados**: no hay una reseña por prenda. Se construye el par
(imagen *i*, reseña *i*) y se define:

> **producto recomendable = 1** si la prenda es **ropa** (camiseta, pantalón, suéter, vestido, abrigo,
> camisa) **y** la reseña es positiva; si no, 0.

Con esa regla ninguna modalidad sola resuelve la tarea, que es lo que hace medible el aporte de la
fusión. Es una tarea **sintética** y así se reporta en las limitaciones.

## 2. Resultados medidos

| Modelo | Modalidad | Parámetros | Accuracy | F1 | Tiempo |
|---|---|---|---|---|---|
| MLP (mejor activación: ReLU) | imagen | — | 0,8431 | — | 3 s |
| **CNN** | imagen | 242.442 | **0,9074** | **0,9073** | ~3 min |
| RNN simple | texto | 656.705 | 0,8212 | 0,8147 | 0,8 min |
| **LSTM bidireccional** | texto | 722.689 | **0,8626** | **0,8678** | 5,7 min |
| Transformer | texto | 715.009 | 0,8575 | 0,8516 | **3,4 min** |
| **Fusión (concatenación + MLP)** | imagen + texto | — | **0,9072** | **0,8554** | 0,08 min |

**Ganancia de la fusión sobre la mejor modalidad sola: +23,11 puntos de F1.**
La tasa base de la tarea conjunta es 69,9% (responder siempre "no recomendable"): las dos modalidades
sueltas quedan en 69,8% y 74,9%, o sea al nivel del azar informado, y la fusión sube a 90,7%.

| Tarea conjunta | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Solo imagen | 0,6984 | 0,5123 | 0,6165 | 0,5596 |
| Solo texto | 0,7492 | 0,5841 | 0,6705 | 0,6243 |
| **Fusión** | **0,9072** | **0,8295** | **0,8829** | **0,8554** |

## 3. Hallazgos que se defienden con evidencia

1. **La CNN supera al MLP en 6,4 puntos de accuracy** (0,9074 contra 0,8431) con la misma tarea: la
   convolución explota la estructura espacial que el aplanado destruye. Sus errores se concentran en
   pares visualmente vecinos (camiseta/camisa, zapatilla/bota, suéter/abrigo).
2. **Las compuertas de la LSTM valen 4,1 puntos** sobre una RNN simple (0,8626 contra 0,8212): el
   estado oculto sin compuertas olvida el principio de una reseña de 200 tokens.
3. **El Transformer casi empata con la LSTM** (0,8575 contra 0,8626 de accuracy, medio punto) y
   entrena **40% más rápido** (3,4 contra 5,7 minutos), porque paraleliza la secuencia en vez de
   recorrerla paso a paso.
4. **ReLU y tanh empatan** en el clasificador pequeño (0,8431 contra 0,8419); sigmoid queda 1,5 puntos
   abajo por saturación. Reportarlo así es más útil que decir que ReLU gana.
5. **La fusión supera a cada modalidad sola por 23,11 puntos de F1**, y no por suerte: el problema está
   construido para que ninguna rama baste.

## 4. Limitaciones

- **Datasets no emparejados**: la etiqueta conjunta es una regla nuestra, no un dato real.
- **El sentimiento es de películas**, no de productos de moda.
- **Fusión tardía**: se combinan representaciones ya aprendidas; no hay entrenamiento de extremo a
  extremo.
- **`maxlen = 200` cubre completa al 59,1% de las reseñas**: el resto se trunca, y es la razón por la
  que la RNN simple pierde tanto recall.
- **Una sola semilla por configuración**: la diferencia de medio punto entre LSTM y Transformer es
  demasiado chica para afirmar que una es mejor sin repetir con tres semillas.
- **Fusión tardía**: se combinan representaciones ya aprendidas, no hay entrenamiento de extremo a
  extremo.

## 5. Mejoras propuestas

Datos emparejados reales; fusión por atención para aprender el peso de cada modalidad; fine-tuning de
DistilBERT en lugar de entrenar texto desde cero; aumento de datos en imagen; subword tokenization.

## 6. Reproducir

Los datasets entregados por el docente están en `data/raw/` como archivos comprimidos. Hay que
descomprimirlos ahí mismo, porque el cuaderno busca las carpetas ya extraídas:

```bash
cd data/raw
unzip Fashion.zip                  # crea Fashion/ con los cuatro archivos idx
unzip "IMDB Dataset.csv.zip"       # crea IMDB Dataset.csv
cd ../..
```

Después:

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/EFT125_DLY0100_Multimodal.ipynb
```

Tiempo de ejecución completa: **~32 minutos en CPU**. El cuaderno entrena con el dataset completo
(60.000 imágenes de Fashion-MNIST y 40.000 reseñas para entrenamiento, 10.000 para test).

## 7. Estructura del repositorio

```
notebooks/EFT125_DLY0100_Multimodal.ipynb   cuaderno ejecutado (entregable principal)
data/raw/                                   datasets comprimidos tal como los entregó el docente
images/                                     las 9 figuras que genera el cuaderno
README.md                                   este informe
requirements.txt
```
