# Predicción de geología de pozos (ROGII) — proyecto integrador

Competencia de Kaggle: **ROGII - Wellbore Geology Prediction** (cerrada; envíos tardíos).
Integrante y usuario de Kaggle: Rosario Rodolfo Luna Ortiz — `rosariolunaortiz`

Estructura del repositorio:

```
README.md            este reporte
LICENSE              MIT
requirements.txt     versiones exactas (Python 3.14)
datos/descargar.py   descarga los datos con la API de Kaggle
libretas/            01 exploración, 02 validación y línea base, 03 modelos, 04 envío final
src/                 código reutilizable (vecinos, predicción base, modelo residual, validación)
experimentos.csv     bitácora de experimentos
resultados_hiperparametros.csv   búsqueda de hiperparámetros del modelo residual
leaderboard/         capturas y tabla del leaderboard privado
```

## 1. El problema

Cada pozo horizontal tiene una trayectoria (MD, X, Y, Z), una señal de rayos gamma (GR) y un valor
de **TVT** (true vertical thickness), que indica en qué posición de la columna de capas geológicas
va el pozo. El TVT se conoce hasta un punto llamado Prediction Start (PS), guardado en
`TVT_input`. Hay que predecir el TVT, pie por pie, **después** del PS (la "cola") para pozos
ocultos. Cada pozo trae además un pozo vertical de referencia (typewell) con TVT, GR y nombre de
la capa.

La métrica es el **RMSE** de `TVT real - TVT predicho` sobre todos los puntos de la cola. Tiene
sentido porque se mide en pies (la unidad del TVT) y, al elevar al cuadrado, castiga más los
errores grandes, que son los que sacarían al pozo de la capa que se quiere perforar. Su riesgo es
que unos pocos pozos con error enorme dominan el resultado.

Es una competencia de código: se envía desde una libreta de Kaggle sin internet y el archivo se
llama `submission.csv`. El descriptivo de la tarea está en el archivo `.pptx` que viene con los datos.

## 2. Los datos

Todo esto se calculó en `libretas/01-exploracion.ipynb` con los 773 pozos de train:

- **La cola es lo grande.** En promedio es el 73 % del pozo (unos 4900 pies), y el tramo conocido
  mide unos 1700 pies. Hay que extrapolar mucho más de lo que se conoce.
- El prefijo conocido es contiguo y `TVT_input` coincide con `TVT` en todos los pozos, así que el
  PS es el último valor conocido.
- **TVT = C + ANCC - Z.** La desviación estándar por pozo de `TVT + Z - ANCC` es ≈ 0.007, así que
  la fórmula se cumple. Predecir el TVT equivale a predecir cómo cambia la superficie ANCC bajo
  la cola. Esto llevó a usar pozos vecinos.
- ANCC y las otras superficies solo existen en train, no en test: sirven para los vecinos, no
  como atributos directos.
- **Al GR le falta en promedio el 29 %** (entre 1 % y 80 % según el pozo).
- Con la línea base (TVT constante) el RMSE es 15.91. Los 10 peores pozos aportan el 19 % del
  error cuadrático y los 3 peores el 8.5 %: hay concentración moderada, por eso se valida por pozo.

## 3. La validación

Cada pozo de train trae el mismo corte que en test (TVT conocido hasta el PS, cola oculta). Se
evalúa el RMSE global sobre la cola de cada pozo, igual que la competencia. Para evitar fugas:

- Los vecinos de un pozo nunca incluyen al propio pozo (leave-one-well-out).
- El modelo residual se valida con **GroupKFold de 5 particiones por pozo**: ningún pozo ve sus
  propias etiquetas.
- Los atributos solo usan lo que también existe en test (X, Y, Z, MD y el tramo conocido).
- Los modelos se eligieron con la validación local, no con el leaderboard. Solo se hicieron
  3 envíos.

Validación local contra el leaderboard (`libretas/02-validacion-y-linea-base.ipynb`):

| Modelo | RMSE validación local | LB público | LB privado |
|---|---|---|---|
| Línea base: TVT constante | 15.91 | – | – |
| Escalón 1: estructura plana | 107.50 | 104.67 | 106.49 |
| Escalón 2: vecinos IDW | 13.77 | 13.51 | 13.29 |
| Escalón 3: vecinos + GBM residual | 13.02 | 12.70 | 12.35 |

La validación local y el leaderboard ordenan igual los modelos, y la mejora del escalón 2 al 3 es
parecida en las tres medidas (0.75 local, 0.81 público, 0.94 privado). En los escalones 2 y 3 el
leaderboard sale 0.3 a 0.7 puntos mejor que la validación local. Dos posibles causas, que no
verificamos: los pozos ocultos podrían ser algo más fáciles que el promedio de train, y el modelo
final se entrena con el 100 % de los pozos mientras que cada partición de la validación entrena
con el 80 %.

## 4. La línea base y la ruta de mejora

Detalle en `experimentos.csv` y `libretas/03-modelos.ipynb`.

| # | Idea | RMSE validación | Resultado |
|---|---|---|---|
| 1 | TVT constante (línea base) | 15.91 | base |
| 2 | Estructura plana (TVT_last + Z_last - Z) | 107.50 | empeora (LB 106.49) |
| 3 | Extrapolar la pendiente del TVT | ≥ 32.7 | empeora |
| 4 | Vecinos IDW, un solo factor 0.25 | 13.82 | mejora |
| 5 | Vecinos IDW, pesos 0.3 (Z) y 0.3 (vecinos) | 13.77 | mejora (LB 13.29) |
| 6 | Vecinos con ajuste de plano local | 895 | falla: extrapola mal |
| 7 | Alinear GR de la cola con el typewell | 12.70 vs 12.66 sin GR | no mejora |
| 8 | Alinear GR de la cola con el GR previo al PS | 12.91 vs 12.66 sin GR | no mejora |
| 9 | Vecinos + GBM residual (shrink 0.75) | 13.02 | mejora (LB 12.35) |
| 10 | Búsqueda de hiperparámetros del GBM | 13.00 a 13.15 | sin mejora real |

Notas: los experimentos 7 y 8 se evaluaron sobre 155 pozos (uno de cada 5), por eso su
referencia es 12.66 y no 13.77. El experimento 9 se midió primero en una muestra (13.16) y la
validación completa de la libreta 02 da 13.02. En el experimento 5, los pesos por mínimos
cuadrados daban 13.75; con los redondeados a 0.3 da 13.77.

**Qué no funcionó y por qué creemos que pasó.** Extrapolar la tendencia del TVT empeora porque el
pozo mantiene el TVT casi constante. La alineación de GR por ventanas independientes empeoró
porque el GR es casi periódico (varias posiciones se ven parecidas) y cada ventana elegía el
desplazamiento por separado; los métodos buenos fuerzan continuidad entre ventanas. En la
búsqueda de hiperparámetros, las ocho configuraciones quedan entre 13.00 y 13.15, y la mejor
gana solo 0.03 a la actual, menos que la diferencia local vs leaderboard; más capacidad (profundidad 6,
400 iteraciones) empeora.

## 5. El modelo final

1. **Predicción base con vecinos.** Con los pozos de train se arma una nube de puntos (X, Y, ANCC).
   Para cada punto de la cola se estima ANCC con un promedio ponderado por distancia (IDW) de los
   12 vecinos más cercanos de **otros** pozos, con peso 1/(distancia² + 100). La predicción es
   `TVT_ultimo + 0.3 * (Z_ultimo - Z) + 0.3 * (cambio de ANCC estimado)`.
2. **Modelo residual.** Un `HistGradientBoostingRegressor` (200 iteraciones, tasa 0.05,
   profundidad 4, mínimo 200 muestras por hoja, regularización L2 1.0, `random_state=0`) aprende
   el error que deja el paso 1. Atributos: distancia recorrida desde el PS, `Z_ultimo - Z`, la
   corrección de los vecinos, pendientes de TVT y de Z en los últimos 300 pies conocidos, seno y
   coseno del azimut, largo de la cola y del prefijo, y `dz/(distancia+1)`.
3. **Corrección encogida.** Se suma solo el 75 % de lo que predice el modelo residual (shrink
   0.75), porque con 1.0 el error sube.

Los hiperparámetros se eligieron a mano; la búsqueda de la libreta 03 confirmó que la
configuración actual está dentro de 0.03 de la mejor. **Tiempo:** el pipeline completo (vecinos,
entrenamiento con los 773 pozos y predicción) tarda unos 28 segundos en Codespaces.

## 6. El resultado

- Envío final: **privado 12.350, público 12.702**.
- Lugar equivalente (puntaje privado en la tabla privada final): **4281 de 6125 equipos**, es
  decir, dentro del 69.9 % superior (por debajo de la mediana).
- Capturas en `leaderboard/`: la tabla del leaderboard privado (descargada el 3 de diciembre de
  2026) y la pestaña de envíos.

## 7. Qué haríamos con más tiempo

- Una alineación de GR con continuidad (programación dinámica tipo Viterbi o un HMM): fija la
  trayectoria completa en vez de elegir cada ventana por separado. Es la dirección de las
  soluciones mejor ubicadas, que usan alineación del pozo completo.
- Rellenar y suavizar los huecos del GR antes de usarlo.
- Modelos de pozo completo (CNN 1D) y ensamble.
- Revisar los pozos que más error aportan.

Ideas leídas (solo ideas, no usamos código de ellas):
[reporte del puesto 192](https://zenn.dev/fusic/articles/240bd206835c53) y
[alineación estratigráfica sin fugas](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT/).

## 8. Equipo y uso de IA

**Equipo:** Rosario Rodolfo Luna Ortiz (individual)

**Uso de IA declarado.** Se usó Claude (Anthropic) como asistente. Ayudó a plantear la ruta por
escalones, a escribir el código de `src/` y de las libretas, a interpretar los resultados y a
redactar este reporte. Los modelos se eligieron con la validación local por pozo, y las
ejecuciones y los envíos a Kaggle se hicieron desde la cuenta de Rosario Rodolfo Luna Ortiz.

## 9. Cómo reproducirlo

Requisitos: Python 3.14 (con el que se probó), cuenta de Kaggle con las reglas de la competencia
aceptadas y un token de API (https://www.kaggle.com/settings/api). **No guardes el token en ningún
archivo del repositorio.**

```bash
git clone https://github.com/rosariorodolfolunaortiz21/LUNA_ORTIZ-PROYECTO-FINAL-RECONOCIMINETO-DE-PATRONES.git
cd LUNA_ORTIZ-PROYECTO-FINAL-RECONOCIMINETO-DE-PATRONES
pip install -r requirements.txt
export KAGGLE_API_TOKEN=<tu_token>
python3 datos/descargar.py
python3 -m src.generar_submission
```

El archivo queda en `salida/submission.csv` (14151 filas). Las libretas se pueden volver a correr
con `python3 -m jupyter nbconvert --to notebook --execute --inplace libretas/NN-nombre.ipynb`.

El envío de 12.350 se hizo con una libreta de Kaggle equivalente a `src/` (el mismo método en una
sola celda). Como el modelo usa scikit-learn, el resultado exacto puede variar levemente con la
versión y la semilla.