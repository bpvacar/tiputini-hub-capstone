# Resultados del pilot — BirdNET vs adaptacion local en aves amazonicas

*Generado automaticamente por `src/report.py`. 113 grabaciones, 6 especies.*

> **Este documento describe un pilot exploratorio.** No es un benchmark de Yasuni ni de la Amazonia. Ver [Limitaciones](#limitaciones) antes de citar cualquier numero.

## Resumen

| Metrica / experimento                                 | Resultado                                                         |
| ----------------------------------------------------- | ----------------------------------------------------------------- |
| Dataset                                               | 113 grabaciones, 6 especies, 106.4 min de audio                   |
| Modelo BirdNET                                        | BirdNET\_GLOBAL\_6K\_V2.4\_Model\_FP32.tflite (v2.4, 6522 clases) |
| BirdNET macro F1 (presence, tau=0.25)                 | 0.867                                                             |
| BirdNET macro F1 (top-1 open)                         | 0.825 \[IC95 0.76–0.88]                                           |
| BirdNET macro F1 (top-1 restricted)                   | 0.867 \[IC95 0.81–0.92]                                           |
| Mejor especie                                         | Cyanocorax violaceus (F1=0.966, n=15)                             |
| Peor especie                                          | Cacicus cela (F1=0.500, recall=0.333, n=18)                       |
| BirdNET F1 — clean                                    | 0.913 (n=41)                                                      |
| BirdNET F1 — insects                                  | 0.691 (n=26)                                                      |
| BirdNET F1 — rain                                     | 0.417 (n=8)                                                       |
| BirdNET F1 — overlap                                  | 0.860 (n=23)                                                      |
| Mejor clasificador local                              | Logistic Regression: macro F1 0.921 \[IC95 0.80–1.00]             |
| Ventaja local vs BirdNET (mismo espacio de etiquetas) | +0.064 macro F1                                                   |
| Cruce aprox. (grabaciones/especie)                    | \~5 (separado por ±1SD)                                           |

## 1. BirdNET off-the-shelf

En esta muestra preliminar, BirdNET 2.4 alcanzo **macro F1 = 0.867** (micro F1 = 0.888) con el protocolo `presence` y umbral 0.25, sobre 113 grabaciones de 6 especies.

Las 6 especies del pilot si estan entre las 6522 clases de BirdNET, de modo que ningun fallo se explica por ausencia de la clase.

### Por especie

| species              | n  | tp | fp | fn | precision | recall | f1    |
| -------------------- | -- | -- | -- | -- | --------- | ------ | ----- |
| Cyanocorax violaceus | 15 | 14 | 0  | 1  | 1.000     | 0.933  | 0.966 |
| Lipaugus vociferans  | 20 | 18 | 0  | 2  | 1.000     | 0.900  | 0.947 |
| Megascops choliba    | 20 | 18 | 0  | 2  | 1.000     | 0.900  | 0.947 |
| Tinamus major        | 20 | 18 | 0  | 2  | 1.000     | 0.900  | 0.947 |
| Ramphastos tucanus   | 20 | 17 | 1  | 3  | 0.944     | 0.850  | 0.895 |
| Cacicus cela         | 18 | 6  | 0  | 12 | 1.000     | 0.333  | 0.500 |

El rendimiento vario sustancialmente entre especies: de **0.97** en *Cyanocorax violaceus* a **0.50** en *Cacicus cela* (0.47 de diferencia en F1).
El fallo en *Cacicus cela* es de **recall**, no de precision (P=1.00, R=0.33): cuando BirdNET la nombra acierta, pero la mayoria de las veces no la nombra. Ese es justamente el modo de fallo que las evaluaciones basadas solo en revisar detecciones no pueden ver.

## 2. Sensibilidad al umbral de confianza

| threshold | macro\_precision | macro\_recall | macro\_f1 | n\_accepted\_detections |
| --------- | ---------------- | ------------- | --------- | ----------------------- |
| 0.100     | 0.975            | 0.883         | 0.923     | 2169                    |
| 0.250     | 0.991            | 0.803         | 0.867     | 1275                    |
| 0.500     | 0.986            | 0.709         | 0.795     | 883                     |
| 0.750     | 0.983            | 0.632         | 0.728     | 696                     |
| 0.900     | 0.833            | 0.447         | 0.534     | 515                     |

La precision se mantiene alta en todo el rango (0.83–0.99) mientras el recall cae de 0.88 (tau=0.1) a 0.45 (tau=0.9). Es decir: **en este corpus el umbral compra poca precision y cuesta mucho recall.**

Este barrido es **descriptivo**. No se eligio un umbral optimo con estos datos; hacerlo seria seleccionar sobre el mismo conjunto con el que se reporta. El umbral primario 0.25 se fijo a priori porque es el default del software BirdNET-Analyzer.

## 3. Condiciones acusticas

> **Etiquetas heuristicas, no anotacion experta.** Se derivan de descriptores de la senal (spectral flatness, energia 4–11 kHz y su estabilidad, ACI) mediante cortes por percentil dentro de este mismo corpus. Nadie escucho el audio. Sirven para demostrar el analisis; no para afirmar que BirdNET falla con lluvia.

| condition    | n  | n\_species | precision | recall | f1    | top1\_open\_accuracy |
| ------------ | -- | ---------- | --------- | ------ | ----- | -------------------- |
| clean        | 41 | 6          | 1.000     | 0.872  | 0.913 | 0.707                |
| other\_noise | 15 | 5          | 1.000     | 0.817  | 0.871 | 0.733                |
| overlap      | 23 | 5          | 1.000     | 0.800  | 0.860 | 0.826                |
| insects      | 26 | 4          | 0.700     | 0.682  | 0.691 | 0.808                |
| rain         | 8  | 4          | 0.500     | 0.375  | 0.417 | 0.500                |

* `insects`: F1 0.691, -0.223 respecto a `clean` (0.913). (n=26)

* `rain`: F1 0.417, -0.497 respecto a `clean` (0.913). **n=8, demasiado pequeno para interpretar**

* `overlap`: F1 0.860, -0.053 respecto a `clean` (0.913). (n=23)

La direccion es consistente con la hipotesis de que la complejidad acustica amazonica degrada a BirdNET, pero con estos n y con etiquetas heuristicas es una **senal, no una medicion**.

## 4. BirdNET vs clasificador local sobre embeddings

Split: StratifiedGroupKFold agrupado por **recording\_id** (grabacion original), objetivo test\_size=30% -> 76 grabaciones de train / 37 de test (33% real). Ninguna ventana de 3 s de una misma grabacion original aparece en train y test a la vez, asi que el clasificador local no puede memorizar la grabacion en lugar de la especie. La fraccion real se desvia del objetivo porque los grupos son de tamano desigual y no se pueden partir.

Entrenamiento sobre 476 ventanas de 3 s (tope 20 por grabacion); evaluacion a nivel de **grabacion**, promediando las probabilidades de sus ventanas. Sin tuning de hiperparametros.

| model                                    | label\_space          | macro\_f1 | ci\_low | ci\_high | accuracy | n\_test\_recordings |
| ---------------------------------------- | --------------------- | --------- | ------- | -------- | -------- | ------------------- |
| BirdNET embeddings + Logistic Regression | cerrado (6 clases)    | 0.921     | 0.795   | 1.000    | 0.919    | 37                  |
| BirdNET embeddings + Linear SVM          | cerrado (6 clases)    | 0.920     | 0.785   | 1.000    | 0.919    | 37                  |
| BirdNET off-the-shelf (restricted)       | cerrado (6 clases)    | 0.857     | 0.712   | 0.943    | 0.784    | 37                  |
| BirdNET off-the-shelf (open)             | abierto (6522 clases) | 0.825     | 0.667   | 0.915    | 0.730    | 37                  |

> **Los dos modelos no resuelven el mismo problema.** BirdNET off-the-shelf (`open`) elige entre 6522 clases sin saber que el problema tiene 6; el clasificador local solo puede responder una de esas 6. La comparacion honesta es contra BirdNET `restricted`, que iguala el espacio de etiquetas. Aun asi el local conserva una ventaja de informacion: sabe que el mundo tiene solo 6 especies posibles.

La adaptacion local **mejoro** el macro F1: 0.857 → 0.921 (+0.064).
Los intervalos de confianza bootstrap **se solapan**, asi que con este tamano de muestra la diferencia no es distinguible del ruido. Reportarla como tendencia, no como superioridad demostrada.

### Robustez: split agrupado por `observer`

Un split mas estricto: se dejan fuera recordistas completos, no solo grabaciones. Si la ventaja local viniera de reconocer al recordista o su equipo, aqui deberia desaparecer.

| model                                    | macro\_f1 | accuracy | n\_train\_recordings | n\_test\_recordings |
| ---------------------------------------- | --------- | -------- | -------------------- | ------------------- |
| BirdNET embeddings + Linear SVM          | 0.940     | 0.944    | 59                   | 54                  |
| BirdNET embeddings + Logistic Regression | 0.884     | 0.889    | 59                   | 54                  |
| BirdNET off-the-shelf (restricted)       | 0.832     | 0.796    | 0                    | 54                  |
| BirdNET off-the-shelf (open)             | 0.806     | 0.722    | 0                    | 54                  |

## 5. Cuanta supervision local hace falta

| model                                    | n\_per\_species | mean\_macro\_f1 | std\_macro\_f1 | n\_runs |
| ---------------------------------------- | --------------- | --------------- | -------------- | ------- |
| BirdNET embeddings + Linear SVM          | 2               | 0.629           | 0.114          | 5       |
| BirdNET embeddings + Linear SVM          | 3               | 0.814           | 0.069          | 5       |
| BirdNET embeddings + Linear SVM          | 5               | 0.902           | 0.030          | 5       |
| BirdNET embeddings + Linear SVM          | 8               | 0.909           | 0.014          | 5       |
| BirdNET embeddings + Linear SVM          | 10              | 0.910           | 0.014          | 5       |
| BirdNET embeddings + Logistic Regression | 2               | 0.807           | 0.090          | 5       |
| BirdNET embeddings + Logistic Regression | 3               | 0.812           | 0.068          | 5       |
| BirdNET embeddings + Logistic Regression | 5               | 0.872           | 0.047          | 5       |
| BirdNET embeddings + Logistic Regression | 8               | 0.886           | 0.022          | 5       |
| BirdNET embeddings + Logistic Regression | 10              | 0.916           | 0.020          | 5       |

Test fijo de 37 grabaciones; referencia BirdNET `restricted` = 0.857. Cada punto es la media sobre 5 submuestreos.

* **Linear SVM**: iguala a BirdNET con \~**5 grabaciones/especie** (F1 0.902 ±0.030), y la banda ±1SD queda por encima de la referencia.

* **Logistic Regression**: cruza nominalmente en 5 grabaciones/especie, pero la banda ±1SD toca la referencia. No es un cruce solido.

**Estimacion pilot: del orden de 5 grabaciones etiquetadas por especie.** No es un punto de cruce establecido — el rango probado llega solo a 10 por especie y las bandas se solapan. Lo defendible es la forma de la curva: la mayor parte de la ganancia aparece muy temprano y luego se aplana.

## Limitaciones

1. **Tamano de muestra.** 113 grabaciones, 6 especies, 113 en el test held-out. Los intervalos bootstrap son anchos y varias comparaciones no se distinguen del ruido.

2. **Grabaciones focales, no soundscapes.** Este corpus es de ciencia ciudadana: alguien apunto el microfono a un ave que estaba oyendo. Un grabador autonomo en Tiputini produce audio continuo donde el ave suele estar lejos, tapada y sin que nadie encuadre nada. Metcalf et al. (2025) reportan PR-AUC de 0.07 y recall medio de 0.08 evaluando BirdNET contra 14 705 vocalizaciones anotadas por expertos en la Amazonia brasilena. **El F1 alto de este pilot mide una tarea mas facil, no contradice ese resultado.** Es el sesgo mas importante de todo el documento.

3. **Sesgo del corpus.** Las grabaciones de iNaturalist favorecen especies llamativas, sonoras y accesibles, y a individuos que estaban vocalizando claramente. Nada de eso representa la deteccion en un punto de PAM.

4. **Leakage de preentrenamiento.** BirdNET se entreno con Xeno-canto y Macaulay. Se uso iNaturalist precisamente para reducir el solape, pero algunas personas suben la misma grabacion a varias plataformas, asi que no puede descartarse.

5. **Open-set vs closed-set.** Ya discutido arriba: el clasificador local resuelve un problema de 6 clases; BirdNET, uno de 6522.

6. **Domain shift geografico.** El bounding box cubre la Amazonia occidental y central, no Yasuni. Los dialectos regionales de canto son reales y no estan controlados.

7. **Un solo split.** Los numeros principales vienen de una particion (con un chequeo de robustez agrupado distinto). Una validacion cruzada agrupada completa daria intervalos mas honestos.

8. **Condiciones acusticas heuristicas.** Sin validar contra escucha experta.

**Este pilot no puede establecer el rendimiento de BirdNET en la Amazonia.** Establece que la maquinaria funciona y que las diferencias entre especies y entre condiciones son medibles.

## Implicaciones para la tesis propuesta

El pilot sostiene que el diseno de tres modelos es ejecutable a mayor escala:

* **BirdNET off-the-shelf** corre sobre 106 min de audio en \~43 s en un portatil Apple Silicon, sin GPU. Escalar a cientos de horas de PAM es cuestion de tiempo de CPU, no de infraestructura.

* **Los embeddings son accesibles** y una cabeza lineal entrena en segundos. El cuello de botella de la tesis sera la **anotacion experta**, no el computo — que es exactamente lo que la curva de aprendizaje mide.

* **La curva de aprendizaje funciona como instrumento** y ya muestra la forma esperada: ganancia rapida al principio, meseta despues.

* **El analisis por condicion acustica discrimina**, lo que justifica invertir en anotacion real de condiciones en el corpus de Tiputini.

Lo que hay que cambiar para la tesis, en orden de importancia:

1. **Soundscapes anotados por expertos de Tiputini**, no grabaciones focales. Es el cambio que mas movera los numeros, y a la baja.

2. **Anotar el test set antes y con independencia de BirdNET**, para poder medir falsos negativos.

3. **Hold-out por grabador/dia/sitio**, no por grabacion.

4. **20–40 especies focales** elegidas para cruzar los contrastes (paseriforme vs no, frecuencia alta vs baja, mucho vs poco material de referencia, dentro vs fuera del vocabulario de BirdNET).

5. **Anotacion real de condiciones acusticas** en vez de heuristicas.

## Figuras

* `results/figures/fig0_dataset_overview.png`

* `results/figures/fig1_birdnet_f1_by_species.png`

* `results/figures/fig2_threshold_sweep.png`

* `results/figures/fig2b_threshold_sweep_top1_open.png`

* `results/figures/fig3_f1_by_condition.png`

* `results/figures/fig4_model_comparison.png`

* `results/figures/fig5_learning_curve.png`

* `results/figures/fig_confidence_distribution.png`

* `results/figures/fig_confusion_birdnet_open.png`

* `results/figures/fig_confusion_birdnet_restricted.png`

* `results/figures/fig_confusion_local.png`

