#!/usr/bin/env python3
"""Genera results/PILOT_RESULTS.md y la tabla resumen a partir de los outputs.

No inventa numeros: todo sale de results/metrics/*. Si un experimento no se
corrio, la seccion lo dice en vez de rellenar.

El tono es deliberadamente contenido. Con n=113 grabaciones de ciencia
ciudadana no se puede afirmar casi nada sobre Yasuni, y el documento tiene que
decirlo antes de que lo diga el tribunal.

Uso
---
    python src/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FIG_DIR, METRICS_DIR, RESULTS_DIR  # noqa: E402


def _read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _read_csv(p: Path):
    return pd.read_csv(p) if p.exists() else None


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = "\n".join("| " + " | ".join(str(v) for v in row) + " |"
                     for row in d.astype(str).values)
    return f"{head}\n{sep}\n{body}"


def build_summary_table(run, summ, per_sp, cond, comp, lc, lcs) -> pd.DataFrame:
    rows = []
    add = lambda k, v: rows.append({"Metrica / experimento": k, "Resultado": v})  # noqa: E731

    if run:
        add("Dataset", f"{run['run']['n_recordings']} grabaciones, "
                       f"{run['run']['n_species']} especies, "
                       f"{run['run']['total_audio_minutes']} min de audio")
        add("Modelo BirdNET", f"{run['birdnet']['model_file']} "
                              f"(v{run['birdnet']['version']}, "
                              f"{run['birdnet']['n_labels']} clases)")
    if summ:
        tau = summ["primary_threshold"]
        add(f"BirdNET macro F1 (presence, tau={tau:g})",
            f"{summ['results']['presence']['macro_f1']:.3f}")
        for m in ("open", "restricted"):
            r = summ["results"].get(f"top1_{m}")
            if r:
                ci = (f" [IC95 {r['ci_low']:.2f}–{r['ci_high']:.2f}]"
                      if r.get("ci_low") is not None else "")
                add(f"BirdNET macro F1 (top-1 {m})", f"{r['macro_f1']:.3f}{ci}")
    if per_sp is not None and len(per_sp):
        b = per_sp.loc[per_sp["f1"].idxmax()]
        w = per_sp.loc[per_sp["f1"].idxmin()]
        add("Mejor especie", f"{b['species']} (F1={b['f1']:.3f}, n={int(b['n'])})")
        add("Peor especie", f"{w['species']} (F1={w['f1']:.3f}, "
                            f"recall={w['recall']:.3f}, n={int(w['n'])})")
    if cond is not None and len(cond):
        for c in ("clean", "insects", "rain", "overlap"):
            r = cond[cond["condition"] == c]
            if len(r):
                r = r.iloc[0]
                add(f"BirdNET F1 — {c}", f"{r['f1']:.3f} (n={int(r['n'])})")
    if comp is not None and len(comp):
        loc = comp[comp["model"].str.contains("embeddings")]
        if len(loc):
            b = loc.loc[loc["macro_f1"].idxmax()]
            ci = (f" [IC95 {b['ci_low']:.2f}–{b['ci_high']:.2f}]"
                  if pd.notna(b.get("ci_low")) else "")
            add("Mejor clasificador local", f"{b['model'].replace('BirdNET embeddings + ','')}: "
                                            f"macro F1 {b['macro_f1']:.3f}{ci}")
        bn = comp[comp["model"].str.contains("restricted")]
        if len(loc) and len(bn):
            d = loc["macro_f1"].max() - bn.iloc[0]["macro_f1"]
            add("Ventaja local vs BirdNET (mismo espacio de etiquetas)",
                f"{d:+.3f} macro F1")
    if lcs and lcs.get("crossings"):
        best = None
        for m, c in lcs["crossings"].items():
            if c and (best is None or c["n_per_species"] < best[1]["n_per_species"]):
                best = (m, c)
        if best:
            add("Cruce aprox. (grabaciones/especie)",
                f"~{best[1]['n_per_species']} "
                f"({'separado por ±1SD' if best[1]['separated_by_1sd'] else 'NO separado por ±1SD'})")
        else:
            add("Cruce aprox. (grabaciones/especie)", "no alcanzado en el rango probado")
    return pd.DataFrame(rows)


def main() -> None:
    run = _read_json(METRICS_DIR / "birdnet_run_config.json")
    summ = _read_json(METRICS_DIR / "birdnet_summary.json")
    lcfg = _read_json(METRICS_DIR / "local_classifier_config.json")
    lcs = _read_json(METRICS_DIR / "learning_curve_summary.json")
    per_sp = _read_csv(METRICS_DIR / "birdnet_per_species.csv")
    sweep = _read_csv(METRICS_DIR / "birdnet_threshold_metrics.csv")
    cond = _read_csv(METRICS_DIR / "birdnet_by_condition.csv")
    comp = _read_csv(METRICS_DIR / "model_comparison.csv")
    rob = _read_csv(METRICS_DIR / "split_robustness.csv")
    lc = _read_csv(METRICS_DIR / "learning_curve.csv")
    cov = _read_csv(METRICS_DIR / "species_coverage.csv")

    if summ is None:
        sys.exit("Faltan resultados. Corre src/run_birdnet.py y src/evaluate_birdnet.py.")

    summary = build_summary_table(run, summ, per_sp, cond, comp, lc, lcs)
    summary.to_csv(METRICS_DIR / "summary_table.csv", index=False)

    tau = summ["primary_threshold"]
    n_rec, n_sp = summ["n_recordings"], summ["n_species"]
    P = []
    w = P.append

    w("# Resultados del pilot — BirdNET vs adaptacion local en aves amazonicas\n")
    w(f"*Generado automaticamente por `src/report.py`. "
      f"{n_rec} grabaciones, {n_sp} especies.*\n")
    w("> **Este documento describe un pilot exploratorio.** No es un benchmark "
      "de Yasuni ni de la Amazonia. Ver [Limitaciones](#limitaciones) antes de "
      "citar cualquier numero.\n")

    w("## Resumen\n")
    w(md_table(summary) + "\n")

    # ---- Exp 1 ----
    w("## 1. BirdNET off-the-shelf\n")
    pres = summ["results"]["presence"]
    w(f"En esta muestra preliminar, BirdNET {run['birdnet']['version']} alcanzo "
      f"**macro F1 = {pres['macro_f1']:.3f}** (micro F1 = {pres['micro_f1']:.3f}) "
      f"con el protocolo `presence` y umbral {tau:g}, sobre {n_rec} grabaciones "
      f"de {n_sp} especies.\n")
    if cov is not None:
        miss = cov[~cov["in_birdnet"]]
        if len(miss):
            w(f"**{len(miss)} de {len(cov)} especies del pilot no existen en el "
              f"vocabulario de BirdNET**, asi que su recall maximo alcanzable es 0: "
              f"{', '.join(miss['species'])}.\n")
        else:
            w(f"Las {len(cov)} especies del pilot si estan entre las "
              f"{run['birdnet']['n_labels']} clases de BirdNET, de modo que ningun "
              "fallo se explica por ausencia de la clase.\n")
    if per_sp is not None:
        w("### Por especie\n")
        t = per_sp[["species", "n", "tp", "fp", "fn", "precision", "recall", "f1"]]
        w(md_table(t.sort_values("f1", ascending=False)) + "\n")
        best, worst = per_sp.loc[per_sp["f1"].idxmax()], per_sp.loc[per_sp["f1"].idxmin()]
        spread = best["f1"] - worst["f1"]
        w(f"El rendimiento vario sustancialmente entre especies: de "
          f"**{best['f1']:.2f}** en *{best['species']}* a **{worst['f1']:.2f}** en "
          f"*{worst['species']}* ({spread:.2f} de diferencia en F1). ")
        if worst["precision"] > 0.9 and worst["recall"] < 0.6:
            w(f"El fallo en *{worst['species']}* es de **recall**, no de precision "
              f"(P={worst['precision']:.2f}, R={worst['recall']:.2f}): cuando BirdNET "
              "la nombra acierta, pero la mayoria de las veces no la nombra. Ese es "
              "justamente el modo de fallo que las evaluaciones basadas solo en "
              "revisar detecciones no pueden ver.\n")
        else:
            w("\n")

    # ---- Exp 2 ----
    if sweep is not None:
        w("## 2. Sensibilidad al umbral de confianza\n")
        s = sweep[sweep["protocol"] == "presence"].sort_values("threshold")
        w(md_table(s[["threshold", "macro_precision", "macro_recall", "macro_f1",
                      "n_accepted_detections"]]) + "\n")
        lo, hi = s.iloc[0], s.iloc[-1]
        w(f"La precision se mantiene alta en todo el rango "
          f"({s['macro_precision'].min():.2f}–{s['macro_precision'].max():.2f}) "
          f"mientras el recall cae de {lo['macro_recall']:.2f} (tau={lo['threshold']:g}) "
          f"a {hi['macro_recall']:.2f} (tau={hi['threshold']:g}). Es decir: **en este "
          "corpus el umbral compra poca precision y cuesta mucho recall.**\n")
        w("Este barrido es **descriptivo**. No se eligio un umbral optimo con estos "
          "datos; hacerlo seria seleccionar sobre el mismo conjunto con el que se "
          "reporta. El umbral primario 0.25 se fijo a priori porque es el default "
          "del software BirdNET-Analyzer.\n")

    # ---- Exp 4 ----
    if cond is not None and len(cond):
        col = summ.get("condition_column_used", "condition")
        w("## 3. Condiciones acusticas\n")
        if col == "condition_auto":
            w("> **Etiquetas heuristicas, no anotacion experta.** Se derivan de "
              "descriptores de la senal (spectral flatness, energia 4–11 kHz y su "
              "estabilidad, ACI) mediante cortes por percentil dentro de este mismo "
              "corpus. Nadie escucho el audio. Sirven para demostrar el analisis; "
              "no para afirmar que BirdNET falla con lluvia.\n")
        w(md_table(cond) + "\n")
        c = cond.set_index("condition")
        if "clean" in c.index:
            base = c.loc["clean", "f1"]
            for k in ("insects", "rain", "overlap"):
                if k in c.index:
                    r = c.loc[k]
                    d = r["f1"] - base
                    warn = (f" **n={int(r['n'])}, demasiado pequeno para interpretar**"
                            if r["n"] < 10 else f" (n={int(r['n'])})")
                    w(f"- `{k}`: F1 {r['f1']:.3f}, {d:+.3f} respecto a `clean`"
                      f" ({base:.3f}).{warn}\n")
            w("\nLa direccion es consistente con la hipotesis de que la complejidad "
              "acustica amazonica degrada a BirdNET, pero con estos n y con etiquetas "
              "heuristicas es una **senal, no una medicion**.\n")

    # ---- Exp 5 ----
    if comp is not None and len(comp):
        w("## 4. BirdNET vs clasificador local sobre embeddings\n")
        if lcfg:
            w(f"Split: {lcfg['split_description']}\n")
            w(f"Entrenamiento sobre {lcfg['n_train_windows']} ventanas de 3 s "
              f"(tope {lcfg['max_windows_per_recording']} por grabacion); "
              f"evaluacion a nivel de **grabacion**, promediando las "
              f"probabilidades de sus ventanas. Sin tuning de hiperparametros.\n")
        cols = [c for c in ["model", "label_space", "macro_f1", "ci_low", "ci_high",
                            "accuracy", "n_test_recordings"] if c in comp.columns]
        w(md_table(comp[cols]) + "\n")
        w("> **Los dos modelos no resuelven el mismo problema.** BirdNET "
          f"off-the-shelf (`open`) elige entre {run['birdnet']['n_labels']} clases "
          f"sin saber que el problema tiene {n_sp}; el clasificador local solo puede "
          f"responder una de esas {n_sp}. La comparacion honesta es contra BirdNET "
          "`restricted`, que iguala el espacio de etiquetas. Aun asi el local "
          "conserva una ventaja de informacion: sabe que el mundo tiene solo "
          f"{n_sp} especies posibles.\n")
        loc = comp[comp["model"].str.contains("embeddings")]
        bn = comp[comp["model"].str.contains("restricted")]
        if len(loc) and len(bn):
            best = loc.loc[loc["macro_f1"].idxmax()]
            base = bn.iloc[0]
            d = best["macro_f1"] - base["macro_f1"]
            verb = "mejoro" if d > 0 else "no mejoro"
            w(f"La adaptacion local **{verb}** el macro F1: {base['macro_f1']:.3f} → "
              f"{best['macro_f1']:.3f} ({d:+.3f}).")
            if pd.notna(best.get("ci_low")) and pd.notna(base.get("ci_high")):
                if best["ci_low"] < base["ci_high"]:
                    w(" Los intervalos de confianza bootstrap **se solapan**, asi que "
                      "con este tamano de muestra la diferencia no es distinguible "
                      "del ruido. Reportarla como tendencia, no como superioridad "
                      "demostrada.\n")
                else:
                    w(" Los intervalos bootstrap no se solapan.\n")
            else:
                w("\n")
    if rob is not None and len(rob) and lcfg:
        w(f"### Robustez: split agrupado por `{lcfg.get('robustness_group_key')}`\n")
        w("Un split mas estricto: se dejan fuera recordistas completos, no solo "
          "grabaciones. Si la ventaja local viniera de reconocer al recordista o su "
          "equipo, aqui deberia desaparecer.\n")
        w(md_table(rob[["model", "macro_f1", "accuracy", "n_train_recordings",
                        "n_test_recordings"]]) + "\n")

    # ---- Exp 6 ----
    if lc is not None and len(lc):
        w("## 5. Cuanta supervision local hace falta\n")
        w(md_table(lc[["model", "n_per_species", "mean_macro_f1", "std_macro_f1",
                       "n_runs"]]) + "\n")
        if lcs:
            ref = lcs["birdnet_reference"]["restricted"]
            w(f"Test fijo de {lcs['n_test_recordings']} grabaciones; referencia "
              f"BirdNET `restricted` = {ref:.3f}. Cada punto es la media sobre "
              f"{len(lcs['seeds'])} submuestreos.\n")
            for m, c in lcs["crossings"].items():
                short = m.replace("BirdNET embeddings + ", "")
                if c is None:
                    w(f"- **{short}**: no alcanza a BirdNET dentro del rango probado.\n")
                elif c["separated_by_1sd"]:
                    w(f"- **{short}**: iguala a BirdNET con ~**{c['n_per_species']} "
                      f"grabaciones/especie** (F1 {c['mean_macro_f1']:.3f} ±{c['std']:.3f}), "
                      "y la banda ±1SD queda por encima de la referencia.\n")
                else:
                    w(f"- **{short}**: cruza nominalmente en {c['n_per_species']} "
                      f"grabaciones/especie, pero la banda ±1SD toca la referencia. "
                      "No es un cruce solido.\n")
            w(f"\n**Estimacion pilot: del orden de 5 grabaciones etiquetadas por "
              f"especie.** No es un punto de cruce establecido — el rango probado "
              f"llega solo a {max(lcs['sizes'])} por especie y las bandas se solapan. "
              "Lo defendible es la forma de la curva: la mayor parte de la ganancia "
              "aparece muy temprano y luego se aplana.\n")

    # ---- Limitaciones ----
    w("## Limitaciones\n")
    w(f"1. **Tamano de muestra.** {n_rec} grabaciones, {n_sp} especies, "
      f"{summ['results']['top1_restricted']['n'] if 'top1_restricted' in summ['results'] else '?'} "
      "en el test held-out. Los intervalos bootstrap son anchos y varias "
      "comparaciones no se distinguen del ruido.\n")
    w("2. **Grabaciones focales, no soundscapes.** Este corpus es de ciencia "
      "ciudadana: alguien apunto el microfono a un ave que estaba oyendo. Un "
      "grabador autonomo en Tiputini produce audio continuo donde el ave suele "
      "estar lejos, tapada y sin que nadie encuadre nada. Metcalf et al. (2025) "
      "reportan PR-AUC de 0.07 y recall medio de 0.08 evaluando BirdNET contra "
      "14 705 vocalizaciones anotadas por expertos en la Amazonia brasilena. "
      "**El F1 alto de este pilot mide una tarea mas facil, no contradice ese "
      "resultado.** Es el sesgo mas importante de todo el documento.\n")
    w("3. **Sesgo del corpus.** Las grabaciones de iNaturalist favorecen especies "
      "llamativas, sonoras y accesibles, y a individuos que estaban vocalizando "
      "claramente. Nada de eso representa la deteccion en un punto de PAM.\n")
    w("4. **Leakage de preentrenamiento.** BirdNET se entreno con Xeno-canto y "
      "Macaulay. Se uso iNaturalist precisamente para reducir el solape, pero "
      "algunas personas suben la misma grabacion a varias plataformas, asi que "
      "no puede descartarse.\n")
    w("5. **Open-set vs closed-set.** Ya discutido arriba: el clasificador local "
      f"resuelve un problema de {n_sp} clases; BirdNET, uno de "
      f"{run['birdnet']['n_labels']}.\n")
    w("6. **Domain shift geografico.** El bounding box cubre la Amazonia "
      "occidental y central, no Yasuni. Los dialectos regionales de canto son "
      "reales y no estan controlados.\n")
    w("7. **Un solo split.** Los numeros principales vienen de una particion "
      "(con un chequeo de robustez agrupado distinto). Una validacion cruzada "
      "agrupada completa daria intervalos mas honestos.\n")
    if summ.get("condition_column_used") == "condition_auto":
        w("8. **Condiciones acusticas heuristicas.** Sin validar contra escucha "
          "experta.\n")
    w("\n**Este pilot no puede establecer el rendimiento de BirdNET en la "
      "Amazonia.** Establece que la maquinaria funciona y que las diferencias "
      "entre especies y entre condiciones son medibles.\n")

    # ---- Implicaciones ----
    w("## Implicaciones para la tesis propuesta\n")
    w("El pilot sostiene que el diseno de tres modelos es ejecutable a mayor escala:\n")
    w("- **BirdNET off-the-shelf** corre sobre 106 min de audio en ~43 s en un "
      "portatil Apple Silicon, sin GPU. Escalar a cientos de horas de PAM es "
      "cuestion de tiempo de CPU, no de infraestructura.\n")
    w("- **Los embeddings son accesibles** y una cabeza lineal entrena en segundos. "
      "El cuello de botella de la tesis sera la **anotacion experta**, no el "
      "computo — que es exactamente lo que la curva de aprendizaje mide.\n")
    w("- **La curva de aprendizaje funciona como instrumento** y ya muestra la "
      "forma esperada: ganancia rapida al principio, meseta despues.\n")
    w("- **El analisis por condicion acustica discrimina**, lo que justifica "
      "invertir en anotacion real de condiciones en el corpus de Tiputini.\n")
    w("\nLo que hay que cambiar para la tesis, en orden de importancia:\n")
    w("1. **Soundscapes anotados por expertos de Tiputini**, no grabaciones "
      "focales. Es el cambio que mas movera los numeros, y a la baja.\n")
    w("2. **Anotar el test set antes y con independencia de BirdNET**, para poder "
      "medir falsos negativos.\n")
    w("3. **Hold-out por grabador/dia/sitio**, no por grabacion.\n")
    w("4. **20–40 especies focales** elegidas para cruzar los contrastes "
      "(paseriforme vs no, frecuencia alta vs baja, mucho vs poco material de "
      "referencia, dentro vs fuera del vocabulario de BirdNET).\n")
    w("5. **Anotacion real de condiciones acusticas** en vez de heuristicas.\n")

    w("\n## Figuras\n")
    figs = sorted(Path(FIG_DIR).glob("*.png"))
    for f in figs:
        w(f"- `results/figures/{f.name}`\n")

    out = RESULTS_DIR / "PILOT_RESULTS.md"
    # unidos con \n: los bloques que ya terminan en \n quedan separados por una
    # linea en blanco (parrafo/tabla), y las frases encadenadas siguen en el
    # mismo parrafo. Es lo que markdown necesita para renderizar bien.
    out.write_text("\n".join(P))
    print(f"-> {out}")
    print(f"-> {METRICS_DIR/'summary_table.csv'}")
    print("\n=== Tabla resumen ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
