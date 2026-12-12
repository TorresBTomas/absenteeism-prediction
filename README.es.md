# Predicción de ausentismo: ¿cuánto se puede predecir realmente?

*[English version](README.md)*

## 1. Problema

El ausentismo es uno de los indicadores que más preocupan a RRHH, HRBPs y Finanzas: afecta la cobertura de turnos, los costos laborales y suele ser señal de problemas de salud, clima o condiciones de trabajo. Contar con predicciones confiables permitiría planificar coberturas, orientar acciones preventivas de medicina laboral y diseñar mejor los esquemas de incentivos.

La pregunta de fondo es: **¿cuánto se puede predecir realmente con los datos de ausentismo que suelen tener las organizaciones?** Este proyecto la aborda con un caso concreto: dado que una ausencia comienza, ¿se puede anticipar si será parcial o de jornada completa, sin conocer su motivo?

## 2. Datos

Dataset público [Absenteeism at work](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work) (UCI Machine Learning Repository): registros de ausentismo de una empresa de mensajería de Brasil, julio 2007 – julio 2010. 740 registros de 36 empleados, 21 variables.

Decisiones de limpieza:

- **Se excluyeron 44 registros con 0 horas.** 40 de ellos tienen motivo 0 y falta disciplinaria = 1: corresponden a sanciones, no a ausencias. Quedan **696 ausencias**.
- **Se descartó `Seasons`.** La estación se asigna por fecha, pero sus etiquetas no coinciden con la documentación (julio y agosto figuran como "verano" en una empresa de Brasil) y además es redundante con el mes.
- **Se excluyó `Reason for absence`.** El motivo no se conoce antes de la ausencia; usarlo sería filtrar información del resultado.
- **Se excluyó `ID` como predictor** y se usó solo para separar a las personas entre entrenamiento y prueba.

## 3. Pregunta predictiva

Clasificar cada ausencia como:

- **Parcial:** menos de 8 horas (61%)
- **Jornada completa o más:** 8 horas o más (39%)

Las horas registradas se agrupan claramente en salidas parciales (1–4 h), una jornada (8 h) y múltiplos de 8 (varios días), lo que justifica clasificar en lugar de predecir horas exactas.

## 4. Hallazgos

**Exploración**

- El ausentismo está concentrado: 5 de 36 empleados acumulan el 41% de las horas. Un solo empleado aporta el 16% de los registros.
- La señal más clara es el día de la semana: las ausencias de jornada completa bajan del 49% los lunes al 30% los viernes.
- Las variables personales (edad, distancia, hijos, IMC, antigüedad) son casi constantes para cada persona: funcionan como una "huella" que identifica al empleado.

**Modelado (AUC, validación cruzada en 6 rondas)**

| Modelo | Personas nuevas (`GroupKFold`) | Filas mezcladas (`StratifiedKFold`) |
|---|---|---|
| Regresión logística, solo calendario | 0.56 | — |
| Regresión logística, todas las variables | 0.58 | — |
| Random forest, **solo el ID del empleado** | 0.55 | **0.73** |
| Random forest, todas las variables | 0.57 | **0.77** |

**Conclusión:** evaluado como suele hacerse (mezclando filas), el modelo parece predecir razonablemente bien (AUC 0.77). Pero un modelo que solo conoce el número de empleado llega a 0.73: casi todo ese resultado se explica por **reconocer a personas que el modelo ya vio**, no por predecir ausentismo. Evaluado con personas nuevas, que es el uso real, la capacidad predictiva es marginal (0.57).

En la práctica, esto significa que con este tipo de datos el valor está en entender patrones agregados (como el efecto lunes), no en predecir el comportamiento de individuos.

## 5. Limitaciones

- Solo 36 personas: poca variabilidad entre individuos y resultados inestables entre rondas.
- Una sola empresa y un solo país, con datos de hace más de 15 años.
- Los registros no son independientes (las mismas personas se repiten muchas veces), por lo que la información efectiva es menor de lo que sugiere el número de filas.
- El dataset no incluye el año de cada registro, lo que impide un análisis temporal riguroso.
- El AUC de 0.55 del modelo "solo ID" con personas nuevas es algo mayor al 0.50 esperable. Puede deberse al ruido o a que los números de ID no sean del todo arbitrarios; no se investigó.

## 6. Uso responsable

- **Este modelo no debe usarse para decisiones sobre personas individuales** (desvinculaciones, sanciones, evaluaciones de desempeño ni reasignaciones), con o sin entrevista previa. Su capacidad predictiva para personas nuevas es marginal (AUC 0.57).
- El dataset incluye variables personales sensibles (hijos, IMC, consumo de alcohol y tabaco). Usarlas para decidir sobre trabajadores puede ser discriminatorio y, en Argentina, los datos de salud tienen protección especial (Ley 25.326).
- El modelo no evalúa la legitimidad de las ausencias ni de las licencias médicas.
- Un uso razonable de este tipo de análisis es **agregado**: entender patrones (por ejemplo, la concentración de ausencias largas los lunes) para diseñar acciones preventivas a nivel de equipo u organización, no de individuos.

## 7. Cómo reproducirlo

Requiere Python 3.12.

```
git clone <url-del-repositorio>
cd absenteeism-prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
jupyter notebook
```

Descargar `Absenteeism_at_work.csv` desde la [página del dataset en UCI](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work) y copiarlo en la carpeta del proyecto. El archivo usa `;` como separador y algunos nombres de columna tienen espacios al final:

```python
df = pd.read_csv("Absenteeism_at_work.csv", sep=";")
df.columns = df.columns.str.strip()
```

Luego abrir y ejecutar `01_exploracion.ipynb`.

## Fuente de los datos

Martiniano, A., Ferreira, R. P., Sassi, R. J., & Affonso, C. (2012). *Application of a neuro fuzzy network in prediction of absenteeism at work*. Iberian Conference on Information Systems and Technologies. Dataset disponible en el UCI Machine Learning Repository; ver condiciones de uso en la página del dataset.

## Autor

**Tomás Torres Barbero**: analista de RRHH y psicólogo, especializado en people analytics.
