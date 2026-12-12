# Absenteeism prediction: how much can we actually predict?

*[Versión en español](README.es.md)*

## 1. Problem

Absenteeism is one of the metrics HR teams, HRBPs and Finance care about most: it affects shift coverage and labor costs, and it often signals health, climate or working-condition issues. Reliable predictions would help plan coverage, guide preventive occupational-health actions and design better incentive schemes.

The underlying question is: **how much can we actually predict with the absenteeism data organizations typically have?** This project addresses it through a concrete case: once an absence begins, can we anticipate whether it will be partial or a full day, without knowing its reason?

## 2. Data

Public dataset [Absenteeism at work](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work) (UCI Machine Learning Repository): absence records from a courier company in Brazil, July 2007 – July 2010. 740 records from 36 employees, 21 variables.

Cleaning decisions:

- **44 records with 0 hours were excluded.** 40 of them have reason 0 and disciplinary failure = 1: they are disciplinary records, not absences. **696 absences** remain.
- **`Seasons` was dropped.** Seasons are assigned by date, but the labels don't match the documentation (July and August are coded as "summer" for a company in Brazil), and the variable is redundant with month.
- **`Reason for absence` was excluded.** The reason is not known before the absence occurs; using it would leak information about the outcome.
- **`ID` was excluded as a predictor** and used only to keep each person entirely in either the training or the test set.

## 3. Prediction task

Classify each absence as:

- **Partial:** less than 8 hours (61%)
- **Full day or longer:** 8 hours or more (39%)

Recorded hours cluster clearly into partial absences (1–4 h), one workday (8 h) and multiples of 8 (several days), which supports classification over predicting exact hours.

## 4. Findings

**Exploration**

- Absenteeism is concentrated: 5 of 36 employees account for 41% of all hours. A single employee contributes 16% of the records.
- The clearest signal is the day of the week: full-day absences drop from 49% on Mondays to 30% on Fridays.
- Personal variables (age, commute distance, children, BMI, tenure) are nearly constant within each person: they act as a "fingerprint" that identifies the employee.

**Modeling (AUC, 6-fold cross-validation)**

| Model | New people (`GroupKFold`) | Shuffled rows (`StratifiedKFold`) |
|---|---|---|
| Logistic regression, calendar only | 0.56 | — |
| Logistic regression, all variables | 0.58 | — |
| Random forest, **employee ID only** | 0.55 | **0.73** |
| Random forest, all variables | 0.57 | **0.77** |

**Conclusion:** evaluated the usual way (shuffling rows), the model seems to predict reasonably well (AUC 0.77). But a model that only knows the employee ID reaches 0.73: almost all of that performance comes from **recognizing people the model has already seen**, not from predicting absenteeism. Evaluated on new people, which is the real use case, predictive power is marginal (0.57).

In practice, this means that with this kind of data the value lies in understanding aggregate patterns (such as the Monday effect), not in predicting individual behavior.

## 5. Limitations

- Only 36 people: little between-person variability and unstable results across folds.
- A single company in a single country, with data more than 15 years old.
- Records are not independent (the same people appear many times), so the effective information is smaller than the row count suggests.
- The dataset has no year column, which prevents a rigorous temporal analysis.
- The 0.55 AUC of the "ID only" model on new people is somewhat above the expected 0.50. It may be noise, or ID numbers may not be fully arbitrary; this was not investigated.

## 6. Responsible use

- **This model must not be used for decisions about individual employees** (dismissals, disciplinary actions, performance reviews or reassignments), with or without a prior interview. Its predictive power on new people is marginal (AUC 0.57).
- The dataset includes sensitive personal variables (children, BMI, alcohol and tobacco use). Using them to make decisions about workers may be discriminatory, and in Argentina health data receives special legal protection (Law 25,326).
- The model does not assess whether absences or medical leaves are legitimate.
- A reasonable use of this kind of analysis is **aggregate**: understanding patterns (for example, long absences concentrating on Mondays) to design preventive actions at the team or organizational level, not the individual level.

## 7. How to reproduce

Requires Python 3.12.

```
git clone <repository-url>
cd absenteeism-prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
jupyter notebook
```

Download `Absenteeism_at_work.csv` from the [UCI dataset page](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work) and copy it into the project folder. The file uses `;` as separator and some column names have trailing spaces:

```python
df = pd.read_csv("Absenteeism_at_work.csv", sep=";")
df.columns = df.columns.str.strip()
```

Then open and run `01_exploracion.ipynb`.

## Data source

Martiniano, A., Ferreira, R. P., Sassi, R. J., & Affonso, C. (2012). *Application of a neuro fuzzy network in prediction of absenteeism at work*. Iberian Conference on Information Systems and Technologies. Dataset available from the UCI Machine Learning Repository; see the dataset page for terms of use.

## Author

**Tomás Torres Barbero**: HR analyst and psychologist focused on people analytics.
