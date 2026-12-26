# Vehicle Diagnostic Dashboard

A small data science project: a person picks the symptoms of a car, the program lists the **3 most likely diagnoses**, asks a few smart **follow-up questions**, and then shows severity, repair time and a **price range**.

> **Important: the data is synthetic** (made by a program, not collected from real garages). All numbers below describe how the project works on this synthetic data. They are **not** real-world accuracy and this is **not** real repair advice.

This is a student project built after learning the basics of *Fundamentals of Data Science* (UPES, B.Tech CSE, Data Science). So the code is intentionally simple and every file has long comments in plain English.

![Dashboard](reports/figures/dash_2_after_answer.png)

---

## What is inside

| Step | What we did | Where |
|---|---|---|
| 1. Cleaning | 6000 raw rows → 5911 clean rows (repeated rows, messy text, 4 date formats, impossible values, missing values) | `src/cleaning.py`, `notebooks/01_cleaning.ipynb` |
| 2. Exploring (EDA) | Basic bar, histogram, scatter and box plots | `notebooks/02_eda.ipynb` |
| 3. Features | 134 symptoms + 88 follow-up answers = 222 yes/no columns. Checked which columns carry information | `src/data_prep.py`, `notebooks/03_features.ipynb` |
| 4. Rules | Apriori and rules (support, confidence, lift) such as *"symptom A + symptom B → diagnosis"* | `src/rules.py`, `notebooks/04_rules.ipynb` |
| 5. Models | Logistic Regression, kNN, Decision Tree, Random Forest | `src/models.py`, `notebooks/05_models.ipynb` |
| 6. Follow-up questions | Pick the question with the largest information gain (entropy) | `src/followup.py`, `notebooks/06_followup.ipynb` |
| 7. Lookup and cost | Severity, urgency, action and a price range from a reference table | `src/lookup.py`, `notebooks/07_lookup_cost.ipynb` |
| 8. Evaluation | Accuracy, top-3, macro F1, confusion matrix, calibration | `notebooks/08_evaluation.ipynb` |
| 9. Dashboard | Streamlit page with three tabs | `dashboard/dashboard.py` |

### Everything is written by hand
All formulas (cleaning fills, KNN imputation, softmax regression with gradient descent, Gini tree, random forest, Apriori, entropy) are written **manually with numpy and pandas**. Libraries such as scikit-learn and mlxtend are used **only to check our answers** (see the table below). They are not used to build the project.

---

## Results (test rows only, 1185 rows the model never saw)

Random guess = 2.9% (35 diagnoses). Always guessing the biggest diagnosis = 3.7%. Standard error is about 1.2 points, so small differences are not clear differences.

| Model (all manual) | Accuracy | Top-3 accuracy | Macro F1 |
|---|---|---|---|
| **Logistic Regression** (L2 = 1e-4) | **78.73%** | 96.79% | 0.761 |
| kNN (k = 25) | 76.20% | 96.46% | 0.742 |
| Decision Tree | 68.78% | 71.98% | 0.668 |
| Random Forest (50 trees) | 76.12% | 96.79% | 0.743 |

* Logistic Regression is used in the dashboard. Its 5-fold cross-validation accuracy on the training rows was 78.2%.
* The Decision Tree over-fits: 97.84% on training rows but 68.78% on test rows.

### Do the follow-up questions help?
Top-1 accuracy on the test rows when we simulate a conversation (a strict simulation: if the test row does not have that question, nothing is added):

| Questions asked | Engine's best question | Random question |
|---|---|---|
| 0 (symptoms only) | 71.22% | 71.22% |
| 1 | 73.33% | 71.73% |
| 2 | 75.70% | 71.48% |
| 3 | 77.72% | 72.07% |
| 4 | **78.65%** | 71.90% |

The upper limit (when both true answers are known) is 78.73%. So choosing the question with information gain clearly beats choosing a random question.

### Can we trust the probability?
| Model's top probability | Rows | Share really correct |
|---|---|---|
| below 0.4 | 345 | 53.3% |
| 0.4 to 0.6 | 300 | 76.3% |
| 0.6 to 0.8 | 261 | 93.5% |
| 0.8 to 1.0 | 279 | 98.9% |

The model is *under-confident*: it is right more often than it says. The dashboard stops asking when the top probability reaches 0.90, when the best question gives less than 0.05 bits, or after 5 questions.

### Other findings
* Apriori found 441 frequent itemsets and 232 rules (36 rules have confidence 1.0). Strong rules cover about 19.7% of the records (this number is measured on the same data, so it is optimistic).
* Input check (5-fold CV on training rows, Logistic Regression): symptoms only **69.5%** → plus follow-up answers **78.0%** → plus vehicle columns (make, year, km ...) **77.8%**. In this data the vehicle columns add nothing.
* Accuracy by car system: AC/HVAC and Fuel System 100%, Brakes 84.1%, Electrical 83.4%, Transmission 77.4%, Steering 75.9%, Engine 74.4%, Suspension 70.9%.
* Biggest confusion: *Worn-out shock absorbers/struts* predicted as *Worn shock absorbers or bushings* (14 rows). These two are almost the same problem.

---

## Verified against libraries

Our manual code is compared with library code in `tests/` (15 tests, run `python -m pytest tests -q -s`).

| Part | Ours | Library | Result |
|---|---|---|---|
| Logistic Regression accuracy | 0.7873 | 0.7857 (scikit-learn) | close; gradient also checked numerically |
| kNN accuracy | 0.7620 | 0.7595 (scikit-learn) | close |
| Decision Tree accuracy | 0.6878 | 0.6835 (scikit-learn) | close |
| Random Forest accuracy | 0.7612 | 0.7662 (scikit-learn) | close (random trees differ) |
| Apriori frequent itemsets | 441 | 441 (mlxtend) | identical sets and counts |
| KNN missing-value fill | 162 of 189 cells equal | `KNNImputer` | the other 27 cells are all exact ties between 5th and 6th neighbour (tie-breaking only) |
| Rule confidence | by hand | – | checked by hand-count |

Small differences in the models are normal: the libraries use different starting points, solvers and tie-breaking.

---

## How to run

```bash
pip install -r requirements.txt

python src/cleaning.py            # raw csv  -> data/vehicle_diagnostic_clean.csv
python -m src.train               # trains logistic model -> models/
python -m pytest tests -q -s      # compare our code with libraries (about 40 seconds)
streamlit run dashboard/dashboard.py
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, matplotlib 3.11, streamlit 1.68, scikit-learn 1.9 and mlxtend 0.25. All 15 tests pass, all 8 notebooks run without error, and running the steps again gives the same clean file, the same model and the same numbers.

Want the whole project in one single file? Run `python full_code/vehicle_diagnostic_full.py` (about 1 minute). It uses the same functions and prints the same numbers (only the random-question column of the follow-up table can differ by a few tenths of a point).

Notebooks `notebooks/01_...` to `08_...` show every step with output. Run them from inside the `notebooks/` folder or open them in Jupyter.

## Dashboard

| Start | Quality tab |
|---|---|
| ![start](reports/figures/dash_0_start.png) | ![quality](reports/figures/dash_3_quality.png) |

* **Tab 1 – Diagnose:** choose make, model, year, km and 1–3 symptoms → top-3 diagnoses with probability bars → answer follow-up questions → severity, repair time, urgency, action, price range and a "Why this diagnosis?" box (the inputs with the biggest model weights, and any matching strong rules).
* **Tab 2 – How good is it?:** the result tables and charts from above.
* **Tab 3 – About the data:** basic overview of the data.

## Project structure
```
data/        raw csv, clean csv, parts price reference
src/         all the manual code (cleaning, models, rules, follow-up, lookup)
full_code/   the whole project in one single python file
tests/       checks against scikit-learn / mlxtend
notebooks/   step-by-step notebooks with output
models/      saved logistic model, rules, diagnosis table
reports/     result json files and figures
dashboard/   Streamlit page
```

## Assumptions and limitations (please read)

1. **The data is synthetic.** Real garages have messier, noisier and more varied cases. Real-world accuracy is unknown.
2. **Vehicle columns carry no information here.** Make, model, year and km do not change the diagnosis in this data (checked with mutual information against a shuffled copy and with the CV test above). They are only used to choose the price level. In real life they would matter.
3. **Price segment is our own rule, not data.** Budget: Maruti Suzuki, Tata, Renault. Mid: Hyundai, Kia, Honda, Toyota, Ford, Mahindra. Premium: Volkswagen, Skoda, Jeep. The price ranges come from the reference table `data/parts_repair_price_reference.csv`; they are a guide, not a quote.
4. **Severity, part, urgency, action and OBD code are fixed per diagnosis** in this data (one value per diagnosis), so they are looked up, not predicted. They are not used as model inputs because that would leak the answer.
5. **141 inspection dates fall outside** the Sep 2024 – Aug 2026 window (the file runs from 2024-01-09 to 2026-12-08). The reason is unknown; we kept them and did not use dates for modelling.
6. **Follow-up simulation is strict**, and the model is a simple one. Only 35 diagnoses and cars only.
7. 89 repeated rows were removed. The test set is small (1185 rows), so numbers can move by about ±1.2 points.

## Use of AI tools
AI assistance (Claude) was used extensively while building this project, to write the code, notebooks, documentation and report, based on my requirements and design decisions.

## License
MIT – see `LICENSE`.
