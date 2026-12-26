"""
diagnose.py
-----------
Puts all parts together for the dashboard:
    symptoms (+ follow-up answers)  ->  top-3 diagnoses with probabilities
                                    ->  next follow-up question
                                    ->  facts (severity, urgency, action, repair time, cost)
                                    ->  "why" (the inputs that pushed this diagnosis up)
No new maths is here. It only uses the functions of the other files.
"""

import json
import os
import numpy as np
import pandas as pd

from src import data_prep as D
from src import models as M
from src import followup as F
from src import lookup as L

# The engine stops asking when it is already sure, or when no question helps much
STOP_PROBABILITY = 0.90
MIN_GAIN_BITS = 0.05
MAX_QUESTIONS = 5


class Diagnoser:
    def __init__(self, root='.'):
        self.root = root
        path = lambda p: os.path.join(root, p)

        self.df = D.load_clean(path('data/vehicle_diagnostic_clean.csv'))
        X, self.feature_names, self.classes, y = D.build_inputs(self.df)
        train_rows, _ = D.stratified_split(y)

        model = np.load(path('models/logistic_model.npz'))
        self.W, self.b = model['W'], model['b']

        self.symptom_names = D.symptom_names(self.df)
        self.n_symptoms = len(self.symptom_names)
        self.column_of = {name: j for j, name in enumerate(self.feature_names)}

        self.bank = F.build_bank(self.df, train_rows, self.feature_names)
        self.table = L.diagnosis_table(self.df)
        self.prices = L.load_prices(path('data/parts_repair_price_reference.csv'))
        self.rules = pd.read_csv(path('models/rules.csv'))

        # Which models exist for every make (for the drop-down lists of the dashboard)
        self.models_of_make = self.df.groupby('Make')['Model'].unique().apply(lambda m: sorted(m)).to_dict()

    # ---- the input vector -------------------------------------------------
    def vector(self, symptoms, answers):
        # symptoms = list of symptom names, answers = {question: answer}
        x = np.zeros(len(self.feature_names))
        for s in symptoms:
            x[self.column_of[s]] = 1
        for question, answer in answers.items():
            x = F.with_answer(x, self.bank, question, answer)
        return x

    # ---- results ----------------------------------------------------------
    def probabilities(self, x):
        return M.softmax((x @ self.W + self.b)[None, :])[0]

    def top(self, x, k=3):
        p = self.probabilities(x)
        best = np.argsort(-p)[:k]
        return [(str(self.classes[c]), float(p[c])) for c in best]

    def next_question(self, x, asked):
        """
        Returns (question, list of answers, information gain) or None when we should stop asking.
        'asked' = all questions that were already shown (answered or skipped).
        """
        p = self.probabilities(x)
        if p.max() >= STOP_PROBABILITY or len(asked) >= MAX_QUESTIONS:
            return None
        ranking = F.rank_questions(x, self.W, self.b, self.bank, set(asked))
        if len(ranking) == 0 or ranking[0][0] < MIN_GAIN_BITS:
            return None
        gain, question = ranking[0]
        return question, self.bank[question]['answers'], float(gain)

    # ---- facts about a diagnosis -----------------------------------------
    def facts(self, diagnosis, make):
        row = self.table.loc[diagnosis]
        part = row['Likely_Part_Affected']
        return {'system': row['System_Category'], 'part': part, 'obd': row['OBD_Code'],
                'severity': row['Severity_Level'], 'urgency': row['Urgency_Status'],
                'action': row['Suggested_Action'],
                'repair_min': float(row['repair_min']), 'repair_median': float(row['repair_median']),
                'repair_max': float(row['repair_max']),
                'cost': L.cost_range(self.prices, part, make)}

    # ---- why this diagnosis? ---------------------------------------------
    def why(self, x, symptoms, diagnosis, n=4):
        d = list(self.classes).index(diagnosis)
        # "points" given by every input that is switched on = weight x 1
        active = np.where(x == 1)[0]
        points = sorted([(float(self.W[j, d]), self.feature_names[j]) for j in active], reverse=True)[:n]
        # strong rules whose symptoms are all present
        chosen = set(symptoms)
        matching = []
        for _, r in self.rules[self.rules['then_diagnosis'] == diagnosis].iterrows():
            if set(r['if_symptoms'].split(' + ')) <= chosen:
                matching.append((float(r['confidence']), r['if_symptoms'], int(r['count'])))
        matching.sort(reverse=True)
        return points, matching[:2]
