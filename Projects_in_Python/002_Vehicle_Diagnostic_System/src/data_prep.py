"""
data_prep.py
------------
This file turns the clean table into numbers that a model can use.

A model cannot read words. So we change every symptom and every follow-up
answer into a 0/1 column:
    1 = "this vehicle has this symptom / this answer"
    0 = "it does not"
This idea is called "multi-hot" coding.

Inputs of the model (decided by the data, proved in notebook 03):
    1. Symptoms                      (134 columns)
    2. Follow-up "question | answer" (88 columns)
The vehicle columns (Make, Model, Year, ...) are NOT used. In this data they
give about zero information about the diagnosis.
"""

import numpy as np
import pandas as pd

SYMPTOM_COLS = ['Symptom_1', 'Symptom_2', 'Symptom_3']
FOLLOWUP_PAIRS = [('Followup_Question_1', 'Followup_Answer_1'),
                  ('Followup_Question_2', 'Followup_Answer_2')]


def load_clean(path='data/vehicle_diagnostic_clean.csv'):
    # Read the clean file. Inspection_Date is read as a real date.
    return pd.read_csv(path, parse_dates=['Inspection_Date'])


def symptom_names(df):
    # All different symptoms, in alphabetical order. 'No_Symptom' is only a filler, so it is removed.
    names = set(df[SYMPTOM_COLS].to_numpy().ravel())
    names.discard('No_Symptom')
    return sorted(names)


def followup_tokens(df):
    # For every row, make a list like ['Is the noise a squeal or grind? | Squealing', ...]
    # One token = one question and the answer that was given.
    tokens = []
    for r in range(len(df)):
        row_tokens = []
        for q_col, a_col in FOLLOWUP_PAIRS:
            if df.loc[r, q_col] != 'No_Followup':
                row_tokens.append(df.loc[r, q_col] + ' | ' + df.loc[r, a_col])
        tokens.append(row_tokens)
    return tokens


def token_names(tokens):
    # All different tokens, in alphabetical order
    return sorted(set(t for row in tokens for t in row))


def multi_hot(list_of_lists, names):
    # Make a matrix with one row per vehicle and one column per name.
    # The cell is 1 if the name is in the vehicle's list, else 0.
    position = {name: j for j, name in enumerate(names)}     # name -> column number
    matrix = np.zeros((len(list_of_lists), len(names)))
    for r, items in enumerate(list_of_lists):
        for item in items:
            if item in position:
                matrix[r, position[item]] = 1
    return matrix


def build_inputs(df):
    """
    Returns
      X             : matrix (rows x 222 columns) of 0/1
      feature_names : name of every column of X
      classes       : the 35 diagnoses in alphabetical order
      y             : the diagnosis of every row as a number 0..34
    """
    sym_names = symptom_names(df)
    symptom_lists = [[s for s in df.loc[r, SYMPTOM_COLS] if s != 'No_Symptom'] for r in range(len(df))]
    tokens = followup_tokens(df)
    tok_names = token_names(tokens)

    X = np.hstack([multi_hot(symptom_lists, sym_names), multi_hot(tokens, tok_names)])
    feature_names = sym_names + tok_names
    classes = np.array(sorted(df['Diagnosis'].unique()))
    position = {c: i for i, c in enumerate(classes)}
    y = np.array([position[d] for d in df['Diagnosis']])
    return X, feature_names, classes, y


def stratified_split(y, test_share=0.2, seed=42):
    """
    Split rows into train and test. "Stratified" means every diagnosis is split
    separately, so train and test have the same mix of diagnoses.
    The test rows are kept aside and are used only once, at the end.
    """
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        rng.shuffle(rows)
        n_test = int(round(test_share * len(rows)))
        is_test[rows[:n_test]] = True
    return np.where(~is_test)[0], np.where(is_test)[0]


def make_folds(n_rows, k=5, seed=1):
    # Cut the row numbers 0..n_rows-1 into k random parts (used for cross-validation).
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n_rows), k)
