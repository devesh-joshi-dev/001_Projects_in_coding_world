"""
vehicle_diagnostic_full.py   -   THE WHOLE PROJECT IN ONE FILE
==============================================================

This file has ALL the main code of the project in one place, in the same order
as the project flow:

    PART 1  Cleaning the data
    PART 2  Turn the table into numbers (features)
    PART 3  Models and scores (logistic regression, kNN, tree, forest) - by hand
    PART 4  Association rules (Apriori) - by hand
    PART 5  Lookup table and price range
    PART 6  Follow-up question engine (entropy / information gain)
    PART 7  MAIN: runs everything from the raw file to the final results

Everything is written by hand with numpy and pandas.
(Libraries like scikit-learn are used only in the tests, to check our answers.)

How to run (from anywhere):
    python full_code/vehicle_diagnostic_full.py

It needs the two data files in the data/ folder and takes about 1 to 2 minutes.
It prints the results and does NOT change any file of the project.

The same code is also split into small files inside the src/ folder, because that
is easier to test and to reuse. The numbers are the same.

NOTE: The data is SYNTHETIC, so these numbers are not real-world accuracy.
"""

import os
from itertools import combinations

import numpy as np
import pandas as pd


##############################################################################
# PART 1 - CLEANING THE DATA
##############################################################################
# ---------------------------------------------------------------------
# Settings (all numbers in one place so they are easy to find)
# ---------------------------------------------------------------------

# The lowest and highest value that is possible in real life for each number column.
# A value outside this range is a mistake in the data.
VALID_RANGE = {
    'Year':                        (1995, 2026),
    'Mileage_KM':                  (1, 400000),
    'Engine_Displacement_CC':      (600, 6000),
    'Fuel_Efficiency_kmpl':        (1, 60),
    'Estimated_Repair_Time_Hours': (0.1, 40),
    'Customer_Rating':             (1, 5),
}

# These 4 columns are used to find "similar" vehicles for the KNN fill
KNN_COLUMNS = ['Year', 'Mileage_KM', 'Engine_Displacement_CC', 'Fuel_Efficiency_kmpl']

# The date column comes in 4 different styles. We try them one by one.
DATE_FORMATS = ['%d-%m-%y',    # example: 04-05-26
                '%d.%m.%Y',    # example: 29.12.2025
                '%m/%d/%Y',    # example: 07/29/2025
                '%d-%b-%y']    # example: 08-Oct-24


# ---------------------------------------------------------------------
# Step 1: remove repeated rows
# ---------------------------------------------------------------------
def remove_repeated_rows(df):
    # drop_duplicates keeps the first copy and removes the repeated copies
    df = df.drop_duplicates()
    # Numbering of rows starts again from 0 (so there are no gaps)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Step 2: tidy the text
# Example: ' SUV ', 'suv' and 'SUV' are all the same thing.
# ---------------------------------------------------------------------
def tidy_text(df, text_cols):
    for col in text_cols:
        # Remove extra spaces at the start and end, and make double spaces single
        clean = df[col].str.strip().str.replace(r'\s+', ' ', regex=True)
        # A small-letter copy is used only to find which values are "the same"
        lower = clean.str.lower()
        # For every small-letter value, find the spelling that is used most often
        best_spelling = {}
        for value in lower.dropna().unique():
            best_spelling[value] = clean[lower == value].value_counts().index[0]
        # Write the most common spelling everywhere
        df[col] = lower.map(best_spelling)
    return df


# ---------------------------------------------------------------------
# Step 3: '-' means missing, and 'unknown' must look the same everywhere
# ---------------------------------------------------------------------
def fix_dash_and_unknown(df, text_cols):
    # A '-' in a cell means "no value", so it becomes NaN (NaN = missing)
    df = df.replace('-', np.nan)
    for col in text_cols:
        is_unknown = df[col].str.lower().isin(['unknown', 'not available'])
        df.loc[is_unknown, col] = 'Unknown'
    return df


# ---------------------------------------------------------------------
# Step 4: change number-like text and date-like text to real types
# ---------------------------------------------------------------------
def parse_one_date(text):
    # Try every date style. The first style that works is used.
    for style in DATE_FORMATS:
        try:
            return pd.to_datetime(text, format=style)
        except (ValueError, TypeError):
            pass
    return pd.NaT      # no style worked, so the date is missing


def convert_types(df, text_cols):
    # A number-like value looks like '1.3 hrs' or '250' (number first, letters after)
    number_pattern = r'^\s*(-?\d+(?:\.\d+)?)\s*[A-Za-z]*\s*$'
    # A date-like value looks like '04-05-26' or '08-Oct-24'
    date_pattern = r'^\s*\d{1,4}[-/.](?:\d{1,2}|[A-Za-z]{3})[-/.]\d{2,4}\s*$'

    for col in text_cols:
        values = df[col].dropna()
        share_number = values.str.match(number_pattern).mean()   # how many look like numbers
        share_date = values.str.match(date_pattern).mean()       # how many look like dates
        if share_number >= 0.90:
            # Keep only the number part
            df[col] = pd.to_numeric(df[col].str.extract(number_pattern)[0])
        elif share_date >= 0.90:
            df[col] = df[col].astype(str).str.strip().map(parse_one_date)
    return df


# ---------------------------------------------------------------------
# Step 5: impossible values become missing (they are filled in Step 6)
# ---------------------------------------------------------------------
def remove_impossible_values(df):
    for col, (low, high) in VALID_RANGE.items():
        bad = (df[col] < low) | (df[col] > high)
        df.loc[bad, col] = np.nan
    return df


# ---------------------------------------------------------------------
# Step 6: fill the missing values
# ---------------------------------------------------------------------
def fill_with_group_mode(table, col, keys, learn_rows=None):
    # Find the most common value of "col" for every group made by "keys".
    # Example: for every Model, the most common Make. Then fill the empty cells.
    learn = table if learn_rows is None else table[learn_rows]
    best = learn.groupby(keys)[col].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    guess = table[keys].merge(best.rename('guess').reset_index(), on=keys, how='left')['guess']
    return table[col].fillna(pd.Series(guess.to_numpy(), index=table.index))


def fill_with_group_median(table, col, keys):
    # Same idea for numbers. The middle value (median) of the group is used.
    best = table.groupby(keys)[col].median()
    guess = table[keys].merge(best.rename('guess').reset_index(), on=keys, how='left')['guess']
    return table[col].fillna(pd.Series(guess.to_numpy(), index=table.index))


def knn_fill(table, columns, k=5):
    """
    Fill missing numbers using the k most similar vehicles (KNN = k nearest neighbours).

    Idea in simple words:
      1. Put all columns on the same scale (so Mileage does not dominate Year).
      2. For a vehicle with a missing value, measure the distance to every other vehicle
         that HAS that value. Distance = square root of the sum of (difference)^2,
         using only the columns that both vehicles have.
      3. Take the k closest vehicles and use the average of their values.
    """
    data = table[columns].to_numpy(dtype=float)
    mean = np.nanmean(data, axis=0)
    # ddof=1 gives the sample standard deviation (same as pandas std)
    std = np.nanstd(data, axis=0, ddof=1)
    scaled = (data - mean) / std                       # every column now has mean 0 and std 1
    seen = ~np.isnan(scaled)                           # True where a value exists
    n_rows, n_cols = scaled.shape
    filled = scaled.copy()

    for i in range(n_rows):
        for j in range(n_cols):
            if seen[i, j]:
                continue                               # this value exists, nothing to fill
            # Possible neighbours: other rows that have column j
            donors = np.where(seen[:, j])[0]
            # Columns that vehicle i has, for every donor
            both = seen[i] & seen[donors]              # shape: (number of donors, columns)
            diff = np.where(both, scaled[i] - np.nan_to_num(scaled[donors]), 0.0)
            squared = (diff ** 2).sum(axis=1)
            count = both.sum(axis=1)
            # If only some columns could be compared, scale the distance up
            # (this is the usual rule for "distance with missing values")
            distance = np.sqrt(squared * n_cols / np.maximum(count, 1))
            distance[count == 0] = np.inf              # nothing to compare -> never a neighbour
            nearest = donors[np.argsort(distance, kind='stable')[:k]]
            filled[i, j] = scaled[nearest, j].mean()

    result = filled * std + mean                       # back to the real scale
    return pd.DataFrame(result, columns=columns, index=table.index)


def fill_missing_values(df):
    # (a) Missing on purpose. A missing 2nd symptom just means "there was no 2nd symptom".
    df['Symptom_2'] = df['Symptom_2'].fillna('No_Symptom')
    df['Symptom_3'] = df['Symptom_3'].fillna('No_Symptom')
    df['Followup_Question_2'] = df['Followup_Question_2'].fillna('No_Followup')
    df['Followup_Answer_2'] = df['Followup_Answer_2'].fillna('No_Followup')
    df['OBD_Code'] = df['OBD_Code'].fillna('No_Code')

    # (b) Text columns: use the most common value of a logical group.
    # One Model belongs to one Make, one City belongs to one State, and so on.
    df['Make'] = fill_with_group_mode(df, 'Make', ['Model'])
    df['Registration_State'] = fill_with_group_mode(
        df, 'Registration_State', ['City'], learn_rows=df['City'] != 'Unknown')
    df['Model'] = fill_with_group_mode(df, 'Model', ['Make', 'Vehicle_Type', 'Engine_Displacement_CC'])
    df['Model'] = fill_with_group_mode(df, 'Model', ['Make', 'Vehicle_Type'])
    df['Model'] = fill_with_group_mode(df, 'Model', ['Vehicle_Type'])
    df['Make'] = fill_with_group_mode(df, 'Make', ['Model'])        # Make again, Model is now known
    df['Fuel'] = fill_with_group_mode(df, 'Fuel', ['Model', 'Engine_Displacement_CC'])

    # Last choice: the most common value, or 'Unknown' where "most common" makes no sense
    for col in ['Fuel', 'Transmission', 'Owner_Number', 'Registration_State', 'Model', 'Make']:
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    for col in ['Insurance_Status', 'Service_History', 'City']:
        df[col] = df[col].fillna('Unknown')

    # (c) Number columns
    # Engine size and fuel efficiency: median of the same Model + Fuel, then wider groups
    df['Engine_Displacement_CC'] = fill_with_group_median(df, 'Engine_Displacement_CC', ['Model', 'Fuel'])
    df['Engine_Displacement_CC'] = fill_with_group_median(df, 'Engine_Displacement_CC', ['Model'])
    df['Engine_Displacement_CC'] = df['Engine_Displacement_CC'].fillna(df['Engine_Displacement_CC'].median())
    df['Fuel_Efficiency_kmpl'] = fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Model', 'Fuel'])
    df['Fuel_Efficiency_kmpl'] = fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Fuel'])
    df['Fuel_Efficiency_kmpl'] = df['Fuel_Efficiency_kmpl'].fillna(df['Fuel_Efficiency_kmpl'].median())

    # Year and Mileage: KNN fill (k = 5) written by hand above
    filled = knn_fill(df, KNN_COLUMNS, k=5)
    df['Year'] = filled['Year'].round()
    df['Mileage_KM'] = filled['Mileage_KM'].round()

    # Repair time: median of the same Diagnosis. Rating: median of all.
    df['Estimated_Repair_Time_Hours'] = fill_with_group_median(df, 'Estimated_Repair_Time_Hours', ['Diagnosis'])
    df['Estimated_Repair_Time_Hours'] = df['Estimated_Repair_Time_Hours'].fillna(
        df['Estimated_Repair_Time_Hours'].median())
    df['Customer_Rating'] = df['Customer_Rating'].fillna(df['Customer_Rating'].median())

    # Whole-number columns get the whole-number type
    for col in ['Year', 'Mileage_KM', 'Engine_Displacement_CC', 'Customer_Rating']:
        df[col] = df[col].astype(int)
    return df


# ---------------------------------------------------------------------
# Run all steps one after the other
# ---------------------------------------------------------------------
def clean_all(raw):
    df = raw.copy()                       # the raw data is never changed
    df = remove_repeated_rows(df)
    # Text columns = all columns that are not numbers
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = tidy_text(df, text_cols)
    df = fix_dash_and_unknown(df, text_cols)
    df = convert_types(df, text_cols)
    df = remove_impossible_values(df)
    df = fill_missing_values(df)
    return df


##############################################################################
# PART 2 - TURN THE TABLE INTO NUMBERS (FEATURES)
##############################################################################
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


##############################################################################
# PART 3 - MODELS AND SCORES (all written by hand)
##############################################################################
N_CLASSES = 35


# ---------------------------------------------------------------------
# Measuring how good a model is
# ---------------------------------------------------------------------
def accuracy(y_true, scores):
    # Share of rows where the diagnosis with the biggest score is the right one
    return float((scores.argmax(axis=1) == y_true).mean())


def top_k_accuracy(y_true, scores, k=3):
    # Share of rows where the right diagnosis is among the k biggest scores
    best_k = np.argsort(-scores, axis=1)[:, :k]
    return float((best_k == y_true[:, None]).any(axis=1).mean())


def macro_f1(y_true, scores):
    # F1 of every diagnosis, then the simple average. It treats big and small diagnoses equally.
    predicted = scores.argmax(axis=1)
    f1_list = []
    for c in range(N_CLASSES):
        tp = np.sum((predicted == c) & (y_true == c))      # true positives
        fp = np.sum((predicted == c) & (y_true != c))      # false positives
        fn = np.sum((predicted != c) & (y_true == c))      # false negatives
        if tp == 0:
            f1_list.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1_list.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1_list))


# ---------------------------------------------------------------------
# 1. Logistic Regression (softmax)
# ---------------------------------------------------------------------
def softmax(S):
    # Turns scores into probabilities that add up to 1 for every row.
    # We subtract the biggest score first. The result is the same, but the numbers stay small.
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def train_logistic(X, y, l2=1e-3, lr=0.5, steps=500):
    """
    Learn a weight for every (column, diagnosis) pair by gradient descent.
      probability = softmax(X @ W + b)
      loss        = average of -log(probability of the right diagnosis)  + l2/2 * sum(W^2)
    Gradient descent repeats: look at the slope of the loss, take a small step downhill.
    """
    n, n_features = X.shape
    Y = (y[:, None] == np.arange(N_CLASSES)[None, :]).astype(float)   # right diagnosis as 0/1 columns
    W = np.zeros((n_features, N_CLASSES))
    b = np.zeros(N_CLASSES)
    losses = []
    for step in range(steps):
        P = softmax(X @ W + b)
        loss = -np.mean(np.log(P[np.arange(n), y] + 1e-12)) + l2 / 2 * np.sum(W ** 2)
        losses.append(loss)
        W = W - lr * (X.T @ (P - Y) / n + l2 * W)      # slope with respect to W, then a step
        b = b - lr * (P - Y).mean(axis=0)              # slope with respect to b, then a step
    return W, b, losses


def logistic_probabilities(X, W, b):
    return softmax(X @ W + b)


# ---------------------------------------------------------------------
# 2. k-Nearest Neighbours
# ---------------------------------------------------------------------
def knn_scores(X_fit, y_fit, X_new, k):
    # Squared distance of every new vehicle to every earlier vehicle:
    # (a - b)^2 = a^2 + b^2 - 2ab
    D = (X_new ** 2).sum(axis=1)[:, None] + (X_fit ** 2).sum(axis=1)[None, :] - 2 * X_new @ X_fit.T
    nearest = np.argsort(D, axis=1)[:, :k]             # positions of the k closest earlier vehicles
    labels = y_fit[nearest]                            # their diagnoses
    votes = np.zeros((len(X_new), N_CLASSES))
    for c in range(N_CLASSES):
        votes[:, c] = (labels == c).sum(axis=1)        # how many of the k neighbours say "c"
    return votes / k


# ---------------------------------------------------------------------
# 3. Decision Tree (the questions are "is this 0/1 column equal to 1?")
# ---------------------------------------------------------------------
def gini(counts):
    # Gini = 1 - sum(share^2). It is 0 when the group has only one diagnosis (pure).
    return 1 - np.sum((counts / counts.sum()) ** 2)


def build_tree(X, Y_onehot, rows, depth, max_depth, rng=None, n_try=None):
    """
    X = 0/1 matrix, Y_onehot = right diagnosis as 0/1 columns,
    rows = the rows that reached this box (node) of the tree.
    n_try (used only by the random forest): only this many random columns are allowed as the question.
    """
    counts = Y_onehot[rows].sum(axis=0)            # how many rows of each diagnosis are in this box
    node = {'counts': counts}                      # a leaf only remembers the counts
    n = len(rows)
    # Stop if the tree is deep enough, the box is tiny, or the box is already pure
    if depth >= max_depth or n < 2 or (counts > 0).sum() == 1:
        return node

    Xr = X[rows]
    n_yes = Xr.sum(axis=0)                         # rows with the column = 1
    n_no = n - n_yes
    counts_yes = Y_onehot[rows].T @ Xr             # diagnosis counts for "yes"  (35 x columns)
    counts_no = counts[:, None] - counts_yes       # diagnosis counts for "no"
    gini_yes = 1 - ((counts_yes / np.maximum(n_yes, 1)) ** 2).sum(axis=0)
    gini_no = 1 - ((counts_no / np.maximum(n_no, 1)) ** 2).sum(axis=0)
    weighted = (n_yes * gini_yes + n_no * gini_no) / n      # smaller = purer groups after the question
    weighted[(n_yes == 0) | (n_no == 0)] = np.inf           # a question that does not split is useless

    if n_try is not None:                          # random forest: block all columns except a few random ones
        allowed = rng.choice(X.shape[1], size=n_try, replace=False)
        blocked = np.ones(X.shape[1], dtype=bool)
        blocked[allowed] = False
        weighted[blocked] = np.inf

    best = int(np.argmin(weighted))
    if weighted[best] >= gini(counts) - 1e-12:     # no question makes the groups purer -> stop
        return node
    yes = Xr[:, best] == 1
    node['column'] = best
    node['yes'] = build_tree(X, Y_onehot, rows[yes], depth + 1, max_depth, rng, n_try)
    node['no'] = build_tree(X, Y_onehot, rows[~yes], depth + 1, max_depth, rng, n_try)
    return node


def tree_scores(node, X, rows=None, out=None):
    # Send every row down the tree. At a leaf, the score is the share of each diagnosis in that leaf.
    if out is None:
        out = np.zeros((len(X), N_CLASSES))
        rows = np.arange(len(X))
    if 'column' not in node:
        out[rows] = node['counts'] / node['counts'].sum()
        return out
    yes = X[rows, node['column']] == 1
    tree_scores(node['yes'], X, rows[yes], out)
    tree_scores(node['no'], X, rows[~yes], out)
    return out


def count_leaves(node):
    return 1 if 'column' not in node else count_leaves(node['yes']) + count_leaves(node['no'])


def onehot_labels(y):
    return (y[:, None] == np.arange(N_CLASSES)[None, :]).astype(float)


# ---------------------------------------------------------------------
# 4. Random Forest
# ---------------------------------------------------------------------
def train_forest(X, y, n_trees=50, max_depth=100, seed=0):
    Y = onehot_labels(y)
    n_try = int(np.sqrt(X.shape[1]))               # each question looks at sqrt(columns) random columns
    rng = np.random.default_rng(seed)
    forest = []
    for t in range(n_trees):
        sample = rng.integers(0, len(X), size=len(X))     # draw rows WITH replacement ("bootstrap")
        forest.append(build_tree(X, Y, sample, 0, max_depth, rng, n_try))
    return forest


def forest_scores(forest, X):
    # Average of the scores of all trees
    return np.mean([tree_scores(t, X) for t in forest], axis=0)


##############################################################################
# PART 4 - ASSOCIATION RULES (Apriori)
##############################################################################
SYMPTOM_COLS = ['Symptom_1', 'Symptom_2', 'Symptom_3']


def make_baskets(df):
    # One set of items per vehicle. The diagnosis gets the prefix 'DX: ' so we can find it later.
    baskets = []
    for i in range(len(df)):
        items = set(df.loc[i, SYMPTOM_COLS]) - {'No_Symptom'}
        items.add('DX: ' + df.loc[i, 'Diagnosis'])
        baskets.append(items)
    return baskets


def apriori(baskets, min_support=0.005):
    """
    Find all itemsets (groups of items) that appear in at least min_support of the baskets.
    Idea: a group can only be frequent if ALL its smaller sub-groups are frequent.
    So we grow the groups one item at a time and throw away the weak ones early.
    """
    n = len(baskets)
    min_count = int(np.ceil(min_support * n))

    # Size 1: count every single item
    counts = {}
    for basket in baskets:
        for item in basket:
            counts[(item,)] = counts.get((item,), 0) + 1
    level = {k: v for k, v in counts.items() if v >= min_count}
    frequent = dict(level)

    size = 1
    while len(level) > 0:
        # (a) Join: two groups that share all items except the last one make a bigger candidate
        keys = sorted(level)
        candidates = set()
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                if keys[a][:-1] != keys[b][:-1]:
                    break
                new = keys[a] + (keys[b][-1],)
                # (b) Prune: every smaller sub-group of the candidate must be frequent
                if all(sub in level for sub in combinations(new, size)):
                    candidates.add(new)
        size += 1
        # (c) Count the candidates in the baskets
        counts = {}
        for basket in baskets:
            for group in combinations(sorted(basket), size):
                if group in candidates:
                    counts[group] = counts.get(group, 0) + 1
        level = {k: v for k, v in counts.items() if v >= min_count}
        frequent.update(level)
    return frequent


def make_rules(frequent, n_baskets):
    # Keep only rules of the form  symptoms -> one diagnosis
    rows = []
    for itemset, count_xy in frequent.items():
        if len(itemset) < 2:
            continue
        for item in itemset:
            if not item.startswith('DX: '):
                continue
            left = tuple(i for i in itemset if i != item)
            if any(i.startswith('DX: ') for i in left):
                continue
            count_x = frequent[left]
            count_y = frequent[(item,)]
            confidence = count_xy / count_x
            lift = confidence / (count_y / n_baskets)
            rows.append({'if_symptoms': ' + '.join(left), 'then_diagnosis': item[4:],
                         'count': count_xy, 'support': count_xy / n_baskets,
                         'confidence': confidence, 'lift': lift})
    return pd.DataFrame(rows)


##############################################################################
# PART 5 - LOOKUP TABLE AND PRICE RANGE
##############################################################################
SEGMENT_OF_MAKE = {
    'Maruti Suzuki': 'Budget', 'Tata': 'Budget', 'Renault': 'Budget',
    'Hyundai': 'Mid', 'Kia': 'Mid', 'Honda': 'Mid', 'Toyota': 'Mid', 'Ford': 'Mid', 'Mahindra': 'Mid',
    'Volkswagen': 'Premium', 'Skoda': 'Premium', 'Jeep': 'Premium',
}

FIXED_COLUMNS = ['System_Category', 'Likely_Part_Affected', 'OBD_Code',
                 'Severity_Level', 'Urgency_Status', 'Suggested_Action']


def diagnosis_table(df):
    # One row per diagnosis with its fixed facts and its repair time range
    facts = df.groupby('Diagnosis')[FIXED_COLUMNS].first()
    hours = df.groupby('Diagnosis')['Estimated_Repair_Time_Hours'].agg(
        repair_min='min', repair_median='median', repair_max='max')
    return facts.join(hours)


def load_prices(path='data/parts_repair_price_reference.csv'):
    return pd.read_csv(path)


def cost_range(prices, part, make):
    """
    Returns the price row for this part and the segment of this car make,
    or None if the part is not in the price file.
    """
    segment = SEGMENT_OF_MAKE.get(make, 'Mid')       # an unknown make is treated as Mid
    row = prices[(prices['Part_Component'] == part) & (prices['Vehicle_Segment'] == segment)]
    if len(row) == 0:
        return None
    row = row.iloc[0]
    return {'segment': segment,
            'oem_price': int(row['OEM_Price_INR']),
            'aftermarket_price': int(row['Aftermarket_Price_INR']),
            'labour': int(row['Labour_Cost_INR']),
            'total_min': int(row['Typical_Total_Cost_Min_INR']),
            'total_max': int(row['Typical_Total_Cost_Max_INR'])}


##############################################################################
# PART 6 - FOLLOW-UP QUESTION ENGINE
##############################################################################
def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0     # + 0.0 turns -0.0 into 0.0


def build_bank(df, train_rows, feature_names):
    """
    Collect the follow-up questions from the TRAIN rows only.
    Returns a dictionary:  question -> {'answers': [...], 'columns': [column number of each token],
                                        'table': 35 x n_answers table of P(answer | diagnosis)}
    """
    classes = sorted(df['Diagnosis'].unique())
    class_number = {c: i for i, c in enumerate(classes)}
    column_of = {name: j for j, name in enumerate(feature_names)}

    # Every token looks like  'question | answer'
    bank = {}
    for name in feature_names:
        if ' | ' in name:
            question, answer = name.rsplit(' | ', 1)
            bank.setdefault(question, {'answers': [], 'columns': []})
            bank[question]['answers'].append(answer)
            bank[question]['columns'].append(column_of[name])

    # Count how often every answer happens for every diagnosis (train rows only)
    train = df.iloc[train_rows]
    pairs = [('Followup_Question_1', 'Followup_Answer_1'), ('Followup_Question_2', 'Followup_Answer_2')]
    for question, info in bank.items():
        counts = np.zeros((N_CLASSES, len(info['answers'])))
        for q_col, a_col in pairs:
            rows = train[train[q_col] == question]
            for diagnosis, answer in zip(rows['Diagnosis'], rows[a_col]):
                counts[class_number[diagnosis], info['answers'].index(answer)] += 1
        # +1 to every cell so that nothing has probability 0 ("Laplace smoothing")
        smooth = counts + 1
        info['table'] = smooth / smooth.sum(axis=1, keepdims=True)
        # A diagnosis that NEVER gets this question tells us nothing about the answer: all answers equal
        never = counts.sum(axis=1) == 0
        info['table'][never] = 1 / len(info['answers'])
    return bank


def with_answer(x, bank, question, answer):
    # Copy of the input with the token "question | answer" switched on
    new_x = x.copy()
    new_x[bank[question]['columns'][bank[question]['answers'].index(answer)]] = 1
    return new_x


def rank_questions(x, W, b, bank, already_asked):
    """
    For every question that was not asked yet, find its information gain.
    Returns a list of (information gain, question), best first.
    """
    p_now = softmax((x @ W + b)[None, :])[0]
    h_now = entropy(p_now)
    result = []
    for question, info in bank.items():
        if question in already_asked:
            continue
        # How likely is each answer? sum over diagnoses of P(diagnosis) * P(answer | diagnosis)
        p_answer = p_now @ info['table']
        expected = 0.0
        for k, answer in enumerate(info['answers']):
            p_new = softmax((with_answer(x, bank, question, answer) @ W + b)[None, :])[0]
            expected += p_answer[k] * entropy(p_new)
        result.append((h_now - expected, question))
    result.sort(reverse=True)
    return result


def true_answers_of_row(df, row):
    # The follow-up questions and answers that this row really has: {question: answer}
    found = {}
    for q_col, a_col in [('Followup_Question_1', 'Followup_Answer_1'), ('Followup_Question_2', 'Followup_Answer_2')]:
        if df.loc[row, q_col] != 'No_Followup':
            found[df.loc[row, q_col]] = df.loc[row, a_col]
    return found


def simulate_conversations(df, rows, X, y, W, b, bank, max_questions=4, how='best', seed=0):
    """
    Test the question engine on rows the model never trained on.

    For every row we start with the symptoms only. Then, up to max_questions times:
      - the engine picks a question  (how='best': biggest information gain, how='random': a random question)
      - if this row really has that question in the data, the answer is added to the input
      - if not, the patient "cannot answer" and nothing is added (the question is still counted as asked)
    After every question we check if the top-1 and top-3 diagnosis are right.

    Returns two lists (top-1 accuracy, top-3 accuracy) of length max_questions + 1
    (index 0 = before any question).
    """
    rng = np.random.default_rng(seed)
    n_symptom_columns = sum(1 for name in bank_feature_free_columns(bank, X.shape[1]))
    top1 = np.zeros(max_questions + 1)
    top3 = np.zeros(max_questions + 1)
    all_questions = list(bank)
    for row in rows:
        x = X[row].copy()
        # remove the follow-up tokens: we start from the symptoms only
        for info in bank.values():
            x[info['columns']] = 0
        truth = true_answers_of_row(df, row)
        asked = set()
        for step in range(max_questions + 1):
            scores = x @ W + b
            top1[step] += scores.argmax() == y[row]
            top3[step] += y[row] in np.argsort(-scores)[:3]
            if step == max_questions:
                break
            if how == 'best':
                question = rank_questions(x, W, b, bank, asked)[0][1]
            else:
                question = rng.choice([q for q in all_questions if q not in asked])
            asked.add(question)
            if question in truth:
                x = with_answer(x, bank, question, truth[question])
    return top1 / len(rows), top3 / len(rows)


def bank_feature_free_columns(bank, n_columns):
    # (small helper) the columns that are NOT follow-up tokens, i.e. the symptom columns
    token_columns = set(c for info in bank.values() for c in info['columns'])
    return [j for j in range(n_columns) if j not in token_columns]

##############################################################################
# PART 7 - MAIN: run everything, step by step
##############################################################################
def main():
    # Always work from the project folder, so the data paths below are right
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

    # ---------------------------------------------------------------- step 1
    print('\n=== STEP 1: cleaning ===')
    raw = pd.read_csv('data/vehicle_diagnostic_dataset_v2.csv')
    df = clean_all(raw).reset_index(drop=True)
    print('Raw shape  :', raw.shape)
    print('Clean shape:', df.shape, '| missing values left:', int(df.isna().sum().sum()))

    # ---------------------------------------------------------------- step 2
    print('\n=== STEP 2: features and split ===')
    X, feature_names, classes, y = build_inputs(df)
    train_rows, test_rows = stratified_split(y, 0.2, 42)
    X_train, y_train = X[train_rows], y[train_rows]
    X_test, y_test = X[test_rows], y[test_rows]
    print('Inputs: %d columns | diagnoses: %d | train rows: %d | test rows: %d' % (
        X.shape[1], len(classes), len(train_rows), len(test_rows)))
    print('Random guess would be right %.1f%% of the time.' % (100 / len(classes)))

    # ---------------------------------------------------------------- step 3
    print('\n=== STEP 3: models (all by hand) ===')
    # 3a. Logistic regression. Choose the L2 penalty with 5-fold cross-validation on TRAIN rows only.
    folds = make_folds(len(X_train), k=5, seed=1)
    cv = {}
    for l2 in (1e-4, 1e-3, 1e-2):
        scores = []
        for k in range(5):
            valid = folds[k]
            fit = np.concatenate([folds[j] for j in range(5) if j != k])
            W_cv, b_cv, _ = train_logistic(X_train[fit], y_train[fit], l2=l2)
            scores.append(accuracy(y_train[valid], X_train[valid] @ W_cv + b_cv))
        cv[l2] = float(np.mean(scores))
    best_l2 = max(cv, key=cv.get)
    print('5-fold accuracy for every L2:', {k: round(v, 4) for k, v in cv.items()}, '-> chosen', best_l2)
    W, b, losses = train_logistic(X_train, y_train, l2=best_l2)
    scores_lr = logistic_probabilities(X_test, W, b)

    # 3b. kNN, decision tree, random forest (settings found in notebook 05)
    scores_knn = knn_scores(X_train, y_train, X_test, 25)
    Y_train = onehot_labels(y_train)
    tree = build_tree(X_train, Y_train, np.arange(len(X_train)), 0, 100)
    scores_tree = tree_scores(tree, X_test)
    forest = train_forest(X_train, y_train, n_trees=50, max_depth=100, seed=0)
    scores_rf = forest_scores(forest, X_test)
    print('Decision tree: %d leaves, train accuracy %.4f (it over-fits)' % (
        count_leaves(tree), accuracy(y_train, tree_scores(tree, X_train))))

    results = pd.DataFrame({'model': ['Logistic Regression', 'kNN (k=25)', 'Decision Tree', 'Random Forest (50 trees)']})
    all_scores = [scores_lr, scores_knn, scores_tree, scores_rf]
    results['accuracy'] = [accuracy(y_test, s) for s in all_scores]
    results['top-3'] = [top_k_accuracy(y_test, s) for s in all_scores]
    results['macro F1'] = [macro_f1(y_test, s) for s in all_scores]
    print('\nResults on the', len(test_rows), 'test rows:')
    print(results.round(4).to_string(index=False))

    # ---------------------------------------------------------------- step 4
    print('\n=== STEP 4: association rules (Apriori) ===')
    baskets = make_baskets(df)
    frequent = apriori(baskets, min_support=0.005)
    rules = make_rules(frequent, len(baskets))
    print('Frequent itemsets:', len(frequent), '| rules:', len(rules),
          '| rules with confidence 1.0:', int((rules['confidence'] >= 0.9999).sum()))
    print(rules.sort_values(['confidence', 'count'], ascending=False).head(3)[
        ['if_symptoms', 'then_diagnosis', 'count', 'confidence', 'lift']].to_string(index=False))

    # ---------------------------------------------------------------- step 5
    print('\n=== STEP 5: follow-up questions (information gain) vs random questions ===')
    bank = build_bank(df, train_rows, feature_names)
    best = simulate_conversations(df, test_rows, X, y, W, b, bank, max_questions=4, how='best')
    rand = simulate_conversations(df, test_rows, X, y, W, b, bank, max_questions=4, how='random')
    table = pd.DataFrame({'questions asked': range(5),
                          'engine top-1': best[0].round(4), 'random top-1': rand[0].round(4),
                          'engine top-3': best[1].round(4), 'random top-3': rand[1].round(4)})
    print(table.to_string(index=False))
    print('(The random column can differ by a few tenths of a point from the README table, because random questions are random.')
    print(' The engine column is always the same.)')

    # ---------------------------------------------------------------- step 6
    print('\n=== STEP 6: lookup and price range (example) ===')
    dx_table = diagnosis_table(df)
    prices = load_prices()
    dx = 'Worn brake pads'
    facts = dx_table.loc[dx]
    print('Diagnosis:', dx, '| severity:', facts['Severity_Level'], '| urgency:', facts['Urgency_Status'])
    print('Suggested action:', facts['Suggested_Action'], '| repair median: %.1f hours' % facts['repair_median'])
    for make in ['Maruti Suzuki', 'Hyundai', 'Skoda']:
        c = cost_range(prices, facts['Likely_Part_Affected'], make)
        print('  %-14s (%s): %d to %d INR' % (make, c['segment'], c['total_min'], c['total_max']))

    print('\nDone. (Data is synthetic: these numbers are not real-world accuracy.)')


if __name__ == '__main__':
    main()
