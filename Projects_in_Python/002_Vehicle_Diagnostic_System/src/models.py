"""
models.py
---------
Four models, all written by hand with numpy (no machine-learning library):

  1. Logistic Regression (softmax)  - gives a probability for every diagnosis
  2. k-Nearest Neighbours (kNN)     - looks at the k most similar earlier vehicles
  3. Decision Tree                  - a chain of yes/no questions
  4. Random Forest                  - many trees that vote

Every model gives "scores": a table with one row per vehicle and one column
per diagnosis (35 columns). A bigger score means "more likely".
The tests/ folder checks every model against the scikit-learn library.
The library is used ONLY for this check.
"""

import numpy as np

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
