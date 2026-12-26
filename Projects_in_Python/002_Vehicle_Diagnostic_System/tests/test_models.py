"""
Tests for src/models.py
Every model of ours is compared with the scikit-learn library.
The library is used ONLY here, as a second opinion. It is never used inside src/.
Run:   python -m pytest tests/test_models.py -s
"""
import sys
sys.path.insert(0, '.')

import numpy as np
from src import data_prep as D
from src import models as M

df = D.load_clean()
X, names, classes, y = D.build_inputs(df)
train, test = D.stratified_split(y)
X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]


def test_logistic_gradient_is_correct():
    # The slope formula is checked with a tiny change of one weight ("numerical derivative")
    Xs, ys = X_train[:300], y_train[:300]
    rng = np.random.default_rng(0)
    W0 = rng.normal(0, 0.1, size=(X.shape[1], 35))
    b0 = np.zeros(35)

    def loss(W):
        P = M.softmax(Xs @ W + b0)
        return -np.mean(np.log(P[np.arange(300), ys] + 1e-12)) + 1e-3 / 2 * np.sum(W ** 2)

    P = M.softmax(Xs @ W0 + b0)
    Y = M.onehot_labels(ys)
    gradient = Xs.T @ (P - Y) / 300 + 1e-3 * W0            # the formula used in train_logistic
    i, j, h = 5, 7, 1e-5
    Wp, Wm = W0.copy(), W0.copy()
    Wp[i, j] += h
    Wm[i, j] -= h
    numeric = (loss(Wp) - loss(Wm)) / (2 * h)
    print('gradient formula %.8f | numerical %.8f' % (gradient[i, j], numeric))
    assert abs(gradient[i, j] - numeric) < 1e-7


def test_logistic_vs_library():
    from sklearn.linear_model import LogisticRegression
    W, b, losses = M.train_logistic(X_train, y_train, l2=1e-4)
    ours = M.accuracy(y_test, M.logistic_probabilities(X_test, W, b))
    lib = LogisticRegression(C=1 / (len(y_train) * 1e-4), max_iter=3000).fit(X_train, y_train).score(X_test, y_test)
    print('Logistic: ours %.4f | library %.4f' % (ours, lib))
    assert all(losses[i + 1] <= losses[i] + 1e-12 for i in range(len(losses) - 1))   # loss only goes down
    assert abs(ours - lib) < 0.02


def test_knn_vs_library():
    from sklearn.neighbors import KNeighborsClassifier
    ours = M.accuracy(y_test, M.knn_scores(X_train, y_train, X_test, 25))
    lib = KNeighborsClassifier(n_neighbors=25).fit(X_train, y_train).score(X_test, y_test)
    print('kNN: ours %.4f | library %.4f' % (ours, lib))
    assert abs(ours - lib) < 0.02


def test_tree_vs_library():
    from sklearn.tree import DecisionTreeClassifier
    tree = M.build_tree(X_train, M.onehot_labels(y_train), np.arange(len(X_train)), 0, 100)
    ours = M.accuracy(y_test, M.tree_scores(tree, X_test))
    lib = DecisionTreeClassifier(max_depth=100, random_state=0).fit(X_train, y_train).score(X_test, y_test)
    print('Tree: ours %.4f | library %.4f | our leaves %d' % (ours, lib, M.count_leaves(tree)))
    assert abs(ours - lib) < 0.03
    # Gini checks: pure group 0, two equal classes 0.5, 35 equal classes 1 - 1/35
    assert M.gini(np.array([10, 0])) == 0
    assert abs(M.gini(np.array([5, 5])) - 0.5) < 1e-12
    assert abs(M.gini(np.ones(35)) - (1 - 1 / 35)) < 1e-12


def test_forest_vs_library():
    from sklearn.ensemble import RandomForestClassifier
    forest = M.train_forest(X_train, y_train, n_trees=50)
    ours = M.accuracy(y_test, M.forest_scores(forest, X_test))
    lib = RandomForestClassifier(n_estimators=50, max_features='sqrt', random_state=0).fit(X_train, y_train).score(X_test, y_test)
    print('Forest: ours %.4f | library %.4f' % (ours, lib))
    assert abs(ours - lib) < 0.03


def test_metrics_on_a_tiny_example():
    scores = np.zeros((4, 35))
    scores[0, 3] = 1; scores[1, 4] = 1; scores[2, 5] = 1; scores[3, 6] = 1
    truth = np.array([3, 4, 9, 6])           # rows 0, 1, 3 are right
    assert M.accuracy(truth, scores) == 0.75
