"""
train.py
--------
Trains the final model (Logistic Regression) and saves it, so the dashboard can use it.

How to run:   python -m src.train
"""

import json
import os
import numpy as np

from src import data_prep as D
from src import models as M


def choose_l2(X_train, y_train, candidates=(1e-4, 1e-3, 1e-2)):
    # Try every L2 strength with 5-fold cross-validation and keep the best one.
    # (L2 = a small penalty on big weights, it stops the model from over-fitting.)
    folds = D.make_folds(len(X_train), k=5, seed=1)
    result = {}
    for l2 in candidates:
        scores = []
        for k in range(5):
            valid = folds[k]
            fit = np.concatenate([folds[j] for j in range(5) if j != k])
            W, b, _ = M.train_logistic(X_train[fit], y_train[fit], l2=l2)
            scores.append(M.accuracy(y_train[valid], X_train[valid] @ W + b))
        result[l2] = float(np.mean(scores))
    best = max(result, key=result.get)
    return best, result


def main():
    df = D.load_clean()
    X, feature_names, classes, y = D.build_inputs(df)
    train_rows, test_rows = D.stratified_split(y)
    best_l2, cv = choose_l2(X[train_rows], y[train_rows])
    print('5-fold accuracy for every L2:', cv, '-> chosen', best_l2)

    W, b, losses = M.train_logistic(X[train_rows], y[train_rows], l2=best_l2)
    scores = M.logistic_probabilities(X[test_rows], W, b)
    print('Test accuracy: %.4f | top-3: %.4f' % (M.accuracy(y[test_rows], scores), M.top_k_accuracy(y[test_rows], scores)))

    os.makedirs('models', exist_ok=True)
    np.savez_compressed('models/logistic_model.npz', W=W, b=b)
    with open('models/model_info.json', 'w') as f:
        json.dump({'feature_names': feature_names, 'classes': list(classes), 'l2': best_l2,
                   'train_rows': len(train_rows), 'test_rows': len(test_rows)}, f, indent=1)
    print('Saved models/logistic_model.npz and models/model_info.json')


if __name__ == '__main__':
    main()
