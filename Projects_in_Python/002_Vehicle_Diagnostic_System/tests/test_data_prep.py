"""
Tests for src/data_prep.py
Run all tests with:   python -m pytest tests/ -s
"""
import sys
sys.path.insert(0, '.')

import numpy as np
from src import data_prep as D


def test_inputs_and_split():
    df = D.load_clean()
    X, names, classes, y = D.build_inputs(df)
    assert X.shape == (5911, 222)                       # 134 symptoms + 88 follow-up tokens
    assert len(names) == 222 and len(classes) == 35
    assert set(np.unique(X)) == {0.0, 1.0}              # only 0 and 1
    assert 1 <= X[:, :134].sum(axis=1).min() and X[:, :134].sum(axis=1).max() <= 3   # 1 to 3 symptoms

    train, test = D.stratified_split(y)
    assert len(train) + len(test) == len(y)
    assert len(set(train) & set(test)) == 0             # no row is in both parts
    assert len(np.unique(y[train])) == 35 and len(np.unique(y[test])) == 35   # all diagnoses in both parts
    share_train = np.bincount(y[train]) / len(train)
    share_test = np.bincount(y[test]) / len(test)
    print('Largest difference in diagnosis share (train - test): %.4f' % np.abs(share_train - share_test).max())
    assert np.abs(share_train - share_test).max() < 0.005
