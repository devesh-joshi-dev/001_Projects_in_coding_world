"""
Tests for src/rules.py, src/lookup.py and src/followup.py
Run:   python -m pytest tests/test_rules_lookup_followup.py -s
"""
import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from src import data_prep as D, models as M, rules as R, lookup as L, followup as F

df = D.load_clean()


def test_apriori_vs_library():
    # mlxtend is a library that has Apriori. We use it ONLY to check our own code.
    from mlxtend.frequent_patterns import apriori as library_apriori
    baskets = R.make_baskets(df)
    ours = R.apriori(baskets, min_support=0.005)
    items = sorted(set().union(*baskets))
    table = pd.DataFrame([[item in b for item in items] for b in baskets], columns=items)
    lib = library_apriori(table, min_support=0.005, use_colnames=True)
    lib_sets = {tuple(sorted(s)): round(sup * len(baskets)) for s, sup in zip(lib['itemsets'], lib['support'])}
    our_sets = {tuple(sorted(k)): v for k, v in ours.items()}
    print('Itemsets: ours %d | library %d' % (len(our_sets), len(lib_sets)))
    assert our_sets == lib_sets                          # same itemsets with the same counts


def test_rule_confidence_by_hand():
    baskets = R.make_baskets(df)
    rules = R.make_rules(R.apriori(baskets), len(baskets))
    top = rules.sort_values('count', ascending=False).iloc[0]
    has_symptom = df[R.SYMPTOM_COLS].eq(top['if_symptoms']).any(axis=1)
    both = has_symptom & (df['Diagnosis'] == top['then_diagnosis'])
    assert abs(both.sum() / has_symptom.sum() - top['confidence']) < 1e-12


def test_lookup_columns_are_fixed_per_diagnosis():
    for col in L.FIXED_COLUMNS:
        assert df.groupby('Diagnosis')[col].nunique().max() == 1, col


def test_every_part_and_make_has_a_price():
    prices = L.load_prices()
    assert set(df['Likely_Part_Affected']) <= set(prices['Part_Component'])
    assert set(df['Make']) <= set(L.SEGMENT_OF_MAKE)
    assert (prices['Typical_Total_Cost_Min_INR'] <= prices['Typical_Total_Cost_Max_INR']).all()
    row = L.cost_range(prices, 'Brake Pads', 'Maruti Suzuki')
    assert row['segment'] == 'Budget' and row['total_min'] <= row['total_max']


def test_entropy():
    assert abs(F.entropy(np.ones(35) / 35) - np.log2(35)) < 1e-12    # 35 equal diagnoses: 5.13 bits
    assert F.entropy(np.array([1.0, 0, 0])) == 0                      # fully sure: 0 bits


def test_question_engine_beats_random_questions():
    X, names, classes, y = D.build_inputs(df)
    train, test = D.stratified_split(y)
    model = np.load('models/logistic_model.npz')
    W, b = model['W'], model['b']
    bank = F.build_bank(df, train, names)
    rows = test[:400]
    best = F.simulate_conversations(df, rows, X, y, W, b, bank, max_questions=4, how='best')
    rand = F.simulate_conversations(df, rows, X, y, W, b, bank, max_questions=4, how='random')
    print('Top-1 after 0..4 questions, engine:', np.round(best[0], 3))
    print('Top-1 after 0..4 questions, random:', np.round(rand[0], 3))
    assert best[0][4] > rand[0][4] + 0.02
    # The best question of a vehicle must have a positive information gain
    x = X[test[0]].copy()
    for info in bank.values():
        x[info['columns']] = 0
    gains = F.rank_questions(x, W, b, bank, set())
    assert gains[0][0] > 0
