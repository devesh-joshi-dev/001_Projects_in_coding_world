"""
rules.py
--------
Association rules written by hand (Apriori idea).

Every vehicle is a "basket" of items:  its symptoms + its diagnosis.
Example basket: {'Grinding noise while braking', 'Longer stopping distance', 'DX: Worn brake pads'}

A rule looks like:   IF symptom A (and symptom B)  THEN diagnosis D
  support    = how many baskets have everything in the rule / all baskets
  confidence = of the baskets that have the "IF" symptoms, how many also have D
  lift       = confidence / (share of D in all baskets).  Lift above 1 means:
               the symptoms really raise the chance of D (more than guessing).
We use the rules to EXPLAIN a result in the dashboard ("why this diagnosis?").
"""

from itertools import combinations
import numpy as np
import pandas as pd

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
