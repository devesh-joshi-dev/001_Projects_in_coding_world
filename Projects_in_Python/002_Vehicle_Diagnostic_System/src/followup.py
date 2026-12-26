"""
followup.py
-----------
Which follow-up question should the system ask next?

Idea (simple): a good question is one whose answer makes us MORE SURE about the diagnosis.
"How sure" is measured with ENTROPY:
    entropy = - sum( p * log2(p) )   over the 35 diagnoses
  - If one diagnosis has probability 1, entropy = 0 bits (fully sure).
  - If all 35 are equally likely, entropy = log2(35) = 5.13 bits (fully confused).

For a question q with possible answers a1, a2, a3 we do this:
  1. Guess how likely each answer is (from the data).
  2. For each answer, add it to the input and let the model give new probabilities.
  3. Expected entropy = sum over answers of  P(answer) * entropy(new probabilities).
  4. Information gain = entropy now - expected entropy.
The question with the biggest information gain is asked first.
"""

import numpy as np
from src.models import softmax, N_CLASSES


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
