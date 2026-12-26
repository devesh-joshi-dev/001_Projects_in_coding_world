# Model Card

## Model
Multi-class **Logistic Regression** (softmax), written by hand in numpy.
* Input: 222 yes/no columns = 134 symptoms + 88 follow-up "question | answer" pairs.
* Output: probability for each of 35 diagnoses.
* Training: gradient descent, learning rate 0.5, 500 steps, L2 penalty 1e-4 (chosen by 5-fold cross-validation from 1e-4, 1e-3, 1e-2).
* Data: 4726 training rows, 1185 test rows (stratified 80/20 split, seed 42).

## Intended use
Learning and portfolio demonstration of a small data science workflow. **Not** for real repair decisions.

## Performance (test rows, synthetic data)
| Measure | Value |
|---|---|
| Accuracy (top-1) | 78.73% |
| Top-3 accuracy | 96.79% |
| Macro F1 | 0.761 |
| Standard error of accuracy | about 1.2 points |
| Random guess / majority class | 2.9% / 3.7% |

Other models tried (kNN, Decision Tree, Random Forest) are listed in the README. The logistic model was the best or tied-best.

## Follow-up question engine
Chooses the question with the largest expected information gain (entropy before minus expected entropy after). In a strict simulation on the test rows, top-1 accuracy went from 71.22% (symptoms only) to 78.65% after 4 engine questions, but stayed at about 72% with random questions.

## Limits
* Trained and tested only on synthetic data; real-world performance is unknown.
* 35 diagnoses, cars only. An unknown problem will still get one of the 35 answers.
* Probabilities are under-confident (for example, when the model said 80%+ it was right 98.9% of the time on the test rows).
* Vehicle details (make, model, year, km) are not model inputs because they added nothing in this data.
* The price range comes from a reference table and our own make → segment rule. It is not a quote.
