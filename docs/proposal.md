# Proposal and methodology

## Abstract
This project studies whether interpretable machine learning can classify websites as legitimate or phishing from precomputed URL characteristics. It compares logistic regression, random forest, and histogram gradient boosting with a stratified held-out evaluation. Permutation importance is used to summarize which input features influence model performance. The work emphasizes reproducibility, transparent reporting, and limitations caused by dataset age, label noise, and distribution shift.

## Proposed chapters
1. Introduction and problem statement
2. Related work and threat context
3. Dataset, feature definitions, and ethics
4. Methodology and implementation
5. Results and explainability
6. Limitations, conclusion, and future work

## Milestones
1. Select a public dataset; document citation, license, date, labels, and features.
2. Inspect class balance, missingness, duplicates, and possible leakage.
3. Train baselines with fixed stratified split and seed.
4. Compare metrics and inspect confusion matrix and permutation importance.
5. Discuss limitations and produce the final report with reproducibility details.

## Important methodological note
Do not tune hyperparameters or select features against the held-out test results. For stronger evidence, use cross-validation on training data and a time-based or independent external test set when available. Report threshold choice and the cost of false negatives and false positives. Explainability scores describe model behavior, not causal evidence.
