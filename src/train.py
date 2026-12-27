"""Train and evaluate reproducible baseline classifiers."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--target', default='label')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    X, y = load_dataset(args.data, args.target)
    if y.nunique() != 2:
        raise ValueError('This baseline currently expects binary labels.')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y)
    models = {
        'logistic_regression': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight='balanced', random_state=args.seed)),
        'random_forest': make_pipeline(SimpleImputer(strategy='median'),
            RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=args.seed, n_jobs=-1)),
        'hist_gradient_boosting': make_pipeline(SimpleImputer(strategy='median'),
            HistGradientBoostingClassifier(random_state=args.seed)),
    }
    out = Path('results'); out.mkdir(exist_ok=True)
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        metrics = {'classification_report': classification_report(y_test, pred, output_dict=True, zero_division=0),
                   'confusion_matrix': confusion_matrix(y_test, pred).tolist()}
        if probabilities is not None:
            metrics['roc_auc'] = float(roc_auc_score(y_test, probabilities))
        scores[name] = metrics
    best_name = max(scores, key=lambda n: scores[n]['classification_report']['macro avg']['f1-score'])
    best = models[best_name]
    joblib.dump({'model': best, 'features': list(X.columns), 'positive_label': 1}, out/'model.joblib')
    importance = permutation_importance(best, X_test, y_test, n_repeats=10,
        random_state=args.seed, scoring='f1_macro', n_jobs=-1)
    pd.DataFrame({'feature': X.columns, 'importance_mean': importance.importances_mean,
                  'importance_std': importance.importances_std}).sort_values('importance_mean', ascending=False).to_csv(out/'permutation_importance.csv', index=False)
    summary = {'seed': args.seed, 'train_rows': len(X_train), 'test_rows': len(X_test),
               'features': list(X.columns), 'models': scores, 'selected_model': best_name,
               'selection_note': 'Selected by held-out macro F1; report all models and avoid treating this single split as definitive.'}
    (out/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"Selected {best_name}; artifacts saved under {out}/")

if __name__ == '__main__':
    main()
