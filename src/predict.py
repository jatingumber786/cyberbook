"""Score rows of precomputed numeric URL features."""
import argparse
import joblib
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--input', required=True, help='CSV containing the exact training feature columns')
a = p.parse_args()
bundle = joblib.load(a.model)
model, features = bundle['model'], bundle['features']
data = pd.read_csv(a.input)
missing = [c for c in features if c not in data.columns]
if missing:
    raise ValueError(f'Missing required feature columns: {missing}')
prob = model.predict_proba(data[features])[:, 1]
result = pd.DataFrame({'phishing_probability': prob, 'predicted_label': (prob >= 0.5).astype(int)})
print(result.to_string(index=False))
