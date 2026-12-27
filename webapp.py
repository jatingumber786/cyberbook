from flask import Flask, jsonify, render_template, request
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from data_utils import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

app = Flask(__name__, template_folder='templates', static_folder='static')
DATA = ROOT / 'phishing+websites' / 'Training Dataset.arff'
FEATURES, LABELS = load_dataset(str(DATA), 'Result')
model = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=220, random_state=42, class_weight='balanced', n_jobs=-1))
model.fit(FEATURES, LABELS)

@app.get('/')
def home():
    counts = LABELS.value_counts().to_dict()
    return render_template('index.html', total=len(LABELS), phishing=counts.get(1, 0), legitimate=counts.get(0, 0), feature_count=len(FEATURES.columns))

@app.post('/api/analyze')
def analyze():
    payload = request.get_json(silent=True) or {}
    url = str(payload.get('url', '')).strip()
    if not url or len(url) > 2048:
        return jsonify(error='Enter a URL between 1 and 2,048 characters.'), 400
    candidate = url if '://' in url else 'https://' + url
    from urllib.parse import urlparse
    parsed = urlparse(candidate)
    if not parsed.hostname:
        return jsonify(error='That does not look like a valid URL or domain.'), 400
    # This app never visits the entered website. It uses lightweight lexical indicators
    # mapped to the closest available UCI feature definitions.
    host = parsed.hostname.lower()
    path = parsed.path or '/'
    values = {c: 1 for c in FEATURES.columns}
    values.update({
        'having_IP_Address': -1 if all(part.isdigit() for part in host.split('.')) else 1,
        'URL_Length': -1 if len(candidate) >= 75 else (0 if len(candidate) >= 54 else 1),
        'Shortining_Service': -1 if any(s in host for s in ['bit.ly','tinyurl','t.co','goo.gl','is.gd']) else 1,
        'having_At_Symbol': -1 if '@' in candidate else 1,
        'double_slash_redirecting': -1 if '//' in path else 1,
        'Prefix_Suffix': -1 if '-' in host else 1,
        'having_Sub_Domain': -1 if host.count('.') > 2 else (0 if host.count('.') == 2 else 1),
        'SSLfinal_State': 1 if parsed.scheme == 'https' else -1,
        'HTTPS_token': -1 if 'https' in host else 1,
        'Abnormal_URL': -1 if parsed.netloc.lower() not in candidate.lower() else 1,
    })
    row = pd.DataFrame([[values[c] for c in FEATURES.columns]], columns=FEATURES.columns)
    probability = float(model.predict_proba(row)[0, 1])
    threshold = min(.95, max(.05, float(payload.get('threshold', .5))))
    risk = 'high' if probability >= threshold else ('moderate' if probability >= threshold * .7 else 'low')
    drivers = []
    checks = [('HTTPS connection', parsed.scheme == 'https'), ('IP address in host', all(part.isdigit() for part in host.split('.'))), ('Long URL', len(candidate) >= 75), ('Hyphen in domain', '-' in host), ('Many subdomains', host.count('.') > 2), ('Known shortener pattern', any(s in host for s in ['bit.ly','tinyurl','t.co','goo.gl','is.gd']))]
    for title, flagged in checks:
        drivers.append({'name': title, 'status': 'positive' if flagged else 'clear', 'detail': 'Review this signal' if flagged else 'No obvious signal'})
    explanation=[]
    for feature in FEATURES.columns:
        changed=row.copy(); changed[feature]=FEATURES[feature].median()
        delta=probability-float(model.predict_proba(changed)[0,1])
        if abs(delta)>.005: explanation.append({'feature':feature,'impact':round(delta,4),'direction':'raises' if delta>0 else 'lowers'})
    explanation.sort(key=lambda item:abs(item['impact']),reverse=True)
    return jsonify(probability=round(probability, 4), threshold=threshold, explanation=explanation[:5], risk=risk, drivers=drivers,
                   note='Prototype estimate from lexical indicators mapped to a dataset of precomputed website features. The entered site was not visited; this is not a safety guarantee.')

from feature_routes import bp
app.register_blueprint(bp)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)

