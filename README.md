# Verity — Website authenticity research lab

A local research prototype for an interpretable phishing-risk estimate. It uses the UCI Phishing Websites dataset supplied in `phishing+websites/Training Dataset.arff` (11,055 samples, 30 features). UCI labels are `-1` phishing and `1` legitimate; the loader maps them to `1` phishing and `0` legitimate.

## Start the app

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python webapp.py
```

Open `http://127.0.0.1:5000`. The model is trained on startup. URL analysis is lexical and does not make a network request to the submitted site. The model feature schema includes page and domain properties unavailable from a URL alone; the app fills unavailable fields with neutral defaults. Treat the displayed probability as a prototype score, not a calibrated real-world probability or safety verdict.

## Research dataset

Mohammad, R. & McCluskey, L. (2012). *Phishing Websites*. UCI Machine Learning Repository. DOI: 10.24432/C51W2X. CC BY 4.0. Dataset details and citation: https://archive.ics.uci.edu/dataset/327/phishing+websites

The dataset is historical and its features include website-derived properties beyond lexical URL characteristics. Results cannot establish current-web generalization.
