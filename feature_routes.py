# Feature APIs registered by webapp.py
from flask import Blueprint, jsonify, request, send_file
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import io

bp = Blueprint('features', __name__)

@bp.post('/api/evaluate')
def evaluate():
    file=request.files.get('dataset'); target=request.form.get('target','label')
    if not file or not file.filename.lower().endswith('.csv'): return jsonify(error='Upload a CSV file.'),400
    try:
        df=pd.read_csv(file)
        if target not in df and target == 'label' and 'Result' in df.columns: target='Result'
        if target not in df: return jsonify(error=f'Target column {target!r} not found. Set the target field to one of: {list(df.columns)}'),400
        y=df.pop(target)
        if y.nunique()!=2: return jsonify(error=f'Target column {target!r} has {y.nunique()} distinct values; choose a binary label column.'),400
        X=df.apply(pd.to_numeric,errors='coerce').dropna(axis=1,how='all')
        if X.empty: return jsonify(error='No numeric feature columns found. Upload numeric features and a binary target.'),400
        # Honest holdout metrics rather than evaluating on training rows.
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import roc_auc_score
        a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        m=make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=160,class_weight='balanced',random_state=42,n_jobs=-1));m.fit(a,c);p=m.predict(b)
        return jsonify(rows=len(X),features=len(X.columns),accuracy=round(accuracy_score(d,p),4),precision=round(precision_score(d,p,average='macro',zero_division=0),4),recall=round(recall_score(d,p,average='macro',zero_division=0),4),f1=round(f1_score(d,p,average='macro',zero_division=0),4),matrix=confusion_matrix(d,p).tolist(),note='Stratified 80/20 holdout; independent from fitting.')
    except Exception as e:return jsonify(error=str(e)),400

@bp.get('/api/compare')
def compare():
    from webapp import FEATURES,LABELS,model
    n=max(2,min(5,int(request.args.get('folds',5))));cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=42)
    models={'Random Forest':model,'Logistic Regression':make_pipeline(SimpleImputer(strategy='median'),LogisticRegression(max_iter=1500,class_weight='balanced'))}
    out=[]
    for name,m in models.items():
        scores=cross_validate(m,FEATURES,LABELS,cv=cv,scoring=['accuracy','precision_macro','recall_macro','f1_macro','roc_auc'],n_jobs=-1)
        out.append({'model':name,**{k:round(float(scores['test_'+k].mean()),4) for k in ['accuracy','precision_macro','recall_macro','f1_macro','roc_auc']}})
    return jsonify(folds=n,results=out)

@bp.get('/api/report')
def report():
    from webapp import FEATURES,LABELS
    from reportlab.pdfgen import canvas
    f=io.BytesIO();c=canvas.Canvas(f);c.setTitle('Verity Research Report')
    lines=['VERITY | WEBSITE AUTHENTICITY RESEARCH',f'UCI Phishing Websites dataset: {len(LABELS)} records',f'Features: {len(FEATURES.columns)}',f'Legitimate: {(LABELS==0).sum()} | Phishing: {(LABELS==1).sum()}','Method: class-balanced Random Forest prototype','URL-only inputs use heuristic approximations for unavailable page features.','This is not a calibrated safety verdict.','Source: Mohammad & McCluskey (2012), UCI, CC BY 4.0.']
    for i,s in enumerate(lines):c.drawString(50,780-i*34,s)
    c.save();f.seek(0);return send_file(f,as_attachment=True,download_name='verity-research-report.pdf',mimetype='application/pdf')

@bp.get('/api/threshold-curve')
def threshold_curve():
    from webapp import FEATURES,LABELS
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import precision_score,recall_score,f1_score
    Xtr,Xte,ytr,yte=train_test_split(FEATURES,LABELS,test_size=.2,random_state=42,stratify=LABELS)
    from sklearn.base import clone
    m=clone(__import__('webapp').model);m.fit(Xtr,ytr);probs=m.predict_proba(Xte)[:,1]
    points=[]
    for t in [i/100 for i in range(10,91,5)]:
        pred=(probs>=t).astype(int)
        points.append({'threshold':t,'precision':round(float(precision_score(yte,pred,zero_division=0)),4),'recall':round(float(recall_score(yte,pred,zero_division=0)),4),'f1':round(float(f1_score(yte,pred,zero_division=0)),4)})
    return jsonify(points=points,note='Metrics use a fixed stratified 20% holdout; positive class is phishing.')

@bp.get('/api/feature-importance')
def feature_importance():
    from webapp import FEATURES,LABELS,model
    from sklearn.model_selection import train_test_split
    from sklearn.inspection import permutation_importance
    Xtr,Xte,ytr,yte=train_test_split(FEATURES,LABELS,test_size=.2,random_state=42,stratify=LABELS)
    from sklearn.base import clone
    fitted=clone(model);fitted.fit(Xtr,ytr)
    result=permutation_importance(fitted,Xte,yte,n_repeats=4,random_state=42,scoring='f1_macro',n_jobs=-1)
    vals=[{'feature':str(f),'importance':round(float(v),5)} for f,v in zip(FEATURES.columns,result.importances_mean)]
    vals.sort(key=lambda x:x['importance'],reverse=True)
    return jsonify(features=vals[:12],metric='Macro F1 decrease after permutation',note='Global model reliance on this held-out split; not causal importance.')


@bp.get('/api/dataset-overview')
def dataset_overview():
    from webapp import FEATURES,LABELS
    counts=LABELS.value_counts().to_dict()
    return jsonify(rows=len(FEATURES),features=len(FEATURES.columns),classes={'legitimate':int(counts.get(0,0)),'phishing':int(counts.get(1,0))},missing=int(FEATURES.isna().sum().sum()),missing_by_feature={str(k):int(v) for k,v in FEATURES.isna().sum().items() if v>0},distributions=[{'feature':str(c),'values':{str(k):int(v) for k,v in FEATURES[c].value_counts().sort_index().items()}} for c in FEATURES.columns[:8]])
