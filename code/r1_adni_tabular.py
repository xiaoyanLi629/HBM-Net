"""ADNI tabular controls on exactly the outer folds of the ADNI repeated nested CV (cvseed 99/11).
Feature sets: demo = age, sex, APOE4 count; mmse; demo_mmse; roi = Braak-ROI GM/CSF fractions (216); roi_demo; roi_demo_mmse.
Library-default hyper-parameters, features standardised on the training fold."""
from paths import ROOT, SCRATCH
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
R = Path(str(ROOT)); O = R / 'results' / 'r1_adni_tab'; O.mkdir(exist_ok=True)
df = pd.read_csv(R / 'data/adni_cache_final/clinical.csv'); y = df.label.values.astype(int); df['sex'] = (df['M/F'] == 'M').astype(float); df['MMSE'] = df.MMSE.fillna(df.MMSE.median())
z2 = np.load(R / 'data/adni_cache_final/roi_feats.npz'); ROI = np.hstack([z2['gm'], z2['csf']]); D3 = ['Age', 'sex', 'APOE4']
SETS = {'demo': df[D3].values, 'mmse': df[['MMSE']].values, 'demo_mmse': df[D3 + ['MMSE']].values, 'roi': ROI,
        'roi_demo': np.hstack([ROI, df[D3].values]), 'roi_demo_mmse': np.hstack([ROI, df[D3 + ['MMSE']].values])}
MODELS = {'logreg': (lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')), 1),
          'rf': (lambda s: RandomForestClassifier(500, class_weight='balanced', random_state=s, n_jobs=16), 2)}
n = 0
for cv in (99, 11):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=cv).split(y, y))
    for fs, X in SETS.items():
        X = X.astype(float)
        for mn, (mk, ns) in MODELS.items():
            for seed in range(ns):
                for f, (tr, te) in enumerate(folds):
                    P = mk(seed).fit(X[tr], y[tr]).predict_proba(X[te]); p = P.argmax(1); n += 1
                    json.dump(dict(tag=f'tab|{mn}|{fs}', cvseed=cv, fold=f, seed=seed, acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average='macro'),
                              auc=roc_auc_score(y[te], P, multi_class='ovr'), test_idx=te.tolist(), test_probs=P.tolist()), open(O / f'{mn}_{fs}_c{cv}_f{f}_s{seed}.json', 'w'))
print('TAB_DONE', n)
