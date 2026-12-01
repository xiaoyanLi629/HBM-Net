"""Clinical-only and ROI-volumetric tabular controls on exactly the outer folds of the
final repeated nested CV (StratifiedKFold(5, seed c) for c in 99/11/22/33/44). Features are standardised on the training
fold; hyper-parameters are library defaults (no tuning). Per-subject test probabilities are saved for paired tests."""
from paths import ROOT, SCRATCH
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
R = Path(str(ROOT)); O = R / 'results' / 'r1_final2_tab'; O.mkdir(exist_ok=True)
df = pd.read_csv(R / 'data/oasis_cache_r1/clinical.csv'); y = df.CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values.astype(int)
df['sex'] = (df['M/F'] == 'M').astype(float)
for c, d in (('Educ', 12), ('SES', 3)): df[c] = df[c].fillna(d)
z = np.load(R / 'data/atlas_r1/oasis_roi.npz'); st = z['stage'][1:]; z2 = np.load(R / 'data/oasis_cache_r1/roi_feats.npz')
ROI = np.hstack([z2['gm'], z2['csf']]); D4 = ['Age', 'sex', 'Educ', 'SES']
SETS = {'demo': df[D4].values, 'mmse': df[['MMSE']].values, 'demo_mmse': df[D4 + ['MMSE']].values,
        'all8': df[D4 + ['MMSE', 'eTIV', 'nWBV', 'ASF']].values, 'no_mmse7': df[D4 + ['eTIV', 'nWBV', 'ASF']].values,
        'roi': ROI, 'roi_demo': np.hstack([ROI, df[D4].values]), 'roi_demo_mmse': np.hstack([ROI, df[D4 + ['MMSE']].values])}
MODELS = {'logreg': (lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')), 1),
          'rf': (lambda s: RandomForestClassifier(500, class_weight='balanced', random_state=s), 2)}
rows = []
for cv in (99, 11, 22, 33, 44):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=cv).split(y, y))
    for fs, X in SETS.items():
        X = X.astype(float)
        for mn, (mk, ns) in MODELS.items():
            for seed in range(ns):
                for f, (tr, te) in enumerate(folds):
                    P = mk(seed).fit(X[tr], y[tr]).predict_proba(X[te]); p = P.argmax(1)
                    r = dict(tag=f'tab|{mn}|{fs}', cvseed=cv, fold=f, seed=seed, acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average='macro'),
                             auc=roc_auc_score(y[te], P, multi_class='ovr'), test_idx=te.tolist(), test_probs=P.tolist())
                    rows.append(r); json.dump(r, open(O / f'{mn}_{fs}_c{cv}_f{f}_s{seed}.json', 'w'))
print('TAB_DONE', len(rows))
