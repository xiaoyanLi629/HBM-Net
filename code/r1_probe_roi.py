"""Probe of Braak-ROI morphometric features (per-ROI GM/CSF fractions from the OASIS FSL segmentation).
Reports ONLY inner-CV scores inside each outer-training fold (outer = StratifiedKFold(5, seed 99)); test folds untouched."""
from paths import ROOT, SCRATCH
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
D = Path(str(ROOT / 'data'))
z = np.load(D / 'atlas_r1/oasis_roi.npz'); roi, names, stage = z['roi'], z['names'], z['stage']
f = D / 'oasis_cache_r1/roi_feats.npz'
if not f.exists():
    S = np.load(D / 'oasis_cache_r1/seg.npy', mmap_mode='r'); idx = [np.where(roi.ravel() == i)[0] for i in range(1, len(names))]
    G, C = [], []
    for i in range(len(S)):
        s = np.asarray(S[i]).ravel(); G.append([(s[ix] == 2).mean() for ix in idx]); C.append([(s[ix] == 1).mean() for ix in idx])
    np.savez(f, gm=np.array(G), csf=np.array(C))
z2 = np.load(f); GM, CSF = z2['gm'], z2['csf']; st = stage[1:]
df = pd.read_csv(D / 'oasis_cache_r1/clinical.csv'); y = df.CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values.astype(int)
df['sex'] = (df['M/F'] == 'M').astype(float)
for c, d in (('Educ', 12), ('SES', 3)): df[c] = df[c].fillna(d)
demo = df[['Age', 'sex', 'Educ', 'SES']].values; mmse = df[['MMSE']].values; vol = df[['eTIV', 'nWBV', 'ASF']].values
sel = lambda s: np.hstack([GM[:, st == s], CSF[:, st == s]])
F = {'ROI all (216)': np.hstack([GM, CSF]), 'stage I-II ROIs': sel('I-II'), 'stage III-IV ROIs': sel('III-IV'), 'stage V-VI ROIs': sel('V-VI'),
     'stage I-II + III-IV': np.hstack([sel('I-II'), sel('III-IV')]),
     'stage means (6)': np.stack([GM[:, st == s].mean(1) for s in ('I-II', 'III-IV', 'V-VI')] + [CSF[:, st == s].mean(1) for s in ('I-II', 'III-IV', 'V-VI')], 1)}
outer = list(StratifiedKFold(5, shuffle=True, random_state=99).split(y, y))
lr = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced'))
def inner(fp):
    A, Fm, U = [], [], []
    for f_, (tv, _) in enumerate(outer):
        P = np.zeros((len(tv), 3))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=1000 + f_).split(tv, y[tv]): P[va] = fp(tv[tr], tv[va])
        p = P.argmax(1); A.append(accuracy_score(y[tv], p)); Fm.append(f1_score(y[tv], p, average='macro')); U.append(roc_auc_score(y[tv], P, multi_class='ovr'))
    return '%5.1f  %.3f  %.3f' % (np.mean(A) * 100, np.mean(Fm), np.mean(U))
single = lambda X, C=1.0: (lambda tr, va: lr(C).fit(X[tr], y[tr]).predict_proba(X[va]))
def stack(Xi, Xc, C):
    def fp(tr, va):
        oof = np.zeros((len(tr), 3))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(tr, y[tr]): oof[b] = lr(C).fit(Xi[tr[a]], y[tr[a]]).predict_log_proba(Xi[tr[b]])
        pv = lr(C).fit(Xi[tr], y[tr]).predict_log_proba(Xi[va])
        return lr().fit(np.hstack([Xc[tr], oof]), y[tr]).predict_proba(np.hstack([Xc[va], pv]))
    return fp
P = lambda n, r: print('%-50s %s' % (n, r), flush=True)
print('%-50s Acc    F1     AUC   (inner CV, outer-train only)' % 'config')
P('demographics (4)', inner(single(demo))); P('demographics + eTIV/nWBV/ASF (7)', inner(single(np.hstack([demo, vol])))); P('MMSE only', inner(single(mmse))); P('demographics + MMSE', inner(single(np.hstack([demo, mmse]))))
for k, X in F.items():
    for C in ((0.01, 0.1) if X.shape[1] > 20 else (1.0,)): P(f'IMG {k}, LR C={C}', inner(single(X, C)))
for k, C in (('ROI all (216)', 0.01), ('stage I-II + III-IV', 0.01), ('stage I-II ROIs', 1.0)):
    P(f'STACK [{k}] + demographics', inner(stack(F[k], demo, C))); P(f'STACK [{k}] + MMSE', inner(stack(F[k], mmse, C))); P(f'STACK [{k}] + demographics + MMSE', inner(stack(F[k], np.hstack([demo, mmse]), C)))
