"""Calibration of the per-subject pooled test probabilities written by r1_final2_oasis.py / r1_final_adni.py.
Top-label expected calibration error (15 equal-width bins), multi-class Brier score and negative log-likelihood, each with a
stratified bootstrap 95% CI (2000 resamples). No post-hoc recalibration is applied to any method.
Usage: r1_calibration.py <results subdir, e.g. r1_final2_oasis>"""
from paths import ROOT, SCRATCH
import sys, numpy as np, pandas as pd
from pathlib import Path
O = Path(str(ROOT / 'results')) / sys.argv[1]
z = np.load(O / 'pooled_probs.npz', allow_pickle=True); y = z['y']; names = list(z['names']); PR = z['probs']
def ece(P, yy, nb=15):
    c = P.max(1); a = (P.argmax(1) == yy).astype(float); b = np.minimum((c * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): e += m.mean() * abs(a[m].mean() - c[m].mean())
    return e
def brier(P, yy): return float(((P - np.eye(3)[yy]) ** 2).sum(1).mean())
def nll(P, yy): return float(-np.log(np.clip(P[np.arange(len(yy)), yy], 1e-12, 1)).mean())
rng = np.random.RandomState(0); ic = [np.where(y == c)[0] for c in range(3)]; B = [np.concatenate([rng.choice(i, len(i)) for i in ic]) for _ in range(2000)]
rows = []
for n, P in zip(names, PR):
    P = P / P.sum(1, keepdims=True); r = dict(method=n, mean_conf=P.max(1).mean(), acc=(P.argmax(1) == y).mean())
    for k, f in (('ece', ece), ('brier', brier), ('nll', nll)):
        v = np.array([f(P[b], y[b]) for b in B]); r[k] = f(P, y); r[k + '_lo'], r[k + '_hi'] = np.percentile(v, [2.5, 97.5])
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(O / 'table_calibration.csv', index=False); pd.set_option('display.width', 250); print(T.round(3).to_string(index=False)); print('CALIB_DONE')
