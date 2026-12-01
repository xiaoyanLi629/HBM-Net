"""input-modality controls under identical participant-level splits, and the stage-attention read-out.
Usage: r1_controls.py oasis|adni  ->  results/r1_controls/{ds}_modalities.csv, {ds}_modalities.tex, {ds}_stage_attention.csv"""
from paths import ROOT, SCRATCH
import json, glob, sys, collections, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
ds = sys.argv[1]; R = Path(str(ROOT / 'results')); O = R / 'r1_controls'; O.mkdir(exist_ok=True)
cache = 'oasis_cache_r1' if ds == 'oasis' else 'adni_cache_final'; main = "r1_final2_v3" if ds == 'oasis' else 'r1_adni_v3'
_c = pd.read_csv(R.parent / 'data' / cache / 'clinical.csv'); y = (_c.CDR.map({0: 0, .5: 1, 1: 2, 2: 2}) if ds == 'oasis' else _c.label).values.astype(int)
cv = (99, 11, 22, 33, 44) if ds == 'oasis' else (99, 11)
D = collections.defaultdict(list)
dirs = [d for d in ([main] if (R / main).exists() else [x.name for x in R.glob('r1*v3*')]) ] + [f'r1_ctrl_{ds}', f'r1_att_{ds}']
for d in dirs:
    for f in glob.glob(str(R / d / '*.json')):
        j = json.load(open(f))
        if j.get('cvseed') in cv and len(j['test_idx']) and max(j['test_idx']) < len(y): D[(d, j['tag'])].append(j)
V = lambda s, c, w='': f'v3|{s}|{c}|st123|enc1|hier1|rb-loss|clr0.01{w}'
def find(tag, pref):
    for d in pref:
        if (d, tag) in D: return D[(d, tag)]
    raise KeyError(tag)
C = f'r1_ctrl_{ds}'
items = [('MRI slices only', V('cnn', 'none'), [C]), ('ROI features only', V('roi', 'none'), [C]), ('MRI + ROI', V('cnn+roi', 'none'), dirs),
         ('MRI + ROI + wavelet', V('cnn+roi', 'none', '|wav'), [C]), ('Clinical only (logistic regression)', None, None),
         ('MRI + clinical', V('cnn', 'demo'), dirs), ('ROI + clinical', V('roi', 'demo'), dirs), ('MRI + ROI + clinical (HBM-Net)', V('cnn+roi', 'demo'), [d for d in dirs if d != f'r1_att_{ds}']),
         ('MRI + ROI + clinical + wavelet', V('cnn+roi', 'demo', '|wav'), [C])]
def pooled(runs):
    P = np.zeros((len(y), 3)); n = np.zeros(len(y))
    for r in runs: P[r['test_idx']] += np.array(r['test_probs']); n[r['test_idx']] += 1
    assert n.min() > 0; return P / n[:, None]
rng = np.random.RandomState(0); ic = [np.where(y == c)[0] for c in range(3)]; B = [np.concatenate([rng.choice(i, len(i)) for i in ic]) for _ in range(2000)]
met = lambda P, b: (accuracy_score(y[b], P[b].argmax(1)), f1_score(y[b], P[b].argmax(1), average='macro'), roc_auc_score(y[b], P[b], multi_class='ovr'))
rows = []; PR = {}
for name, tag, pref in items:
    if tag is None: continue
    runs = find(tag, pref); m = [r['TEST_DO_NOT_USE_FOR_DESIGN']['sum'] for r in runs]; P = pooled(runs); PR[name] = np.array([met(P, b) for b in B])
    d = dict(inputs=name, n=len(runs)); 
    for k in ('acc', 'f1', 'auc'): d[k] = np.mean([x[k] for x in m]); d[k + '_sd'] = np.std([x[k] for x in m], ddof=1)
    d['pooled_auc'] = roc_auc_score(y, P, multi_class='ovr'); rows.append(d)
ref = PR['MRI + ROI + clinical (HBM-Net)']
for d in rows:
    dd = ref - PR[d['inputs']]
    for i, k in enumerate(('acc', 'f1', 'auc')):
        d['d_' + k] = dd[:, i].mean(); d[k + '_lo'], d[k + '_hi'] = np.percentile(dd[:, i], [2.5, 97.5]); d['p_' + k] = min(1.0, 2 * min((dd[:, i] <= 0).mean(), (dd[:, i] >= 0).mean()))
T = pd.DataFrame(rows); T.to_csv(O / f'{ds}_modalities.csv', index=False); pd.set_option('display.width', 250)
S = T.copy(); S[['acc', 'acc_sd']] *= 100; print(S[['inputs', 'n', 'acc', 'acc_sd', 'f1', 'f1_sd', 'auc', 'auc_sd', 'pooled_auc', 'd_auc', 'auc_lo', 'auc_hi', 'p_auc', 'd_f1', 'p_f1']].round(3).to_string(index=False))
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Inputs & Accuracy (\\%) & Macro-F1 (\\%) & AUC (\\%) & $\\Delta$AUC vs.\\ full [95\\,\\% CI] \\\\", "\\midrule"]
for _, r in T.iterrows():
    full = 'HBM-Net' in r.inputs
    L.append(f"{r.inputs} & {100*r.acc:.1f} $\\pm$ {100*r.acc_sd:.1f} & {100*r.f1:.1f} $\\pm$ {100*r.f1_sd:.1f} & {100*r.auc:.1f} $\\pm$ {100*r.auc_sd:.1f} & " + ('--' if full else f"{r.d_auc:+.3f} [{r.auc_lo:+.3f}, {r.auc_hi:+.3f}]") + " \\\\")
(O / f'{ds}_modalities.tex').write_text("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
# ---- stage attention: mean weight per subject over runs, summarised by diagnostic class
runs = D[(f'r1_att_{ds}', V('cnn+roi', 'demo'))]; A = np.zeros((len(y), 3)); n = np.zeros(len(y))
for r in runs: a = np.array(r['test_stage_att']).reshape(len(r['test_idx']), -1); A[r['test_idx']] += a[:, :3]; n[r['test_idx']] += 1
A /= n[:, None]; from scipy.stats import kruskal, spearmanr
rows = []
for c in range(3): rows.append(dict(cls=c, n=int((y == c).sum()), **{f'w_{s}': A[y == c, i].mean() for i, s in enumerate(('I-II', 'III-IV', 'V-VI'))}, **{f'sd_{s}': A[y == c, i].std(ddof=1) for i, s in enumerate(('I-II', 'III-IV', 'V-VI'))}))
Q = pd.DataFrame(rows); Q.to_csv(O / f'{ds}_stage_attention.csv', index=False); print(Q.round(4).to_string(index=False))
for i, s in enumerate(('I-II', 'III-IV', 'V-VI')):
    print(s, 'KW p=%.3g' % kruskal(*[A[y == c, i] for c in range(3)]).pvalue, 'spearman rho=%.3f p=%.3g' % spearmanr(y, A[:, i]), 'att shape', np.array(runs[0]['test_stage_att']).shape)
np.save(O / f'{ds}_stage_attention_per_subject.npy', A); print('CONTROLS_DONE', ds)
