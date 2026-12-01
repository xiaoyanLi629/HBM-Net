"""FINAL OASIS report for the frozen HBM-Net v3 and all comparators under repeated nested CV
(5 partitions x 5 outer folds x 2 seeds). All design choices were made on inner-validation data; the held-out test folds
are read here. Per-fold mean/SD, per-subject pooled metrics (probabilities averaged over the 10 predictions each subject
receives), stratified paired bootstrap (2000 resamples) and exact McNemar tests.
Outputs: results/r1_final2_oasis/{table_*.csv, stats_*.csv, pooled_probs.npz}."""
from paths import ROOT, SCRATCH
import json, glob, collections, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score
from scipy.stats import binomtest
R = Path(str(ROOT / 'results')); O = R / 'r1_final2_oasis'; O.mkdir(exist_ok=True)
y = pd.read_csv(R.parent / 'data/oasis_cache_r1/clinical.csv').CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values.astype(int)
D = collections.defaultdict(list)
for d in ('r1_final2_v3', 'r1_final2_bl', 'r1_final2_tab'):
    for f in glob.glob(str(R / d / '*.json')):
        j = json.load(open(f)); D[j['tag']].append(j)
def fm(r, view='sum'):
    return r['TEST_DO_NOT_USE_FOR_DESIGN'][view] if 'TEST_DO_NOT_USE_FOR_DESIGN' in r else r
def pooled(runs):
    P = np.zeros((len(y), 3)); n = np.zeros(len(y))
    for r in runs: P[r['test_idx']] += np.array(r['test_probs']); n[r['test_idx']] += 1
    assert n.min() > 0, n.min(); return P / n[:, None], (int(n.min()), int(n.max()))
PR = {}
def row(name, tag, kind, view='sum'):
    runs = D[tag]; m = [fm(r, view) for r in runs]; d = dict(method=name, kind=kind, n=len(runs))
    for k in ('acc', 'f1', 'auc'): d[k] = np.mean([x[k] for x in m]); d[k + '_sd'] = np.std([x[k] for x in m], ddof=1)
    if view == 'sum':
        P, nn = pooled(runs); p = P.argmax(1); PR[name] = P; d.update(pred_per_subj='%d-%d' % nn, pooled_acc=accuracy_score(y, p), pooled_bacc=balanced_accuracy_score(y, p),
            pooled_f1=f1_score(y, p, average='macro'), pooled_auc=roc_auc_score(y, P, multi_class='ovr'))
    return d
V = lambda streams='cnn+roi', clin='demo', st='123', enc=1, hier=1: f'v3|{streams}|{clin}|st{st}|enc{enc}|hier{hier}|rb-loss|clr0.01'
BL = {'clip_fusion': '0.0001', 'blip_fusion': '0.0001', 'flamingo_style': '0.0001', 'efficientnetv2_s': '0.0001', 'maxvit_tiny': '0.0001', 'transunet': '0.0001',
      'swin_base': '3e-05', 'deit3_base': '3e-05', 'convnext_tiny': '1e-05', 'vit_base': '1e-05', 'medvit': '1e-05'}
MM = ('clip_fusion', 'blip_fusion', 'flamingo_style')
def table(title, items, fn):
    rows = [row(*it) for it in items]; T = pd.DataFrame(rows); T.to_csv(O / fn, index=False)
    S = T.copy(); S['acc'] *= 100; S['acc_sd'] *= 100; S['pooled_acc'] = S.get('pooled_acc', np.nan) * 100; S['pooled_bacc'] = S.get('pooled_bacc', np.nan) * 100
    print(f'\n=== {title} ==='); print(S.round(3).to_string(index=False)); return T
rng = np.random.RandomState(0); idx_c = [np.where(y == c)[0] for c in range(3)]
B = [np.concatenate([rng.choice(ic, len(ic)) for ic in idx_c]) for _ in range(2000)]
def met(P, b): p = P[b].argmax(1); return accuracy_score(y[b], p), f1_score(y[b], p, average='macro'), roc_auc_score(y[b], P[b], multi_class='ovr')
BM = {}
def bm(n):
    if n not in BM: BM[n] = np.array([met(PR[n], b) for b in B])
    return BM[n]
def stats(title, ref, others, fn):
    rb = bm(ref); ci = np.percentile(rb, [2.5, 97.5], axis=0); rows = []
    print(f'\n=== {title}: [{ref}] minus other (positive = ours better) ===')
    print('ref pooled 95%% CI: acc [%.3f, %.3f] f1 [%.3f, %.3f] auc [%.3f, %.3f]' % tuple(ci.T.ravel()))
    for n in others:
        d = rb - bm(n); r = dict(vs=n)
        for i, k in enumerate(('acc', 'f1', 'auc')):
            r['d_' + k] = d[:, i].mean(); r[k + '_lo'], r[k + '_hi'] = np.percentile(d[:, i], [2.5, 97.5]); r['p_' + k] = min(1.0, 2 * min((d[:, i] <= 0).mean(), (d[:, i] >= 0).mean()))
        a, b_ = PR[ref].argmax(1) == y, PR[n].argmax(1) == y; n01, n10 = int((a & ~b_).sum()), int((~a & b_).sum())
        r['mcnemar_p'] = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0; rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(O / fn, index=False)
    print(S[['vs', 'd_acc', 'acc_lo', 'acc_hi', 'p_acc', 'd_f1', 'f1_lo', 'f1_hi', 'p_f1', 'd_auc', 'auc_lo', 'auc_hi', 'p_auc', 'mcnemar_p']].round(3).to_string(index=False))
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print('runs per tag:', {t: len(v) for t, v in sorted(D.items())})
# ---------- primary setting: no MMSE, no global volumetric summaries ----------
P1 = [('HBM-Net', V(), 'proposed')] + [(m, f'{m}|full|lr{BL[m]}|eta0.02|demo', 'multimodal baseline') for m in MM] \
   + [(m, f'{m}|full|lr{BL[m]}|eta0.02', 'image baseline') for m in BL if m not in MM] \
   + [(f'{a} ({s})', f'tab|{a}|{s}', 'tabular control') for s in ('demo', 'no_mmse7', 'roi', 'roi_demo') for a in ('logreg', 'rf')]
table('PRIMARY (no MMSE): main table, test', P1, 'table_primary.csv'); stats('PRIMARY', 'HBM-Net', [p[0] for p in P1[1:]], 'stats_primary.csv')
# ---------- secondary setting: with MMSE ----------
P2 = [('HBM-Net +MMSE', V(clin='demo_mmse'), 'proposed')] + [(m + ' +MMSE', f'{m}|full|lr{BL[m]}|eta0.02|demo_mmse', 'multimodal baseline') for m in MM] \
   + [(f'{a} ({s})', f'tab|{a}|{s}', 'tabular control') for s in ('mmse', 'demo_mmse', 'all8', 'roi_demo_mmse') for a in ('logreg', 'rf')]
table('SECONDARY (+MMSE): main table, test', P2, 'table_secondary.csv'); stats('SECONDARY', 'HBM-Net +MMSE', [p[0] for p in P2[1:]], 'stats_secondary.csv')
# ---------- ablations (primary setting) ----------
A = [('full', V()), ('w/o ROI branch (CNN + clinical)', V('cnn')), ('w/o CNN path (ROI + clinical)', V('roi')), ('w/o clinical head (imaging only)', V(clin='none')),
     ('w/o stage-wise encoders', V(enc=0)), ('w/o hierarchical inference', V(hier=0)), ('stage I-II only', V(st='1')), ('stage III-IV only', V(st='2')),
     ('stage V-VI only', V(st='3')), ('stages I-IV', V(st='12')), ('stages III-VI', V(st='23'))]
table('ABLATIONS (primary), test', [(n, t, 'ablation') for n, t in A], 'table_ablation.csv'); stats('ABLATIONS', 'full', [a[0] for a in A[1:]], 'stats_ablation.csv')
A2 = [('full +MMSE', V(clin='demo_mmse')), ('CNN + clinical +MMSE', V('cnn', 'demo_mmse')), ('ROI + clinical +MMSE', V('roi', 'demo_mmse')), ('imaging + MMSE only', V(clin='mmse'))]
table('ABLATIONS (secondary), test', [(n, t, 'ablation') for n, t in A2], 'table_ablation2.csv'); stats('ABLATIONS-2', 'full +MMSE', [a[0] for a in A2[1:]] + ['logreg (mmse)', 'logreg (demo_mmse)', 'HBM-Net'], 'stats_ablation2.csv')
# per-head views of the full model
hv = [dict(row(f'full: {v} head', V(), 'view', view=v)) for v in ('z_cnn', 'z_roi', 'z_clin')] + [dict(row(f'full+MMSE: {v} head', V(clin='demo_mmse'), 'view', view=v)) for v in ('z_cnn', 'z_roi', 'z_clin')]
H = pd.DataFrame(hv); H.to_csv(O / 'table_heads.csv', index=False); print('\n=== per-head views (fold mean) ==='); print(H.round(3).to_string(index=False))
np.savez(O / 'pooled_probs.npz', y=y, names=np.array(list(PR)), probs=np.stack(list(PR.values())))
print('FINAL2_DONE')
