"""LaTeX table bodies for the revised manuscript, generated directly from the per-run result files so that no number
is transcribed by hand. Per-run test metrics (accuracy, macro precision, macro recall = balanced accuracy, macro F1, macro
specificity, one-vs-rest AUC) are recomputed from the stored test probabilities and reported as mean +- SD over runs; the paired
statistics come from stats_*.csv written by r1_final2_oasis.py / r1_final_adni.py.
Usage: r1_make_tables.py oasis|adni   ->  results/r1_tables/<dataset>_*.tex and <dataset>_numbers.json"""
from paths import ROOT, SCRATCH
import sys, json, glob, collections, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
ds = sys.argv[1]; R = Path(str(ROOT / 'results')); O = R / 'r1_tables'; O.mkdir(exist_ok=True)
if ds == 'oasis':
    y = pd.read_csv(R.parent / 'data/oasis_cache_r1/clinical.csv').CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values.astype(int); dirs = ('r1_final2_v3', 'r1_final2_bl', 'r1_final2_tab'); F = R / 'r1_final2_oasis'
else:
    y = pd.read_csv(R.parent / 'data/adni_cache_final/clinical.csv').label.values.astype(int); dirs = ('r1_adni_v3', 'r1_adni_bl', 'r1_adni_tab'); F = R / 'r1_final_adni'
D = collections.defaultdict(list)
for d in dirs:
    for f in glob.glob(str(R / d / '*.json')):
        j = json.load(open(f)); D[j['tag']].append(j)
def spec(yt, p):
    cm = confusion_matrix(yt, p, labels=[0, 1, 2]); out = []
    for c in range(3):
        tn = cm.sum() - cm[c].sum() - cm[:, c].sum() + cm[c, c]; fp = cm[:, c].sum() - cm[c, c]; out.append(tn / (tn + fp))
    return float(np.mean(out))
def runm(r):
    yt = y[r['test_idx']]; P = np.array(r['test_probs']); p = P.argmax(1)
    return dict(acc=accuracy_score(yt, p), prec=precision_score(yt, p, average='macro', zero_division=0), rec=recall_score(yt, p, average='macro'),
                f1=f1_score(yt, p, average='macro'), spec=spec(yt, p), auc=roc_auc_score(yt, P, multi_class='ovr'))
K = ('acc', 'prec', 'rec', 'f1', 'spec', 'auc'); NUM = {}
def agg(tag):
    M = pd.DataFrame([runm(r) for r in D[tag]]); assert len(M), tag; return {k: (M[k].mean() * 100, M[k].std(ddof=1) * 100) for k in K}, len(M)
V = lambda streams='cnn+roi', clin='demo', st='123', enc=1, hier=1: f'v3|{streams}|{clin}|st{st}|enc{enc}|hier{hier}|rb-loss|clr0.01'
BL = {'clip_fusion': '0.0001', 'blip_fusion': '0.0001', 'flamingo_style': '0.0001', 'efficientnetv2_s': '0.0001', 'maxvit_tiny': '0.0001', 'transunet': '0.0001',
      'swin_base': '3e-05', 'deit3_base': '3e-05', 'convnext_tiny': '1e-05', 'vit_base': '1e-05', 'medvit': '1e-05'}
NM = {'clip_fusion': 'CLIP-Fusion', 'blip_fusion': 'BLIP-Fusion', 'flamingo_style': 'Flamingo-Style', 'efficientnetv2_s': 'EfficientNetV2-S', 'maxvit_tiny': 'MaxViT-Tiny', 'transunet': 'TransUNet',
      'swin_base': 'Swin-Base', 'deit3_base': 'DeiT3-Base', 'convnext_tiny': 'ConvNeXt-Tiny', 'vit_base': 'ViT-Base', 'medvit': 'MedViT'}
def pfmt(p): return '$<$0.001' if p < 0.001 else '%.3f' % p
def body(rows, stats_fn, fn, ref):
    """rows: (category, display name, tag, name used in stats csv or None)"""
    S = pd.read_csv(F / stats_fn).set_index('vs') if stats_fn else None
    A = [(c, n, agg(t), sn) for c, n, t, sn in rows]; best = {k: max(a[2][0][k][0] for a in A) for k in K}; L = []; prev = None
    for c, n, (m, nr), sn in A:
        if prev is not None and c != prev: L.append('\\midrule')
        cells = ['\\textbf{%.1f$\\pm$%.1f}' % m[k] if abs(m[k][0] - best[k]) < 1e-9 else '%.1f$\\pm$%.1f' % m[k] for k in K]
        if S is not None:
            if sn is None: cells += ['--', '--']
            else: s = S.loc[sn]; cells += ['%+.3f [%+.3f, %+.3f]' % (s.d_auc, s.auc_lo, s.auc_hi), pfmt(s.p_auc)]
        L.append(' & '.join([c if c != prev else '', n] + cells) + ' \\\\'); prev = c
        NUM[f'{fn}|{n}'] = dict(n_runs=nr, **{k: [round(v, 2) for v in m[k]] for k in K}, **({} if S is None or sn is None else {kk: float(S.loc[sn][kk]) for kk in S.columns}))
    open(O / f'{ds}_{fn}.tex', 'w').write('\n'.join(L) + '\n'); print(f'--- {ds}_{fn}.tex'); print('\n'.join(L))
MM = ('clip_fusion', 'blip_fusion', 'flamingo_style'); IM = ('efficientnetv2_s', 'convnext_tiny', 'maxvit_tiny', 'swin_base', 'deit3_base', 'vit_base', 'transunet', 'medvit')
cat = {'efficientnetv2_s': 'CNN', 'convnext_tiny': 'CNN', 'maxvit_tiny': 'Transformer', 'swin_base': 'Transformer', 'deit3_base': 'Transformer', 'vit_base': 'Transformer', 'transunet': 'Medical', 'medvit': 'Medical'}
tabs = [('demo', 'demographics'), ('roi', 'ROI features'), ('roi_demo', 'ROI features + demographics')]
body([('Proposed', 'HBM-Net (ours)', V(), None)] + [('Multimodal', NM[m], f'{m}|full|lr{BL[m]}|eta0.02|demo', m) for m in MM] + [(cat[m], NM[m], f'{m}|full|lr{BL[m]}|eta0.02', m) for m in IM]
     + [('Tabular', f'{a} ({d})', f'tab|{k}|{s}', f'{k} ({s})') for s, d in tabs for k, a in (('logreg', 'LR'), ('rf', 'RF'))], 'stats_primary.csv', 'primary', 'HBM-Net')
tabs2 = [('mmse', 'MMSE only'), ('demo_mmse', 'demographics + MMSE'), ('roi_demo_mmse', 'ROI + demographics + MMSE')]
body([('Proposed', 'HBM-Net + MMSE', V(clin='demo_mmse'), None)] + [('Multimodal', NM[m] + ' + MMSE', f'{m}|full|lr{BL[m]}|eta0.02|demo_mmse', m + ' +MMSE') for m in MM]
     + [('Tabular', f'{a} ({d})', f'tab|{k}|{s}', f'{k} ({s})') for s, d in tabs2 for k, a in (('logreg', 'LR'), ('rf', 'RF'))], 'stats_secondary.csv', 'secondary', 'HBM-Net +MMSE')
A = [('full', V()), ('w/o ROI branch (CNN + clinical)', V('cnn')), ('w/o CNN path (ROI + clinical)', V('roi')), ('w/o clinical head (imaging only)', V(clin='none')),
     ('w/o stage-wise encoders', V(enc=0)), ('w/o hierarchical inference', V(hier=0)), ('stage I-II only', V(st='1')), ('stage III-IV only', V(st='2')),
     ('stage V-VI only', V(st='3')), ('stages I-IV', V(st='12')), ('stages III-VI', V(st='23'))]
grp = lambda n: 'Full model' if n == 'full' else ('Stage subsets' if n.startswith('stage') else 'Component removed')
body([(grp(n), 'HBM-Net (full)' if n == 'full' else n.replace('I-II', 'I--II').replace('III-IV', 'III--IV').replace('V-VI', 'V--VI').replace('I-IV', 'I--IV').replace('III-VI', 'III--VI'), t, None if n == 'full' else n) for n, t in A], 'stats_ablation.csv', 'ablation', 'full')
H = pd.read_csv(F / 'table_heads.csv'); NUM['heads'] = H[['method', 'acc', 'f1', 'auc']].round(4).to_dict('records')
for fn in ('table_primary', 'table_secondary', 'table_ablation', 'table_ablation2'):
    T = pd.read_csv(F / f'{fn}.csv'); NUM[fn + '_pooled'] = T[['method', 'n', 'pooled_acc', 'pooled_bacc', 'pooled_f1', 'pooled_auc']].round(4).to_dict('records')
for fn in ('stats_primary', 'stats_secondary', 'stats_ablation', 'stats_ablation2'): NUM[fn] = pd.read_csv(F / f'{fn}.csv').round(4).to_dict('records')
json.dump(NUM, open(O / f'{ds}_numbers.json', 'w'), indent=1); print('TABLES_DONE', ds)
