"""Result figures (performance heatmap, per-model radar
charts, pairwise significance matrix, calibration bars, cross-fold stability violins, representative scans), rebuilt from
the leakage-free R2 results, plus the R2 analyses (paired AUC differences, ablation, Braak-group effect sizes, reliability,
selective prediction) redrawn in the same style.

Every plotted number is read from the per-run result files or from the summary files written by r1_final2_oasis.py /
r1_final_adni.py / r1_calibration.py; nothing is typed in by hand, no model is re-run and no test result is re-selected.
Per-run metrics are recomputed from the stored test probabilities exactly as in r1_make_tables.py; the pairwise bootstrap
uses the same 2000 class-stratified resamples (RandomState(0)) as the statistics scripts, and the HBM-Net row of the
pairwise matrix is asserted to equal stats_primary.csv.

Usage: r2_figs_classic.py [fig ...]   ->  results/r2_figs_classic/{*.pdf, *.png, fig_numbers.json, fig_assets.npz}"""
import sys as _s, pathlib as _p; _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1] / 'code'))
from paths import ROOT, SCRATCH
import sys, json, glob, collections
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
import seaborn as sns
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
from scipy.stats import mannwhitneyu

E = Path(str(ROOT)); R = E / 'results'; O = ROOT / 'results' / 'figures'; O.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 13, 'xtick.labelsize': 11,
                     'ytick.labelsize': 11, 'legend.fontsize': 11, 'figure.titlesize': 16, 'axes.spines.top': False, 'axes.spines.right': False,
                     'mathtext.fontset': 'dejavusans', 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08, 'pdf.fonttype': 42})
C_OURS = '#C0392B'; C_VAL = '#E74C3C'; C_ACC = '#27AE60'; C_DARK = '#1C2833'
CLASS_COLORS = ['#27AE60', '#F39C12', '#C0392B']
BRAAK = collections.OrderedDict([('I-II', '#C0392B'), ('III-IV', '#F39C12'), ('V-VI', '#2980B9')])
BRAAK_LAB = {'I-II': 'Braak I–II', 'III-IV': 'Braak III–IV', 'V-VI': 'Braak V–VI'}
def _truncate_cmap(name, lo=0.0, hi=1.0, n=256):
    return LinearSegmentedColormap.from_list(f'trunc_{name}_{lo:.2f}_{hi:.2f}', plt.get_cmap(name)(np.linspace(lo, hi, n)))
HEATMAP_CMAP = _truncate_cmap('Blues', 0.0, 0.65); SIG_CMAP = _truncate_cmap('Blues_r', 0.30, 1.0)
MODEL_COLORS = {'HBM-Net (Ours)': C_OURS, 'CLIP-Fusion': '#8E44AD', 'BLIP-Fusion': '#2471A3', 'Flamingo-Style': '#2E4053',
                'EfficientNetV2-S': '#3498DB', 'ConvNeXt-Tiny': '#D4AC0D', 'MaxViT-Tiny': '#CA6F1E', 'Swin-Base': '#148F77', 'DeiT3-Base': '#1A5276',
                'ViT-Base': '#566573', 'TransUNet-Style': '#1E8449', 'ViT-Attn': '#BB8FCE',
                'LR (demographics)': '#CCD1D1', 'RF (demographics)': '#99A3A4', 'LR (ROI features)': '#A3E4D7', 'RF (ROI features)': '#48C9B0',
                'LR (ROI + demographics)': '#ABEBC6', 'RF (ROI + demographics)': '#58D68D'}
GROUP_COLORS = {'mm': '#8E44AD', 'img': '#2980B9', 'tab': '#27AE60'}; GROUP_LAB = {'mm': 'multimodal baseline', 'img': 'image baseline', 'tab': 'tabular control'}

# ------------------------------------------------------------------ data
COH = {'oasis': dict(label='OASIS-1', n=235, dirs=('r1_final2_v3', 'r1_final2_bl', 'r1_final2_tab'), F=R / 'r1_final2_oasis', cache='oasis_cache_r1',
                     runs='5 partitions × 5 folds × 2 seeds = 50 runs per model', cls=['Normal', 'Very Mild', 'Mild/Moderate'],
                     cls_long=['Normal\nCDR = 0', 'Very Mild\nCDR = 0.5', 'Mild/Moderate\nCDR ≥ 1']),
       'adni': dict(label='ADNI-1', n=628, dirs=('r1_adni_v3', 'r1_adni_bl', 'r1_adni_tab'), F=R / 'r1_final_adni', cache='adni_cache_final',
                    runs='2 partitions × 5 folds × 2 seeds = 20 runs per model', cls=['CN', 'MCI', 'AD'],
                    cls_long=['CN\ncognitively normal', 'MCI\nmild cognitive\nimpairment', "AD\nAlzheimer's\ndisease"])}
V = lambda streams='cnn+roi', clin='demo', st='123', enc=1, hier=1: f'v3|{streams}|{clin}|st{st}|enc{enc}|hier{hier}|rb-loss|clr0.01'
BL = {'clip_fusion': '0.0001', 'blip_fusion': '0.0001', 'flamingo_style': '0.0001', 'efficientnetv2_s': '0.0001', 'maxvit_tiny': '0.0001', 'transunet': '0.0001',
      'swin_base': '3e-05', 'deit3_base': '3e-05', 'convnext_tiny': '1e-05', 'vit_base': '1e-05', 'medvit': '1e-05'}
NM = {'clip_fusion': 'CLIP-Fusion', 'blip_fusion': 'BLIP-Fusion', 'flamingo_style': 'Flamingo-Style', 'efficientnetv2_s': 'EfficientNetV2-S', 'maxvit_tiny': 'MaxViT-Tiny',
      'transunet': 'TransUNet-Style', 'swin_base': 'Swin-Base', 'deit3_base': 'DeiT3-Base', 'convnext_tiny': 'ConvNeXt-Tiny', 'vit_base': 'ViT-Base', 'medvit': 'ViT-Attn'}
MM = ('clip_fusion', 'blip_fusion', 'flamingo_style'); IM = ('efficientnetv2_s', 'convnext_tiny', 'maxvit_tiny', 'swin_base', 'deit3_base', 'vit_base', 'transunet', 'medvit')
TAB = [('demo', 'demographics'), ('roi', 'ROI features'), ('roi_demo', 'ROI + demographics')]
# (display name, run tag, name in pooled_probs.npz / stats csv, group) -- the 18 methods of Tables 3 and 4, in table order
METHODS = [('HBM-Net (Ours)', V(), 'HBM-Net', 'ours')] + [(NM[m], f'{m}|full|lr{BL[m]}|eta0.02|demo', m, 'mm') for m in MM] \
        + [(NM[m], f'{m}|full|lr{BL[m]}|eta0.02', m, 'img') for m in IM] + [(f'{a} ({d})', f'tab|{k}|{s}', f'{k} ({s})', 'tab') for s, d in TAB for k, a in (('logreg', 'LR'), ('rf', 'RF'))]
GROUP = {m[0]: m[3] for m in METHODS}; DEEP = [m[0] for m in METHODS if m[3] != 'tab']
K = ('acc', 'prec', 'rec', 'f1', 'spec', 'auc'); MET = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity', 'AUC-ROC']
def labels(ds):
    if ds == 'oasis': return pd.read_csv(E / 'data/oasis_cache_r1/clinical.csv').CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values.astype(int)
    return pd.read_csv(E / 'data/adni_cache_final/clinical.csv').label.values.astype(int)
def spec(yt, p):
    cm = confusion_matrix(yt, p, labels=[0, 1, 2]); out = []
    for c in range(3):
        tn = cm.sum() - cm[c].sum() - cm[:, c].sum() + cm[c, c]; fp = cm[:, c].sum() - cm[c, c]; out.append(tn / (tn + fp))
    return float(np.mean(out))
def runm(r, y):
    yt = y[r['test_idx']]; P = np.array(r['test_probs']); p = P.argmax(1)
    return dict(acc=accuracy_score(yt, p), prec=precision_score(yt, p, average='macro', zero_division=0), rec=recall_score(yt, p, average='macro'),
                f1=f1_score(yt, p, average='macro'), spec=spec(yt, p), auc=roc_auc_score(yt, P, multi_class='ovr'))
def load(ds):
    c = COH[ds]; y = labels(ds); per = {}; cache = O / f'_perrun_{ds}.pkl'
    if cache.exists(): per = pd.read_pickle(cache)
    else:
        D = collections.defaultdict(list); want = {m[1] for m in METHODS}
        for d in c['dirs']:
            for f in glob.glob(str(R / d / '*.json')):
                j = json.load(open(f))
                if j['tag'] in want: D[j['tag']].append(j)
        for name, tag, sn, g in METHODS:
            assert len(D[tag]), (ds, tag)
            per[name] = pd.DataFrame([dict(runm(r, y), cvseed=r.get('cvseed'), fold=r.get('fold'), seed=r.get('seed')) for r in D[tag]])
        pd.to_pickle(per, cache)
    z = np.load(c['F'] / 'pooled_probs.npz', allow_pickle=True); names = list(z['names']); assert (z['y'] == y).all()
    PR = {name: z['probs'][names.index(sn)] for name, tag, sn, g in METHODS}
    return dict(y=y, per=per, PR=PR, cal=pd.read_csv(c['F'] / 'table_calibration.csv').set_index('method'), sp=pd.read_csv(c['F'] / 'stats_primary.csv').set_index('vs'),
                sa=pd.read_csv(c['F'] / 'stats_ablation.csv').set_index('vs'), allprobs=(names, z['probs']))
DATA = {ds: load(ds) for ds in COH}; NUM = {}
SN = {m[0]: m[2] for m in METHODS}
def boot_auc(ds):
    """bootstrap distribution of the pooled one-vs-rest AUC of every method; resamples identical to r1_final2_oasis.py / r1_final_adni.py"""
    cache = O / f'_bootauc_{ds}.npz'
    if cache.exists(): z = np.load(cache, allow_pickle=True); return dict(zip(list(z['names']), z['A']))
    y = DATA[ds]['y']; PR = DATA[ds]['PR']; rng = np.random.RandomState(0); idx_c = [np.where(y == c)[0] for c in range(3)]
    B = [np.concatenate([rng.choice(ic, len(ic)) for ic in idx_c]) for _ in range(2000)]
    A = {n: np.array([roc_auc_score(y[b], P[b], multi_class='ovr') for b in B]) for n, P in PR.items()}
    np.savez(cache, names=np.array(list(A)), A=np.stack(list(A.values()))); return A
def pval(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
def pfmt(p): return '<0.001' if p < 0.001 else '%.3f' % p
def save(fig, name):
    fig.savefig(O / f'{name}.pdf', facecolor='white', edgecolor='none'); fig.savefig(O / f'{name}.png', dpi=110, facecolor='white', edgecolor='none'); plt.close(fig); print('  [OK]', name, flush=True)
def mean_table(ds): return pd.DataFrame({n: [d[k].mean() * 100 for k in K] for n, d in DATA[ds]['per'].items()}, index=MET).T

# ------------------------------------------------------------------ Fig: performance heatmap
def fig_heatmap():
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6)); NUM['heatmap'] = {}
    for ax, ds, t in zip(axes, COH, 'ab'):
        M = mean_table(ds).sort_values('AUC-ROC', ascending=False); NUM['heatmap'][ds] = {'order': list(M.index), 'values': M.round(2).to_dict('index')}
        sns.heatmap(M, annot=True, fmt='.1f', cmap=HEATMAP_CMAP, ax=ax, linewidths=0.5, linecolor='white', cbar_kws={'label': 'Score (%)', 'shrink': 0.85},
                    vmin=30, vmax=80, annot_kws={'fontsize': 12})
        ax.set_title(f'({t}) {COH[ds]["label"]} (3-class, ' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15, fontweight='bold', pad=10)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=12, rotation=0); ax.set_xticklabels(ax.get_xticklabels(), fontsize=11.5, rotation=28, ha='right', rotation_mode='anchor'); ax.grid(False)
        for i, (lab, tl) in enumerate(zip(M.index, ax.get_yticklabels())):
            if 'Ours' in lab:
                ax.add_patch(plt.Rectangle((0, i), len(MET), 1, fill=False, edgecolor=C_OURS, linewidth=2.8, clip_on=False)); tl.set_color(C_OURS); tl.set_fontweight('bold')
            elif GROUP[lab] == 'tab': tl.set_style('italic')
    fig.suptitle('Comprehensive Performance Heatmap: All Models × All Metrics (primary setting, no MMSE)', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(); save(fig, 'fig_performance_heatmap')

# ------------------------------------------------------------------ Fig: radar charts
def fig_radar(ds):
    M = mean_table(ds).loc[DEEP]; order = ['HBM-Net (Ours)'] + list(M.drop('HBM-Net (Ours)').sort_values('AUC-ROC', ascending=False).index)
    ang = np.linspace(0, 2 * np.pi, len(MET), endpoint=False).tolist(); ang += ang[:1]; ref = M.loc['HBM-Net (Ours)'].tolist(); ref += ref[:1]
    fig, axs = plt.subplots(4, 3, figsize=(13.4, 14.2), subplot_kw=dict(polar=True))
    for ax, m in zip(axs.flatten(), order):
        v = M.loc[m].tolist(); vc = v + v[:1]; col = MODEL_COLORS[m]; ours = 'Ours' in m
        if not ours: ax.plot(ang, ref, '--', linewidth=1.3, color=C_OURS, alpha=0.55); ax.fill(ang, ref, alpha=0.05, color=C_OURS)
        ax.plot(ang, vc, 'o-', linewidth=2.6 if ours else 2.1, color=col, markersize=5); ax.fill(ang, vc, alpha=0.25 if ours else 0.16, color=col)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels([]); ax.set_ylim(0, 88); ax.set_yticks([20, 40, 60, 80]); ax.set_yticklabels([]); ax.grid(alpha=0.35)
        for a_, lab_ in zip(ang[:-1], MET):
            c_ = np.cos(a_); ax.text(a_, 96, lab_, fontsize=13.5, ha='left' if c_ > 0.3 else ('right' if c_ < -0.3 else 'center'), va='center', clip_on=False)
        for r_ in (20, 40, 80):
            ax.text(np.deg2rad(270), r_, str(r_), fontsize=11.5, color='#555555', ha='center', va='center', zorder=10, bbox=dict(facecolor='white', edgecolor='none', pad=0.7))
        ax.set_title(f'{m}\nAcc: {v[0]:.1f}%   AUC: {v[5]:.1f}%', fontsize=14, fontweight='bold', color=C_OURS if ours else C_DARK, pad=16)
    fig.suptitle(f'{COH[ds]["label"]} (3-class): Individual Model Performance Radar Charts', fontsize=17, fontweight='bold', y=1.0)
    fig.subplots_adjust(left=0.09, right=0.91, top=0.9, bottom=0.025, wspace=1.06, hspace=0.42); save(fig, f'fig_radar_{ds}'); NUM[f'radar_{ds}'] = order

# ------------------------------------------------------------------ Fig: paired AUC differences
def fig_forest():
    fig, axs = plt.subplots(1, 2, figsize=(15.5, 8.0), sharey=True); order = [m for m in METHODS if m[3] != 'ours']
    for ax, ds, t in zip(axs, COH, 'ab'):
        S = DATA[ds]['sp']; ypos = []; yy = 0; prev = None; bands = []
        for name, tag, sn, g in order:
            if prev is not None and g != prev: yy += 0.7
            ypos.append(yy); yy += 1; prev = g
        for g in ('mm', 'img', 'tab'):
            ys = [yp for yp, m in zip(ypos, order) if m[3] == g]; ax.axhspan(min(ys) - 0.5, max(ys) + 0.5, color=GROUP_COLORS[g], alpha=0.06, lw=0)
        xmax = max(S.loc[[m[2] for m in order]].auc_hi.max(), 0.05); xmin = min(S.loc[[m[2] for m in order]].auc_lo.min(), -0.02)
        for yp, (name, tag, sn, g) in zip(ypos, order):
            s = S.loc[sn]; c = GROUP_COLORS[g]; sig = s.p_auc < 0.05
            ax.plot([s.auc_lo, s.auc_hi], [yp, yp], color=c, lw=2.6, solid_capstyle='round'); ax.plot([s.auc_lo, s.auc_lo], [yp - 0.16, yp + 0.16], color=c, lw=1.6); ax.plot([s.auc_hi, s.auc_hi], [yp - 0.16, yp + 0.16], color=c, lw=1.6)
            ax.plot(s.d_auc, yp, 'o', ms=10, mfc=c if sig else 'white', mec=c, mew=2.2, zorder=5)
            ax.text(xmax + 0.012, yp, f'{s.d_auc:+.3f}', va='center', ha='left', fontsize=11, color=C_DARK, fontweight='bold' if sig else 'normal')
            ax.text(xmax + 0.062, yp, (r'$\mathbfit{p}$ ' if sig else r'$p$ ') + ('< 0.001' if s.p_auc < 0.001 else f'= {s.p_auc:.3f}'), va='center', ha='left', fontsize=11, color=C_DARK, fontweight='bold' if sig else 'normal')
        ax.axvline(0, color='#555555', lw=1.3, ls='--', zorder=1); ax.set_yticks(ypos); ax.set_yticklabels([m[0] for m in order], fontsize=12); ax.invert_yaxis()
        ax.set_xlim(xmin - 0.012, xmax + 0.135); ax.set_xlabel('ΔAUC (HBM-Net − comparator), bootstrap 95% CI', fontsize=13); ax.grid(axis='y', alpha=0)
        ax.set_xticks([t_ for t_ in np.round(np.arange(-0.10, 0.31, 0.05), 2) if xmin - 0.012 <= t_ <= xmax + 0.004]); ax.xaxis.set_major_formatter('{x:.2f}')
        ax.set_title(f'({t}) {COH[ds]["label"]} (' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15, fontweight='bold', pad=10)
        ax.text(xmax + 0.012, min(ypos) - 1.0, 'ΔAUC', fontsize=11, fontweight='bold', va='center'); ax.text(xmax + 0.062, min(ypos) - 1.0, r'$\mathbfit{p}$-value', fontsize=11, fontweight='bold', va='center')
        ax.set_ylim(max(ypos) + 0.7, min(ypos) - 1.5)
    h = [Line2D([], [], color=GROUP_COLORS[g], marker='o', ms=9, lw=2.6, label=GROUP_LAB[g]) for g in ('mm', 'img', 'tab')] + \
        [Line2D([], [], color='#444444', marker='o', ms=9, mfc='#444444', lw=0, label=r'$p$ < 0.05'), Line2D([], [], color='#444444', marker='o', ms=9, mfc='white', mew=2, lw=0, label=r'$p$ ≥ 0.05')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle('Paired AUC Difference Between HBM-Net and Each Comparator (positive favours HBM-Net)', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, 'fig_auc_difference')

# ------------------------------------------------------------------ Fig: pairwise significance matrix (paired bootstrap on pooled AUC)
def fig_significance(ds):
    y = DATA[ds]['y']; PR = DATA[ds]['PR']; A = boot_auc(ds); S = DATA[ds]['sp']
    pooled = {n: roc_auc_score(y, P, multi_class='ovr') for n, P in PR.items()}; names = sorted(pooled, key=pooled.get, reverse=True); n = len(names)
    P = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if i != j: P[i, j] = pval(A[names[i]] - A[names[j]])
    i0 = names.index('HBM-Net (Ours)')
    for j, m in enumerate(names):   # the HBM-Net row must reproduce the p column of Tables 3/4
        if j != i0: assert abs(P[i0, j] - S.loc[SN[m]].p_auc) < 1e-12, (ds, m, P[i0, j], S.loc[SN[m]].p_auc)
    mask = np.eye(n, dtype=bool); ann = np.array([['' if i == j else ('<.001' if P[i, j] < 0.001 else ('%.3f' % P[i, j])[1:] if P[i, j] < 1 else '1.00') for j in range(n)] for i in range(n)])
    fig, ax = plt.subplots(figsize=(13.2, 11.2))
    sns.heatmap(np.where(mask, np.nan, P), annot=ann, fmt='', cmap=SIG_CMAP, ax=ax, xticklabels=names, yticklabels=names, vmin=0, vmax=1, linewidths=0.5, linecolor='white', mask=mask,
                cbar_kws={'label': r'$p$-value (paired bootstrap over subjects, pooled AUC)', 'shrink': 0.85}, annot_kws={'fontsize': 10.5})
    ax.grid(False)
    for i in range(n): ax.add_patch(plt.Rectangle((i, i), 1, 1, facecolor='#F2F3F4', edgecolor='white', linewidth=0.5))
    for i in range(n):
        for j in range(n):
            if i != j and P[i, j] < 0.05: ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor='black', linewidth=1.6))
    for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if 'Ours' in tl.get_text(): tl.set_color(C_OURS); tl.set_fontweight('bold')
        elif GROUP[tl.get_text()] == 'tab': tl.set_style('italic')
    ax.set_title(f'Pairwise Statistical Significance (pooled AUC): {COH[ds]["label"]}\n(cells with black border: ' + r'$\mathbfit{p}$' + ' < 0.05)', fontsize=15, fontweight='bold', pad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=11.5); ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11.5)
    fig.tight_layout(); save(fig, f'fig_significance_{ds}')
    pd.DataFrame(P, index=names, columns=names).to_csv(O / f'pairwise_p_auc_{ds}.csv')
    off = ~mask; NUM[f'significance_{ds}'] = dict(order=names, pooled_auc={k: round(float(v), 4) for k, v in pooled.items()}, n_pairs=int(n * (n - 1) / 2), n_sig_pairs=int((P[np.triu_indices(n, 1)] < 0.05).sum()),
        hbm_sig_vs=[names[j] for j in range(n) if j != i0 and P[i0, j] < 0.05], deep_pairs=int(len(DEEP) * (len(DEEP) - 1) / 2),
        deep_sig_pairs=int(sum(P[i, j] < 0.05 for i in range(n) for j in range(i + 1, n) if names[i] in DEEP and names[j] in DEEP)),
        deep_sig_list=[(names[i], names[j], round(float(P[i, j]), 4)) for i in range(n) for j in range(i + 1, n) if names[i] in DEEP and names[j] in DEEP and P[i, j] < 0.05])

# ------------------------------------------------------------------ Fig: ablation (change relative to the full model, with CI)
AB = [('w/o ROI branch (CNN + clinical)', 'c'), ('w/o CNN path (ROI + clinical)', 'c'), ('w/o clinical head (imaging only)', 'c'), ('w/o stage-wise encoders', 'c'), ('w/o hierarchical inference', 'c'),
      ('stage I-II only', 's'), ('stage III-IV only', 's'), ('stage V-VI only', 's'), ('stages I-IV', 's'), ('stages III-VI', 's')]
def dash(a): return a.replace('III-IV', 'III–IV').replace('III-VI', 'III–VI').replace('I-II', 'I–II').replace('V-VI', 'V–VI').replace('I-IV', 'I–IV')
def fig_ablation():
    fig, axs = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True); ypos = [i + (0.8 if g == 's' else 0) for i, (a, g) in enumerate(AB)]
    for ax, ds, t in zip(axs, COH, 'ab'):
        S = DATA[ds]['sa']; lo_all = []; hi_all = []
        for g, c in (('c', '#7F8C8D'), ('s', '#F39C12')):
            ys = [yp for yp, (a, gg) in zip(ypos, AB) if gg == g]; ax.axhspan(min(ys) - 0.5, max(ys) + 0.5, color=c, alpha=0.07, lw=0)
        for yp, (a, g) in zip(ypos, AB):
            s = S.loc[a]; d = -s.d_auc; lo, hi = -s.auc_hi, -s.auc_lo; sig = s.p_auc < 0.05; col = (C_VAL if d < 0 else C_ACC) if sig else '#AAB7B8'
            ax.barh(yp, d, height=0.62, color=col, edgecolor='white', linewidth=0.8, alpha=0.9, zorder=3)
            ax.errorbar(d, yp, xerr=[[d - lo], [hi - d]], fmt='none', ecolor='#34495E', elinewidth=1.4, capsize=4, zorder=4); lo_all.append(lo); hi_all.append(hi)
        xr = max(hi_all) - min(lo_all); xtext = max(hi_all) + 0.095 * xr
        for yp, (a, g) in zip(ypos, AB):
            s = S.loc[a]; sig = s.p_auc < 0.05
            ax.text(xtext, yp, f'{-s.d_auc:+.3f}   (' + (r'$\mathbfit{p}$ ' if sig else r'$p$ ') + ('< 0.001' if s.p_auc < 0.001 else f'= {s.p_auc:.3f}') + ')', va='center', ha='left', fontsize=11, fontweight='bold' if sig else 'normal', color=C_DARK)
        ax.plot([0, 0], [min(ypos) - 0.55, max(ypos) + 0.7], color=C_OURS, lw=1.6, ls='--', zorder=2); ax.text(0, min(ypos) - 0.75, 'Full HBM-Net', color=C_OURS, fontsize=11, fontweight='bold', ha='center', va='bottom')
        ax.set_yticks(ypos); ax.set_yticklabels([dash(a) for a, g in AB], fontsize=12); ax.set_ylim(max(ypos) + 0.7, min(ypos) - 1.45)
        ax.set_xlim(min(lo_all) - 0.05 * xr, max(hi_all) + 0.62 * xr); ax.set_xlabel('ΔAUC (variant − full model), bootstrap 95% CI', fontsize=13); ax.grid(False)
        step_ = 0.05 if xr > 0.12 else 0.02; ticks_ = np.round(np.arange(np.ceil(ax.get_xlim()[0] / step_) * step_, max(hi_all) + 0.045 * xr, step_), 2); ax.set_xticks(ticks_); ax.xaxis.set_major_formatter('{x:.2f}')
        for t_ in ticks_: ax.plot([t_, t_], [min(ypos) - 0.55, max(ypos) + 0.7], color='#CCCCCC', lw=0.9, zorder=1)
        ax.set_title(f'({t}) {COH[ds]["label"]} (' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15, fontweight='bold', pad=10)
    axs[0].text(-0.585, np.mean([yp for yp, (a, g) in zip(ypos, AB) if g == 'c']), 'Component\nremoved', transform=axs[0].get_yaxis_transform(), rotation=90, ha='center', va='center', fontsize=12, fontweight='bold', color='#566573')
    axs[0].text(-0.585, np.mean([yp for yp, (a, g) in zip(ypos, AB) if g == 's']), 'Braak-stage\nsubset', transform=axs[0].get_yaxis_transform(), rotation=90, ha='center', va='center', fontsize=12, fontweight='bold', color='#B9770E')
    h = [mpatches.Patch(color=C_VAL, alpha=0.9, label=r'significantly lower than the full model ($p$ < 0.05)'), mpatches.Patch(color='#AAB7B8', alpha=0.9, label=r'not significantly different ($p$ ≥ 0.05)')]
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, -0.045))
    fig.suptitle('Ablation Study: Impact of Removing Each Component and of Restricting the Braak-Stage Groups', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(rect=(0.035, 0.02, 1, 1)); save(fig, 'fig_ablation')

# ------------------------------------------------------------------ Fig: Braak-inspired region groups and regional effect sizes (R2 atlas figure, restyled)
def fig_atlas():
    z = np.load(E / 'data/atlas_r1/oasis_roi.npz', allow_pickle=True); roi = z['roi']; names = list(z['names']); stage = list(z['stage'])
    sv = np.zeros(roi.shape, np.uint8)
    for i in range(1, len(names)):
        if stage[i] in BRAAK: sv[roi == i] = list(BRAAK).index(stage[i]) + 1
    cm = ListedColormap(list(BRAAK.values())); planes = [(1, 104, 'coronal, y = 104'), (2, 62, 'axial, z = 62'), (0, 58, 'sagittal, x = 58')]
    means = [('OASIS-1 mean brain (n = 235)', np.load(E / 'data/atlas_r1/oasis_mean.npy')), ('ADNI-1 mean brain (n = 628)', np.load(E / 'data/adni_cache_final/adni_mean.npy'))]
    with plt.rc_context({'axes.grid': False}):
        fig = plt.figure(figsize=(15.5, 8.9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=0.34, wspace=0.13, left=0.035, right=0.985, top=0.88, bottom=0.115); assets = {}
        for r, (nm, mv) in enumerate(means):
            sub = gs[r, 0].subgridspec(1, 3, wspace=0.03, width_ratios=[1, 1, 1.18])
            for c, (ax_, k, pl) in enumerate(planes):
                a = fig.add_subplot(sub[0, c]); im = np.take(mv, k, ax_); ov = np.take(sv, k, ax_)
                im, ov = np.rot90(im), np.rot90(ov)   # coronal/sagittal: superior up; axial: anterior up
                assets[f'mean_{r}_{c}'] = im.astype(np.float32); assets[f'ov_{r}_{c}'] = ov
                a.imshow(im, cmap='gray'); a.imshow(np.ma.masked_equal(ov, 0), cmap=cm, vmin=1, vmax=3, alpha=0.5, interpolation='nearest'); a.set_xticks([]); a.set_yticks([]); a.set_anchor('S')
                for sp in a.spines.values(): sp.set_visible(False)
                a.set_xlabel(pl, fontsize=12.5, labelpad=5)
                if c == 0: fig.text(0.035, gs[r, 0].get_position(fig).y1 + 0.012, f'({"ab"[r]}) {nm}', fontsize=15, fontweight='bold', ha='left', va='bottom')
        fig.legend(handles=[mpatches.Patch(color=BRAAK[s], alpha=0.75, label=BRAAK_LAB[s] + ' regions') for s in BRAAK], loc='lower left', bbox_to_anchor=(0.09, 0.012), ncol=3, frameon=False, fontsize=13, handlelength=1.4, columnspacing=1.8)
    rows = []; rng = np.random.RandomState(0); NUM['atlas'] = {}
    for r, (ds, cache, lab, ttl) in enumerate((('OASIS-1', 'oasis_cache_r1', None, 'CDR 0 vs CDR ≥ 1'), ('ADNI-1', 'adni_cache_final', 'label', 'CN vs AD'))):
        df = pd.read_csv(E / 'data' / cache / 'clinical.csv'); y = df[lab].values if lab else df.CDR.map({0: 0, .5: 1, 1: 2, 2: 2}).values
        gm = np.load(E / 'data' / cache / 'roi_feats.npz')['gm']; a0, a2 = gm[y == 0], gm[y == 2]
        d = (a0.mean(0) - a2.mean(0)) / np.sqrt(((len(a0) - 1) * a0.var(0, ddof=1) + (len(a2) - 1) * a2.var(0, ddof=1)) / (len(a0) + len(a2) - 2))
        e = pd.DataFrame(dict(dataset=ds, roi=names[1:1 + gm.shape[1]], stage=stage[1:1 + gm.shape[1]], cohen_d=d)); rows.append(e)
        a = fig.add_subplot(gs[r, 1]); vals = [e.cohen_d[e.stage == s].values for s in BRAAK]
        parts = a.violinplot(vals, positions=range(3), showmeans=False, showmedians=False, showextrema=False, widths=0.78)
        for pc, s in zip(parts['bodies'], BRAAK): pc.set_facecolor(BRAAK[s]); pc.set_alpha(0.22); pc.set_edgecolor(BRAAK[s])
        for j, (s, v) in enumerate(zip(BRAAK, vals)):
            a.scatter(j + rng.uniform(-0.17, 0.17, len(v)), v, s=42, color=BRAAK[s], alpha=0.85, edgecolors='white', linewidths=0.6, zorder=5)
            a.hlines(np.median(v), j - 0.33, j + 0.33, color=C_DARK, lw=2.4, zorder=6); a.text(j + 0.37, np.median(v), f'{np.median(v):.2f}', va='center', ha='left', fontsize=12, fontweight='bold', color=C_DARK)
        p = mannwhitneyu(vals[0], vals[2]).pvalue; top = max(v.max() for v in vals); a.plot([0, 0, 2, 2], [top * 1.06, top * 1.1, top * 1.1, top * 1.06], color='#555555', lw=1.2)
        a.text(1, top * 1.115, f'I–II vs V–VI: p = {p:.3f}' if p >= 0.001 else 'I–II vs V–VI: p < 0.001', ha='center', va='bottom', fontsize=12)
        a.axhline(0, color='#888888', lw=1, ls='--'); a.set_xticks(range(3)); a.set_xticklabels([f'{BRAAK_LAB[s]}\n({len(v)} regions)' for s, v in zip(BRAAK, vals)], fontsize=12)
        a.set_ylabel("Cohen's d of regional GM fraction", fontsize=13); a.set_xlim(-0.6, 2.75); a.set_ylim(min(-0.12, min(v.min() for v in vals) - 0.1), top * 1.24); a.grid(axis='x', alpha=0)
        a.set_title(f'({"cd"[r]}) {ds}: {ttl}', fontsize=15, fontweight='bold', loc='left', pad=8)
        NUM['atlas'][ds] = dict(median={s: round(float(np.median(v)), 3) for s, v in zip(BRAAK, vals)}, n={s: int(len(v)) for s, v in zip(BRAAK, vals)}, mwu_p_I_II_vs_V_VI=float(p))
    pd.concat(rows).to_csv(O / 'roi_effect_sizes.csv', index=False)
    fig.suptitle('Braak-Inspired Region Groups and Regional Grey-Matter Effect Sizes', fontsize=16, fontweight='bold', y=0.985)
    save(fig, 'fig_braak_regions'); return assets

# ------------------------------------------------------------------ Fig: calibration bars
def fig_calibration(ds):
    C = DATA[ds]['cal']; T = pd.DataFrame({m[0]: C.loc[m[2]] for m in METHODS}).T.astype(float); NUM[f'calibration_{ds}'] = {}
    fig, axs = plt.subplots(2, 1, figsize=(13.6, 10.4))
    for ax, k, ttl, yl in ((axs[0], 'ece', '(a) Expected Calibration Error', 'ECE (↓ lower is better)'), (axs[1], 'brier', '(b) Brier Score', 'Brier Score (↓ lower is better)')):
        G = T.sort_values(k); x = np.arange(len(G)); cols = [MODEL_COLORS[m] for m in G.index]
        err = [np.clip(G[k] - G[k + '_lo'], 0, None), np.clip(G[k + '_hi'] - G[k], 0, None)]
        bars = ax.bar(x, G[k], yerr=err, capsize=3.5, color=cols, edgecolor='white', linewidth=0.8, alpha=0.9, error_kw={'linewidth': 1.2, 'ecolor': '#34495E'})
        for b, m in zip(bars, G.index):
            if GROUP[m] == 'tab': b.set_hatch('///'); b.set_edgecolor('white')
            if 'Ours' in m: b.set_edgecolor(C_DARK); b.set_linewidth(1.8); b.set_alpha(1.0)
        top = np.maximum(G[k + '_hi'], G[k]).max(); ax.set_ylim(0, top * 1.16)
        for xi, (m, row) in zip(x, G.iterrows()):
            ax.text(xi, max(row[k + '_hi'], row[k]) + top * 0.02, f'{row[k]:.3f}', ha='center', va='bottom', fontsize=10.5, fontweight='bold' if 'Ours' in m else 'normal', color=C_OURS if 'Ours' in m else C_DARK)
        ax.set_xticks(x); ax.set_xticklabels(G.index, rotation=32, ha='right', fontsize=11.5); ax.set_ylabel(yl, fontsize=13); ax.set_title(ttl, fontweight='bold', fontsize=15); ax.grid(False)
        for tl in ax.get_xticklabels():
            if 'Ours' in tl.get_text(): tl.set_color(C_OURS); tl.set_fontweight('bold')
        NUM[f'calibration_{ds}'][k] = {'order': list(G.index), 'values': G[k].round(4).to_dict(), 'rank_hbm': int(list(G.index).index('HBM-Net (Ours)') + 1),
                                       'rank_hbm_deep': int([m for m in G.index if m in DEEP].index('HBM-Net (Ours)') + 1)}
    h = [mpatches.Patch(facecolor='#BFC9CA', edgecolor='white', hatch='///', label='tabular control (hatched)'), mpatches.Patch(facecolor=C_OURS, edgecolor=C_DARK, linewidth=1.5, label='HBM-Net (Ours)')]
    axs[0].legend(handles=h, loc='upper left', frameon=True, framealpha=0.95, fontsize=11.5)
    fig.suptitle(f'Model Calibration Quality: {COH[ds]["label"]} (lower = better calibrated)', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(h_pad=1.6); save(fig, f'fig_calibration_{ds}')

# ------------------------------------------------------------------ Fig: cross-fold stability
def fig_stability(ds):
    per = DATA[ds]['per']; names = sorted(per, key=lambda m: per[m].acc.mean(), reverse=True); data = [per[m].acc.values * 100 for m in names]; rng = np.random.RandomState(0)
    fig, ax = plt.subplots(figsize=(15.5, 6.4)); pos = np.arange(len(names))
    parts = ax.violinplot(data, positions=pos, showmeans=True, showmedians=True, widths=0.78)
    for pc, m in zip(parts['bodies'], names): pc.set_facecolor(MODEL_COLORS[m]); pc.set_alpha(0.45); pc.set_edgecolor(MODEL_COLORS[m])
    for key in ('cmeans', 'cmedians', 'cmins', 'cmaxes', 'cbars'):
        if key in parts: parts[key].set_color('#555555'); parts[key].set_linewidth(1.1)
    for i, (m, v) in enumerate(zip(names, data)):
        ax.scatter(pos[i] + rng.normal(0, 0.07, len(v)), v, c=MODEL_COLORS[m], s=20, alpha=0.75, edgecolors='white', linewidth=0.5, zorder=5)
    ax.set_xticks(pos); ax.set_xticklabels(names, rotation=35, ha='right', fontsize=12); ax.set_ylabel('Accuracy (%)', fontsize=13.5); ax.grid(axis='x', alpha=0)
    for tl in ax.get_xticklabels():
        if 'Ours' in tl.get_text(): tl.set_color(C_OURS); tl.set_fontweight('bold')
        elif GROUP[tl.get_text()] == 'tab': tl.set_style('italic')
    ax.set_title(f'Cross-Fold Stability: {COH[ds]["label"]} (3-class; {COH[ds]["runs"]})', fontsize=15.5, fontweight='bold', pad=10)
    fig.tight_layout(); save(fig, f'fig_stability_{ds}')
    NUM[f'stability_{ds}'] = dict(order=names, n_runs={m: int(len(per[m])) for m in names}, mean={m: round(float(per[m].acc.mean() * 100), 2) for m in names}, sd={m: round(float(per[m].acc.std(ddof=1) * 100), 2) for m in names},
                                  min={m: round(float(per[m].acc.min() * 100), 1) for m in names}, max={m: round(float(per[m].acc.max() * 100), 1) for m in names})

# ------------------------------------------------------------------ Supplementary: reliability diagrams and risk-coverage curves (R2 figures, restyled)
SHOW = [('HBM-Net (Ours)', C_OURS, 'o', '-'), ('CLIP-Fusion', '#8E44AD', 's', '-'), ('EfficientNetV2-S', '#2980B9', '^', '-'), ('RF (ROI + demographics)', '#27AE60', 'D', '--')]
def rel(P, y, nb=10):
    c = P.max(1); a = (P.argmax(1) == y).astype(float); b = np.minimum((c * nb).astype(int), nb - 1)
    return [(c[b == k].mean(), a[b == k].mean(), (b == k).sum()) for k in range(nb) if (b == k).sum() >= 5]
def fig_reliability():
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 7.4))
    for ax, ds, t in zip(axs, COH, 'ab'):
        y = DATA[ds]['y']; C = DATA[ds]['cal']; ax.plot([0, 1], [0, 1], color='#7F8C8D', lw=1.3, ls=':', label='perfect calibration', zorder=1)
        for m, col, mk, ls in SHOW:
            r = rel(DATA[ds]['PR'][m], y); ax.plot([q[0] for q in r], [q[1] for q in r], ls=ls, marker=mk, ms=8.5, lw=2.3, color=col, mec='white', mew=0.9,
                                                   label=f'{m}  (ECE {C.loc[SN[m]].ece:.3f}, Brier {C.loc[SN[m]].brier:.3f})')
        ax.set_xlim(0.28, 1.01); ax.set_ylim(-0.035, 1.04); ax.set_xlabel('Confidence (maximum class probability)', fontsize=13.5); ax.set_ylabel('Accuracy', fontsize=13.5); ax.set_aspect('auto')
        ax.set_title(f'({t}) {COH[ds]["label"]} (' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15, fontweight='bold', pad=10)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False, fontsize=12)
    fig.suptitle('Reliability Diagrams on the Pooled Per-Subject Test Predictions', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(); save(fig, 'fig_reliability')
def fig_risk_coverage():
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 7.2)); RC = []
    for ax, ds, t in zip(axs, COH, 'ab'):
        y = DATA[ds]['y']
        for m, col, mk, ls in SHOW:
            P = DATA[ds]['PR'][m]; o = np.argsort(-P.max(1)); ok = (P.argmax(1) == y)[o].astype(float); cov = np.arange(1, len(y) + 1) / len(y); acc = np.cumsum(ok) / np.arange(1, len(y) + 1)
            k = cov >= 0.2; aurc = float(np.mean(1 - acc)); ax.plot(cov[k], acc[k] * 100, lw=2.3, ls=ls, color=col, label=f'{m}  (AURC {aurc:.3f})')
            RC.append(dict(dataset=COH[ds]['label'], method=m, aurc=aurc, **{'acc_at_%d' % c: float(acc[int(round(c / 100 * len(y))) - 1]) for c in (50, 70, 80, 90, 100)}))
        ax.set_xlim(0.2, 1.0); ax.set_xlabel('Coverage (fraction of subjects retained)', fontsize=13.5); ax.set_ylabel('Accuracy on retained subjects (%)', fontsize=13.5)
        ax.set_title(f'({t}) {COH[ds]["label"]} (' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15, fontweight='bold', pad=10)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False, fontsize=12)   # legend below the axes: no overlap with the curves
    pd.DataFrame(RC).to_csv(O / 'risk_coverage.csv', index=False); NUM['risk_coverage'] = RC
    fig.suptitle('Selective Prediction: Accuracy on the Most Confident Subjects', fontsize=16, fontweight='bold', y=0.995)
    fig.tight_layout(); save(fig, 'fig_risk_coverage')

# ------------------------------------------------------------------ Fig: representative scans
CROP = 20
def fig_scans(K_=4):
    rng = np.random.RandomState(0); pl = ['coronal', 'axial', 'sagittal']; sel = {}
    with plt.rc_context({'axes.grid': False}):
        fig = plt.figure(figsize=(15.5, 8.6)); outer = fig.add_gridspec(2, 1, hspace=0.30, left=0.02, right=0.99, top=0.9, bottom=0.075)
        for bi, ds in enumerate(COH):
            y = DATA[ds]['y']; X = np.load(E / 'data' / COH[ds]['cache'] / 'imgj_triplanar_hc.npy', mmap_mode='r'); sel[ds] = {}
            wr = [2.15] + sum([[1, 1, 1, 0.16]] * K_, [])[:-1]; gs = outer[bi].subgridspec(3, len(wr), width_ratios=wr, wspace=0.035, hspace=0.07)
            for c in range(3):
                idx = np.where(y == c)[0]; pick = np.sort(rng.choice(idx, K_, replace=False)); sel[ds][c] = [int(i) for i in pick]
                a = fig.add_subplot(gs[c, 0]); a.axis('off'); a.add_patch(mpatches.FancyBboxPatch((0.04, 0.1), 0.86, 0.8, boxstyle='round,pad=0.02,rounding_size=0.06', fc=CLASS_COLORS[c], ec='none', alpha=0.16, transform=a.transAxes))
                a.text(0.47, 0.66, COH[ds]['cls'][c], transform=a.transAxes, ha='center', va='center', fontsize=13.5, fontweight='bold', color=CLASS_COLORS[c])
                a.text(0.47, 0.35, COH[ds]['cls_long'][c].split('\n', 1)[1].replace('\n', ' ') + '\n(' + r'$n$' + f' = {len(idx)})', transform=a.transAxes, ha='center', va='center', fontsize=10, color=C_DARK, linespacing=1.3)
                for k, s in enumerate(pick):
                    for p in range(3):
                        a = fig.add_subplot(gs[c, 1 + k * 4 + p]); im = np.asarray(X[s, 2, p], dtype=np.float32)
                        if p == 1: im = np.rot90(im)   # axial: anterior up
                        im = im[CROP:-CROP, CROP:-CROP]; a.imshow(im, cmap='gray', vmin=0, vmax=max(float(np.percentile(im, 99.7)), 1e-3))
                        a.set_xticks([]); a.set_yticks([])
                        for sp in a.spines.values(): sp.set_visible(True); sp.set_color(CLASS_COLORS[c]); sp.set_linewidth(2.6)
                        if c == 0: a.set_title(pl[p], fontsize=11, pad=3)
                        if c == 0 and p == 1: a.text(0.5, 1.27, f'Subject {k + 1}', transform=a.transAxes, ha='center', va='bottom', fontsize=12.5, fontweight='bold')
                if c == 0: fig.text(0.022, a.get_position().y1 + 0.052, f'({"ab"[bi]}) {COH[ds]["label"]} (' + r'$\mathbfit{n}$' + f' = {COH[ds]["n"]})', fontsize=15.5, fontweight='bold', ha='left', va='bottom')
    fig.text(0.5, 0.022, 'Tri-planar network input at the hippocampal level (coronal $y$ = 104, axial $z$ = 62, sagittal $x$ = 58 on the common 1 mm grid)', ha='center', fontsize=12.5, style='italic', color='#444444')
    NUM['scans'] = sel; save(fig, 'fig_data_overview')

# ------------------------------------------------------------------ run
if __name__ == '__main__':
    which = set(sys.argv[1:]); go = lambda n: not which or n in which
    for ds in COH:   # per-run means must reproduce Tables 3/4
        T = json.load(open(R / 'r1_tables' / f'{ds}_numbers.json')); M = mean_table(ds); ref = T['primary|HBM-Net (ours)']
        for k, col in zip(K, MET): assert abs(M.loc['HBM-Net (Ours)', col] - ref[k][0]) < 0.006, (ds, k, M.loc['HBM-Net (Ours)', col], ref[k][0])
        for tn, fn in (('RF (ROI features + demographics)', 'RF (ROI + demographics)'), ('CLIP-Fusion', 'CLIP-Fusion'), ('TransUNet', 'TransUNet-Style'), ('LR (demographics)', 'LR (demographics)')):
            for k, col in zip(K, MET): assert abs(M.loc[fn, col] - T[f'primary|{tn}'][k][0]) < 0.006, (ds, tn, k)
        print(ds, 'per-run means reproduce the table values; runs per method:', {m: len(d) for m, d in DATA[ds]['per'].items()}, flush=True)
    if go('heatmap'): fig_heatmap()
    if go('radar'): [fig_radar(ds) for ds in COH]
    if go('forest'): fig_forest()
    if go('significance'): [fig_significance(ds) for ds in COH]
    if go('ablation'): fig_ablation()
    if go('atlas'):
        assets = fig_atlas(); X = np.load(E / 'data/oasis_cache_r1/imgj_triplanar_hc.npy', mmap_mode='r'); y = DATA['oasis']['y']
        ex = np.asarray(X[int(np.where(y == 0)[0][0]), 2], dtype=np.float32); ex[1] = np.rot90(ex[1]); assets['example_triplanar'] = ex; np.savez_compressed(O / 'fig_assets.npz', **assets)
    if go('calibration'): [fig_calibration(ds) for ds in COH]
    if go('stability'): [fig_stability(ds) for ds in COH]
    if go('reliability'): fig_reliability()
    if go('risk'): fig_risk_coverage()
    if go('scans'): fig_scans()
    old = json.load(open(O / 'fig_numbers.json')) if (O / 'fig_numbers.json').exists() else {}
    old.update(NUM); json.dump(old, open(O / 'fig_numbers.json', 'w'), indent=1, default=str); print('R2_FIGS_CLASSIC_DONE', sorted(NUM), flush=True)
