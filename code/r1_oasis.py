#!/usr/bin/env python3
"""Unified OASIS runner for HBM-Net v2 AND all baselines (--model), same data, splits, augmentation, TTA.
--mode summary prints validation metrics (used for every selection); --mode final prints the held-out test metrics
of the configurations selected on validation. Derived from the development harness:
Development harness for HBM-Net v2 (OASIS). Same protocol as dev_hbmnet_oasis.py:
outer StratifiedKFold(5, seed 99), inner 20% validation split. Summary prints VALIDATION metrics only.
Reported validation views: img (imaging expert), clin (clinical expert), sum (z_img+z_clin),
cal (a*z_img+b*z_clin with (a,b) cross-fitted on two halves of the validation split)."""
from paths import ROOT, SCRATCH
import os, sys, json, math, argparse
import numpy as np
from pathlib import Path
ROOT = Path(str(ROOT)); CODE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('OASIS_CACHE', str(ROOT / 'data' / 'oasis_cache_r1'))); OUT = ROOT / 'results' / os.environ.get('R1_OUT', 'r1_oasis')
BASE = {'triplanar_hc': [(1, 104), (2, 62), (0, 58)], 'axial_mid': [(2, 88), (2, 88), (2, 88)], 'coronal_hc': [(1, 96), (1, 104), (1, 112)]}
OFFS = [-4, -2, 0, 2, 4]
GRID = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]

def build_jitter(proto):
    import cv2
    f = CACHE / f'imgj_{proto}.npy'
    if not f.exists():
        V = np.load(CACHE / 'vol.npy' if (CACHE / 'vol.npy').exists() else str(SCRATCH / 'oasis_cache' / 'vol.npy'), mmap_mode='r'); out = []
        for i in range(len(V)):
            v = np.asarray(V[i]).astype(np.float32); v = (v - v.min()) / (v.max() - v.min() + 1e-8); per = []
            for o in OFFS:
                ch = []
                for ax, k in BASE[proto]:
                    s = np.take(v, k + o, axis=ax); s = np.rot90(s) if ax != 2 else s
                    ch.append(cv2.resize(np.ascontiguousarray(s), (224, 224), interpolation=cv2.INTER_LINEAR))
                per.append(np.stack(ch))
            out.append(np.stack(per))
        np.save(f, np.stack(out).astype(np.float16))
    return f

def clin_table():
    """Returns (df, y, is_adni). OASIS: CDR-derived 3 classes. ADNI: CN/MCI/AD; covariates Age, sex, APOE4 (+MMSE)."""
    import pandas as pd
    df = pd.read_csv(CACHE / 'clinical.csv'); df['sex'] = (df['M/F'] == 'M').astype(float)
    if 'label' in df.columns: return df, df.label.values.astype(int), True
    for c, d in (('Educ', 12), ('SES', 3)): df[c] = df[c].fillna(d)
    return df, df.CDR.map({0: 0, 0.5: 1, 1: 2, 2: 2}).values.astype(int), False

def load(proto):
    df, y, adni = clin_table()
    if adni:   # same 8-slot layout as OASIS: [3 non-cognitive covariates, unused, MMSE, unused x3]; unused slots stay zero after standardisation
        C = np.zeros((len(y), 8), np.float32); C[:, 0], C[:, 1], C[:, 2], C[:, 4] = df.Age, df.sex, df.APOE4, df.MMSE.fillna(df.MMSE.median())
        f = CACHE / f'wav_{proto}.npy'; W = np.load(f) if f.exists() else np.zeros((len(y),) + np.load(ROOT / 'data' / 'oasis_cache_r1' / f'wav_{proto}.npy').shape[1:], np.float32)
        return np.load(build_jitter(proto)), W, C, y
    C = df[['Age', 'sex', 'Educ', 'SES', 'MMSE', 'eTIV', 'nWBV', 'ASF']].values.astype(np.float32)
    return np.load(build_jitter(proto)), np.load(CACHE / f'wav_{proto}.npy'), C, y

def metrics(y, P):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    p = P.argmax(1)
    return dict(acc=float(accuracy_score(y, p)), f1=float(f1_score(y, p, average='macro')), auc=float(roc_auc_score(y, P, multi_class='ovr')))
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def fit_ab(zi, zc, y):
    w = 1.0 / np.bincount(y, minlength=3)[y]; best = (1e9, 1.0, 1.0)
    for a in GRID:
        for b in GRID:
            if a == 0 and b == 0: continue
            nll = -(w * np.log(softmax(a * zi + b * zc)[np.arange(len(y)), y] + 1e-9)).sum() / w.sum()
            if nll < best[0] - 1e-9: best = (nll, a, b)
    return best[1], best[2]

def worker(a):
    import warnings; warnings.filterwarnings('ignore')
    sys.path.insert(0, str(CODE)); os.chdir(str(CODE))
    import torch
    from torchvision import transforms
    from sklearn.model_selection import StratifiedKFold
    from run_comprehensive_experiments import set_seed, get_class_weights, FocalLoss
    from hbmnet_v2 import HBMNetV2
    dev = torch.device('cuda')
    X, W, C, y = load(a.proto)
    tv, te = list(StratifiedKFold(5, shuffle=True, random_state=a.cvseed).split(y, y))[a.fold]
    itr, iva = next(StratifiedKFold(5, shuffle=True, random_state=1000 + a.fold).split(tv, y[tv]))
    tr, va = tv[itr], tv[iva]
    C = (C - C[tr].mean(0)) / (C[tr].std(0) + 1e-6); W = (W - W[tr].mean(0)) / (W[tr].std(0) + 1e-6)
    if a.variant == 'no_mmse': C[:, 4] = 0
    if a.clin == 'demo': C[:, 4:] = 0          # sanitised clinical input: age, sex, education, SES only
    if a.clin == 'demo_mmse': C[:, 5:] = 0
    if a.variant in ('mri_only', 'mri_wavelet'): C[:] = 0
    if a.variant in ('mri_only', 'mri_clin'): W[:] = 0
    use_clin = a.variant not in ('mri_only', 'mri_wavelet')
    Xt = torch.tensor(X); Wt, Ct, yt = [torch.tensor(z) for z in (W.astype(np.float32), C.astype(np.float32), y)]
    set_seed(42 + a.fold * 10 + a.seed + 99)
    flags = dict(use_ms_bafp=True, use_hcrn=True, use_acmf=True)
    if a.ablate: flags.update({'no_ms_bafp': dict(use_ms_bafp=False), 'no_acmf': dict(use_acmf=False), 'no_hcrn': dict(use_hcrn=False),
                               'no_branch': dict(use_ms_bafp=False, use_acmf=False, use_hcrn=False)}[a.ablate])
    is_base = a.model != 'hbmnet_v2'
    if not is_base:
        model = HBMNetV2(3, 128, 64, 8, 0.3, use_clin=use_clin, eta=a.eta, clin_hidden=a.clin_hidden, **flags).to(dev)
    else:
        from run_comprehensive_experiments import MultiModalBaselineWrapper
        from official_baseline_models import create_official_model
        mm = a.model in ('clip_fusion', 'flamingo_style', 'blip_fusion')
        net = MultiModalBaselineWrapper(a.model, num_classes=3, clinical_dim=8) if mm else create_official_model(a.model, num_classes=3)
        class BW(torch.nn.Module):
            def __init__(s): super().__init__(); s.net = net
            def clinical_parameters(s): return []
            def forward(s, im, w, c):
                o = s.net(im, clinical=c, wavelet=w) if mm else s.net(im)
                z = o['logits'] if isinstance(o, dict) else o
                return {'logits_img': z, 'logits_clin': torch.zeros_like(z), 'logits': z}
            def compute_loss(s, out, labels, crit): return crit(out['logits'], labels)
        model = BW().to(dev); use_clin = False
    crit = FocalLoss(alpha=get_class_weights(y[tr].tolist(), 3).to(dev), gamma=2.0)
    cp = model.clinical_parameters(); ids = {id(p) for p in cp}
    groups = [{'params': [p for p in model.parameters() if id(p) not in ids], 'lr': a.lr, 'weight_decay': 1e-5}]
    if cp: groups.append({'params': cp, 'lr': a.clin_lr, 'weight_decay': a.clin_wd})
    opt = torch.optim.AdamW(groups)
    E, PAT, BS = a.epochs, 30, 16
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / 5 if e < 5 else 0.5 * (1 + math.cos(math.pi * (e - 5) / max(E - 5, 1))))
    aug = transforms.Compose([transforms.RandomHorizontalFlip(0.5), transforms.RandomAffine(10, (0.05, 0.05), (0.9, 1.1))])
    sw = 1.0 / np.bincount(y[tr], minlength=3)[y[tr]]; sw = sw / sw.sum()
    rng = np.random.RandomState(a.seed * 100 + a.fold); mid = len(OFFS) // 2
    offs_eval = list(range(len(OFFS))) if a.jitter else [mid]
    def logits(idx):
        model.eval(); ZI, ZC = [], []
        with torch.no_grad():
            for i in range(0, len(idx), 32):
                b = idx[i:i + 32]; c = Ct[b].to(dev); w = Wt[b].to(dev); zi = 0
                for o in offs_eval:
                    im = Xt[b, o].float().to(dev)
                    for fl in (False, True):
                        out = model(torch.flip(im, [-1]) if fl else im, w, c); zi = zi + out['logits_img']
                ZI.append((zi / (2 * len(offs_eval))).cpu().numpy()); ZC.append(out['logits_clin'].cpu().numpy())
        return np.concatenate(ZI), np.concatenate(ZC)
    def val_views(zi, zc, yy):
        v = dict(img=metrics(yy, softmax(zi)), sum=metrics(yy, softmax(zi + zc)))
        if use_clin:
            v['clin'] = metrics(yy, softmax(zc)); P = np.zeros((len(yy), 3))
            for h1, h2 in StratifiedKFold(2, shuffle=True, random_state=0).split(yy, yy):
                for fit, app in ((h1, h2), (h2, h1)):
                    aa, bb = fit_ab(zi[fit], zc[fit], yy[fit]); P[app] = softmax(aa * zi[app] + bb * zc[app])
                break
            v['cal'] = metrics(yy, P)
        return v
    best, best_ep, pat, state, vs = -1, 0, 0, None, None
    for ep in range(E):
        model.train()
        for _ in range(max(1, len(tr) // BS)):
            b = tr[rng.choice(len(tr), BS, p=sw)]
            o = torch.tensor(rng.randint(0, len(OFFS), BS) if a.jitter else np.full(BS, mid))
            im = aug(Xt[b, o].float().to(dev)); lb = yt[b].to(dev)
            opt.zero_grad(); loss = model.compute_loss(model(im, Wt[b].to(dev), Ct[b].to(dev)), lb, crit)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        zi, zc = logits(va); s = metrics(y[va], softmax(zi + zc)); m = 0.5 * s['acc'] + 0.5 * s['f1']
        if m > best:
            best, best_ep, pat = m, ep + 1, 0; vs = val_views(zi, zc, y[va]); vz = (zi, zc)
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= PAT: break
    model.load_state_dict(state)
    zi, zc = logits(te); ab = fit_ab(vz[0], vz[1], y[va]) if use_clin else (1.0, 0.0)
    test = dict(img=metrics(y[te], softmax(zi)), sum=metrics(y[te], softmax(zi + zc)), cal=metrics(y[te], softmax(ab[0] * zi + ab[1] * zc)))
    if use_clin: test['clin'] = metrics(y[te], softmax(zc))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(a), val=vs, ab=ab, best_epoch=best_ep, TEST_DO_NOT_USE_FOR_DESIGN=test,
                   test_probs=softmax(zi + zc).tolist(), test_probs_img=softmax(zi).tolist(), test_probs_clin=softmax(zc).tolist(), test_idx=te.tolist()), open(OUT / (f'{a.tag}_f{a.fold}_s{a.seed}.json' if a.cvseed == 99 and OUT.name == 'r1_oasis' else f'{a.tag}_c{a.cvseed}_f{a.fold}_s{a.seed}.json'), 'w'))
    print(f"[dev-r1] {a.tag} f{a.fold}s{a.seed} VAL " + ' '.join(f"{k}:{v['acc']:.3f}/{v['f1']:.3f}/{v['auc']:.3f}" for k, v in vs.items()) + f" ep={best_ep}", flush=True)

def summary():
    import glob, collections
    D = collections.defaultdict(list)
    for f in glob.glob(str(OUT / '*.json')):
        j = json.load(open(f)); D[j['tag']].append(j)
    print('%-46s %3s | %-17s | %-17s | %-17s | %-17s (VALIDATION acc/f1/auc)' % ('tag', 'n', 'img', 'clin', 'sum', 'cal'))
    key = lambda t: -np.mean([r['val'].get('cal', r['val']['img'])['auc'] for r in D[t]])
    for t in sorted(D, key=key):
        R = D[t]; cells = []
        for v in ('img', 'clin', 'sum', 'cal'):
            cells.append('%.3f %.3f %.3f' % tuple(np.mean([r['val'][v][k] for r in R]) for k in ('acc', 'f1', 'auc')) if v in R[0]['val'] else ' ' * 17)
        print('%-46s %3d | %s | %s | %s | %s ep=%.0f' % (t, len(R), *cells, np.mean([r['best_epoch'] for r in R])))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='worker'); p.add_argument('--cvseed', type=int, default=99); p.add_argument('--clin', default='all8'); p.add_argument('--model', default='hbmnet_v2'); p.add_argument('--proto', default='triplanar_hc'); p.add_argument('--variant', default='full')
    p.add_argument('--jitter', type=int, default=1); p.add_argument('--ablate', default=''); p.add_argument('--eta', type=float, default=0.02)
    p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--clin_lr', type=float, default=1e-2); p.add_argument('--clin_wd', type=float, default=1e-2)
    p.add_argument('--clin_hidden', type=int, default=0); p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--fold', type=int, default=0); p.add_argument('--seed', type=int, default=0); p.add_argument('--tag', default='')
    a = p.parse_args()
    if a.mode == 'summary': summary()
    elif a.mode == 'final':
        import glob, collections
        D = collections.defaultdict(list)
        for f in glob.glob(str(OUT / '*.json')):
            j = json.load(open(f)); D[j['tag']].append(j)
        print('%-52s %3s | val(sel)  | TEST acc±sd      f1±sd        auc±sd' % ('tag', 'n'))
        for t in sorted(D):
            R = D[t]; T = [r['TEST_DO_NOT_USE_FOR_DESIGN']['sum'] for r in R]
            sel = np.mean([0.5 * r['val']['sum']['acc'] + 0.5 * r['val']['sum']['f1'] for r in R])
            print('%-52s %3d |  %.3f    | %5.1f±%4.1f  %.3f±%.3f  %.3f±%.3f' % (t, len(R), sel, np.mean([x['acc'] for x in T]) * 100, np.std([x['acc'] for x in T], ddof=1) * 100,
                  np.mean([x['f1'] for x in T]), np.std([x['f1'] for x in T], ddof=1), np.mean([x['auc'] for x in T]), np.std([x['auc'] for x in T], ddof=1)))
    elif a.mode == 'build': [build_jitter(k) for k in BASE]
    else:
        a.tag = a.tag or f'{a.model}|{a.variant}|lr{a.lr:g}|eta{a.eta:g}' + (f'|{a.ablate}' if a.ablate else '') + ('' if a.proto == 'triplanar_hc' and a.jitter else f'|{a.proto}|j{a.jitter}') + ('' if a.clin == 'all8' else f'|{a.clin}')
        if not ((OUT / f'{a.tag}_f{a.fold}_s{a.seed}.json').exists() and a.cvseed == 99 and OUT.name == 'r1_oasis') and not (OUT / f'{a.tag}_c{a.cvseed}_f{a.fold}_s{a.seed}.json').exists(): worker(a)
