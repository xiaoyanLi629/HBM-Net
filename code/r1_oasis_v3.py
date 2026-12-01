#!/usr/bin/env python3
"""Development/evaluation harness for HBM-Net v3 on OASIS. Protocol identical to r1_oasis.py
(outer StratifiedKFold(5, seed --cvseed); inner 20% validation split for early stopping). --mode summary prints
VALIDATION metrics only. Test-fold metrics are stored but must not be used for design decisions."""
import os, sys, json, math, argparse
import numpy as np
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r1_oasis import ROOT, CODE, CACHE, OFFS, build_jitter, metrics, softmax
OUT = ROOT / 'results' / os.environ.get('R1_OUT', 'r1v3_dev')
CLIN = {'none': [], 'demo': ['Age', 'sex', 'Educ', 'SES'], 'demo_mmse': ['Age', 'sex', 'Educ', 'SES', 'MMSE'], 'mmse': ['MMSE'],
        'all8': ['Age', 'sex', 'Educ', 'SES', 'MMSE', 'eTIV', 'nWBV', 'ASF'], 'no_mmse7': ['Age', 'sex', 'Educ', 'SES', 'eTIV', 'nWBV', 'ASF']}

def worker(a):
    import warnings; warnings.filterwarnings('ignore')
    sys.path.insert(0, str(CODE)); os.chdir(str(CODE))
    import torch, pandas as pd
    from torchvision import transforms
    from sklearn.model_selection import StratifiedKFold
    from run_comprehensive_experiments import set_seed, get_class_weights, FocalLoss
    from hbmnet_v3 import HBMNetV3
    dev = torch.device('cuda')
    from r1_oasis import clin_table
    df, y, adni = clin_table(); cols = [{'Educ': 'APOE4'}.get(c, c) for c in CLIN[a.clin] if c != 'SES'] if adni else CLIN[a.clin]   # ADNI: Age, sex, APOE4 (+MMSE)
    if adni: assert a.clin in ('none', 'demo', 'demo_mmse', 'mmse'); df['MMSE'] = df.MMSE.fillna(df.MMSE.median())
    C = df[cols].values.astype(np.float32) if cols else np.zeros((len(y), 1), np.float32)
    use_cnn, use_roi = 'cnn' in a.streams, 'roi' in a.streams
    X = np.load(build_jitter('triplanar_hc')) if use_cnn else None
    z = np.load(CACHE / 'roi_feats.npz'); st = np.load(ROOT / 'data/atlas_r1/oasis_roi.npz')['stage'][1:]
    Rf = np.hstack([z['gm'], z['csf']]).astype(np.float32); st2 = np.concatenate([st, st])
    stage_idx = [np.where(st2 == s)[0] for s, k in (('I-II', '1'), ('III-IV', '2'), ('V-VI', '3')) if k in a.stages]
    tv, te = list(StratifiedKFold(5, shuffle=True, random_state=a.cvseed).split(y, y))[a.fold]
    itr, iva = next(StratifiedKFold(5, shuffle=True, random_state=1000 + a.fold).split(tv, y[tv])); tr, va = tv[itr], tv[iva]
    C = (C - C[tr].mean(0)) / (C[tr].std(0) + 1e-6); Rf = (Rf - Rf[tr].mean(0)) / (Rf[tr].std(0) + 1e-6)
    Wv = np.load(CACHE / 'wav_triplanar_hc.npy').astype(np.float32) if a.wav else np.zeros((len(y), 1), np.float32); Wv = (Wv - Wv[tr].mean(0)) / (Wv[tr].std(0) + 1e-6); Wt = torch.tensor(Wv)
    Xt = torch.tensor(X) if use_cnn else None; Rt, Ct, yt = torch.tensor(Rf), torch.tensor(C), torch.tensor(y)
    set_seed(42 + a.fold * 10 + a.seed + 99)
    model = HBMNetV3(stage_idx, len(cols), use_cnn=use_cnn, use_roi=use_roi, use_stage=bool(a.stage_enc), use_hcrn=bool(a.hier), hidden=a.hidden, wav_dim=Wv.shape[1] if a.wav else 0).to(dev)
    cw = get_class_weights(y[tr].tolist(), 3).to(dev)
    crit = FocalLoss(alpha=cw if a.rebalance in ('both', 'loss') else None, gamma=2.0)
    cp = model.cnn_parameters(); ids = {id(p) for p in cp}
    kp = list(model.clin_head.parameters()) if model.use_clin else []; ids |= {id(p) for p in kp}
    groups = [{'params': [p for p in model.parameters() if id(p) not in ids], 'lr': a.head_lr, 'weight_decay': a.head_wd}]
    if kp: groups.append({'params': kp, 'lr': a.clin_lr, 'weight_decay': a.head_wd})
    if cp: groups.append({'params': cp, 'lr': a.lr, 'weight_decay': 1e-5})
    opt = torch.optim.AdamW(groups)
    E, PAT, BS = a.epochs, 30, 16
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / 5 if e < 5 else 0.5 * (1 + math.cos(math.pi * (e - 5) / max(E - 5, 1))))
    aug = transforms.Compose([transforms.RandomHorizontalFlip(0.5), transforms.RandomAffine(10, (0.05, 0.05), (0.9, 1.1))])
    sw = 1.0 / np.bincount(y[tr], minlength=3)[y[tr]] if a.rebalance in ('both', 'sampler') else np.ones(len(tr)); sw = sw / sw.sum()
    rng = np.random.RandomState(a.seed * 100 + a.fold); mid = len(OFFS) // 2
    ATT = []
    def logits(idx):
        model.eval(); Z = {}; ATT.clear()
        with torch.no_grad():
            for i in range(0, len(idx), 32):
                b = idx[i:i + 32]; r = Rt[b].to(dev); c = Ct[b].to(dev); acc = {}
                reps = [(o, fl) for o in range(len(OFFS)) for fl in (False, True)] if use_cnn else [(mid, False)]
                for o, fl in reps:
                    im = Xt[b, o].float().to(dev) if use_cnn else None
                    out = model(torch.flip(im, [-1]) if fl else im, r, c, Wt[b].to(dev) if a.wav else None)
                    if 'stage_att' in out and (o, fl) == reps[0]: ATT.append(out['stage_att'].cpu().numpy())
                    for k in ('z_cnn', 'z_roi', 'z_clin', 'z_wav'):
                        if k in out: acc[k] = acc.get(k, 0) + out[k] / len(reps)
                for k, v in acc.items(): Z.setdefault(k, []).append(v.cpu().numpy())
        Z = {k: np.concatenate(v) for k, v in Z.items()}; Z['sum'] = sum(Z.values()); return Z
    views = lambda Z, yy: {k: metrics(yy, softmax(v)) for k, v in Z.items()}
    best, best_ep, pat, state, vs = -1, 0, 0, None, None
    for ep in range(E):
        model.train()
        for _ in range(max(1, len(tr) // BS)):
            b = tr[rng.choice(len(tr), BS, p=sw)]
            im = aug(Xt[b, torch.tensor(rng.randint(0, len(OFFS), BS))].float().to(dev)) if use_cnn else None
            opt.zero_grad(); loss = model.compute_loss(model(im, Rt[b].to(dev), Ct[b].to(dev), Wt[b].to(dev) if a.wav else None), yt[b].to(dev), crit)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        Z = logits(va); s = metrics(y[va], softmax(Z['sum'])); m = 0.5 * s['acc'] + 0.5 * s['f1']
        if m > best:
            best, best_ep, pat, vs = m, ep + 1, 0, views(Z, y[va]); state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= PAT: break
    model.load_state_dict(state); Z = logits(te)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(vars(a), val=vs, best_epoch=best_ep, TEST_DO_NOT_USE_FOR_DESIGN=views(Z, y[te]), test_idx=te.tolist(),
                   test_probs=softmax(Z['sum']).tolist(), **({'test_stage_att': np.concatenate(ATT).tolist()} if a.save_att and ATT else {})), open(OUT / f'{a.tag}_c{a.cvseed}_f{a.fold}_s{a.seed}.json', 'w'))
    print(f"[dev-v3] {a.tag} c{a.cvseed}f{a.fold}s{a.seed} VAL " + ' '.join(f"{k}:{v['acc']:.3f}/{v['f1']:.3f}/{v['auc']:.3f}" for k, v in vs.items()) + f" ep={best_ep}", flush=True)

def summary():
    import glob, collections
    D = collections.defaultdict(list)
    for f in glob.glob(str(OUT / '*.json')):
        j = json.load(open(f)); D[j['tag']].append(j)
    print('%-50s %3s  sel(SE)        | VAL sum acc/f1/auc  | cnn auc | roi auc | clin auc' % ('tag', 'n'))
    sel = lambda R: [0.5 * r['val']['sum']['acc'] + 0.5 * r['val']['sum']['f1'] for r in R]
    for t in sorted(D, key=lambda t: -np.mean(sel(D[t]))):
        R = D[t]; s = sel(R); g = lambda k: ('%.3f' % np.mean([r['val'][k]['auc'] for r in R])) if k in R[0]['val'] else '  -  '
        print('%-50s %3d  %.4f(%.4f) | %.3f %.3f %.3f   | %s   | %s   | %s' % (t, len(R), np.mean(s), np.std(s, ddof=1) / np.sqrt(len(s)),
              *[np.mean([r['val']['sum'][k] for r in R]) for k in ('acc', 'f1', 'auc')], g('z_cnn'), g('z_roi'), g('z_clin')))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='worker'); p.add_argument('--streams', default='cnn+roi'); p.add_argument('--clin', default='demo')
    p.add_argument('--stages', default='123'); p.add_argument('--stage_enc', type=int, default=1); p.add_argument('--hier', type=int, default=1)
    p.add_argument('--rebalance', default='loss'); p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-5); p.add_argument('--head_lr', type=float, default=3e-3); p.add_argument('--clin_lr', type=float, default=3e-3); p.add_argument('--head_wd', type=float, default=1e-2)
    p.add_argument('--epochs', type=int, default=150); p.add_argument('--cvseed', type=int, default=99)
    p.add_argument('--wav', type=int, default=0); p.add_argument('--save_att', type=int, default=0); p.add_argument('--fold', type=int, default=0); p.add_argument('--seed', type=int, default=0); p.add_argument('--tag', default='')
    a = p.parse_args()
    if a.mode == 'summary': summary()
    else:
        a.tag = a.tag or f'v3|{a.streams}|{a.clin}|st{a.stages}|enc{a.stage_enc}|hier{a.hier}|rb-{a.rebalance}' + (f'|clr{a.clin_lr:g}' if a.clin_lr != 3e-3 else '') + ('|wav' if a.wav else '')
        if not (OUT / f'{a.tag}_c{a.cvseed}_f{a.fold}_s{a.seed}.json').exists(): worker(a)
