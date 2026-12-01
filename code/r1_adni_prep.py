"""ADNI1 (Complete 1Yr 1.5T) preprocessing: ONE screening scan per subject -> same space/format as the OASIS cache.
Per subject: (1) 12-dof affine registration of the N3-corrected MPRAGE to the MNI152NLin6Asym head template (analogous to the
OASIS T88 atlas registration); (2) brain mask = template brain mask carried back through a 2 mm SyN registration; (3) fixed,
cohort-level affine MNI -> OASIS T88 grid (176x208x176, 1 mm) so that slice positions and the Braak ROI atlas are shared with
OASIS; (4) 3-class tissue segmentation (ANTs Atropos, k-means init; 1=CSF, 2=GM, 3=WM, the FSL FAST convention used by OASIS).
Usage: r1_adni_prep.py template | one <row> | all <workers> | assemble"""
from paths import ROOT, SCRATCH
import os, sys, numpy as np, pandas as pd
os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', '4')
from pathlib import Path
D = Path(str(ROOT / 'data')); A = D / 'atlas_r1'; RAW = D / 'adni_r1_raw/sc_subset'
O = D / 'adni_cache_r1'; (O / 'subj').mkdir(parents=True, exist_ok=True)
H = str(A / 'ho' / 'tpl-MNI152NLin6Asym_res-01_')
def tpl():
    import ants, nibabel as nib
    t = ants.image_read(H + 'T1w.nii.gz'); m = ants.image_read(H + 'desc-brain_mask.nii.gz')
    assert np.allclose(t.numpy(), nib.load(H + 'T1w.nii.gz').get_fdata(), atol=1e-3)
    return t, m
def template():
    import ants, shutil
    t, m = tpl(); md = (t.numpy() * (m.numpy() > 0)).astype(np.float32); om = np.load(A / 'oasis_mean.npy')
    reg = ants.registration(ants.from_numpy(om), ants.from_numpy(md / md.max()), type_of_transform='Affine')
    shutil.copy(reg['fwdtransforms'][0], A / 'mni2oasis_affine.mat')
    print('MNI->OASIS affine, correlation %.3f' % np.corrcoef(reg['warpedmovout'].numpy().ravel(), om.ravel())[0, 1])
def one(i):
    import ants
    r = pd.read_csv(RAW / 'adni_sc_selected.csv').iloc[i]; out = O / 'subj' / f'{r.subject}.npz'
    if out.exists(): return
    t, m = tpl(); om = ants.from_numpy(np.load(A / 'oasis_mean.npy'))
    x = ants.image_read(str(RAW / f'{r.subject}_I{r.image}.nii.gz'))
    aff = ants.registration(t, x, type_of_transform='Affine')['warpedmovout']                      # subject in MNI affine space, 1 mm
    t2, a2 = ants.resample_image(t, (2, 2, 2)), ants.resample_image(aff, (2, 2, 2))
    syn = ants.registration(t2, a2, type_of_transform='SyN')
    mk = ants.apply_transforms(aff, m, syn['invtransforms'], interpolator='genericLabel', whichtoinvert=[True, False])
    cc = float(np.corrcoef(syn['warpedmovout'].numpy().ravel(), t2.numpy().ravel())[0, 1])
    b = (aff.numpy() * (mk.numpy() > 0)).astype(np.float32); b = np.clip(b, 0, np.percentile(b[b > 0], 99.9))
    tf = [str(A / 'mni2oasis_affine.mat')]
    v = ants.apply_transforms(om, ants.from_numpy(b), tf, interpolator='linear')
    k = ants.apply_transforms(om, ants.from_numpy((mk.numpy() > 0).astype(np.float32)), tf, interpolator='nearestNeighbor')
    v = v * k; seg = ants.atropos(a=v, x=k, i='Kmeans[3]', m='[0.1,1x1x1]', c='[5,0]')['segmentation'].numpy().astype(np.uint8)
    vn = v.numpy(); mu = [vn[seg == j].mean() for j in (1, 2, 3)]; assert mu[0] < mu[1] < mu[2], mu
    np.savez_compressed(out, vol=(vn / vn.max() * 4000).astype(np.float16), seg=seg, cc=cc, brain_ml=float((k.numpy() > 0).sum()) / 1000)
    print(i, r.subject, 'cc=%.3f' % cc, flush=True)
def redo(i):
    """Robust re-run for scans flagged by the label-free QC rule: N4 bias correction, neck removed by keeping the top 190 mm of the
    field of view, multi-start affine initialisation, then the same steps as one(). Written to subj_redo/; assemble() keeps whichever
    version has the higher correlation with the template after 2 mm SyN."""
    import ants
    r = pd.read_csv(RAW / 'adni_sc_selected.csv').iloc[i]; (O / 'subj_redo').mkdir(exist_ok=True); out = O / 'subj_redo' / f'{r.subject}.npz'
    if out.exists(): return
    t, m = tpl(); om = ants.from_numpy(np.load(A / 'oasis_mean.npy'))
    x = ants.image_read(str(RAW / f'{r.subject}_I{r.image}.nii.gz')); x = ants.reorient_image2(x, 'RAS'); x = ants.n4_bias_field_correction(x)
    nz = int(round(190 / x.spacing[2]))
    if x.shape[2] > nz: x = ants.crop_indices(x, (0, 0, x.shape[2] - nz), x.shape)
    t4, x4 = ants.resample_image(t, (4, 4, 4)), ants.resample_image(x, (4, 4, 4))
    init = ants.affine_initializer(t4, x4, search_factor=20, radian_fraction=0.2, use_principal_axis=False, local_search_iterations=10)
    aff = ants.registration(t, x, type_of_transform='Affine', initial_transform=init)['warpedmovout']
    t2, a2 = ants.resample_image(t, (2, 2, 2)), ants.resample_image(aff, (2, 2, 2))
    syn = ants.registration(t2, a2, type_of_transform='SyN')
    mk = ants.apply_transforms(aff, m, syn['invtransforms'], interpolator='genericLabel', whichtoinvert=[True, False])
    cc = float(np.corrcoef(syn['warpedmovout'].numpy().ravel(), t2.numpy().ravel())[0, 1])
    b = (aff.numpy() * (mk.numpy() > 0)).astype(np.float32); b = np.clip(b, 0, np.percentile(b[b > 0], 99.9))
    tf = [str(A / 'mni2oasis_affine.mat')]
    v = ants.apply_transforms(om, ants.from_numpy(b), tf, interpolator='linear')
    k = ants.apply_transforms(om, ants.from_numpy((mk.numpy() > 0).astype(np.float32)), tf, interpolator='nearestNeighbor')
    v = v * k; seg = ants.atropos(a=v, x=k, i='Kmeans[3]', m='[0.1,1x1x1]', c='[5,0]')['segmentation'].numpy().astype(np.uint8)
    vn = v.numpy(); mu = [vn[seg == j].mean() for j in (1, 2, 3)]; assert mu[0] < mu[1] < mu[2], mu
    np.savez_compressed(out, vol=(vn / vn.max() * 4000).astype(np.float16), seg=seg, cc=cc, brain_ml=float((k.numpy() > 0).sum()) / 1000)
    print('redo', i, r.subject, 'cc=%.3f' % cc, flush=True)
def redo2(i):
    """Second robust path: as redo(), then a brain-only refinement. The rough mask from the whole-head SyN is dilated by 4 mm, the
    head outside it is zeroed, and the skull-stripped template is registered (SyN, 2 mm) to that image to obtain the final mask."""
    import ants
    r = pd.read_csv(RAW / 'adni_sc_selected.csv').iloc[i]; (O / 'subj_redo2').mkdir(exist_ok=True); out = O / 'subj_redo2' / f'{r.subject}.npz'
    if out.exists(): return
    t, m = tpl(); om = ants.from_numpy(np.load(A / 'oasis_mean.npy'))
    x = ants.image_read(str(RAW / f'{r.subject}_I{r.image}.nii.gz')); x = ants.reorient_image2(x, 'RAS'); x = ants.n4_bias_field_correction(x)
    nz = int(round(190 / x.spacing[2]))
    if x.shape[2] > nz: x = ants.crop_indices(x, (0, 0, x.shape[2] - nz), x.shape)
    t4, x4 = ants.resample_image(t, (4, 4, 4)), ants.resample_image(x, (4, 4, 4))
    init = ants.affine_initializer(t4, x4, search_factor=20, radian_fraction=0.2, use_principal_axis=False, local_search_iterations=10)
    aff = ants.registration(t, x, type_of_transform='Affine', initial_transform=init)['warpedmovout']
    t2, a2 = ants.resample_image(t, (2, 2, 2)), ants.resample_image(aff, (2, 2, 2))
    syn = ants.registration(t2, a2, type_of_transform='SyN')
    mk0 = ants.apply_transforms(aff, m, syn['invtransforms'], interpolator='genericLabel', whichtoinvert=[True, False])
    tb = t * m; rough = aff * ants.iMath(ants.threshold_image(mk0, 0.5, 1e9), 'MD', 4)
    tb2, r2 = ants.resample_image(tb, (2, 2, 2)), ants.resample_image(rough, (2, 2, 2))
    syn2 = ants.registration(tb2, r2, type_of_transform='SyN')
    mk = ants.apply_transforms(aff, m, syn2['invtransforms'], interpolator='genericLabel', whichtoinvert=[True, False])
    cc = float(np.corrcoef(syn2['warpedmovout'].numpy().ravel(), tb2.numpy().ravel())[0, 1])
    b = (aff.numpy() * (mk.numpy() > 0)).astype(np.float32); b = np.clip(b, 0, np.percentile(b[b > 0], 99.9))
    tf = [str(A / 'mni2oasis_affine.mat')]
    v = ants.apply_transforms(om, ants.from_numpy(b), tf, interpolator='linear')
    k = ants.apply_transforms(om, ants.from_numpy((mk.numpy() > 0).astype(np.float32)), tf, interpolator='nearestNeighbor')
    v = v * k; seg = ants.atropos(a=v, x=k, i='Kmeans[3]', m='[0.1,1x1x1]', c='[5,0]')['segmentation'].numpy().astype(np.uint8)
    vn = v.numpy(); mu = [vn[seg == j].mean() for j in (1, 2, 3)]; assert mu[0] < mu[1] < mu[2], mu
    np.savez_compressed(out, vol=(vn / vn.max() * 4000).astype(np.float16), seg=seg, cc=cc, brain_ml=float((k.numpy() > 0).sum()) / 1000)
    print('redo2', i, r.subject, 'cc=%.3f' % cc, flush=True)
def qc(vol, om):
    """Label-free QC of one final-grid volume: correlation with the OASIS mean image and median in-mask intensity (fraction of maximum)."""
    v = np.asarray(vol[::2, ::2, ::2]).astype(np.float32); return float(np.corrcoef(v.ravel(), om[::2, ::2, ::2].ravel())[0, 1]), float(np.median(v[v > 0]) / v.max())
def assemble():
    s = pd.read_csv(RAW / 'adni_sc_selected.csv'); ok = [(O / 'subj' / f'{x}.npz').exists() for x in s.subject]; print('done', sum(ok), 'of', len(s)); s = s[ok].reset_index(drop=True)
    z = np.load(A / 'oasis_roi.npz'); roi = z['roi']; idx = [np.where(roi.ravel() == i)[0] for i in range(1, len(z['names']))]
    global O; SUBJ = O / 'subj'; O = Path(os.environ.get('ADNI_LOCAL', str(O))); O.mkdir(parents=True, exist_ok=True)   # memmap writes on the network file system stall, so assemble on local disk
    V = np.lib.format.open_memmap(O / 'vol.npy', 'w+', np.float16, (len(s),) + roi.shape); S = np.lib.format.open_memmap(O / 'seg.npy', 'w+', np.uint8, (len(s),) + roi.shape)
    G, C, cc, bm, redone, ccf, med, vers = [], [], [], [], [], [], [], []; OM = np.load(A / 'oasis_mean.npy')
    for i, x in enumerate(s.subject):
        d = np.load(SUBJ / f'{x}.npz'); d = {k: d[k] for k in d.files}; ver = 0
        for vv, nm in ((1, 'subj_redo'), (2, 'subj_redo2')):   # for re-run scans keep the version whose final volume correlates best with the OASIS mean
            rp = SUBJ.parent / nm / f'{x}.npz'
            if rp.exists():
                e = np.load(rp); e = {k: e[k] for k in e.files}
                if qc(e['vol'], OM)[0] > qc(d['vol'], OM)[0]: d, ver = e, vv
        if ver: redone.append(x)
        q = qc(d['vol'], OM); ccf.append(q[0]); med.append(q[1]); vers.append(ver); V[i] = d['vol']; S[i] = d['seg']; g = d['seg'].ravel(); cc.append(float(d['cc'])); bm.append(float(d['brain_ml']))
        G.append([(g[ix] == 2).mean() for ix in idx]); C.append([(g[ix] == 1).mean() for ix in idx])
    V.flush(); S.flush(); np.savez(O / 'roi_feats.npz', gm=np.array(G), csf=np.array(C))
    s['label'] = s.group.map({'CN': 0, 'MCI': 1, 'AD': 2}); s['Age'] = s.age; s['M/F'] = s.sex; s['APOE4'] = s.apoe4; s['reg_cc'] = cc; s['brain_ml'] = bm; s['redone'] = vers; s['cc_final'] = ccf; s['med_int'] = med; s['qc_pass'] = (s.med_int >= 0.5).astype(int); print('QC fail (median in-mask intensity < 0.5):', int((1 - s.qc_pass).sum()), s.subject[s.qc_pass == 0].tolist()); print('re-run version used for', len(redone), redone)
    s[['subject', 'cc_final', 'brain_ml']].assign(med=s.med_int).to_csv(O / 'qc_metrics.csv', index=False)
    s.to_csv(O / 'clinical.csv', index=False); print(s.label.value_counts().to_dict(), 'reg cc: min %.3f median %.3f' % (min(cc), np.median(cc)), 'worst:', s.sort_values('reg_cc').subject.head(8).tolist())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    om = np.load(A / 'oasis_mean.npy'); am = np.zeros(roi.shape, np.float32)
    for i in range(len(s)): am += np.asarray(V[i]).astype(np.float32) / 4000
    am /= len(s); np.save(O / 'adni_mean.npy', am); print('ADNI-mean vs OASIS-mean correlation %.3f' % np.corrcoef(am.ravel(), om.ravel())[0, 1])
    w = s.sort_values('reg_cc').index[:3].tolist(); fig, ax = plt.subplots(5, 6, figsize=(24, 20)); sl = [(1, 104), (2, 62), (0, 58), (1, 96), (2, 88), (0, 88)]
    for rr, (nm, vv) in enumerate([('OASIS mean', om), ('ADNI mean', am)] + [(f'worst {s.subject[j]} cc={s.reg_cc[j]:.2f}', np.asarray(V[j]).astype(np.float32)) for j in w]):
        for j, (ax_, kk) in enumerate(sl):
            ax[rr, j].imshow(np.rot90(np.take(vv, kk, ax_)), cmap='gray'); ax[rr, j].contour(np.rot90(np.take(roi > 0, kk, ax_)), [0.5], colors='r', linewidths=.4); ax[rr, j].set_title(nm, fontsize=8); ax[rr, j].axis('off')
    plt.tight_layout(); plt.savefig(O / 'adni_qc.png', dpi=55); print('ASSEMBLE_DONE')
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'template': template()
    elif c == 'one': one(int(sys.argv[2]))
    elif c == 'assemble': assemble()
    elif c == 'redo': redo(int(sys.argv[2]))
    elif c == 'redo2': redo2(int(sys.argv[2]))
    elif c == 'redo2_flagged':   # label-free rule: median in-mask intensity < 0.5 of maximum (bright non-brain tissue left inside the mask)
        import subprocess; from concurrent.futures import ThreadPoolExecutor
        q = pd.read_csv(os.environ['ADNI_LOCAL'] + '/qc_metrics.csv'); fl = q.index[q.med < 0.5].tolist(); print('flagged', len(fl), q.subject[fl].tolist(), flush=True)
        def run(i): subprocess.run([sys.executable, __file__, 'redo2', str(i)])
        with ThreadPoolExecutor(14) as ex: list(ex.map(run, fl))
        print('REDO2_DONE')
    elif c == 'redo_flagged':   # label-free rule: final-grid correlation with the OASIS mean < 0.84 or brain-mask volume > 1600 ml
        import subprocess; from concurrent.futures import ThreadPoolExecutor
        q = pd.read_csv(os.environ['ADNI_LOCAL'] + '/qc_metrics.csv'); fl = q.index[(q.cc_final < 0.84) | (q.brain_ml > 1600)].tolist(); print('flagged', len(fl), q.subject[fl].tolist(), flush=True)
        def run(i): subprocess.run([sys.executable, __file__, 'redo', str(i)])
        with ThreadPoolExecutor(17) as ex: list(ex.map(run, fl))
        print('REDO_DONE')
    elif c == 'all':
        import subprocess; from concurrent.futures import ThreadPoolExecutor
        n = len(pd.read_csv(RAW / 'adni_sc_selected.csv'))
        def run(i): subprocess.run([sys.executable, __file__, 'one', str(i)], stderr=subprocess.DEVNULL)
        with ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(run, range(n)))
        print('PREP_ALL_DONE')
