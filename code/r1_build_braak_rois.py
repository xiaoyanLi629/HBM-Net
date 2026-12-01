"""Bring the Harvard-Oxford atlas (MNI152) into the OASIS T88_111 grid and define Braak-stage ROI groups.
MNI152 brain template -> (affine + SyN, ANTs) -> OASIS cohort-mean masked brain; atlas labels follow with nearest-neighbour
interpolation. Output: data/atlas_r1/oasis_roi.npz (roi label volume, names, stage of each ROI) + QC figure."""
from paths import ROOT, SCRATCH
import numpy as np, ants, json, glob, nibabel as nib
from pathlib import Path
from nilearn import datasets
D = Path(str(ROOT / 'data')); A = D / 'atlas_r1'
ho = glob.glob(str(A / '**/HarvardOxford-cort-maxprob-thr25-1mm.nii.gz'), recursive=True)[0]
hs = ho.replace('cort', 'sub')
import xml.etree.ElementTree as ET
names = lambda x: [l.text for l in ET.parse(glob.glob(str(A / f'**/HarvardOxford-{x}.xml'), recursive=True)[0]).getroot().iter('label')]
cn, sn = names('Cortical'), names('Subcortical')
V = np.load(D / 'oasis_cache_r1/vol.npy', mmap_mode='r'); m = np.zeros(V.shape[1:], np.float32)
for i in range(len(V)):
    v = np.asarray(V[i]).astype(np.float32); m += v / (v.max() + 1e-8)
m /= len(V); np.save(A / 'oasis_mean.npy', m)
H = str(A / "ho" / "tpl-MNI152NLin6Asym_res-01_")  # FSL MNI152 (same grid as the Harvard-Oxford atlas)
md = (nib.load(H + "T1w.nii.gz").get_fdata() * (nib.load(H + "desc-brain_mask.nii.gz").get_fdata() > 0)).astype(np.float32)
assert nib.load(ho).shape == md.shape, (nib.load(ho).shape, md.shape)
fixed = ants.from_numpy(m); moving = ants.from_numpy(md / md.max())
reg = ants.registration(fixed, moving, type_of_transform='SyN')
warp = lambda arr: ants.apply_transforms(fixed, ants.from_numpy(arr.astype(np.float32)), reg['fwdtransforms'], interpolator='genericLabel').numpy().astype(np.int16)
C = warp(np.asarray(nib.load(ho).dataobj)); S = warp(np.asarray(nib.load(hs).dataobj))
cc = float(np.corrcoef(reg['warpedmovout'].numpy().ravel(), m.ravel())[0, 1]); print('template-to-OASIS correlation after SyN: %.3f' % cc)
# ROI list: cortical labels 1..48 (bilateral, split into L/R by the mid-sagittal plane) + selected subcortical structures
sub_keep = {'Hippocampus': 'I-II', 'Amygdala': 'III-IV', 'Thalamus': 'III-IV', 'Lateral Ventricle': 'CSF', 'Caudate': 'other', 'Putamen': 'other', 'Pallidum': 'other'}
s12 = ['Parahippocampal Gyrus, anterior division']
s34 = ['Parahippocampal Gyrus, posterior division', 'Temporal Fusiform Cortex, anterior division', 'Temporal Fusiform Cortex, posterior division',
       'Temporal Occipital Fusiform Cortex', 'Lingual Gyrus', 'Inferior Temporal Gyrus, anterior division', 'Inferior Temporal Gyrus, posterior division',
       'Inferior Temporal Gyrus, temporooccipital part', 'Middle Temporal Gyrus, anterior division', 'Middle Temporal Gyrus, posterior division',
       'Middle Temporal Gyrus, temporooccipital part', 'Temporal Pole', 'Insular Cortex', 'Cingulate Gyrus, anterior division', 'Cingulate Gyrus, posterior division']
roi = np.zeros(m.shape, np.int16); rn, rs = ['background'], ['none']; mid = m.shape[0] // 2; side = np.zeros(m.shape, bool); side[mid:] = True
for i, n in enumerate(cn):
    assert n in cn
    st = 'I-II' if n in s12 else 'III-IV' if n in s34 else 'V-VI'
    for sd, nm in ((False, 'a'), (True, 'b')):
        msk = (C == i + 1) & (side == sd)
        if msk.sum() > 50: roi[msk] = len(rn); rn.append(f'{n} [{nm}]'); rs.append(st)
for i, n in enumerate(sn):
    for k, st in sub_keep.items():
        if k in n and 'Cerebral' not in n:
            msk = (S == i + 1)
            if msk.sum() > 50: roi[msk] = len(rn); rn.append(n); rs.append(st)
missing = [n for n in s12 + s34 if n not in cn]; assert not missing, missing
np.savez_compressed(A / 'oasis_roi.npz', roi=roi, names=np.array(rn), stage=np.array(rs))
import collections; print(len(rn) - 1, 'ROIs;', collections.Counter(rs)); print({s: int(np.isin(roi, [i for i, x in enumerate(rs) if x == s]).sum()) for s in ('I-II', 'III-IV', 'V-VI')})
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
stv = np.zeros(m.shape, np.int8)
for i, s in enumerate(rs): stv[roi == i] = {'I-II': 1, 'III-IV': 2, 'V-VI': 3}.get(s, 0)
fig, ax = plt.subplots(2, 5, figsize=(20, 8))
for j, (axis, k) in enumerate([(1, 96), (1, 104), (1, 112), (2, 62), (0, 58)]):
    a = np.rot90(np.take(m, k, axis)); b = np.rot90(np.take(stv, k, axis))
    ax[0, j].imshow(a, cmap='gray'); ax[0, j].set_title(f'axis{axis} idx{k}'); ax[1, j].imshow(a, cmap='gray'); ax[1, j].imshow(np.ma.masked_equal(b, 0), cmap='jet', alpha=.45, vmin=1, vmax=3)
    ax[0, j].axis('off'); ax[1, j].axis('off')
plt.tight_layout(); plt.savefig(A / 'roi_qc.png', dpi=60)
