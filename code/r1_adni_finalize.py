"""Final ADNI cache: drop scans failing the label-free skull-stripping QC (median in-mask intensity < 0.5 of maximum)
and write the small arrays used for training into data/adni_cache_final (network disk) and a local mirror."""
from paths import ROOT, SCRATCH
import numpy as np, pandas as pd, shutil
from pathlib import Path
L = Path(str(SCRATCH / 'adni_cache_r1')); F = Path(str(ROOT / 'data' / 'adni_cache_final')); M = Path(str(SCRATCH / 'adni_cache_final'))
s = pd.read_csv(L / 'clinical.csv'); k = s.index[s.qc_pass == 1].values; print('keep', len(k), 'of', len(s), 'excluded by group', s.group[s.qc_pass == 0].value_counts().to_dict())
z = np.load(L / 'roi_feats.npz'); J = np.load(L / 'imgj_triplanar_hc.npy', mmap_mode='r'); W = np.load(L / 'wav_triplanar_hc.npy')
assert len(J) == len(W) == len(s) == len(z['gm'])
for D in (M, F):
    D.mkdir(parents=True, exist_ok=True)
    s.to_csv(D / 'clinical_all639.csv', index=False); s.iloc[k].reset_index(drop=True).to_csv(D / 'clinical.csv', index=False)
    np.savez(D / 'roi_feats.npz', gm=z['gm'][k], csf=z['csf'][k]); np.save(D / 'wav_triplanar_hc.npy', W[k])
Jk = np.ascontiguousarray(J[k]); np.save(M / 'imgj_triplanar_hc.npy', Jk); shutil.copy(M / 'imgj_triplanar_hc.npy', F / 'imgj_triplanar_hc.npy')
for f in ('adni_mean.npy', 'adni_qc.png', 'adni_qc_redo.png', 'qc_metrics_pass1.csv'): (L / f).exists() and shutil.copy(L / f, F / f)
t = pd.read_csv(M / 'clinical.csv'); print(t.group.value_counts().to_dict(), Jk.shape, Jk.dtype, 'FINALIZE_DONE')
