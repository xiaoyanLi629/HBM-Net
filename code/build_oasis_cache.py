"""Cache OASIS-1 T88 masked volumes + FSL segmentation + clinical table for fast experiments."""
from paths import ROOT, SCRATCH
import numpy as np, pandas as pd, nibabel as nib, glob, os
from pathlib import Path
R = Path(str(ROOT / 'data' / 'OASIS'))
O = Path(str(SCRATCH / 'oasis_cache')); O.mkdir(exist_ok=True)
df = pd.read_excel([f for f in R.glob("*.xlsx") if "reliab" not in f.name][0])
df = df[df.CDR.notna()].reset_index(drop=True)
vols, segs, keep = [], [], []
for i, r in df.iterrows():
    f = glob.glob(str(R / "disc*" / r.ID / "PROCESSED/MPRAGE/T88_111/*_masked_gfc.hdr"))
    s = glob.glob(str(R / "disc*" / r.ID / "FSL_SEG/*_fseg.hdr"))
    if not f or not s: print("missing", r.ID, len(f), len(s)); continue
    v = np.squeeze(nib.load(f[0]).get_fdata()).astype(np.float32)
    g = np.squeeze(nib.load(s[0]).get_fdata()).astype(np.uint8)
    vols.append(v.astype(np.float16) if v.max() < 60000 else (v / v.max() * 4000).astype(np.float16)); segs.append(g); keep.append(i)
df = df.loc[keep].reset_index(drop=True)
V = np.stack(vols); S = np.stack(segs)
print(V.shape, V.dtype, float(V.max()), S.shape, np.unique(S))
np.save(O / "vol.npy", V); np.save(O / "seg.npy", S); df.to_csv(O / "clinical.csv", index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
m = V[:20].astype(np.float32).mean(0)
fig, ax = plt.subplots(3, 6, figsize=(18, 9))
for a, (axis, n) in enumerate(zip(range(3), m.shape)):
    for j, frac in enumerate([0.3, 0.38, 0.46, 0.54, 0.62, 0.7]):
        k = int(n * frac); ax[a, j].imshow(np.rot90(np.take(m, k, axis=axis)), cmap="gray"); ax[a, j].set_title(f"axis{axis} idx{k}"); ax[a, j].axis("off")
plt.tight_layout(); plt.savefig(O / "orient.png", dpi=70)
