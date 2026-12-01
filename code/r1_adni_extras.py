"""Cache extras for either cohort: tri-planar slice stacks (with +-4 voxel jitter offsets) and the
64-d wavelet descriptor (db4, 3 levels) consumed by the multimodal baselines. Run with OASIS_CACHE=<cache directory of the cohort>."""
import numpy as np, cv2, pywt, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r1_oasis import CACHE, BASE, build_jitter
proto = 'triplanar_hc'
J = np.load(build_jitter(proto), mmap_mode='r'); X = np.asarray(J[:, 2]).astype(np.float32); print('jitter stack', J.shape)   # offset 0 = base slices
W = []
for i in range(len(X)):
    feats = []
    for c in range(3):
        co = pywt.wavedec2(X[i, c], 'db4', level=3); feats += [co[0].mean(), co[0].std()]
        for d in co[1:]:
            for b in d: feats += [np.abs(b).mean(), b.std()]
    W.append(feats[:64] + [0.0] * max(0, 64 - len(feats)))
np.save(CACHE / f'wav_{proto}.npy', np.array(W, dtype=np.float32)); print('EXTRAS_DONE', np.array(W).shape)
