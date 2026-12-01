"""parameters, GFLOPs (fvcore, one 3x224x224 forward pass) and GPU latency (batch 1, RTX 5090,
mean of 200 passes after 30 warm-up passes, torch.cuda.synchronize) for HBM-Net v3 and the 11 baselines."""
import os, sys, time, json, warnings, numpy as np, torch; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.dirname(os.path.abspath(__file__)))
from fvcore.nn import FlopCountAnalysis
from hbmnet_v3 import HBMNetV3
from run_comprehensive_experiments import MultiModalBaselineWrapper
from official_baseline_models import create_official_model
dev = torch.device('cuda'); st = np.load('../data/atlas_r1/oasis_roi.npz')['stage'][1:]; st2 = np.concatenate([st, st])
idx = [np.where(st2 == s)[0] for s in ('I-II', 'III-IV', 'V-VI')]; nr = len(st2)
class W3(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, im, r, c): return s.m(im, r, c)['logits']
class WM(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, im, w, c):
        o = s.m(im, clinical=c, wavelet=w); return o['logits'] if isinstance(o, dict) else o
class WI(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, im):
        o = s.m(im); return o['logits'] if isinstance(o, dict) else o
im = torch.randn(1, 3, 224, 224, device=dev); rows = []
def bench(name, model, inp):
    model = model.to(dev).eval(); p = sum(x.numel() for x in model.parameters()) / 1e6
    try:
        f = FlopCountAnalysis(model, inp); f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False); g = f.total() / 1e9
    except Exception as e: g = float('nan'); print(name, 'flops failed', str(e)[:80])
    with torch.no_grad():
        for _ in range(30): model(*inp)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(200): model(*inp)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t) / 200 * 1000
    rows.append(dict(model=name, params_M=round(p, 2), gflops=round(g, 2), latency_ms=round(ms, 2))); print(rows[-1], flush=True)
bench('HBM-Net v3', W3(HBMNetV3(idx, 4)), (im, torch.randn(1, nr, device=dev), torch.randn(1, 4, device=dev)))
bench('HBM-Net v3 (ROI branch + clinical head only)', W3(HBMNetV3(idx, 4, use_cnn=False)), (None, torch.randn(1, nr, device=dev), torch.randn(1, 4, device=dev))) if False else None
m = HBMNetV3(idx, 4, use_cnn=False); print('branch+clinical params', sum(x.numel() for x in m.parameters()))
for n in ('clip_fusion', 'blip_fusion', 'flamingo_style'): bench(n, WM(MultiModalBaselineWrapper(n, num_classes=3, clinical_dim=8)), (im, torch.randn(1, 64, device=dev), torch.randn(1, 8, device=dev)))
for n in ('efficientnetv2_s', 'maxvit_tiny', 'convnext_tiny', 'transunet', 'deit3_base', 'vit_base', 'swin_base', 'medvit'): bench(n, WI(create_official_model(n, num_classes=3)), (im,))
json.dump(rows, open('../results/r1_complexity.json', 'w'), indent=1); print('COMPLEXITY_DONE')
