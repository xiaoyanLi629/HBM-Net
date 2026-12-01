# Supplementary Table S2 (atlas regions per Braak-inspired group) and the complexity table, written as LaTeX.
from paths import ROOT, SCRATCH
import numpy as np, json, re, collections
from pathlib import Path
R = Path(str(ROOT)); O = R / 'results' / 'r1_tables'; O.mkdir(exist_ok=True)
z = np.load(R / 'data/atlas_r1/oasis_roi.npz', allow_pickle=True)
g = collections.OrderedDict((k, []) for k in ['I-II', 'III-IV', 'V-VI', 'other', 'CSF'])
for n, s in zip(z['names'][1:], z['stage'][1:]):
    b = re.sub(r' \[[ab]\]$|^(Left|Right) ', '', str(n)); b = b.replace(' (formerly Supplementary Motor Cortex)', '').replace(' (includes H1 and H2)', '')
    g[str(s)].append(b)
lab = {'I-II': 'Stage I--II', 'III-IV': 'Stage III--IV', 'V-VI': 'Stage V--VI', 'other': 'Not assigned', 'CSF': 'CSF reference (unused)'}
rows = []
for k, v in g.items():
    u = list(collections.OrderedDict.fromkeys(v)); rows.append(f"{lab[k]} & {len(v)} & {'; '.join(u)} \\\\")
    print(k, len(v), len(u))
(O / 'supp_roi_table.tex').write_text("\\begin{tabular}{p{2.6cm}cp{11cm}}\n\\toprule\nGroup & ROIs & Harvard--Oxford structures (each counted per hemisphere) \\\\\n\\midrule\n" + "\n\\midrule\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
nm = {'HBM-Net v3': 'HBM-Net (ours)', 'clip_fusion': 'CLIP-style fusion', 'blip_fusion': 'BLIP-style fusion', 'flamingo_style': 'Flamingo-style fusion', 'efficientnetv2_s': 'EfficientNetV2-S',
      'maxvit_tiny': 'MaxViT-T', 'convnext_tiny': 'ConvNeXt-T', 'transunet': 'TransUNet', 'deit3_base': 'DeiT-III-B', 'vit_base': 'ViT-B/16', 'swin_base': 'Swin-B', 'medvit': 'MedViT'}
C = json.load(open(R / 'results/r1_complexity.json'))
(O / 'complexity.tex').write_text("\\begin{tabular}{lccc}\n\\toprule\nModel & Parameters (M) & FLOPs (G) & Latency (ms) \\\\\n\\midrule\n" + "\n".join(
    f"{nm[c['model']]} & {c['params_M']:.1f} & {c['gflops']:.2f} & {c['latency_ms']:.1f} \\\\" for c in C) + "\n\\bottomrule\n\\end{tabular}\n")
print((O / 'supp_roi_table.tex').read_text()[:600])
