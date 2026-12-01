"""Figure 1: architecture of HBM-Net, drawn
(layer panels, colour-coded operation blocks, tensor shapes, MRI thumbnails). The content follows Section 3 of the R2
manuscript: tri-planar EfficientNetV2-S main path (Eq. 1), MS-BAFP on atlas-defined Braak-stage ROI features (Eqs. 3-4),
HCRN chain-rule head (Eq. 5), linear clinical expert (Eq. 6), additive fusion ACMF (Eq. 2) and the training objective (Eq. 7).
Thumbnails come from fig_assets.npz written by r2_figs_classic.py (OASIS-1 mean brain with the stage groups, one subject's slices).
Usage: python make_fig_architecture.py <fig_assets.npz> <output stem>"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import ListedColormap

A = np.load(sys.argv[1]); OUT = sys.argv[2]; SURF = sys.argv[3]          # SURF: medial surface view written by make_fig_braak_regions.py
from PIL import Image
plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'image.composite_image': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.bfit': 'Arial:italic:bold'})
W, H = 140.0, 78.0
fig = plt.figure(figsize=(W / 10, H / 10)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')

# ---- palette
GREY, GREY_E = '#EFEFEF', '#9A9A9A'
C = dict(drop='#F4A9A0', fc='#F8C9A0', relu='#A9D4F2', gelu='#A9D4F2', lin='#D9C4EC', ln='#F6B98B', soft='#F6B98B', stem='#F6B98B', fmb='#A9D4F2', mb='#F4A9A0', head='#FFE08A',
         gap='#FFD966', teal='#8EC6CC', blue='#A9D4F2', green='#B6CC52', yellow='#FFD966', score='#D9C4EC')
BRAAK = ['#C0392B', '#F39C12', '#2980B9']; BRAAK_L = ['#F2C7C1', '#FBE0B5', '#C3DDF0']
E_CNN, E_ROI, E_CLIN = '#5B9BD5', '#ED7D31', '#FFC000'

def panel(x, y, w, h, fc=GREY, ec=GREY_E, lw=1.0, r=1.2, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def text(x, y, s, fs=9.5, w='normal', c='black', ha='center', va='center', rot=0, z=10, style='normal', ls=1.15):
    return ax.text(x, y, s, fontsize=fs, fontweight=w, color=c, ha=ha, va=va, rotation=rot, zorder=z, style=style, linespacing=ls)
def block(x, y, w, h, s, fc, fs=9.5, rot=0, ec='black', lw=0.8, z=5, w_='normal'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z)); text(x + w / 2, y + h / 2, s, fs=fs, rot=rot, z=z + 1, w=w_)
def cells(x, y, nx, ny, cw=0.9, ch=0.9, fc='#A9D4F2', ec='black', lw=0.55, z=6):
    fcs = fc if isinstance(fc, (list, tuple)) else [fc] * (nx * ny)
    for j in range(ny):
        for i in range(nx): ax.add_patch(Rectangle((x + i * cw, y + j * ch), cw, ch, fc=fcs[(j * nx + i) % len(fcs)], ec=ec, lw=lw, zorder=z))
def line(pts, c='black', lw=1.1, arrow=True, z=4, ls='-'):
    pts = list(pts); xs = [q[0] for q in pts]; ys_ = [q[1] for q in pts]
    if not arrow: ax.plot(xs, ys_, color=c, lw=lw, zorder=z, ls=ls, solid_capstyle='butt', solid_joinstyle='miter'); return
    if len(pts) > 2: ax.plot(xs[:-1], ys_[:-1], color=c, lw=lw, zorder=z, ls=ls, solid_capstyle='butt', solid_joinstyle='miter')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=8.5, lw=lw, color=c, zorder=z, shrinkA=0, shrinkB=0))
def op(x, y, sym, r=0.95, z=8):
    ax.add_patch(Circle((x, y), r, fc='white', ec='black', lw=0.9, zorder=z))
    d = r * 0.62
    if sym == 'x': ax.plot([x - d, x + d], [y - d, y + d], color='black', lw=0.9, zorder=z + 1); ax.plot([x - d, x + d], [y + d, y - d], color='black', lw=0.9, zorder=z + 1)
    else: ax.plot([x - r * 0.72, x + r * 0.72], [y, y], color='black', lw=0.9, zorder=z + 1); ax.plot([x, x], [y - r * 0.72, y + r * 0.72], color='black', lw=0.9, zorder=z + 1)
def thumb(img, x, y, w, h, ec='black', lw=0.7, z=6, vmax=None):
    g = np.clip(np.asarray(img, float) / (vmax or float(np.percentile(img, 99.7))), 0, 1); rgb8 = (np.repeat(g[:, :, None], 3, axis=2) * 255).astype(np.uint8)
    ax.imshow(rgb8, extent=(x, x + w, y, y + h), zorder=z, aspect='auto', interpolation='lanczos'); ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=ec, lw=lw, zorder=z + 0.2))
def icon(path, x, y, w, bg):
    """surface rendering on the panel colour (white background replaced), kept as an RGB image"""
    im = np.asarray(Image.open(path).convert('RGB')).copy(); from scipy import ndimage
    white = (im > 247).all(2); lab, n = ndimage.label(white); border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1]); border.discard(0)
    im[np.isin(lab, list(border))] = [int(bg[i:i + 2], 16) for i in (1, 3, 5)]; h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=(x, x + w, y, y + h), zorder=6, aspect='auto', interpolation='lanczos'); return h
ex = A['example_triplanar']; crop = lambda im, c=20: im[c:-c, c:-c]

# =================================================================== Input Layer
panel(0.8, 0.8, 27.6, 76.4); text(14.6, 75.2, 'Input Layer', fs=15, w='bold')
# --- structural MRI
panel(2.0, 44.6, 25.2, 28.6, fc='#E1ECF7', ec='#9DB7D5', r=0.9); text(14.6, 71.8, 'Structural MRI (sMRI)', fs=11)
for k, dx in enumerate((1.3, 0.65, 0.0)): thumb(crop(ex[2]), 10.9 + dx, 62.9 + dx * 0.9, 6.6, 6.6, z=6 + k)
text(19.3, 67.6, 'T1-weighted\nvolume', fs=8.2, ha='left'); text(19.3, 64.6, '176×208×176\n1 mm grid', fs=7.4, ha='left', c='#444444')
line([(14.2, 62.9), (14.2, 61.4)])
block(4.6, 58.3, 20.0, 3.1, 'Registration to common atlas grid', C['teal'], fs=9.0)
for xx in (6.6, 14.6, 22.6): line([(xx, 58.3), (xx, 57.1)])
for k, (xx, nm) in enumerate(((3.3, 'coronal\n$y$ = 104'), (11.3, 'axial\n$z$ = 62'), (19.3, 'sagittal\n$x$ = 58'))):
    thumb(crop(ex[k]), xx, 50.5, 6.6, 6.6); text(xx + 3.3, 49.15, nm, fs=7.4, c='#333333', ls=1.0)
for xx in (6.6, 14.6, 22.6): line([(xx, 48.0), (xx, 47.6)], arrow=False)
line([(6.6, 47.6), (22.6, 47.6)], arrow=False); line([(14.6, 47.6), (14.6, 47.15)])
block(4.6, 45.1, 20.0, 2.05, 'Resize 224×224, stack as 3 channels', C['blue'], fs=8.3)
# --- atlas-based regional features
panel(2.0, 21.6, 25.2, 22.2, fc='#E2EFDA', ec='#A9C99A', r=0.9); text(14.6, 42.4, 'Atlas-based Regional Features', fs=11)
icon(SURF, 2.55, 32.7, 11.0, '#E2EFDA'); text(8.05, 31.75, 'stage groups (Fig. 9a)', fs=6.6, c='#444444', style='italic')
block(14.0, 37.1, 12.2, 3.9, 'Tissue segmentation\n(GM / WM / CSF)', '#C9E2B8', fs=8.3)
block(14.0, 31.9, 12.2, 3.9, 'Harvard–Oxford atlas\n102 regions (ROIs)', '#C9E2B8', fs=8.3)
for k, lab in enumerate(('I–II', 'III–IV', 'V–VI')):
    ax.add_patch(Rectangle((2.75 + k * 3.75, 29.55), 0.85, 0.85, fc=BRAAK[k], ec='none', alpha=0.8, zorder=6)); text(3.8 + k * 3.75, 29.97, lab, fs=6.8, ha='left')
line([(20.1, 31.9), (20.1, 28.75)]); line([(20.1, 37.1), (20.1, 35.8)])
block(3.6, 25.75, 22.0, 3.0, 'GM and CSF fraction of every ROI', C['green'], fs=8.8)
text(14.6, 23.65, r'grouped by Braak stage:  $\mathbfit{x}_{\mathrm{I–II}}$,  $\mathbfit{x}_{\mathrm{III–IV}}$,  $\mathbfit{x}_{\mathrm{V–VI}}$', fs=8.0, c='#222222')
# --- clinical indicators
panel(2.0, 2.0, 25.2, 18.8, fc='#FFF2CC', ec='#E0C36A', r=0.9); text(14.6, 19.4, 'Clinical Indicators (non-cognitive)', fs=10.6)
cells(4.6, 13.9, 4, 1, 1.1, 1.1, fc='#FFE08A'); text(6.8, 16.7, 'OASIS-1', fs=8.6, w='bold'); text(6.8, 12.4, 'age, sex,\neducation, SES', fs=7.6); text(6.8, 10.35, '[$B$,4]', fs=7.2, c='#444444')
cells(19.75, 13.9, 3, 1, 1.1, 1.1, fc='#FFE08A'); text(21.4, 16.7, 'ADNI-1', fs=8.6, w='bold'); text(21.4, 12.4, 'age, sex,\nAPOE ε4 count', fs=7.6); text(21.4, 10.35, '[$B$,3]', fs=7.2, c='#444444')
text(14.1, 14.45, 'or', fs=8, style='italic', c='#555555')
line([(6.8, 9.75), (6.8, 8.9), (21.4, 8.9), (21.4, 9.75)], arrow=False); line([(14.1, 8.9), (14.1, 7.75)])
block(3.6, 4.75, 22.0, 3.0, 'Standardize (training-fold statistics)', C['yellow'], fs=8.6)
text(14.6, 3.3, 'primary setting: no MMSE; CDR is never an input', fs=7.2, style='italic', c='#7B5B00')

# =================================================================== EfficientNetV2-S backbone (main path)
panel(29.8, 28.8, 16.9, 48.4); text(38.25, 74.5, 'EfficientNetV2-S\nBackbone', fs=13.5, w='bold', ls=1.05)
for k, c in enumerate(('#DDE9F5', '#C9DCEF', '#B5CFE9')): ax.add_patch(Rectangle((34.0 + k * 0.7, 65.6 + k * 0.7), 6.0, 4.6, fc=c, ec='black', lw=0.6, zorder=5 + k))
thumb(crop(ex[0]), 35.4, 67.0, 6.0, 4.6, z=8); text(38.3, 64.5, '[$B$,3,224,224]', fs=7.6, c='#333333')
panel(31.1, 46.3, 14.3, 16.9, fc='none', ec='#555555', lw=0.8, r=0.6, ls='--', z=3)
for k, (s, col) in enumerate((('Stem Conv 3×3', C['stem']), ('Fused-MBConv  ×3', C['fmb']), ('MBConv  ×3', C['mb']), ('Head Conv 1×1', C['head']))):
    block(32.2, 59.2 - k * 3.9, 12.1, 3.0, s, col, fs=9.2)
    if k: line([(38.25, 59.2 - (k - 1) * 3.9), (38.25, 59.2 - k * 3.9 + 3.0)])
line([(38.25, 63.9), (38.25, 62.2)])
for k in range(3): cells(35.3 + k * 0.55, 39.3 + k * 0.55, 5, 5, 0.75, 0.75, fc='#CFE5F7', lw=0.4, z=5 + k)
line([(38.25, 47.5), (38.25, 44.3)]); text(43.2, 38.9, '[$B$,1280,\n7,7]', fs=7.2, c='#333333')
line([(38.25, 39.3), (38.25, 37.65)]); block(32.2, 34.65, 12.1, 3.0, 'Global Average Pool', C['gap'], fs=9.0)
line([(38.25, 34.65), (38.25, 33.35)]); cells(34.2, 32.15, 9, 1, 0.9, 1.2, fc='#CFE5F7'); text(38.25, 30.75, r'$\mathbfit{f}$  [$B$,1280]', fs=8.2)
line([(24.6, 46.1), (29.1, 46.1), (29.1, 68.6), (34.0, 68.6)], c='black')

# =================================================================== main-path classification head
panel(48.3, 63.2, 61.2, 14.0); text(78.9, 75.5, 'Main-Path Classification Head', fs=12, w='bold')
hx = [56.0, 63.2, 70.4, 77.6, 84.8]
for x, (s_, col) in zip(hx, (('Dropout ($p$ = 0.5)', C['drop']), ('FC  1280 → 512', C['fc']), ('ReLU', C['relu']), ('Dropout ($p$ = 0.5)', C['drop']), ('FC  512 → 3', C['fc']))): block(x, 64.6, 4.3, 9.3, s_, col, fs=8.8, rot=90)
for a, b in zip(hx[:-1], hx[1:]): line([(a + 4.3, 69.25), (b, 69.25)])
line([(43.3, 32.75), (47.5, 32.75), (47.5, 69.25), (56.0, 69.25)])
line([(89.1, 69.25), (95.6, 69.25)]); cells(95.6, 68.6, 3, 1, 1.25, 1.3, fc=E_CNN); text(97.5, 71.3, r'$\mathbfit{z}_{\mathrm{cnn}}$', fs=11); text(97.5, 67.4, '[$B$,3]', fs=7.4, c='#333333')

# =================================================================== brain-aware branch
panel(48.3, 13.9, 61.2, 48.2); text(78.9, 60.4, 'BRAIN-AWARE BRANCH', fs=14, w='bold')
panel(49.4, 19.4, 41.2, 39.1, fc='#EEF1FA', ec='#A8B4D9', r=0.9, z=2); text(70.0, 57.1, 'Multi-Scale Braak-Aware Feature Processing (MS-BAFP)', fs=10.2)
rows = [(48.2, 'I–II', '4 ROIs', '[$B$,8]', 2), (39.8, 'III–IV', '34 ROIs', '[$B$,68]', 5), (31.4, 'V–VI', '64 ROIs', '[$B$,128]', 7)]
bx = [59.5, 63.5, 67.5, 71.5, 75.5]; bl = (('Dropout (0.2)', C['drop']), ('Linear → 32', C['lin']), ('Layer Norm', C['ln']), ('GELU', C['gelu']), ('Dropout (0.3)', C['drop']))
for k, (y0, st, nr, shp, nc) in enumerate(rows):
    yc = y0 + 3.6
    panel(50.2, y0, 30.0, 7.2, fc='#FDF6E3', ec='#C9B37E', lw=0.8, r=0.5, z=3)
    ax.add_patch(Rectangle((50.55, y0 + 0.35), 1.7, 6.5, fc=BRAAK[k], ec='none', zorder=5)); text(51.4, yc, f'Braak {st}', fs=7.6, rot=90, c='white', w='bold')
    cells(53.55, yc - nc * 0.36, 1, nc, 1.15, 0.72, fc=BRAAK_L[k])
    text(57.05, yc + 2.25, rf'$\mathbfit{{x}}_{{\mathrm{{{st}}}}}$', fs=8.4); text(57.05, yc - 1.45, nr, fs=6.5, c='#333333'); text(57.05, yc - 2.6, shp, fs=6.5, c='#333333')
    line([(49.8, yc), (53.55, yc)], c=BRAAK[k], lw=1.3); line([(54.7, yc), (59.5, yc)])
    for x, (s_, col) in zip(bx, bl): block(x, y0 + 0.45, 3.3, 6.3, s_, col, fs=7.6, rot=90)
    for a, b in zip(bx[:-1], bx[1:]): line([(a + 3.3, yc), (b, yc)])
    line([(78.8, yc), (81.3, yc)]); cells(81.3, yc - 2.0, 1, 5, 0.95, 0.8, fc='#A9D4F2', z=7)
    text(83.0, yc + 2.85, rf'$\mathbfit{{h}}_{{\mathrm{{{st}}}}}$', fs=8.4); text(83.55, yc - 1.25, '[$B$,32]', fs=6.2, c='#333333')
line([(25.6, 27.25), (49.8, 27.25), (49.8, 51.8)], arrow=False, c='#555555', lw=1.3)
for k, (y0, *_r) in enumerate(rows): ax.plot([49.8], [y0 + 3.6], 'o', ms=3.2, color=BRAAK[k], zorder=6)
# stage attention
ys = [r_[0] + 3.6 for r_ in rows]; sx = 85.7
for k, yc in enumerate(ys):
    line([(82.25, yc), (sx - 0.95, yc)]); op(sx, yc, 'x'); text(sx + 1.75, yc + 1.6, (r'$\alpha_{\mathrm{I–II}}$', r'$\alpha_{\mathrm{III–IV}}$', r'$\alpha_{\mathrm{V–VI}}$')[k], fs=8.4)
block(sx - 3.3, 27.2, 6.6, 2.5, 'Softmax', C['soft'], fs=8.2); block(sx - 3.3, 23.5, 6.6, 2.5, r'Scores $\mathbfit{v}^{\top}\mathbfit{h}_{s}$', C['score'], fs=7.6)
text(sx, 21.4, 'Stage attention', fs=8.8, w='bold'); text(64.5, 25.6, r'$\mathbfit{h}_{s}=\mathrm{Drop}(\mathrm{GELU}(\mathrm{LN}(W_{s}\,\mathrm{Drop}(\mathbfit{x}_{s}))))\in\mathbb{R}^{32}$', fs=8.6, c='#333333')
text(64.5, 22.6, r'$\alpha_{s}=\mathrm{softmax}_{s}(\mathbfit{v}^{\top}\mathbfit{h}_{s}),\quad \mathbfit{h}=\sum_{s}\alpha_{s}\mathbfit{h}_{s}$', fs=8.6, c='#333333')
line([(80.75, ys[0]), (80.75, 24.75), (sx - 3.3, 24.75)], c='#555555', lw=0.9)
for yc in ys: ax.plot([80.75], [yc], 'o', ms=2.8, color='#555555', zorder=6)
line([(sx, 26.0), (sx, 27.2)])
line([(sx, 29.7), (sx, ys[2] - 0.95)]); line([(sx, ys[2] + 0.95), (sx, ys[1] - 0.95)]); line([(sx, ys[1] + 0.95), (sx, ys[0] - 0.95)])
px = 89.1; op(px, ys[1], '+'); line([(sx + 0.95, ys[1]), (px - 0.95, ys[1])]); line([(sx + 0.95, ys[0]), (px, ys[0]), (px, ys[1] + 0.95)]); line([(sx + 0.95, ys[2]), (px, ys[2]), (px, ys[1] - 0.95)])
# HCRN
panel(91.7, 19.4, 16.7, 39.1, fc='#FBE5D6', ec='#E0A070', r=0.9, z=2); text(100.05, 56.35, 'Hierarchical Clinical\nReasoning Network (HCRN)', fs=9.3, ls=1.05)
line([(px + 0.95, ys[1]), (92.7, ys[1])]); cells(92.7, ys[1] - 2.0, 1, 5, 0.95, 0.8, fc='#A9D4F2', z=7); text(93.2, ys[1] + 2.8, r'$\mathbfit{h}$', fs=8.8); text(93.3, ys[1] - 2.8, '[$B$,32]', fs=6.4, c='#333333')
yA, yB = 49.2, 35.0; cx_ = 103.5
for yy, lab in ((yA, 'Level 1: screening'), (yB, 'Level 2: grading')):
    block(95.3, yy, 4.6, 2.6, 'Linear', C['lin'], fs=8.2); block(cx_ - 2.7, yy, 5.4, 2.6, 'Softmax', C['soft'], fs=8.2); line([(99.9, yy + 1.3), (cx_ - 2.7, yy + 1.3)])
    text(100.3, yy + (4.75 if yy == yA else -1.2), lab, fs=8.3, w='bold', c='#8A4B12'); text(100.3, yy + (3.55 if yy == yA else -2.4), '(normal vs. impaired)' if yy == yA else '(severity given impaired)', fs=6.8, c='#555555')
line([(93.65, ys[1] + 1.2), (94.5, ys[1] + 1.2), (94.5, yA + 1.3), (95.3, yA + 1.3)]); line([(93.65, ys[1] - 1.2), (94.5, ys[1] - 1.2), (94.5, yB + 1.3), (95.3, yB + 1.3)])
cells(cx_ - 1.35, yA - 2.85, 2, 1, 1.35, 1.25, fc=['#F6D2B4', '#ED7D31']); line([(cx_, yA), (cx_, yA - 1.6)]); text(cx_ - 1.75, yA - 2.22, r'$p_{\mathrm{L1}}$', fs=8.2, ha='right'); text(cx_ + 1.65, yA - 2.22, '[$B$,2]', fs=6.4, c='#333333', ha='left')
cells(cx_ - 1.35, yB + 4.2, 2, 1, 1.35, 1.25, fc=['#FBE0B5', '#F2C7C1']); line([(cx_, yB + 2.6), (cx_, yB + 4.2)]); text(cx_ - 1.75, yB + 4.83, r'$p_{\mathrm{L2}}$', fs=8.2, ha='right'); text(cx_ + 1.65, yB + 4.83, '[$B$,2]', fs=6.4, c='#333333', ha='left')
op(cx_, ys[1], 'x'); line([(cx_, yA - 2.85), (cx_, ys[1] + 0.95)]); line([(cx_, yB + 5.45), (cx_, ys[1] - 0.95)])
text(98.7, ys[1], 'chain\nrule', fs=7.8, style='italic', c='#8A4B12', ls=1.0)
text(100.05, 27.6, 'Chain-rule composition', fs=7.8, w='bold', c='#8A4B12')
text(100.05, 25.4, r'$P(\mathrm{normal})=p_{\mathrm{L1}}(\mathrm{normal})$', fs=7.6, c='#222222')
text(100.05, 23.0, r'$P(c)=p_{\mathrm{L1}}(\mathrm{impaired})\cdot p_{\mathrm{L2}}(c\,|\,\mathrm{impaired})$', fs=7.0, c='#222222')
text(100.05, 20.8, r'$\mathbfit{z}_{\mathrm{roi}}=\log P$', fs=7.8, c='#222222')
line([(cx_ + 0.95, ys[1]), (105.9, ys[1])], arrow=False); block(105.9, ys[1] - 1.55, 1.6, 3.1, 'log', '#FFFFFF', fs=7.4, rot=90)

# =================================================================== clinical expert
panel(48.3, 0.8, 41.2, 11.4, fc='#FFF2CC', ec='#E0C36A'); text(68.9, 10.5, 'Clinical Expert', fs=12, w='bold')
line([(25.6, 6.25), (52.8, 6.25)], c='#555555', lw=1.3); cells(52.8, 5.65, 4, 1, 1.1, 1.2, fc='#FFE08A'); text(55.0, 8.1, r'$\tilde{\mathbfit{f}}_{\mathrm{clin}}$', fs=9.5); text(55.0, 4.35, '[$B$,4] or [$B$,3]', fs=6.8, c='#333333')
line([(57.2, 6.25), (60.6, 6.25)]); block(60.6, 4.5, 15.6, 3.5, r'Linear head  $W_{c}\,\tilde{\mathbfit{f}}_{\mathrm{clin}}+\mathbfit{b}_{c}$', C['lin'], fs=8.8)
line([(76.2, 6.25), (79.8, 6.25)]); cells(79.8, 5.6, 3, 1, 1.25, 1.3, fc=E_CLIN); text(81.7, 8.3, r'$\mathbfit{z}_{\mathrm{clin}}$', fs=11); text(81.7, 4.35, '[$B$,3]', fs=7.4, c='#333333')

# =================================================================== ACMF
panel(110.7, 13.9, 14.0, 63.3, fc='#FCE4D6', ec='#E6A57E'); text(117.7, 73.7, 'Adaptive\nCross-Modal\nFusion (ACMF)', fs=10.6, w='bold', ls=1.08)
fx, fy = 120.9, ys[1]; op(fx, fy, '+', r=1.3)
line([(99.35, 69.25), (fx, 69.25), (fx, 61.0)], arrow=False); cells(fx - 1.875, 59.7, 3, 1, 1.25, 1.3, fc=E_CNN); line([(fx, 59.7), (fx, fy + 1.3)]); text(fx - 2.3, 60.35, r'$\mathbfit{z}_{\mathrm{cnn}}$', fs=10.5, ha='right')
line([(107.5, fy), (112.2, fy)], arrow=False); cells(112.2, fy - 0.65, 3, 1, 1.25, 1.3, fc=E_ROI); line([(115.95, fy), (fx - 1.3, fy)]); text(114.05, fy + 1.95, r'$\mathbfit{z}_{\mathrm{roi}}=\log P$', fs=9.6)
line([(83.55, 6.25), (90.3, 6.25), (90.3, 13.05), (fx, 13.05), (fx, 24.4)], arrow=False); cells(fx - 1.875, 24.4, 3, 1, 1.25, 1.3, fc=E_CLIN); line([(fx, 25.7), (fx, fy - 1.3)]); text(fx - 2.3, 25.05, r'$\mathbfit{z}_{\mathrm{clin}}$', fs=10.5, ha='right')
text(115.3, 52.6, 'decision-level\nfusion of three\nseparately\nsupervised\nexperts', fs=7.8, c='#7A3E12', style='italic', ls=1.14)
text(115.3, 33.3, r'$\mathbfit{z}=\mathbfit{z}_{\mathrm{cnn}}$' + '\n' + r'$+\,\mathbfit{z}_{\mathrm{roi}}$' + '\n' + r'$+\,\mathbfit{z}_{\mathrm{clin}}$', fs=9.4, ls=1.15)

# =================================================================== output layer
panel(126.0, 13.9, 13.2, 63.3); text(132.6, 75.2, 'Output Layer', fs=13.5, w='bold')
line([(fx + 1.3, fy), (127.3, fy)]); cells(127.3, fy - 1.95, 1, 3, 1.3, 1.3, fc='#F6B98B'); text(127.95, fy + 3.05, r'$\mathbfit{z}$', fs=11); text(128.0, fy - 3.0, '[$B$,3]', fs=7.2, c='#333333')
line([(128.6, fy), (130.2, fy)]); block(130.2, fy - 3.6, 2.5, 7.2, 'Softmax', C['soft'], fs=8.6, rot=90); line([(132.7, fy), (134.4, fy)])
cells(134.4, fy - 1.95, 1, 3, 1.3, 1.3, fc=['#F2C7C1', '#FBE0B5', '#CDE9D2']); text(135.05, fy + 3.05, r'$\mathbfit{p}$', fs=11); text(135.1, fy - 3.0, '[$B$,3]', fs=7.2, c='#333333')
text(132.6, 69.6, 'Class probabilities', fs=9.6, w='bold'); text(132.6, 51.6, 'example: the subject\nshown at the input\n(true class: Normal)', fs=7.0, c='#444444', style='italic', ls=1.12)
PROBS = [float(q) for q in sys.argv[4:7]]
for k, (lab, col, v) in enumerate((('Normal / CN', '#27AE60', PROBS[0]), ('Very mild / MCI', '#F39C12', PROBS[1]), ('Mild–mod. / AD', '#C0392B', PROBS[2]))):
    yy = 65.2 - k * 4.3; text(127.4, yy + 1.6, lab, fs=8.0, ha='left'); text(137.8, yy + 1.6, f'{v:.2f}', fs=8.0, ha='right', w='bold'); ax.add_patch(Rectangle((127.4, yy - 0.55), 10.4, 1.35, fc='white', ec='#888888', lw=0.5, zorder=5)); ax.add_patch(Rectangle((127.4, yy - 0.55), 10.4 * v, 1.35, fc=col, ec='none', zorder=6))
text(132.6, 30.6, 'Inference: average over\n5 slice offsets\n× horizontal flip', fs=7.7, c='#444444', style='italic', ls=1.14)
text(132.6, 19.6, 'CDR-based severity\n(OASIS-1) or\nCN / MCI / AD (ADNI-1)', fs=7.5, c='#444444', ls=1.12)

# =================================================================== training-only box
panel(91.2, 0.8, 48.0, 11.4, fc='white', ec='#444444', lw=0.9, ls='--', r=1.0)
text(115.2, 10.35, 'Training objective (no tunable loss weights)', fs=9.8, w='bold')
text(115.2, 7.5, r'$\mathcal{L}=\mathcal{L}_{\mathrm{FL}}(\mathbfit{z})+\mathcal{L}_{\mathrm{FL}}(\mathbfit{z}_{\mathrm{cnn}})+\mathcal{L}_{\mathrm{FL}}(\mathbfit{z}_{\mathrm{roi}})+\mathcal{L}_{\mathrm{FL}}(\mathbfit{z}_{\mathrm{clin}})$', fs=10.2)
text(115.2, 3.75, r'$\mathcal{L}_{\mathrm{FL}}$: class-weighted focal loss, $\gamma=2$;  every expert is supervised separately,' + '\nso that no modality can be ignored during optimization', fs=8.0, c='#222222', ls=1.15)

ax.set_xlim(0, W); ax.set_ylim(0, H)
fig.savefig(OUT + '.pdf', facecolor='white', dpi=450); fig.savefig(OUT + '.png', dpi=130, facecolor='white'); print('saved', OUT)
