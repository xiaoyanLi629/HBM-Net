"""Figure 9: Braak-inspired region groups and regional effect sizes, with a surface rendering of the groups.

(a) The Harvard-Oxford cortical regions (maximum-probability atlas, 25 % threshold, MNI space) are projected onto the fsaverage
    pial surface and coloured by the stage group they are assigned to in MS-BAFP (Supplementary Table S2); the subcortical
    members (hippocampus, amygdala, thalamus) are shown as surfaces extracted from the Harvard-Oxford subcortical atlas.
    The assignment of regions to groups is read from oasis_roi.npz, i.e. it is exactly the one used by the model.
(b, c) The same groups on the mean T1-weighted image of each cohort on the common grid (the slices stored in fig_assets.npz by
    r2_figs_classic.py), drawn with smooth outlines instead of voxel blocks.
(d, e) Cohen's d of the regional grey-matter fraction per region (roi_effect_sizes.csv written by r2_figs_classic.py).

Rendering only: no number is computed here except the Mann-Whitney test that was already in the previous version of the figure.
Usage: uv run --no-project --python 3.12 --with pyvista==0.44.2 --with nilearn==0.11.1 --with nibabel --with scikit-image
       --with scipy --with matplotlib --with pandas python make_fig_braak_regions.py <atlas dir> <fig_assets.npz> <roi_effect_sizes.csv> <out dir>"""
import sys, os, json, collections, xml.etree.ElementTree as ET
import numpy as np, nibabel as nib, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

ATL, ASSETS, EFFECT, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
BRAAK = collections.OrderedDict([('I-II', '#C0392B'), ('III-IV', '#F39C12'), ('V-VI', '#2980B9')])
LAB = {'I-II': 'Braak I–II', 'III-IV': 'Braak III–IV', 'V-VI': 'Braak V–VI'}
GREY = '#D4D7DB'; C_DARK = '#1C2833'
def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
z = np.load(os.path.join(ATL, 'oasis_roi.npz'), allow_pickle=True)
STAGE = {str(n).split(' [')[0]: str(s) for n, s in zip(z['names'], z['stage'])}       # region name -> stage group, as used by the model

# ------------------------------------------------------------------ (a) surface rendering
VIEWS = ['lateral', 'medial', 'ventral', 'subcortical']
def render_views():
    import pyvista as pv, vtk
    from nilearn import datasets, surface
    from skimage import measure
    try: fs = datasets.fetch_surf_fsaverage('fsaverage6', data_dir=os.path.join(OUT, '_nilearn_data')); mesh_name = 'fsaverage6'
    except Exception as e: print('fsaverage6 not available (%s); using the bundled fsaverage5' % type(e).__name__); fs = datasets.fetch_surf_fsaverage('fsaverage5'); mesh_name = 'fsaverage5'
    cimg = nib.load(os.path.join(ATL, 'HarvardOxford-cort-maxprob-thr25-1mm.nii.gz')); cdat = np.asarray(cimg.dataobj).astype(int); cinv = np.linalg.inv(cimg.affine)
    cnames = {int(l.get('index')) + 1: l.text.strip() for l in ET.parse(os.path.join(ATL, 'HarvardOxford-Cortical.xml')).getroot().iter('label')}
    gidx = {v: (list(BRAAK).index(STAGE[n]) + 1 if STAGE.get(n) in BRAAK else 0) for v, n in cnames.items()}; assert all(g > 0 for g in gidx.values()), gidx
    meshes = {}; stats = {}
    for hemi in ('left', 'right'):
        P = np.asarray(surface.load_surf_mesh(fs[f'pial_{hemi}']).coordinates, float); Wm = np.asarray(surface.load_surf_mesh(fs[f'white_{hemi}']).coordinates, float)
        F = np.asarray(surface.load_surf_mesh(fs[f'pial_{hemi}']).faces, int); sulc = np.asarray(surface.load_surf_data(fs[f'sulc_{hemi}']), float)
        counts = np.zeros((len(P), 49), int)                      # label votes along the cortical ribbon (white -> pial, slightly beyond both)
        for t in np.linspace(-0.3, 1.3, 9):
            ijk = np.rint(nib.affines.apply_affine(cinv, Wm + t * (P - Wm))).astype(int); ok = np.all((ijk >= 0) & (ijk < np.array(cdat.shape)), axis=1)
            lab = np.zeros(len(P), int); lab[ok] = cdat[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]; np.add.at(counts, (np.arange(len(P)), lab), 1)
        counts[:, 0] = 0; lab = np.where(counts.sum(1) > 0, counts.argmax(1), 0); n_direct = int((lab > 0).sum())
        mid = (P + Wm) / 2; cortex = np.linalg.norm(P - Wm, axis=1) > 0.5   # the medial wall has no cortical ribbon
        d, j = cKDTree(mid[lab > 0]).query(mid[lab == 0]); fill = np.zeros(len(P), int); fill[lab == 0] = np.where(d <= 4.0, lab[lab > 0][j], 0)
        lab = np.where((lab == 0) & cortex, fill, lab)             # close small gaps of the thresholded atlas (nearest label within 4 mm)
        grp = np.array([gidx.get(v, 0) for v in lab]); stats[hemi] = dict(vertices=len(P), labelled_directly=n_direct, labelled_after_fill=int((lab > 0).sum()))
        base = np.array([rgb(GREY)] + [rgb(c) for c in BRAAK.values()])[grp]
        s = np.clip((sulc - np.percentile(sulc, 5)) / (np.percentile(sulc, 95) - np.percentile(sulc, 5)), 0, 1)
        col = base * (1.0 - 0.30 * s[:, None])                     # darker in the sulci
        m = pv.PolyData(P, np.hstack([np.full((len(F), 1), 3), F]).ravel()); m['rgb'] = (col * 255).astype(np.uint8); m['grp'] = grp; meshes[hemi] = m
    print('surface:', mesh_name, stats)
    simg = nib.load(os.path.join(ATL, 'HarvardOxford-sub-maxprob-thr25-1mm.nii.gz')); sdat = np.asarray(simg.dataobj).astype(int)
    snames = {int(l.get('index')) + 1: l.text.strip() for l in ET.parse(os.path.join(ATL, 'HarvardOxford-Subcortical.xml')).getroot().iter('label')}
    sub = []
    for v, n in snames.items():
        if not n.startswith('Left') or n.split(' ', 1)[1] not in ('Thalamus', 'Hippocampus', 'Amygdala', 'Caudate', 'Putamen', 'Pallidum'): continue
        vts, fcs, _, _ = measure.marching_cubes(ndimage.gaussian_filter((sdat == v).astype(float), 0.9), 0.5)
        m = pv.PolyData(nib.affines.apply_affine(simg.affine, vts), np.hstack([np.full((len(fcs), 1), 3), fcs]).ravel()).smooth_taubin(n_iter=30, pass_band=0.08).compute_normals(auto_orient_normals=True)
        sub.append((n, STAGE.get(n, 'other'), m))
    print('subcortical:', [(n, s) for n, s, _ in sub])
    def shot(name, actors, pos, up, zoom=1.0, size=(2000, 1560), anchors=None):
        pl = pv.Plotter(off_screen=True, window_size=size, lighting='three lights'); pl.set_background('white'); pl.enable_anti_aliasing('ssaa')
        for kind, m, kw in actors:
            if kind == 'cortex': pl.add_mesh(m, scalars='rgb', rgb=True, smooth_shading=True, ambient=0.30, diffuse=0.78, specular=0.10, specular_power=20, **kw)
            else: pl.add_mesh(m, smooth_shading=True, ambient=0.30, diffuse=0.80, specular=0.25, specular_power=25, **kw)
        if any(kw.get('opacity', 1) < 1 for _, _, kw in actors): pl.enable_depth_peeling(12)
        pl.enable_parallel_projection(); c = np.array(pl.center); pl.camera.focal_point = c; pl.camera.position = c + np.array(pos, float); pl.camera.up = up; pl.reset_camera(); pl.camera.zoom(zoom)
        img = pl.screenshot(None, return_img=True); xy = {}
        for k, w in (anchors or {}).items():
            co = vtk.vtkCoordinate(); co.SetCoordinateSystemToWorld(); co.SetValue(*[float(q) for q in w]); dx, dy = co.GetComputedDoubleDisplayValue(pl.renderer); xy[k] = (dx * img.shape[1] / pl.window_size[0], img.shape[0] - dy * img.shape[0] / pl.window_size[1])
        pl.close()
        bg = (img < 250).any(2); r = np.where(bg.any(1))[0]; cc = np.where(bg.any(0))[0]; img = img[r[0] - 8:r[-1] + 9, cc[0] - 8:cc[-1] + 9]
        if anchors: json.dump({k: [(v[0] - (cc[0] - 8)) / img.shape[1], (v[1] - (r[0] - 8)) / img.shape[0]] for k, v in xy.items()}, open(os.path.join(OUT, f'surf_{name}_anchors.json'), 'w'))
        from PIL import Image; Image.fromarray(img).save(os.path.join(OUT, f'surf_{name}.png')); print('  rendered', name, img.shape)
    L, Rm = meshes['left'], meshes['right']
    shot('lateral', [('cortex', L, {})], (-500, 0, 0), (0, 0, 1))
    shot('medial', [('cortex', L, {})], (500, 0, 0), (0, 0, 1))
    shot('ventral', [('cortex', L, {}), ('cortex', Rm, {})], (0, 0, -500), (0, 1, 0))
    glass = [('glass', L, dict(color='#C9CED3', opacity=0.16))] + [('sub', m, dict(color=BRAAK.get(s, '#9AA3AB'), opacity=1.0 if s in BRAAK else 0.55)) for n, s, m in sub]
    i12 = L.extract_points(L['grp'] == 1, adjacent_cells=False).extract_surface()   # anterior parahippocampal gyrus (group I-II) shown solid inside the glass cortex
    anc = {n.split(' ', 1)[1]: np.asarray(m.points).mean(0) for n, s, m in sub}; anc['Anterior parahippocampal gyrus'] = np.asarray(i12.points).mean(0)
    shot('subcortical', glass + [('sub', i12, dict(color=BRAAK['I-II'], opacity=1.0))], (-500, 0, 0), (0, 0, 1), anchors=anc)
if not all(os.path.exists(os.path.join(OUT, f'surf_{v}.png')) for v in VIEWS) or '--render' in sys.argv: render_views()

# ------------------------------------------------------------------ composition
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from matplotlib.colors import to_rgb
from PIL import Image
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans', 'savefig.dpi': 300, 'image.composite_image': False})
A = np.load(ASSETS)
def darker(c, f=0.62): return tuple(np.array(to_rgb(c)) * f)
def crop_box(im, pad=5):
    m = ndimage.binary_dilation(im > 0.06 * im.max(), iterations=3); r = np.where(m.any(1))[0]; c = np.where(m.any(0))[0]
    return max(r[0] - pad, 0), min(r[-1] + pad + 1, im.shape[0]), max(c[0] - pad, 0), min(c[-1] + pad + 1, im.shape[1])
def draw_slice(ax, im, ov, Z=4):
    """mean image with the stage groups drawn as smooth translucent areas with crisp outlines"""
    r0, r1, c0, c1 = crop_box(im); im, ov = im[r0:r1, c0:c1], ov[r0:r1, c0:c1]
    up = np.clip(ndimage.zoom(im.astype(float), Z, order=3), 0, None); ax.imshow(up, cmap='gray', vmin=0, vmax=float(np.percentile(im[im > 0], 99.6)), interpolation='lanczos', extent=(0, im.shape[1], im.shape[0], 0))
    yy = (np.arange(im.shape[0] * Z) + 0.5) / Z; xx = (np.arange(im.shape[1] * Z) + 0.5) / Z
    for k, col in enumerate(BRAAK.values(), start=1):
        f = ndimage.zoom(ndimage.gaussian_filter((ov == k).astype(float), 0.75), Z, order=1)
        ax.contourf(xx, yy, f, levels=[0.5, 2], colors=[col], alpha=0.46, antialiased=True); ax.contour(xx, yy, f, levels=[0.5], colors=[darker(col)], linewidths=0.85, antialiased=True)
    ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor('black')
    for sp in ax.spines.values(): sp.set_visible(False)
    return im.shape
with plt.rc_context({'axes.grid': False}):
    fig = plt.figure(figsize=(15.5, 13.3)); gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.92, 1.18], hspace=0.30, left=0.055, right=0.985, top=0.915, bottom=0.085)
    # (a) surface views
    views = [np.asarray(Image.open(os.path.join(OUT, f'surf_{v}.png'))) for v in VIEWS]; hmax = max(v.shape[0] for v in views)
    g = gs[0].subgridspec(1, 4, wspace=0.05, width_ratios=[v.shape[1] / hmax for v in views]); ttl = ['left hemisphere, lateral view', 'left hemisphere, medial view', 'both hemispheres, ventral view', 'subcortical and medial temporal regions']
    for k, (v, im) in enumerate(zip(VIEWS, views)):
        a = fig.add_subplot(g[0, k]); a.imshow(im, interpolation='lanczos'); a.axis('off'); a.set_anchor('C'); bb = g[0, k].get_position(fig)
        fig.text((bb.x0 + bb.x1) / 2, gs[0].get_position(fig).y0 - 0.012, ttl[k], fontsize=12.5, ha='center', va='top')
        if v == 'subcortical':
            anc = json.load(open(os.path.join(OUT, 'surf_subcortical_anchors.json'))); H_, W_ = im.shape[:2]
            lab = [('Thalamus', 'thalamus', (0.82, 0.075), BRAAK['III-IV']), ('Caudate', 'caudate, putamen, pallidum\n(not assigned)', (0.27, 0.065), '#6C757D'), ('Amygdala', 'amygdala', (0.13, 0.64), BRAAK['III-IV']),
                   ('Anterior parahippocampal gyrus', 'anterior\nparahippocampal\ngyrus', (0.16, 0.90), BRAAK['I-II']), ('Hippocampus', 'hippocampus', (0.87, 0.90), BRAAK['I-II'])]
            for key, txt, (tx, ty), col in lab:
                a.annotate(txt, xy=(anc[key][0] * W_, anc[key][1] * H_), xytext=(tx * W_, ty * H_), fontsize=10.5, color=darker(col, 0.8), ha='center', va='center', fontweight='bold', linespacing=1.05,
                           arrowprops=dict(arrowstyle='-', color=darker(col, 0.8), lw=0.9, shrinkA=2, shrinkB=1), annotation_clip=False)
    fig.text(0.055, gs[0].get_position(fig).y1 + 0.012, '(a) Stage groups of the Harvard–Oxford atlas on the cortical surface', fontsize=15, fontweight='bold', ha='left', va='bottom')
    h = [mpatches.Patch(color=c, label=LAB[s] + ' regions') for s, c in BRAAK.items()] + [mpatches.Patch(color='#B4BAC0', label='not assigned to a group')]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.008), ncol=4, frameon=False, fontsize=13, handlelength=1.4, columnspacing=2.2)
    # (b, c) mean brains: all slices at the same height
    boxes = [[crop_box(A[f'mean_{r}_{c}']) for c in range(3)] for r in range(2)]; wr = [[(b[3] - b[2]) / (b[1] - b[0]) for b in row] for row in boxes]
    g = gs[1].subgridspec(1, 7, wspace=0.035, width_ratios=wr[0] + [0.16] + wr[1]); pl_names = ['coronal, $y$ = 104', 'axial, $z$ = 62', 'sagittal, $x$ = 58']
    for r, (nm, off) in enumerate(((r'OASIS-1 mean brain ($\mathbfit{n}$ = 235)', 0), (r'ADNI-1 mean brain ($\mathbfit{n}$ = 628)', 4))):
        for c in range(3):
            a = fig.add_subplot(g[0, off + c]); draw_slice(a, A[f'mean_{r}_{c}'], A[f'ov_{r}_{c}']); a.set_anchor('C'); a.set_xlabel(pl_names[c], fontsize=12.5, labelpad=6)
        fig.text(g[0, off].get_position(fig).x0, gs[1].get_position(fig).y1 + 0.008, f'({"bc"[r]}) {nm}', fontsize=15, fontweight='bold', ha='left', va='bottom')
# (d, e) effect sizes
E = pd.read_csv(EFFECT); g = gs[2].subgridspec(1, 2, wspace=0.16); rng = np.random.RandomState(0)
for r, (ds, ttl_) in enumerate((('OASIS-1', 'CDR 0 vs CDR ≥ 1'), ('ADNI-1', 'CN vs AD'))):
    a = fig.add_subplot(g[0, r]); e = E[E.dataset == ds]; vals = [e.cohen_d[e.stage == s].values for s in BRAAK]
    parts = a.violinplot(vals, positions=range(3), showmeans=False, showmedians=False, showextrema=False, widths=0.78)
    for pc, s in zip(parts['bodies'], BRAAK): pc.set_facecolor(BRAAK[s]); pc.set_alpha(0.22); pc.set_edgecolor(BRAAK[s])
    for j, (s, v) in enumerate(zip(BRAAK, vals)):
        a.scatter(j + rng.uniform(-0.17, 0.17, len(v)), v, s=46, color=BRAAK[s], alpha=0.85, edgecolors='white', linewidths=0.6, zorder=5)
        a.hlines(np.median(v), j - 0.33, j + 0.33, color=C_DARK, lw=2.4, zorder=6); a.text(j + 0.43, np.median(v), f'{np.median(v):.2f}', va='center', ha='left', fontsize=12.5, fontweight='bold', color=C_DARK)
    p = mannwhitneyu(vals[0], vals[2]).pvalue; top = max(v.max() for v in vals); a.plot([0, 0, 2, 2], [top * 1.06, top * 1.1, top * 1.1, top * 1.06], color='#555555', lw=1.2)
    a.text(1, top * 1.115, f'I–II vs V–VI: $p$ = {p:.3f}' if p >= 0.001 else 'I–II vs V–VI: $p$ < 0.001', ha='center', va='bottom', fontsize=12.5)
    a.axhline(0, color='#888888', lw=1, ls='--'); a.set_xticks(range(3)); a.set_xticklabels([f'{LAB[s]}\n({len(v)} regions)' for s, v in zip(BRAAK, vals)], fontsize=12.5)
    a.set_ylabel("Cohen's $d$ of regional GM fraction", fontsize=13.5); a.set_xlim(-0.6, 2.75); a.set_ylim(min(-0.12, min(v.min() for v in vals) - 0.1), top * 1.24); a.grid(False); a.tick_params(axis='y', labelsize=11.5)
    a.set_title(f'({"de"[r]}) {ds}: {ttl_}', fontsize=15, fontweight='bold', loc='left', pad=8)
    print(ds, 'medians', [round(float(np.median(v)), 3) for v in vals], 'p(I-II vs V-VI) = %.4f' % p)
fig.suptitle('Braak-Inspired Region Groups and Regional Grey-Matter Effect Sizes', fontsize=16.5, fontweight='bold', y=0.988)
fig.savefig(os.path.join(OUT, 'fig_braak_regions.pdf'), facecolor='white'); fig.savefig(os.path.join(OUT, 'fig_braak_regions.png'), dpi=110, facecolor='white'); print('saved fig_braak_regions')
