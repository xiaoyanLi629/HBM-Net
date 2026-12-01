"""Fetch Harvard-Oxford atlas (cortical + subcortical, 1mm, maxprob thr25) and the MNI152 template."""
from paths import ROOT, SCRATCH
from nilearn import datasets
d = str(ROOT / 'data' / 'atlas_r1')
c = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=d)
s = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=d)
import json; json.dump({"cort": list(c.labels), "sub": list(s.labels)}, open(d + "/labels.json", "w"), indent=1)
c.maps.to_filename(d + "/ho_cort.nii.gz"); s.maps.to_filename(d + "/ho_sub.nii.gz")
datasets.load_mni152_template(resolution=1).to_filename(d + "/mni152_1mm.nii.gz")
import shutil, os, templateflow.api as tflow
os.makedirs(d + "/ho", exist_ok=True)
for kw, name in ((dict(desc=None, suffix="T1w"), "T1w"), (dict(desc="brain", suffix="mask"), "desc-brain_mask")):
    src = tflow.get("MNI152NLin6Asym", resolution=1, extension=".nii.gz", **kw)
    shutil.copy(str(src), d + "/ho/tpl-MNI152NLin6Asym_res-01_" + name + ".nii.gz")
print("ATLAS_OK", len(c.labels), len(s.labels))
