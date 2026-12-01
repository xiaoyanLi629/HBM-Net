# Notices

This repository contains no participant data. The [MIT License](LICENSE) covers the authors' own code and documentation. It does not cover the components below, which are third-party material or are derived from it and keep their own terms.

| Component | Where | Terms |
|---|---|---|
| three.js r160 | `docs/vendor/three.module.min.js`, `docs/vendor/OrbitControls.js` | MIT licence, `docs/vendor/THREE_LICENSE.txt` |
| Harvard–Oxford cortical and subcortical atlases (distributed with FSL) | region labels and subcortical surfaces in `docs/data/brain.*`, `assets/3d/*.stl` and `assets/brain_stages.gif` | CC BY-SA 4.0 according to the [FSL licence page](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html), https://creativecommons.org/licenses/by-sa/4.0/. Segmentations were provided to the atlas authors by the Harvard Center for Morphometric Analysis. The parts of these files derived from the atlas are shared under the same licence. |
| fsaverage6 cortical surface (FreeSurfer, obtained through nilearn) | cortex in `docs/data/brain.*`, `assets/3d/cortex_*.stl` and `assets/brain_stages.gif` | FreeSurfer Software License, `licenses/FreeSurfer_Software_License.txt`. **Modified here:** vertices were assigned atlas labels, coordinates quantised and, in the STL files, the mesh decimated. Reference: Fischl et al., *Human Brain Mapping* 8, 272–284 (1999). |
| MNI152NLin6Asym template | not included; downloaded by `code/r1_fetch_atlas.py` | see TemplateFlow |

The results shown on the companion page are the aggregate values reported in the paper.
