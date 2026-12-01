"""Build the ADNI-1 screening cohort from a user's own LONI IDA download of the "ADNI1: Complete 1Yr 1.5T" collection.

One screening scan per subject. When a subject has several screening images, one is chosen by a fixed rule: the original
rather than the re-scaled ("Scaled_2") series, the first rather than the repeat ("MPR-R") acquisition, then the lowest image
identifier. The table is sorted by subject identifier; this row order, together with the seeds in the training scripts, fixes
the cross-validation folds. No ADNI data are distributed with this repository.

Usage: python r1_adni_select.py <IDA_Metadata.zip> <output dir> [image zip ...]
Writes <output dir>/adni_sc_selected.csv and, if image zips are given, <output dir>/<subject>_I<image>.nii.gz
"""
import sys, re, gzip, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

SCORES = {'MMSE': 'MMSCORE', 'GDSCALE': 'GDTOTAL', 'CDR': 'CDGLOBAL',
          'Neuropsychiatric Inventory-Questionnaire (NPI-Q)': 'NPISCORE', 'Functional Assessment Questionnaire': 'FAQTOTAL'}


def local(tag):
    return tag.split('}')[-1]


def parse(blob):
    root = ET.fromstring(blob)
    if local(root.tag) != 'idaxs':
        return None
    first = lambda name: next((e.text.strip() for e in root.iter() if local(e.tag) == name and e.text and e.text.strip()), None)
    items = {e.get('item'): (e.text or '').strip() for e in root.iter() if local(e.tag) == 'subjectInfo'}
    scores = {e.get('attribute'): (e.text or '').strip() for e in root.iter() if local(e.tag) == 'assessmentScore'}
    derived = next(e for e in root.iter() if local(e.tag) == 'derivedProduct')
    child = lambda name: next(c.text.strip() for c in derived if local(c.tag) == name)
    series = next(e for e in root.iter() if local(e.tag) == 'series')
    sid = next(c.text.strip() for c in series if local(c.tag) == 'seriesIdentifier')
    row = dict(subject=first('subjectIdentifier'), group=first('researchGroup'), sex=first('subjectSex'), visit=first('visitIdentifier'),
               age=first('subjectAge'), date=first('dateAcquired'), series=int(sid), image=int(re.sub(r'\D', '', child('imageUID'))),
               label=child('processedDataLabel'), weight=first('weightKg'))
    row.update({'APOE A1': items.get('APOE A1'), 'APOE A2': items.get('APOE A2')})
    row.update({k: scores.get(v) or None for k, v in SCORES.items()})
    return row


def select(metadata_zip):
    z = zipfile.ZipFile(metadata_zip)
    rows = [r for r in (parse(z.read(n)) for n in z.namelist() if n.endswith('.xml')) if r]
    d = pd.DataFrame(rows)
    d = d[d.visit == 'ADNI Screening'].copy()
    d['rescaled'] = d.label.str.endswith('Scaled_2')
    d['repeat'] = d.label.str.startswith('MPR-R')
    d = d.sort_values(['subject', 'rescaled', 'repeat', 'image']).drop_duplicates('subject').drop(columns=['rescaled', 'repeat'])
    for c in ['age', 'weight', *SCORES]:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    for c in ['APOE A1', 'APOE A2']:
        d[c] = pd.to_numeric(d[c]).astype(int)
    d['apoe4'] = (d['APOE A1'] == 4).astype(int) + (d['APOE A2'] == 4).astype(int)
    return d.reset_index(drop=True)


def extract(table, out, image_zips):
    want = {f'_I{r.image}.nii': r.subject for r in table.itertuples()}
    for path in image_zips:
        z = zipfile.ZipFile(path)
        for name in z.namelist():
            m = re.search(r'_I(\d+)\.nii$', name)
            if m and f'_I{m.group(1)}.nii' in want:
                target = out / f"{want.pop(f'_I{m.group(1)}.nii')}_I{m.group(1)}.nii.gz"
                with gzip.open(target, 'wb') as g:
                    g.write(z.read(name))
    if want:
        print('images not found in the given zip files:', len(want))


if __name__ == '__main__':
    meta, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = select(meta)
    table.to_csv(out / 'adni_sc_selected.csv', index=False)
    print('subjects', len(table), table.group.value_counts().to_dict())
    if sys.argv[3:]:
        extract(table, out, sys.argv[3:])
