"""Build the cached multi-visit ADNI samples used by the subject-leakage control experiment (84 subjects, 305 scans).

Input:  HBMNET_ROOT/data/ADNI    the multi-visit ADNI collection: its metadata CSV and the NIfTI folders
Output: HBMNET_ROOT/results/adni_cached_data.pt

The output holds participant-level data. Keep it private; the ADNI data use agreement forbids sharing it.
"""
import torch

from adni_dataset import ADNIDataset
from paths import ROOT

dataset = ADNIDataset(ROOT / 'data' / 'ADNI', image_size=224, mode='2d', use_multi_view=True)
samples = [dataset[i] for i in range(len(dataset))]
subjects, subject_labels = dataset.get_subject_labels()
out = ROOT / 'results' / 'adni_cached_data.pt'
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({'samples': samples, 'labels': [s['label'] for s in samples], 'subjects': subjects,
            'subject_labels': subject_labels, 'subject_ids': dataset.get_subject_ids()}, out)
print(f'{len(samples)} scans from {len(subjects)} subjects written to {out}')
