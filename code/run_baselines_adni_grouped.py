#!/usr/bin/env python3
"""
Control experiment, arm 2: the deep baselines with every subject kept in one fold (outer StratifiedGroupKFold,
seed 42, and an inner subject-disjoint validation split). Same settings as run_baselines_adni.py.

In the runs of the study, swin_base completed 6 and maxvit_tiny 7 of the 15 fold-run combinations.

Input:  results/adni_cached_data.pt (build_adni_multivisit_cache.py)     Output: results/baselines_adni_grouped
"""
import os, sys, json, time, queue, threading, argparse, subprocess, math
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from paths import ROOT
CODE_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / 'results'
CACHE_PATH = RESULTS_ROOT / 'adni_cached_data.pt'

NUM_GPUS = int(os.environ.get("HBMNET_NUM_GPUS", 2))
WORKERS_PER_GPU = int(os.environ.get("HBMNET_WORKERS_PER_GPU", 3))
N_FOLDS = 5
N_RUNS = 3
BASE_SEED = 42
CV_SEED = 42
NUM_CLASSES = 3
CLINICAL_DIM = 5
BATCH_SIZE = 12
EPOCHS = int(os.environ.get("HBM_EPOCHS", 100))
PATIENCE = 20
LR = 1e-4
WD = 1e-5

BASELINE_MODELS = [
    'convnext_tiny', 'efficientnetv2_s',
    'vit_base', 'swin_base', 'deit3_base', 'maxvit_tiny',
    'medvit', 'transunet',
    'clip_fusion', 'flamingo_style', 'blip_fusion',
]
MULTIMODAL_MODELS = {'clip_fusion', 'flamingo_style', 'blip_fusion'}


def worker_main(model_name, fold, run, output_dir):
    import warnings
    warnings.filterwarnings('ignore')
    sys.path.insert(0, str(CODE_ROOT))
    os.chdir(str(CODE_ROOT))

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset, Dataset
    from torchvision import transforms
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score as f1_fn

    from run_comprehensive_experiments import (
        MultiModalBaselineWrapper,
        set_seed, get_class_weights, get_weighted_sampler,
        compute_metrics, FocalLoss,
    )
    from official_baseline_models import create_official_model

    device = torch.device('cuda')

    cache = torch.load(str(CACHE_PATH), map_location='cpu')
    labels = cache['labels']

    class CachedDataset(Dataset):
        def __init__(self, samples):
            self.data = samples
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            return self.data[idx]

    dataset = CachedDataset(cache['samples'])
    subj = np.array([s['subject_id'] for s in cache['samples']])
    y_all = np.array(labels)
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    all_splits = list(outer.split(np.zeros(len(y_all)), y_all, groups=subj))
    trainval_idx, test_idx = all_splits[fold]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1000 + fold)
    itr, iva = next(inner.split(np.zeros(len(trainval_idx)), y_all[trainval_idx], groups=subj[trainval_idx]))
    train_idx = [int(trainval_idx[i]) for i in itr]
    val_idx = [int(trainval_idx[i]) for i in iva]
    test_idx = [int(i) for i in test_idx]
    S = lambda idx: set(subj[idx].tolist())
    assert not (S(train_idx) & S(val_idx)) and not (S(train_idx) & S(test_idx)) and not (S(val_idx) & S(test_idx)), "subject overlap!"
    class_weights = get_class_weights([labels[i] for i in train_idx], NUM_CLASSES).to(device)

    set_seed(BASE_SEED + fold * 10 + run)

    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)
    test_subset = Subset(dataset, test_idx)
    train_sampler = get_weighted_sampler([labels[i] for i in train_idx], NUM_CLASSES)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, sampler=train_sampler,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)

    is_multimodal = model_name in MULTIMODAL_MODELS
    if is_multimodal:
        model = MultiModalBaselineWrapper(model_name, num_classes=NUM_CLASSES,
                                          clinical_dim=CLINICAL_DIM).to(device)
    else:
        model = create_official_model(model_name, num_classes=NUM_CLASSES).to(device)

    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    def lr_lambda(e):
        if e < 5: return (e + 1) / 5
        p = (e - 5) / max(EPOCHS - 5, 1)
        return 0.5 * (1 + math.cos(math.pi * p))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_aug = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ])

    def cutmix(x, y, alpha=1.0):
        B, C, H, W = x.shape
        lam = np.random.beta(alpha, alpha)
        perm = torch.randperm(B).to(x.device)
        cut_h = int(H * np.sqrt(1 - lam))
        cut_w = int(W * np.sqrt(1 - lam))
        if cut_h == 0 or cut_w == 0:
            return x, y, y, 1.0
        cy = np.random.randint(H); cx = np.random.randint(W)
        y1 = max(0, cy - cut_h // 2); y2 = min(H, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2); x2 = min(W, cx + cut_w // 2)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))
        return x, y, y[perm], lam

    def fwd(imgs, c, w):
        if is_multimodal:
            out = model(imgs, clinical=c, wavelet=w)
        else:
            out = model(imgs)
        return out['logits'] if isinstance(out, dict) else out

    best_metric = 0
    best_epoch = 0
    patience_ctr = 0
    best_preds, best_probs, best_labels = [], [], []
    best_state = None
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    for epoch in range(EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            imgs = batch['image'].to(device)
            lbls = batch['label'].to(device)
            w = batch.get('wavelet')
            c = batch.get('clinical')
            if w is not None: w = w.to(device)
            if c is not None: c = c.to(device)
            imgs = train_aug(imgs)

            if np.random.rand() < 0.5:
                imgs, la, lb, lam = cutmix(imgs, lbls, alpha=1.0)
                optimizer.zero_grad()
                logits = fwd(imgs, c, w)
                loss = lam * criterion(logits, la) + (1 - lam) * criterion(logits, lb)
            else:
                optimizer.zero_grad()
                logits = fwd(imgs, c, w)
                loss = criterion(logits, lbls)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_train_loss += float(loss.detach().cpu())
            n_batches += 1
        scheduler.step()
        train_loss_avg = epoch_train_loss / max(n_batches, 1)

        model.eval()
        all_preds, all_probs, all_labels_v = [], [], []
        val_loss_sum = 0.0
        val_n_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch['image'].to(device)
                lbls = batch['label'].to(device)
                w = batch.get('wavelet')
                c = batch.get('clinical')
                if w is not None: w = w.to(device)
                if c is not None: c = c.to(device)
                logits = fwd(imgs, c, w)
                probs = F.softmax(logits, dim=-1)
                logits_f = fwd(torch.flip(imgs, dims=[-1]), c, w)
                probs_f = F.softmax(logits_f, dim=-1)
                probs = (probs + probs_f) / 2
                preds = torch.argmax(probs, dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels_v.extend(lbls.cpu().numpy())
                val_loss_sum += float(criterion(logits, lbls).detach().cpu())
                val_n_batches += 1
        val_loss_avg = val_loss_sum / max(val_n_batches, 1)

        val_acc = accuracy_score(all_labels_v, all_preds)
        val_f1 = f1_fn(all_labels_v, all_preds, average='macro', zero_division=0)
        history['train_loss'].append(train_loss_avg)
        history['val_loss'].append(val_loss_avg)
        history['val_acc'].append(float(val_acc))
        history['val_f1'].append(float(val_f1))

        val_metric = 0.5 * val_acc + 0.5 * val_f1
        if val_metric > best_metric:
            best_metric = val_metric
            best_epoch = epoch + 1
            patience_ctr = 0
            best_preds = all_preds
            best_probs = all_probs
            best_labels = all_labels_v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    t_preds, t_probs, t_labels = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch['image'].to(device)
            lbls = batch['label'].to(device)
            w = batch.get('wavelet'); c = batch.get('clinical')
            if w is not None: w = w.to(device)
            if c is not None: c = c.to(device)
            pr = (F.softmax(fwd(imgs, c, w), dim=-1) + F.softmax(fwd(torch.flip(imgs, dims=[-1]), c, w), dim=-1)) / 2
            t_preds.extend(torch.argmax(pr, dim=-1).cpu().numpy())
            t_probs.extend(pr.cpu().numpy())
            t_labels.extend(lbls.cpu().numpy())
    metrics = compute_metrics(np.array(t_labels), np.array(t_preds), np.array(t_probs), NUM_CLASSES)
    metrics['val_best_metric'] = float(best_metric)
    metrics['model'] = model_name
    metrics['cv_seed'] = CV_SEED
    metrics['fold'] = fold + 1
    metrics['run'] = run + 1
    metrics['best_epoch'] = best_epoch

    result_dir = Path(output_dir) / 'adni'
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / 'models').mkdir(parents=True, exist_ok=True)
    tag = f'{model_name}_fold{fold+1}_run{run+1}'
    with open(result_dir / 'models' / f'{tag}_history.json', 'w') as f:
        json.dump(history, f)
    if best_state is not None:
        torch.save(best_state, result_dir / 'models' / f'{tag}_best.pth')

    json_m = {k: (float(v) if isinstance(v, (np.floating, np.integer))
                  else v.tolist() if isinstance(v, np.ndarray)
                  else bool(v) if isinstance(v, (bool, np.bool_)) else v)
              for k, v in metrics.items()}
    with open(result_dir / f'baseline_{model_name}_fold{fold+1}_run{run+1}.json', 'w') as f:
        json.dump(json_m, f, indent=2)

    print(f"[ADNI-v2 cv={CV_SEED}] {model_name} f{fold+1}r{run+1}: "
          f"Acc={metrics['accuracy']:.4f} F1={metrics['f1_score']:.4f} "
          f"AUC={metrics['auc_roc']:.4f} ep={best_epoch}", flush=True)
    del model
    torch.cuda.empty_cache()


def merge_results(output_dir):
    result_dir = Path(output_dir) / 'adni'
    json_files = sorted(result_dir.glob('baseline_*_fold*_run*.json'))
    rows = []
    for jf in json_files:
        with open(jf) as f:
            rows.append(json.load(f))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(result_dir / 'baseline_comparison_detailed.csv', index=False)
    agg_cols = [c for c in ['accuracy', 'precision', 'recall', 'f1_score', 'specificity',
                            'auc_roc', 'ece', 'brier_score', 'confidence_mean']
                if c in df.columns and df[c].notna().any()]
    summary = df.groupby('model')[agg_cols].agg(['mean', 'std']).round(6)
    summary.to_csv(result_dir / 'baseline_comparison_summary.csv')
    print(f"\nMerged {len(rows)} results -> {result_dir}/baseline_comparison_summary.csv")
    print(f"\n{'Model':<18} {'Acc':>12} {'F1':>12} {'AUC':>12} {'Runs':>6}")
    print('-' * 65)
    counts = df.groupby('model').size()
    for m in sorted(summary.index):
        print(f"{m:<18} "
              f"{summary.loc[m, ('accuracy', 'mean')]*100:>6.2f}±{summary.loc[m, ('accuracy', 'std')]*100:<4.2f} "
              f"{summary.loc[m, ('f1_score', 'mean')]:>5.3f}±{summary.loc[m, ('f1_score', 'std')]:<4.3f} "
              f"{summary.loc[m, ('auc_roc', 'mean')]:>5.3f}±{summary.loc[m, ('auc_roc', 'std')]:<4.3f} "
              f"{counts.get(m, 0):>4}/15")


def launcher_main():
    output_dir = RESULTS_ROOT / 'baselines_adni_grouped'
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'adni').mkdir(parents=True, exist_ok=True)
    (output_dir / 'adni' / 'models').mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'config.json', 'w') as f:
        json.dump({
            'cv_seed': CV_SEED, 'n_folds': N_FOLDS, 'n_runs': N_RUNS,
            'batch_size': BATCH_SIZE, 'epochs': EPOCHS, 'patience': PATIENCE,
            'lr': LR, 'weight_decay': WD, 'focal_gamma': 2.0,
            'augmentation': 'RandomHorizontalFlip(0.5) + RandomAffine(8deg, 0.05, 0.95-1.05)',
            'cutmix': {'alpha': 1.0, 'probability': 0.5},
            'tta': 'horizontal_flip_mean_prob',
            'optimizer': 'AdamW uniform',
            'scheduler': '5-epoch warmup + cosine',
            'note': 'Mirrors run_hbmnet_adni.py pipeline exactly for paired comparison'
        }, f, indent=2)

    tasks = []
    for model_name in BASELINE_MODELS:
        for fold in range(N_FOLDS):
            for run in range(N_RUNS):
                rf = output_dir / 'adni' / f'baseline_{model_name}_fold{fold+1}_run{run+1}.json'
                if not rf.exists():
                    tasks.append((model_name, fold, run))

    total = len(tasks)
    print(f"ADNI-v2 baselines: {total}/{len(BASELINE_MODELS)*N_FOLDS*N_RUNS} tasks to run")
    print(f"Output: {output_dir}/adni/")
    if total == 0:
        print("All done, merging...")
        merge_results(output_dir)
        return

    gpu_q = queue.Queue()
    for gid in range(NUM_GPUS):
        for _ in range(WORKERS_PER_GPU):
            gpu_q.put(gid)

    done = [0]
    successes = [0]
    lock = threading.Lock()
    start = time.time()

    def run_task(t):
        model_name, fold, run = t
        gid = gpu_q.get()
        try:
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(gid)
            env['HF_HUB_OFFLINE'] = '1'
            env['TRANSFORMERS_OFFLINE'] = '1'
            env['OMP_NUM_THREADS'] = '4'
            for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
                env.pop(k, None)
            cmd = [sys.executable, os.path.abspath(__file__), '--mode', 'worker',
                   '--model', model_name,
                   '--fold', str(fold), '--run', str(run),
                   '--output_dir', str(output_dir)]
            t0 = time.time()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  cwd=str(CODE_ROOT), timeout=10800)
            el = time.time() - t0
            with lock:
                done[0] += 1
                if proc.returncode == 0:
                    successes[0] += 1
                    acc = '?'
                    for line in proc.stdout.strip().split('\n'):
                        if 'Acc=' in line:
                            try: acc = line.split('Acc=')[1].split()[0]
                            except: pass
                    eta = (time.time() - start) / done[0] * (total - done[0])
                    print(f"  [{done[0]:3d}/{total}] {model_name:<18s} "
                          f"f{fold+1}r{run+1} GPU{gid} Acc={acc} "
                          f"({el/60:.1f}m) ETA={eta/60:.0f}m", flush=True)
                else:
                    print(f"  [{done[0]:3d}/{total}] {model_name:<18s} "
                          f"f{fold+1}r{run+1} GPU{gid} FAILED\n"
                          f"    {proc.stderr[-500:]}", flush=True)
        finally:
            gpu_q.put(gid)

    with ThreadPoolExecutor(max_workers=NUM_GPUS * WORKERS_PER_GPU) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        [f.result() for f in futs]

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Success: {successes[0]}/{total}")
    merge_results(output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='launcher', choices=['launcher', 'worker'])
    parser.add_argument('--model', type=str, default='')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--run', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='')
    args = parser.parse_args()
    if args.mode == 'worker':
        worker_main(args.model, args.fold, args.run, args.output_dir)
    else:
        launcher_main()
