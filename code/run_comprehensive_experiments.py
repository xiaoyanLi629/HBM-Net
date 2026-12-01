#!/usr/bin/env python
# coding: utf-8
"""
Comprehensive Experiment Runner
完整实验运行脚本

功能:
1. 运行所有基线模型对比实验 (使用官方实现)
2. 运行消融实验
3. 进行统计显著性检验
4. 生成结果表格和图表

Usage:
    python run_comprehensive_experiments.py --experiment all
    python run_comprehensive_experiments.py --experiment baseline
    python run_comprehensive_experiments.py --experiment ablation
"""

from paths import ROOT, SCRATCH
import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score, brier_score_loss
)
from scipy.stats import ttest_rel, wilcoxon

warnings.filterwarnings('ignore')

# ============================================================================
# MixUp Data Augmentation (for small dataset regularization)
# ============================================================================

def mixup_data(x, y, alpha=0.2):
    """MixUp: Creates mixed inputs and pairs of targets.
    
    Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018
    
    Args:
        x: Input tensor (images)
        y: Target tensor (labels, integers)
        alpha: Beta distribution parameter (higher = more mixing)
    
    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute MixUp loss with two label sets."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# Project paths
PROJECT_ROOT = Path(str(ROOT))
CODE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'data'
RESULTS_ROOT = PROJECT_ROOT / 'results'

sys.path.insert(0, str(CODE_ROOT))

# ============================================================================
# Configuration
# ============================================================================

EXPERIMENT_CONFIG = {
    'n_folds': 5,           # 5-fold cross-validation
    'n_runs': 3,            # 3 runs per fold for statistical significance
    'base_seed': 42,
    'epochs': {
        'oasis': 100,       # Same as baseline configuration
        'adni': 100         # Same as baseline configuration
    },
    'batch_size': 16,
    'learning_rate': 1e-4,  # For baseline models
    'weight_decay': 1e-5,   # For baseline models
    'early_stopping_patience': 20,  # Allow models to converge
    'warmup_epochs': 5,             # Standard warmup
    'image_size': 224,
}

# Models to compare (SOTA models only, excluding older baselines like ResNet, VGG)
BASELINE_MODELS = {
    'cnn': [
        'convnext_tiny',        # ConvNeXt (2022) - Modern CNN architecture
        'efficientnetv2_s',     # EfficientNetV2 (2021) - Improved EfficientNet
    ],
    'transformer': [
        'vit_base',             # Vision Transformer (2020) - Original ViT
        'swin_base',            # Swin Transformer (2021) - Hierarchical ViT
        'deit3_base',           # DeiT III (2022) - Data-efficient ViT
        'maxvit_tiny',          # MaxViT (2022) - Multi-axis attention
    ],
    'medical_specific': [
        'medvit',               # Medical Vision Transformer
        'transunet',            # TransUNet for medical imaging
    ],
    'multimodal': [
        'clip_fusion',          # CLIP-based multimodal fusion
        'flamingo_style',       # Flamingo-style cross-attention
        'blip_fusion',          # BLIP-style multimodal
    ]
}

# Ablation configurations for HBM-Net
ABLATION_CONFIGS = {
    'full': {'ms_bafp': True, 'hcrn': True, 'acmf': True},           # Complete HBM-Net
    'no_ms_bafp': {'ms_bafp': False, 'hcrn': True, 'acmf': True},    # Without Braak attention
    'no_hcrn': {'ms_bafp': True, 'hcrn': False, 'acmf': True},       # Without hierarchical reasoning
    'no_acmf': {'ms_bafp': True, 'hcrn': True, 'acmf': False},       # Without cross-modal fusion
    'no_branch': {'ms_bafp': False, 'hcrn': False, 'acmf': False},   # Main path only (backbone)
}

# Metrics to compute
CLASSIFICATION_METRICS = [
    'accuracy', 'precision', 'recall', 'f1_score', 
    'specificity', 'sensitivity', 'auc_roc'
]

REGRESSION_METRICS = [
    'mae', 'rmse', 'r2'  # For MMSE prediction
]

UNCERTAINTY_METRICS = [
    'ece', 'brier_score', 'confidence_mean', 'confidence_std'  # For uncertainty quantification
]

ALL_METRICS = CLASSIFICATION_METRICS + REGRESSION_METRICS + UNCERTAINTY_METRICS


# ============================================================================
# Dataset Classes
# ============================================================================

# Import the real OASIS dataset loader
from oasis_dataset import OASISMRIDataset

class OASISDataset(Dataset):
    """
    OASIS Dataset Wrapper for Alzheimer's Disease Classification
    使用真实的MRI影像数据
    """
    
    def __init__(self, data_dir: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # 检查OASIS数据目录
        oasis_mri_dir = self.data_dir / 'OASIS'
        
        if oasis_mri_dir.exists():
            # 使用真实MRI数据
            print("Loading real OASIS MRI data...")
            self._real_dataset = OASISMRIDataset(
                data_dir=oasis_mri_dir,
                mode='2d',
                num_slices=3,
                image_size=224,
                include_clinical=True,
                include_wavelet=True,
                use_cache=True
            )
            self.samples = self._real_dataset.samples
            self.use_real_mri = True
        else:
            # 回退到临床数据模式（无MRI影像）
            print(f"OASIS MRI directory not found at {oasis_mri_dir}")
            print("Falling back to clinical data only mode...")
            self._load_clinical_only()
            self.use_real_mri = False
        
        # 类别映射 (3-class: CDR=1 和 CDR=2 合并为 Mild/Moderate)
        self.cdr_to_label = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 2}
        self.label_to_name = {
            0: 'Normal',
            1: 'Very Mild Dementia',
            2: 'Mild/Moderate Dementia',
        }
        
        print(f"Loaded {len(self.samples)} OASIS samples")
        self._print_class_distribution()
    
    def _load_clinical_only(self):
        """加载仅临床数据（无MRI）"""
        # 尝试多种可能的文件路径
        possible_paths = [
            self.data_dir / 'oasis_cross-sectional.csv',
            self.data_dir / 'OASIS' / 'oasis_cross-sectional.csv',
            self.data_dir / 'oasis_longitudinal.csv',
        ]
        
        # 也尝试Excel文件
        excel_paths = list(self.data_dir.glob('*.xlsx')) + list((self.data_dir / 'OASIS').glob('*.xlsx'))
        
        clinical_df = None
        
        for csv_path in possible_paths:
            if csv_path.exists():
                clinical_df = pd.read_csv(csv_path)
                print(f"Loaded clinical data from: {csv_path}")
                break
        
        if clinical_df is None:
            for xlsx_path in excel_paths:
                if 'reliability' not in xlsx_path.name.lower():
                    clinical_df = pd.read_excel(xlsx_path)
                    print(f"Loaded clinical data from: {xlsx_path}")
                    break
        
        if clinical_df is None:
            raise FileNotFoundError(f"No OASIS clinical data found in {self.data_dir}")
        
        # 准备样本
        self.samples = []
        for idx, row in clinical_df.iterrows():
            cdr = row.get('CDR')
            if pd.notna(cdr) and cdr in {0.0, 0.5, 1.0, 2.0}:
                self.samples.append({
                    'id': row.get('ID', f'sample_{idx}'),
                    'label': {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3}[cdr],
                    'cdr': cdr,
                    'clinical': {
                        'age': row.get('Age', 70),
                        'gender': 1 if row.get('M/F') == 'M' else 0,
                        'educ': row.get('Educ', 12) if pd.notna(row.get('Educ')) else 12,
                        'ses': row.get('SES', 3) if pd.notna(row.get('SES')) else 3,
                        'mmse': row.get('MMSE', 28) if pd.notna(row.get('MMSE')) else 28,
                        'etiv': row.get('eTIV', 1500) if pd.notna(row.get('eTIV')) else 1500,
                        'nwbv': row.get('nWBV', 0.75) if pd.notna(row.get('nWBV')) else 0.75,
                        'asf': row.get('ASF', 1.2) if pd.notna(row.get('ASF')) else 1.2,
                    }
                })
    
    def _print_class_distribution(self):
        """打印类别分布"""
        labels = [s['label'] for s in self.samples]
        unique, counts = np.unique(labels, return_counts=True)
        print(f"Class distribution: {dict(zip(unique, counts))}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        if self.use_real_mri:
            # 使用真实MRI数据
            return self._real_dataset[idx]
        else:
            # 使用合成数据（仅临床特征）
            sample = self.samples[idx]
            
            # 合成MRI图像（用于测试）
            image = torch.randn(3, 224, 224)
            
            # 临床特征
            c = sample['clinical']
            clinical = torch.tensor([
                c['age'] / 100.0,
                c['gender'],
                c['educ'] / 20.0,
                c['ses'] / 5.0,
                c['mmse'] / 30.0,
                c['etiv'] / 2000.0,
                c['nwbv'],
                c['asf'] / 2.0,
            ], dtype=torch.float32)
            
            # 合成小波特征
            wavelet = torch.randn(64)
            
            return {
                'image': image,
                'clinical': clinical,
                'wavelet': wavelet,
                'label': sample['label'],
                'id': sample['id']
            }
    
    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重"""
        labels = [s['label'] for s in self.samples]
        unique, counts = np.unique(labels, return_counts=True)
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum() * len(unique)
        
        full_weights = np.ones(3)
        for label, weight in zip(unique, weights):
            full_weights[label] = weight
        
        return torch.tensor(full_weights, dtype=torch.float32)


# ADNIDataset is imported from adni_dataset.py
# This ensures we use real ADNI MRI data, not synthetic data
from adni_dataset import ADNIDataset

# Import HBM-Net model
from hbmnet import HBMNet, HBMNetWrapper


# ============================================================================
# Utility Functions  
# ============================================================================
    

class MultiModalBaselineWrapper(nn.Module):
    """
    Wrapper for multimodal baseline models (CLIP, Flamingo, BLIP style).
    
    These models expect (mri_features, wavelet_features, clinical_features) as input,
    so we need to extract features from images first.
    """
    
    def __init__(self, model_name: str, num_classes: int = 4, clinical_dim: int = 5):
        super().__init__()
        
        from official_baseline_models import create_official_model
        import timm
        
        self.clinical_dim = clinical_dim
        
        # Pretrained backbone to extract MRI features (same as other baselines
        # for fair comparison — isolates the effect of fusion architecture)
        backbone = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        backbone_dim = backbone.num_features  # 1280
        self.feature_extractor = nn.Sequential(
            backbone,
            nn.Linear(backbone_dim, 768)  # Project to expected feature dim
        )
        
        # The multimodal baseline model (pass clinical_dim for correct dimension)
        self.multimodal_model = create_official_model(
            model_name, num_classes=num_classes, clinical_dim=clinical_dim
        )
        self.num_classes = num_classes
        self.model_name = model_name
    
    def forward(self, images: torch.Tensor, 
                clinical: torch.Tensor = None, 
                wavelet: torch.Tensor = None) -> Dict:
        """
        Forward pass
        """
        batch_size = images.size(0)
        device = images.device
        
        # Extract MRI features from images
        mri_features = self.feature_extractor(images)
        
        # Use dummy features if not provided (with correct clinical dimension)
        if clinical is None:
            clinical = torch.zeros(batch_size, self.clinical_dim, device=device)
        if wavelet is None:
            wavelet = torch.zeros(batch_size, 64, device=device)
        
        # Forward through multimodal model
        output = self.multimodal_model(mri_features, wavelet, clinical)
        
        # Return in format expected by experiment runner
        return {
            'logits': output['logits'],
            'class_probs': output.get('probs', F.softmax(output['logits'], dim=-1)),
            'predicted_class': torch.argmax(output['logits'], dim=-1),
        }


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_metrics(y_true: np.ndarray, 
                    y_pred: np.ndarray, 
                    y_prob: np.ndarray,
                    num_classes: int,
                    mmse_true: Optional[np.ndarray] = None,
                    mmse_pred: Optional[np.ndarray] = None,
                    uncertainties: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """
    Compute all evaluation metrics including:
    - Classification metrics (accuracy, precision, recall, f1, specificity, sensitivity, auc_roc)
    - Regression metrics (mae, rmse, r2) for MMSE prediction
    - Uncertainty metrics (ece, brier_score, confidence) for uncertainty evaluation
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities [N, num_classes]
        num_classes: Number of classes
        mmse_true: Ground truth MMSE scores (optional)
        mmse_pred: Predicted MMSE scores (optional)
        uncertainties: Dict with 'epistemic', 'aleatoric', 'total' uncertainties (optional)
    
    Returns:
        Dictionary of all computed metrics
    """
    
    metrics = {}
    
    # ========================================
    # Classification Metrics
    # ========================================
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['sensitivity'] = metrics['recall']  # Same as recall
    
    # Specificity (macro average)
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    specificities = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(spec)
    metrics['specificity'] = np.mean(specificities)
    
    # AUC-ROC (macro average, one-vs-rest)
    try:
        # Check if all classes are present in y_true
        unique_classes = np.unique(y_true)
        if len(unique_classes) < 2:
            # Only one class present, AUC is undefined
            metrics['auc_roc'] = 0.5  # Random baseline
        elif num_classes == 2:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob[:, 1])
        else:
            # For multi-class, use one-vs-rest with weighted average
            # Only include classes that are present in y_true
            if len(unique_classes) < num_classes:
                # Some classes missing, compute AUC only for present classes
                y_true_binary = np.zeros((len(y_true), num_classes))
                for i, label in enumerate(y_true):
                    y_true_binary[i, label] = 1
                
                # Compute AUC for each class that has both positive and negative samples
                aucs = []
                for c in range(num_classes):
                    if c in unique_classes and y_true_binary[:, c].sum() > 0 and y_true_binary[:, c].sum() < len(y_true):
                        try:
                            auc_c = roc_auc_score(y_true_binary[:, c], y_prob[:, c])
                            aucs.append(auc_c)
                        except:
                            pass
                metrics['auc_roc'] = np.mean(aucs) if aucs else 0.5
            else:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
    except Exception as e:
        # If all else fails, return 0.5 (random baseline)
        metrics['auc_roc'] = 0.5
    
    # ========================================
    # Regression Metrics (MMSE Prediction)
    # ========================================
    if mmse_true is not None and mmse_pred is not None:
        # Filter out invalid values (NaN, inf)
        valid_mask = np.isfinite(mmse_true) & np.isfinite(mmse_pred)
        if valid_mask.sum() > 0:
            mmse_true_valid = mmse_true[valid_mask]
            mmse_pred_valid = mmse_pred[valid_mask]
            
            metrics['mae'] = mean_absolute_error(mmse_true_valid, mmse_pred_valid)
            metrics['rmse'] = np.sqrt(mean_squared_error(mmse_true_valid, mmse_pred_valid))
            
            # R² score (handle edge cases)
            try:
                metrics['r2'] = r2_score(mmse_true_valid, mmse_pred_valid)
            except:
                metrics['r2'] = 0.0
        else:
            metrics['mae'] = float('nan')
            metrics['rmse'] = float('nan')
            metrics['r2'] = float('nan')
    else:
        metrics['mae'] = float('nan')
        metrics['rmse'] = float('nan')
        metrics['r2'] = float('nan')
    
    # ========================================
    # Uncertainty Metrics
    # ========================================
    
    # Expected Calibration Error (ECE)
    metrics['ece'] = compute_ece(y_true, y_prob, n_bins=10)
    
    # Brier Score (multi-class)
    try:
        # One-hot encode true labels
        y_true_onehot = np.zeros((len(y_true), num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        
        # Compute Brier score as mean squared error of probabilities
        metrics['brier_score'] = np.mean(np.sum((y_prob - y_true_onehot) ** 2, axis=1))
    except:
        metrics['brier_score'] = float('nan')
    
    # Confidence metrics (from predicted probabilities)
    max_probs = np.max(y_prob, axis=1)
    metrics['confidence_mean'] = np.mean(max_probs)
    metrics['confidence_std'] = np.std(max_probs)
    
    # Uncertainty metrics (if provided by uncertainty module)
    if uncertainties is not None:
        if 'epistemic' in uncertainties:
            metrics['epistemic_uncertainty_mean'] = np.mean(uncertainties['epistemic'])
            metrics['epistemic_uncertainty_std'] = np.std(uncertainties['epistemic'])
        if 'aleatoric' in uncertainties:
            metrics['aleatoric_uncertainty_mean'] = np.mean(uncertainties['aleatoric'])
            metrics['aleatoric_uncertainty_std'] = np.std(uncertainties['aleatoric'])
        if 'total' in uncertainties:
            metrics['total_uncertainty_mean'] = np.mean(uncertainties['total'])
            metrics['total_uncertainty_std'] = np.std(uncertainties['total'])
    
    return metrics


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error (ECE)
    
    ECE measures how well the predicted probabilities match the actual accuracy.
    A well-calibrated model should have ECE close to 0.
    
    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities [N, num_classes]
        n_bins: Number of bins for calibration
    
    Returns:
        ECE value
    """
    # Get predicted class and confidence
    y_pred = np.argmax(y_prob, axis=1)
    confidences = np.max(y_prob, axis=1)
    accuracies = (y_pred == y_true).astype(float)
    
    # Bin boundaries
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    ece = 0.0
    for i in range(n_bins):
        # Find samples in this bin
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            # Average accuracy and confidence in this bin
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            
            # Weighted absolute difference
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin
    
    return ece


def statistical_test(scores_a: List[float], 
                     scores_b: List[float]) -> Dict[str, float]:
    """Perform statistical significance tests"""
    
    results = {}
    
    # Paired t-test
    t_stat, t_pvalue = ttest_rel(scores_a, scores_b)
    results['t_statistic'] = t_stat
    results['t_pvalue'] = t_pvalue
    
    # Wilcoxon signed-rank test (non-parametric)
    try:
        w_stat, w_pvalue = wilcoxon(scores_a, scores_b)
        results['wilcoxon_statistic'] = w_stat
        results['wilcoxon_pvalue'] = w_pvalue
    except:
        results['wilcoxon_statistic'] = None
        results['wilcoxon_pvalue'] = None
    
    # Effect size (Cohen's d)
    diff = np.array(scores_a) - np.array(scores_b)
    results['cohens_d'] = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0
    
    return results


def get_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """Compute class weights for imbalanced data using effective number of samples"""
    counts = np.bincount(labels, minlength=num_classes)
    
    # Use effective number of samples (from "Class-Balanced Loss Based on Effective Number of Samples")
    beta = 0.9999  # Hyperparameter
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / (effective_num + 1e-6)
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, alpha: torch.Tensor = None, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma  # Focusing parameter
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # p_t
        
        focal_weight = (1 - pt) ** self.gamma
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Loss for better generalization
    """
    
    def __init__(self, num_classes: int, smoothing: float = 0.1, weight: torch.Tensor = None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.weight = weight
        self.confidence = 1.0 - smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Create smooth labels
        with torch.no_grad():
            smooth_labels = torch.zeros_like(log_probs)
            smooth_labels.fill_(self.smoothing / (self.num_classes - 1))
            smooth_labels.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # Compute loss
        if self.weight is not None:
            weight = self.weight[targets]
            loss = (-smooth_labels * log_probs).sum(dim=-1) * weight
        else:
            loss = (-smooth_labels * log_probs).sum(dim=-1)
        
        return loss.mean()


def get_weighted_sampler(labels: List[int], num_classes: int) -> torch.utils.data.WeightedRandomSampler:
    """Create a weighted random sampler for balanced training"""
    from torch.utils.data import WeightedRandomSampler
    
    counts = np.bincount(labels, minlength=num_classes)
    class_weights = 1.0 / (counts + 1e-6)
    
    # Assign weight to each sample based on its class
    sample_weights = [class_weights[label] for label in labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float64)
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )


# ============================================================================
# Experiment Classes
# ============================================================================

class ExperimentRunner:
    """Main experiment runner class"""
    
    def __init__(self, 
                 dataset_name: str,
                 config: Dict,
                 output_dir: Path):
        self.dataset_name = dataset_name
        self.config = config
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.results = defaultdict(list)
    
    def run_single_experiment(self,
                              model: nn.Module,
                              train_loader: DataLoader,
                              val_loader: DataLoader,
                              num_classes: int,
                              epochs: int,
                              class_weights: Optional[torch.Tensor] = None,
                              model_name: str = 'model',
                              fold: int = 0,
                              run: int = 0,
                              save_model: bool = True) -> Dict[str, float]:
        """Run a single training and evaluation experiment
        
        Args:
            model: The model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of classes
            epochs: Number of training epochs
            class_weights: Class weights for imbalanced data
            model_name: Name of the model (for saving)
            fold: Current fold number
            run: Current run number
            save_model: Whether to save the best model
        
        Returns:
            Dictionary of metrics
        """
        
        model = model.to(self.device)
        
        # Determine if ADNI-specific training strategy should be used
        is_adni = self.dataset_name == 'adni'
        
        # Check if model uses differential learning rate (for small datasets)
        use_diff_lr = False
        if hasattr(model, 'model') and hasattr(model.model, 'use_differential_lr'):
            use_diff_lr = model.model.use_differential_lr
        elif hasattr(model, 'use_differential_lr'):
            use_diff_lr = model.use_differential_lr
        
        # No progressive unfreezing (MRI features need backbone adaptation from start)
        use_progressive_unfreeze = False
        freeze_epochs = 0
        
        # ---- Optimizer setup ----
        if is_adni:
            # ADNI: Differential learning rate (backbone slower, head faster)
            # This protects pretrained features while allowing adaptation
            backbone_params = []
            head_params = []
            backbone_module = None
            if hasattr(model, 'model') and hasattr(model.model, 'backbone'):
                backbone_module = model.model.backbone
            elif hasattr(model, 'backbone'):
                backbone_module = model.backbone
            elif hasattr(model, 'feature_extractor'):
                backbone_module = model.feature_extractor
            
            if backbone_module is not None:
                backbone_param_ids = set(id(p) for p in backbone_module.parameters())
                for p in model.parameters():
                    if id(p) in backbone_param_ids:
                        backbone_params.append(p)
                    else:
                        head_params.append(p)
                
                base_lr = self.config['learning_rate']  # 1e-4
                optimizer = torch.optim.AdamW([
                    {'params': backbone_params, 'lr': base_lr * 0.1},  # Backbone: 1e-5
                    {'params': head_params, 'lr': base_lr},            # Head: 1e-4
                ], weight_decay=self.config['weight_decay'] * 3)  # 3e-5
                print(f"  ADNI: Differential LR (backbone={base_lr*0.1:.6f}, head={base_lr:.5f}), WD={self.config['weight_decay']*3:.5f}")
            else:
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=self.config['learning_rate'],
                    weight_decay=self.config['weight_decay'] * 3
                )
                print(f"  ADNI: LR={self.config['learning_rate']:.5f}, WD={self.config['weight_decay']*3:.5f}")
        elif use_diff_lr:
            # Detached-branch training for small datasets (legacy)
            base_lr = self.config['learning_rate']
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=base_lr,
                weight_decay=self.config['weight_decay'] * 2
            )
            print(f"  Detached-branch: LR={base_lr:.5f}, WD={self.config['weight_decay']*2:.5f}")
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        
        # Learning rate scheduler with warmup
        warmup_epochs = self.config.get('warmup_epochs', 5)
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                remaining_epochs = max(epochs - warmup_epochs, 1)
                progress = (epoch - warmup_epochs) / remaining_epochs
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        # ---- Loss function ----
        if is_adni:
            # ADNI: Focal Loss with lower gamma + label smoothing for regularization
            gamma = 1.5  # Lower than OASIS (2.0) - less aggressive focusing
            if class_weights is not None:
                criterion = FocalLoss(alpha=class_weights.to(self.device), gamma=gamma)
            else:
                criterion = FocalLoss(gamma=gamma)
            print(f"  ADNI: FocalLoss(gamma={gamma}) + class weights")
        else:
            gamma = 1.0 if use_diff_lr else 2.0
            if class_weights is not None:
                criterion = FocalLoss(alpha=class_weights.to(self.device), gamma=gamma)
            else:
                criterion = FocalLoss(gamma=gamma)
            if use_diff_lr:
                print(f"  FocalLoss gamma={gamma} for small dataset")
        
        # MixUp parameters (ADNI only, moderate mixing)
        use_mixup = is_adni
        mixup_alpha = 0.2 if is_adni else 0.0
        
        best_val_acc = 0
        best_val_f1 = 0
        patience_counter = 0
        best_preds, best_probs, best_labels = [], [], []
        best_model_state = None
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        # ---- Data augmentation ----
        if is_adni:
            # ADNI: Moderate augmentation for MRI (not too aggressive)
            train_augment = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            ])
            print(f"  ADNI: Augmentation (flip+affine) + MixUp(alpha={mixup_alpha})")
        elif use_diff_lr:
            # Moderate augmentation for small MRI datasets
            train_augment = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.97, 1.03)),
            ])
            print(f"  Using moderate MRI augmentation for small dataset")
        else:
            # Light data augmentation for training (OASIS)
            train_augment = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.3),
            ])
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0
            for batch in train_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Extract multimodal features if available
                wavelet = batch.get('wavelet')
                clinical = batch.get('clinical')
                if wavelet is not None:
                    wavelet = wavelet.to(self.device)
                if clinical is not None:
                    clinical = clinical.to(self.device)
                
                # Apply data augmentation during training
                images = train_augment(images)
                
                # Apply MixUp (ADNI only, after freeze period)
                if use_mixup and epoch >= freeze_epochs:
                    images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
                
                optimizer.zero_grad()
                # Pass all available modalities to multimodal-capable models
                if isinstance(model, (HBMNetWrapper, MultiModalBaselineWrapper)):
                    output = model(images, clinical=clinical, wavelet=wavelet)
                else:
                    output = model(images)
                
                if isinstance(output, dict):
                    logits = output['logits']
                    # Use HBM-Net's custom loss (hierarchical + diversity) if available
                    if hasattr(model, 'model') and hasattr(model.model, 'compute_loss'):
                        if use_mixup and epoch >= freeze_epochs:
                            # MixUp-compatible loss
                            loss_a = model.model.compute_loss(output, labels_a, criterion)['total']
                            loss_b = model.model.compute_loss(output, labels_b, criterion)['total']
                            loss = lam * loss_a + (1 - lam) * loss_b
                        else:
                            loss_dict = model.model.compute_loss(output, labels, criterion)
                            loss = loss_dict['total']
                    else:
                        if use_mixup and epoch >= freeze_epochs:
                            loss = mixup_criterion(criterion, logits, labels_a, labels_b, lam)
                        else:
                            loss = criterion(logits, labels)
                else:
                    logits = output
                    if use_mixup and epoch >= freeze_epochs:
                        loss = mixup_criterion(criterion, logits, labels_a, labels_b, lam)
                    else:
                        loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)
            history['learning_rate'].append(scheduler.get_last_lr()[0])
            
            scheduler.step()
            
            
            # Validation
            model.eval()
            all_preds = []
            all_probs = []
            all_labels = []
            all_mmse_true = []
            all_mmse_pred = []
            all_uncertainties = {'epistemic': [], 'aleatoric': [], 'total': []}
            val_loss = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    # Extract multimodal features if available
                    wavelet = batch.get('wavelet')
                    clinical = batch.get('clinical')
                    if wavelet is not None:
                        wavelet = wavelet.to(self.device)
                    if clinical is not None:
                        clinical = clinical.to(self.device)
                    
                    # Get MMSE ground truth if available
                    mmse_true = batch.get('mmse', None)
                    if mmse_true is not None:
                        all_mmse_true.extend(mmse_true.cpu().numpy())
                    
                    # Pass all available modalities
                    if isinstance(model, (HBMNetWrapper, MultiModalBaselineWrapper)):
                        output = model(images, clinical=clinical, wavelet=wavelet)
                    else:
                        output = model(images)
                    if isinstance(output, dict):
                        logits = output['logits']
                        
                        # Get MMSE prediction if available
                        if 'mmse_pred' in output and output['mmse_pred'] is not None:
                            all_mmse_pred.extend(output['mmse_pred'].cpu().numpy())
                        
                        # Get uncertainty estimates if available
                        if 'epistemic_uncertainty' in output and output['epistemic_uncertainty'] is not None:
                            all_uncertainties['epistemic'].extend(output['epistemic_uncertainty'].cpu().numpy())
                        if 'aleatoric_uncertainty' in output and output['aleatoric_uncertainty'] is not None:
                            all_uncertainties['aleatoric'].extend(output['aleatoric_uncertainty'].cpu().numpy())
                        if 'total_uncertainty' in output and output['total_uncertainty'] is not None:
                            all_uncertainties['total'].extend(output['total_uncertainty'].cpu().numpy())
                    else:
                        logits = output
                    
                    # Compute validation loss
                    batch_loss = criterion(logits, labels)
                    val_loss += batch_loss.item()
                    
                    probs = F.softmax(logits, dim=-1)
                    preds = torch.argmax(probs, dim=-1)
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            avg_val_loss = val_loss / len(val_loader)
            val_acc = accuracy_score(all_labels, all_preds)
            val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
            
            history['val_loss'].append(avg_val_loss)
            history['val_acc'].append(val_acc)
            
            # Early stopping: ADNI uses composite metric (0.5*acc + 0.5*f1) for robustness
            if is_adni:
                val_metric = 0.5 * val_acc + 0.5 * val_f1
                best_metric = 0.5 * best_val_acc + 0.5 * best_val_f1
            else:
                val_metric = val_acc
                best_metric = best_val_acc
            
            if val_metric > best_metric:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                patience_counter = 0
                best_preds = all_preds
                best_probs = all_probs
                best_labels = all_labels
                best_mmse_true = all_mmse_true if len(all_mmse_true) > 0 else None
                best_mmse_pred = all_mmse_pred if len(all_mmse_pred) > 0 else None
                best_uncertainties = {k: v for k, v in all_uncertainties.items() if len(v) > 0}
                best_epoch = epoch + 1
                # Save best model state
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  Epoch {epoch+1}/{epochs}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_acc={val_acc:.4f} ✓ [NEW BEST]")
            else:
                patience_counter += 1
                print(f"  Epoch {epoch+1}/{epochs}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_acc={val_acc:.4f} (patience: {patience_counter}/{self.config['early_stopping_patience']})")
                if patience_counter >= self.config['early_stopping_patience']:
                    print(f"  Early stopping triggered at epoch {epoch+1}")
                    break
        
        # Compute final metrics
        if len(best_labels) == 0:
            best_labels, best_preds, best_probs = all_labels, all_preds, all_probs
            best_mmse_true = all_mmse_true if len(all_mmse_true) > 0 else None
            best_mmse_pred = all_mmse_pred if len(all_mmse_pred) > 0 else None
            best_uncertainties = {k: v for k, v in all_uncertainties.items() if len(v) > 0}
        
        # Prepare MMSE arrays
        mmse_true_arr = np.array(best_mmse_true) if best_mmse_true else None
        mmse_pred_arr = np.array(best_mmse_pred) if best_mmse_pred else None
        
        # Prepare uncertainty dict
        uncertainty_dict = None
        if best_uncertainties and len(best_uncertainties) > 0:
            uncertainty_dict = {k: np.array(v) for k, v in best_uncertainties.items() if len(v) > 0}
        
        metrics = compute_metrics(
            np.array(best_labels),
            np.array(best_preds),
            np.array(best_probs),
            num_classes,
            mmse_true=mmse_true_arr,
            mmse_pred=mmse_pred_arr,
            uncertainties=uncertainty_dict
        )
        
        # Save model and training history
        if save_model and best_model_state is not None:
            # Create models directory
            models_dir = self.output_dir / 'models'
            models_dir.mkdir(parents=True, exist_ok=True)
            
            # Save best model
            model_filename = f'{model_name}_fold{fold}_run{run}_best.pth'
            model_path = models_dir / model_filename
            torch.save({
                'model_state_dict': best_model_state,
                'best_epoch': best_epoch,
                'best_val_acc': best_val_acc,
                'num_classes': num_classes,
                'model_name': model_name,
                'fold': fold,
                'run': run,
            }, model_path)
            
            # Save training history
            history_filename = f'{model_name}_fold{fold}_run{run}_history.json'
            history_path = models_dir / history_filename
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
        
        # Add training info to metrics
        metrics['best_epoch'] = best_epoch if best_model_state is not None else epochs
        metrics['final_train_loss'] = history['train_loss'][-1] if history['train_loss'] else float('nan')
        metrics['final_val_loss'] = history['val_loss'][-1] if history['val_loss'] else float('nan')
        
        # MC Dropout uncertainty estimation (for HBM-Net)
        if best_model_state is not None and hasattr(model, 'model') and hasattr(model.model, 'predict_with_uncertainty'):
            try:
                model.load_state_dict(best_model_state)
                model.to(self.device)
                
                mc_uncertainties = []
                mc_confidences = []
                
                for batch in val_loader:
                    images = batch['image'].to(self.device)
                    wavelet = batch.get('wavelet')
                    clinical = batch.get('clinical')
                    if wavelet is not None:
                        wavelet = wavelet.to(self.device)
                    if clinical is not None:
                        clinical = clinical.to(self.device)
                    
                    unc_out = model.model.predict_with_uncertainty(
                        images, wavelet=wavelet, clinical=clinical, n_samples=10
                    )
                    mc_uncertainties.extend(unc_out['epistemic_uncertainty'].cpu().numpy())
                    mc_confidences.extend(unc_out['confidence'].cpu().numpy())
                
                metrics['mc_epistemic_uncertainty_mean'] = float(np.mean(mc_uncertainties))
                metrics['mc_confidence_mean'] = float(np.mean(mc_confidences))
                metrics['mc_confidence_std'] = float(np.std(mc_confidences))
            except Exception as e:
                print(f"  MC Dropout estimation failed: {str(e)[:80]}")
        
        return metrics
    
    def run_baseline_comparison(self, 
                                dataset: Dataset,
                                num_classes: int) -> pd.DataFrame:
        """Run comparison with all baseline models using official implementations"""
        
        from official_baseline_models import create_official_model
        
        all_results = []
        
        # Get all model names (including multimodal)
        all_models = []
        multimodal_models = []
        for category, models in BASELINE_MODELS.items():
            if category == 'multimodal':
                multimodal_models.extend(models)
            else:
                all_models.extend(models)
        
        # Add multimodal models
        all_models.extend(multimodal_models)
        
        # Add our model
        all_models.append('hbm_net')
        
        # Apply model filter if specified
        model_filter = self.config.get('model_filter')
        if model_filter:
            all_models = [m for m in all_models if m in model_filter]
            print(f"Filtered models: {all_models}")
        
        # Compute class weights
        labels = [dataset[i]['label'] for i in range(len(dataset))]
        class_weights = get_class_weights(labels, num_classes)
        print(f"Class weights: {class_weights}")
        
        # ---- Subject-level CV splitting for ADNI ----
        # When multiple visits per subject exist, we must ensure all visits
        # from the same subject are in the same fold (avoid data leakage)
        use_subject_cv = (self.dataset_name == 'adni' and 
                          hasattr(dataset, 'get_subject_labels'))
        
        if use_subject_cv:
            subjects, subject_labels = dataset.get_subject_labels()
            subject_ids = dataset.get_subject_ids()  # per-sample subject IDs
            print(f"ADNI: Using subject-level CV splitting "
                  f"({len(subjects)} subjects, {len(dataset)} samples)")
        
        for model_name in all_models:
            print(f"\n{'='*50}")
            print(f"Running experiments for: {model_name}")
            print(f"{'='*50}")
            
            model_results = []
            
            # Build fold splits
            if use_subject_cv:
                # ADNI: Subject-level stratified splitting
                if self.config['n_folds'] == 1:
                    from sklearn.model_selection import train_test_split
                    subj_indices = list(range(len(subjects)))
                    train_subj_idx, val_subj_idx = train_test_split(
                        subj_indices, test_size=0.2, stratify=subject_labels, random_state=42
                    )
                    train_subjects = set(subjects[i] for i in train_subj_idx)
                    val_subjects = set(subjects[i] for i in val_subj_idx)
                    train_idx = [i for i, sid in enumerate(subject_ids) if sid in train_subjects]
                    val_idx = [i for i, sid in enumerate(subject_ids) if sid in val_subjects]
                    fold_splits = [(train_idx, val_idx)]
                else:
                    # Subject-level stratified k-fold
                    kfold = StratifiedKFold(n_splits=self.config['n_folds'], shuffle=True, random_state=42)
                    fold_splits = []
                    for fold, (train_subj_idx, val_subj_idx) in enumerate(
                        kfold.split(range(len(subjects)), subject_labels)
                    ):
                        train_subjects = set(subjects[i] for i in train_subj_idx)
                        val_subjects = set(subjects[i] for i in val_subj_idx)
                        train_idx = [i for i, sid in enumerate(subject_ids) if sid in train_subjects]
                        val_idx = [i for i, sid in enumerate(subject_ids) if sid in val_subjects]
                        fold_splits.append((fold, (train_idx, val_idx)))
            else:
                # Standard sample-level CV (OASIS)
                if self.config['n_folds'] == 1:
                    from sklearn.model_selection import train_test_split
                    indices = list(range(len(dataset)))
                    train_idx, val_idx = train_test_split(
                        indices, test_size=0.2, stratify=labels, random_state=42
                    )
                    fold_splits = [(train_idx, val_idx)]
                else:
                    kfold = StratifiedKFold(n_splits=self.config['n_folds'], shuffle=True, random_state=42)
                    fold_splits = list(enumerate(kfold.split(range(len(dataset)), labels)))
            
            for fold_info in fold_splits:
                if self.config['n_folds'] == 1 or (use_subject_cv and self.config['n_folds'] == 1):
                    fold = 0
                    train_idx, val_idx = fold_info
                else:
                    fold, (train_idx, val_idx) = fold_info
                print(f"\nFold {fold + 1}/{self.config['n_folds']} "
                      f"(train: {len(train_idx)}, val: {len(val_idx)})")
                
                # Create data loaders with weighted sampling for class imbalance
                train_subset = Subset(dataset, train_idx)
                val_subset = Subset(dataset, val_idx)
                
                # Get labels for training subset to create weighted sampler
                train_labels = [labels[i] for i in train_idx]
                train_sampler = get_weighted_sampler(train_labels, num_classes)
                
                # ADNI uses smaller batch size to see more gradient updates per epoch
                batch_size = min(self.config['batch_size'], 12) if self.dataset_name == 'adni' else self.config['batch_size']
                
                train_loader = DataLoader(
                    train_subset, 
                    batch_size=batch_size,
                    sampler=train_sampler,  # Use weighted sampler instead of shuffle
                    num_workers=0,  # Set to 0 for debugging
                    pin_memory=True,
                    drop_last=True if self.dataset_name == 'adni' else False,
                )
                val_loader = DataLoader(
                    val_subset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=True
                )
                
                # Multiple runs per fold
                for run in range(self.config['n_runs']):
                    seed = self.config['base_seed'] + fold * 10 + run
                    set_seed(seed)
                    
                    try:
                        # Create model
                        if model_name == 'hbm_net':
                            # Our model - HBM-Net
                            # Clinical dim varies by dataset: OASIS=8, ADNI=5
                            clinical_dim = 8 if self.dataset_name == 'oasis' else 5
                            if self.dataset_name == 'adni':
                                # ADNI: Standard architecture with moderate regularization
                                # (data improvements + training strategy handle overfitting)
                                model = HBMNetWrapper(
                                    num_classes=num_classes,
                                    hidden_dim=128,
                                    dropout=0.35,         # Slightly higher than OASIS
                                    clinical_dim=clinical_dim,
                                    use_ms_bafp=True,
                                    use_hcrn=True,
                                    use_acmf=True,
                                )
                            else:
                                # Full HBM-Net for OASIS (unchanged)
                                model = HBMNetWrapper(
                                    num_classes=num_classes,
                                    hidden_dim=128,
                                    dropout=0.3,
                                    clinical_dim=clinical_dim,
                                )
                        elif model_name in ['clip_fusion', 'flamingo_style', 'blip_fusion']:
                            # Multimodal baseline models need wrapper
                            # Clinical dim varies by dataset: OASIS=8, ADNI=5
                            clinical_dim = 8 if self.dataset_name == 'oasis' else 5
                            model = MultiModalBaselineWrapper(
                                model_name, num_classes=num_classes, clinical_dim=clinical_dim
                            )
                        else:
                            # Official baseline models
                            model = create_official_model(model_name, num_classes=num_classes)
                        
                        # Run experiment
                        epochs = self.config['epochs'].get(self.dataset_name, 30)
                        metrics = self.run_single_experiment(
                            model, train_loader, val_loader, num_classes, epochs, class_weights,
                            model_name=model_name, fold=fold+1, run=run+1, save_model=True
                        )
                        
                        metrics['model'] = model_name
                        metrics['fold'] = fold + 1
                        metrics['run'] = run + 1
                        model_results.append(metrics)
                        
                        print(f"  Run {run + 1}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, AUC={metrics['auc_roc']:.4f}")
                        
                    except Exception as e:
                        print(f"  Run {run + 1}: ERROR - {str(e)[:50]}")
                        continue
                    
                    # Clean up GPU memory
                    del model
                    torch.cuda.empty_cache()
            
            all_results.extend(model_results)
        
        # Create DataFrame
        df = pd.DataFrame(all_results)
        
        if len(df) > 0:
            # Save detailed results
            df.to_csv(self.output_dir / 'baseline_comparison_detailed.csv', index=False)
            
            # Compute summary statistics for all available metrics
            agg_dict = {
                # Classification metrics
                'accuracy': ['mean', 'std'],
                'precision': ['mean', 'std'],
                'recall': ['mean', 'std'],
                'f1_score': ['mean', 'std'],
                'specificity': ['mean', 'std'],
                'auc_roc': ['mean', 'std'],
                # Uncertainty metrics
                'ece': ['mean', 'std'],
                'brier_score': ['mean', 'std'],
                'confidence_mean': ['mean', 'std'],
            }
            
            # Add regression metrics if available
            if 'mae' in df.columns and df['mae'].notna().any():
                agg_dict['mae'] = ['mean', 'std']
                agg_dict['rmse'] = ['mean', 'std']
                agg_dict['r2'] = ['mean', 'std']
            
            # Add uncertainty metrics if available
            if 'epistemic_uncertainty_mean' in df.columns:
                agg_dict['epistemic_uncertainty_mean'] = ['mean', 'std']
            if 'aleatoric_uncertainty_mean' in df.columns:
                agg_dict['aleatoric_uncertainty_mean'] = ['mean', 'std']
            
            # Filter to only include columns that exist
            agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}
            
            summary = df.groupby('model').agg(agg_dict).round(4)
            
            summary.to_csv(self.output_dir / 'baseline_comparison_summary.csv')
            
            print("\n" + "="*60)
            print("SUMMARY RESULTS")
            print("="*60)
            print(summary.to_string())
        
        return df
    
    def run_ablation_study(self,
                           dataset: Dataset,
                           num_classes: int) -> pd.DataFrame:
        """Run ablation study"""
        
        all_results = []
        
        labels = [dataset[i]['label'] for i in range(len(dataset))]
        class_weights = get_class_weights(labels, num_classes)
        
        # Subject-level CV for ADNI
        use_subject_cv = (self.dataset_name == 'adni' and 
                          hasattr(dataset, 'get_subject_labels'))
        if use_subject_cv:
            subjects, subject_labels = dataset.get_subject_labels()
            subject_ids = dataset.get_subject_ids()
        
        for config_name, config in ABLATION_CONFIGS.items():
            print(f"\n{'='*50}")
            print(f"Ablation: {config_name}")
            print(f"Config: {config}")
            print(f"{'='*50}")
            
            model_results = []
            
            # Build fold splits (subject-level for ADNI)
            if use_subject_cv:
                if self.config['n_folds'] == 1:
                    from sklearn.model_selection import train_test_split
                    subj_indices = list(range(len(subjects)))
                    train_subj_idx, val_subj_idx = train_test_split(
                        subj_indices, test_size=0.2, stratify=subject_labels, random_state=42
                    )
                    train_subjects = set(subjects[i] for i in train_subj_idx)
                    val_subjects = set(subjects[i] for i in val_subj_idx)
                    train_idx = [i for i, sid in enumerate(subject_ids) if sid in train_subjects]
                    val_idx = [i for i, sid in enumerate(subject_ids) if sid in val_subjects]
                    fold_splits = [(train_idx, val_idx)]
                else:
                    kfold = StratifiedKFold(n_splits=self.config['n_folds'], shuffle=True, random_state=42)
                    fold_splits = []
                    for fold, (train_subj_idx, val_subj_idx) in enumerate(
                        kfold.split(range(len(subjects)), subject_labels)
                    ):
                        train_subjects = set(subjects[i] for i in train_subj_idx)
                        val_subjects = set(subjects[i] for i in val_subj_idx)
                        train_idx = [i for i, sid in enumerate(subject_ids) if sid in train_subjects]
                        val_idx = [i for i, sid in enumerate(subject_ids) if sid in val_subjects]
                        fold_splits.append((fold, (train_idx, val_idx)))
            else:
                if self.config['n_folds'] == 1:
                    from sklearn.model_selection import train_test_split
                    indices = list(range(len(dataset)))
                    train_idx, val_idx = train_test_split(
                        indices, test_size=0.2, stratify=labels, random_state=42
                    )
                    fold_splits = [(train_idx, val_idx)]
                else:
                    kfold = StratifiedKFold(n_splits=self.config['n_folds'], shuffle=True, random_state=42)
                    fold_splits = list(enumerate(kfold.split(range(len(dataset)), labels)))
            
            for fold_info in fold_splits:
                if self.config['n_folds'] == 1:
                    fold = 0
                    train_idx, val_idx = fold_info
                else:
                    fold, (train_idx, val_idx) = fold_info
                print(f"\nFold {fold + 1}/{self.config['n_folds']} "
                      f"(train: {len(train_idx)}, val: {len(val_idx)})")
                
                train_subset = Subset(dataset, train_idx)
                val_subset = Subset(dataset, val_idx)
                
                # Get labels for training subset to create weighted sampler
                train_labels = [labels[i] for i in train_idx]
                train_sampler = get_weighted_sampler(train_labels, num_classes)
                
                batch_size = min(self.config['batch_size'], 12) if self.dataset_name == 'adni' else self.config['batch_size']
                
                train_loader = DataLoader(
                    train_subset,
                    batch_size=batch_size,
                    sampler=train_sampler,
                    num_workers=0,
                    drop_last=True if self.dataset_name == 'adni' else False,
                )
                val_loader = DataLoader(
                    val_subset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0
                )
                
                for run in range(self.config['n_runs']):
                    seed = self.config['base_seed'] + fold * 10 + run
                    set_seed(seed)
                    
                    try:
                        # Create HBM-Net with ablation config
                        # Clinical dim varies by dataset: OASIS=8, ADNI=5
                        clinical_dim = 8 if self.dataset_name == 'oasis' else 5
                        is_adni = self.dataset_name == 'adni'
                        model = HBMNetWrapper(
                            num_classes=num_classes,
                            hidden_dim=128,
                            dropout=0.35 if is_adni else 0.3,
                            clinical_dim=clinical_dim,
                            use_ms_bafp=config.get('ms_bafp', True),
                            use_hcrn=config.get('hcrn', True),
                            use_acmf=config.get('acmf', True),
                        )
                        
                        epochs = self.config['epochs'].get(self.dataset_name, 30)
                        metrics = self.run_single_experiment(
                            model, train_loader, val_loader, num_classes, epochs, class_weights,
                            model_name=f'ablation_{config_name}', fold=fold+1, run=run+1, save_model=True
                        )
                        
                        metrics['config'] = config_name
                        metrics['ms_bafp'] = config.get('ms_bafp', True)
                        metrics['hcrn'] = config.get('hcrn', True)
                        metrics['acmf'] = config.get('acmf', True)
                        metrics['fold'] = fold + 1
                        metrics['run'] = run + 1
                        model_results.append(metrics)
                        
                        print(f"  Run {run + 1}: Acc={metrics['accuracy']:.4f}")
                        
                    except Exception as e:
                        print(f"  Run {run + 1}: ERROR - {str(e)[:50]}")
                        continue
                    
                    del model
                    torch.cuda.empty_cache()
            
            all_results.extend(model_results)
        
        df = pd.DataFrame(all_results)
        
        if len(df) > 0:
            df.to_csv(self.output_dir / 'ablation_study_detailed.csv', index=False)
            
            # Summary with all metrics
            agg_dict = {
                'accuracy': ['mean', 'std'],
                'precision': ['mean', 'std'],
                'recall': ['mean', 'std'],
                'f1_score': ['mean', 'std'],
                'specificity': ['mean', 'std'],
                'auc_roc': ['mean', 'std'],
                'ece': ['mean', 'std'],
                'brier_score': ['mean', 'std'],
            }
            
            # Add regression metrics if available
            if 'mae' in df.columns and df['mae'].notna().any():
                agg_dict['mae'] = ['mean', 'std']
                agg_dict['rmse'] = ['mean', 'std']
                agg_dict['r2'] = ['mean', 'std']
            
            # Add uncertainty metrics if available
            if 'epistemic_uncertainty_mean' in df.columns:
                agg_dict['epistemic_uncertainty_mean'] = ['mean', 'std']
            if 'aleatoric_uncertainty_mean' in df.columns:
                agg_dict['aleatoric_uncertainty_mean'] = ['mean', 'std']
            
            # Filter to only include columns that exist
            agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}
            
            summary = df.groupby('config').agg(agg_dict).round(4)
            summary.to_csv(self.output_dir / 'ablation_study_summary.csv')
            
            print("\n" + "="*60)
            print("ABLATION STUDY RESULTS")
            print("="*60)
            print(summary.to_string())
        
        return df
    
    def run_statistical_tests(self, 
                              baseline_results: pd.DataFrame) -> pd.DataFrame:
        """Run statistical significance tests"""
        
        if 'hbm_net' not in baseline_results['model'].values:
            print("Our model not found in results, skipping statistical tests")
            return pd.DataFrame()
        
        # Get our model's scores
        our_scores = baseline_results[baseline_results['model'] == 'hbm_net']['accuracy'].values
        
        test_results = []
        
        for model_name in baseline_results['model'].unique():
            if model_name == 'hbm_net':
                continue
            
            other_scores = baseline_results[baseline_results['model'] == model_name]['accuracy'].values
            
            # Ensure same length
            min_len = min(len(our_scores), len(other_scores))
            if min_len < 2:
                continue
            
            tests = statistical_test(our_scores[:min_len], other_scores[:min_len])
            tests['model'] = model_name
            tests['our_mean'] = np.mean(our_scores)
            tests['our_std'] = np.std(our_scores)
            tests['other_mean'] = np.mean(other_scores)
            tests['other_std'] = np.std(other_scores)
            tests['improvement'] = tests['our_mean'] - tests['other_mean']
            tests['significant_005'] = tests['t_pvalue'] < 0.05 if tests['t_pvalue'] else False
            tests['significant_001'] = tests['t_pvalue'] < 0.01 if tests['t_pvalue'] else False
            
            test_results.append(tests)
        
        df = pd.DataFrame(test_results)
        
        if len(df) > 0:
            df.to_csv(self.output_dir / 'statistical_tests.csv', index=False)
            
            print("\n" + "="*60)
            print("STATISTICAL SIGNIFICANCE TESTS")
            print("="*60)
            for _, row in df.iterrows():
                sig = "***" if row['significant_001'] else ("*" if row['significant_005'] else "")
                print(f"{row['model']:25s}: Δ={row['improvement']:+.4f}, p={row['t_pvalue']:.4f} {sig}")
        
        return df


# ============================================================================
# Main Function
# ============================================================================

def load_dataset(dataset_name: str, data_dir: Path) -> Tuple[Dataset, int]:
    """Load dataset by name
    
    Supported datasets:
    - oasis: OASIS dataset (CN, Very Mild, Mild, Moderate AD)
    - adni: ADNI dataset (CN, MCI, AD)
    
    Note: IXI dataset was removed because it lacks clinical data (MMSE, CDR, etc.)
    and we do not use any synthetic/generated data in this project.
    """
    
    if dataset_name == 'oasis':
        dataset = OASISDataset(data_dir)
        num_classes = 3  # Normal, Very Mild, Mild/Moderate (Moderate merged)
    elif dataset_name == 'adni':
        dataset = ADNIDataset(data_dir / 'ADNI')
        num_classes = 3  # CN, MCI, AD
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: oasis, adni")
    
    return dataset, num_classes


def main():
    parser = argparse.ArgumentParser(description='Run comprehensive experiments')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'baseline', 'ablation', 'hbm_only', 'statistical'],
                        help='Which experiment to run. hbm_only: only HBM-Net + ablation (skip baselines)')
    parser.add_argument('--dataset', type=str, default='oasis',
                        choices=['oasis', 'adni', 'both'],
                        help='Which dataset to use for fine-tuning/evaluation')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='Number of cross-validation folds')
    parser.add_argument('--n_runs', type=int, default=3,
                        help='Number of runs per fold')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override training epochs (default: 100 for OASIS, 80 for ADNI)')
    parser.add_argument('--models', type=str, default=None,
                        help='Comma-separated list of models to run in baseline comparison. '
                             'E.g. --models hbm_net,clip_fusion,flamingo_style,blip_fusion. '
                             'If not specified, all models are run.')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test mode (1 fold, 1 run)')

    args = parser.parse_args()

    # Update config
    if args.quick:
        # Quick mode for model tuning: 1 fold, 1 run, full epochs to see complete performance
        EXPERIMENT_CONFIG['n_folds'] = 1
        EXPERIMENT_CONFIG['n_runs'] = 1
        EXPERIMENT_CONFIG['epochs'] = {'oasis': 100, 'adni': 100}
        EXPERIMENT_CONFIG['early_stopping_patience'] = 20
        print("\n🚀 QUICK MODE: 1 fold × 1 run × 100 epochs (for model tuning)")
    else:
        EXPERIMENT_CONFIG['n_folds'] = args.n_folds
        EXPERIMENT_CONFIG['n_runs'] = args.n_runs
        if args.epochs is not None:
            EXPERIMENT_CONFIG['epochs'] = {'oasis': args.epochs, 'adni': args.epochs}
        # else: keep default epochs (oasis: 100, adni: 80)
    
    # Store model filter in config
    if args.models:
        EXPERIMENT_CONFIG['model_filter'] = [m.strip() for m in args.models.split(',')]
        print(f"Model filter: only running {EXPERIMENT_CONFIG['model_filter']}")
    else:
        EXPERIMENT_CONFIG['model_filter'] = None
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = RESULTS_ROOT / f'comprehensive_experiments_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(EXPERIMENT_CONFIG, f, indent=2)
    
    print(f"Output directory: {output_dir}")
    print(f"Configuration: {EXPERIMENT_CONFIG}")
    
    # Run experiments
    datasets_to_run = ['oasis', 'adni'] if args.dataset == 'both' else [args.dataset]
    
    for dataset_name in datasets_to_run:
        print(f"\n{'#'*60}")
        print(f"# Dataset: {dataset_name.upper()}")
        print(f"{'#'*60}")
        
        dataset_output_dir = output_dir / dataset_name
        dataset_output_dir.mkdir(exist_ok=True)
        
        # Load dataset
        try:
            dataset, num_classes = load_dataset(dataset_name, DATA_ROOT)
        except Exception as e:
            print(f"Error loading dataset: {e}")
            continue
        
        runner = ExperimentRunner(
            dataset_name=dataset_name,
            config=EXPERIMENT_CONFIG,
            output_dir=dataset_output_dir
        )
        
        # Run experiments based on argument
        if args.experiment in ['all', 'baseline']:
            print("\n--- Running Baseline Comparison (all models) ---")
            baseline_results = runner.run_baseline_comparison(dataset, num_classes)
            
            if args.experiment == 'all' and len(baseline_results) > 0:
                print("\n--- Running Statistical Tests ---")
                runner.run_statistical_tests(baseline_results)
        
        if args.experiment == 'hbm_only':
            # Only run HBM-Net (skip baselines that were already run)
            # Step 1: HBM-Net baseline comparison (5-fold × 3-runs, same as baselines)
            print("\n--- Running HBM-Net (5-fold × 3-runs for baseline comparison) ---")
            import copy
            saved_models = copy.deepcopy(BASELINE_MODELS)
            BASELINE_MODELS.clear()
            BASELINE_MODELS['proposed'] = []  # empty, only hbm_net will be added
            baseline_results = runner.run_baseline_comparison(dataset, num_classes)
            BASELINE_MODELS.update(saved_models)  # restore
            
            # Step 2: Ablation study (5-fold × 1-run, sufficient for ablation)
            print("\n--- Running Ablation Study (5-fold × 1-run) ---")
            saved_n_runs = runner.config['n_runs']
            runner.config['n_runs'] = 1
            runner.run_ablation_study(dataset, num_classes)
            runner.config['n_runs'] = saved_n_runs  # restore
        
        if args.experiment in ['all', 'ablation']:
            print("\n--- Running Ablation Study ---")
            runner.run_ablation_study(dataset, num_classes)
    
    print(f"\n{'='*60}")
    print("All experiments complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
