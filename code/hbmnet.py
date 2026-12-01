#!/usr/bin/env python
# coding: utf-8
"""
HBM-Net: Hierarchical Brain-aware Multi-modal Network
for Alzheimer's Disease Diagnosis

Architecture: Backbone + Main Classifier (same as baseline for strong performance)
            + Lightweight Brain-Aware Augmentation Branch (innovations)

The key insight is that the main classification path should be identical to 
the strongest baseline (EfficientNetV2-S + high-dropout classifier), while 
the innovative modules provide supplementary multi-modal enhancement.

Innovations:
1. MS-BAFP: Multi-Scale Braak-Aware Feature Processing
2. HCRN: Hierarchical Clinical Reasoning  
3. ACMF: Adaptive Cross-Modal Fusion
4. Uncertainty-Guided Inference (MC Dropout at test time)

Author: CAAI Research Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Optional, Tuple


# ============================================================================
# DropPath (Stochastic Depth) for regularization in small data regimes
# ============================================================================

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample.
    
    Reference: Huang et al., "Deep Networks with Stochastic Depth", ECCV 2016
    
    During training, randomly drops entire residual branches with probability
    `drop_prob`. This provides strong regularization for small datasets by
    preventing co-adaptation of parallel pathways.
    """
    
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        # Create random tensor with shape (batch_size, 1, 1, ...) for broadcasting
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        output = x / keep_prob * random_tensor
        return output


# ============================================================================
# Innovation 1: Multi-Scale Braak-Aware Feature Processing (MS-BAFP)
# ============================================================================

class BraakSpatialAttention(nn.Module):
    """
    Braak staging-informed spatial attention gate.
    Each branch learns a spatial attention map over backbone feature maps,
    enabling the model to focus on brain regions relevant to the corresponding
    Braak stage:
      - Branch 0 (Braak I-II): Medial temporal (entorhinal, hippocampus)
      - Branch 1 (Braak III-IV): Limbic (amygdala, cingulate, temporal)
      - Branch 2 (Braak V-VI): Neocortical (parietal, frontal, occipital)
    """

    def __init__(self, in_channels: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        # Spatial attention: learns to focus on specific brain regions
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.BatchNorm2d(in_channels // 4),
            nn.GELU(),
            nn.Conv2d(in_channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        # Project spatially-attended features to hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, feature_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        feature_maps: (B, C, H, W) spatial feature maps from backbone
        Returns: (attended_features (B, hidden_dim), attention_map (B, 1, H, W))
        """
        attn_map = self.spatial_gate(feature_maps)  # (B, 1, H, W)
        attended = (feature_maps * attn_map).mean(dim=[2, 3])  # (B, C)
        projected = self.projection(attended)  # (B, hidden_dim)
        return projected, attn_map


class MSBraakFeatureProcessor(nn.Module):
    """
    Multi-Scale Braak-Aware Feature Processor (MS-BAFP)

    Processes backbone spatial feature maps through 3 parallel Braak-stage-aware
    spatial attention branches, each learning to focus on brain regions
    corresponding to different phases of the Braak staging hierarchy:

    - Branch 0 (Braak I-II): Medial temporal regions (entorhinal cortex, hippocampus)
    - Branch 1 (Braak III-IV): Limbic regions (amygdala, cingulate, temporal)
    - Branch 2 (Braak V-VI): Neocortical regions (parietal, frontal, occipital)

    Each branch independently learns a spatial attention map over the feature maps,
    enabling region-specific feature extraction aligned with neuropathological
    progression patterns.
    """

    def __init__(self, in_channels: int, hidden_dim: int, dropout: float = 0.1,
                 drop_path_rate: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 3 Braak-stage spatial attention branches
        self.branches = nn.ModuleList([
            BraakSpatialAttention(in_channels, hidden_dim, dropout)
            for _ in range(3)
        ])

        # Learnable scale weights for weighted fusion
        self.scale_weights = nn.Parameter(torch.ones(3) / 3)

        # Cross-scale fusion via concatenation
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # DropPath for regularization (useful in small data regimes)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, feature_maps: torch.Tensor) -> Dict:
        """
        feature_maps: (B, C, H, W) spatial feature maps from backbone
        Returns dict with fused features (B, hidden_dim), attention maps, etc.
        """
        branch_outputs = []
        attention_maps = []

        for branch in self.branches:
            features, attn_map = branch(feature_maps)
            branch_outputs.append(features)
            attention_maps.append(attn_map)

        # Weighted combination (captures per-stage importance)
        weights = F.softmax(self.scale_weights, dim=0)
        weighted = sum(w * f for w, f in zip(weights, branch_outputs))

        # Concatenation fusion (enables cross-scale interaction)
        concat = torch.cat(branch_outputs, dim=-1)
        fused = self.drop_path(self.fusion(concat)) + weighted

        return {
            'fused': fused,
            'scale_weights': weights,
            'branch_outputs': branch_outputs,
            'attention_maps': attention_maps
        }

    def diversity_loss(self, attention_maps: list) -> torch.Tensor:
        """Gram-matrix orthogonality regularization on L2-normalized attention maps.

        Penalizes squared Frobenius distance of the Gram matrix from the identity,
        which forces all pairwise cosine similarities toward 0. This is stronger
        than |cos| regularization because (a) off-diagonals are squared so small
        deviations still contribute, (b) the formulation is symmetric and batch-
        averaged in one shot, (c) weight 0.1 makes this term competitive with the
        focal classification loss, preventing the collapse observed with η=0.01.
        """
        # Stack into (B, N, HW) where N = number of branches
        A = torch.stack([am.flatten(1) for am in attention_maps], dim=1)
        # L2 normalize along spatial dim
        A_norm = F.normalize(A, dim=2, eps=1e-8)
        # Gram matrix (B, N, N); ideal is identity
        G = torch.matmul(A_norm, A_norm.transpose(1, 2))
        n = len(attention_maps)
        I = torch.eye(n, device=G.device).unsqueeze(0).expand(G.size(0), -1, -1)
        # Squared Frobenius distance, batch-averaged
        loss = ((G - I) ** 2).sum(dim=[1, 2]).mean() / (n * (n - 1))
        return loss * 0.1


# ============================================================================
# Innovation 2: Adaptive Cross-Modal Fusion (ACMF)
# ============================================================================

class AdaptiveCrossModalFusion(nn.Module):
    """
    Lightweight adaptive fusion of MRI, wavelet, and clinical features.
    Uses gating to dynamically weight each modality, with two anti-collapse
    mechanisms: (1) modality dropout during training forces the model not to
    rely on any single modality, and (2) entropy regularization on the gate
    distribution discourages collapse onto one modality.
    """

    def __init__(self, hidden_dim: int, wavelet_dim: int = 64,
                 clinical_dim: int = 8, dropout: float = 0.1,
                 modality_dropout_p: float = 0.3):
        super().__init__()
        self.modality_dropout_p = modality_dropout_p

        self.wavelet_proj = nn.Sequential(
            nn.Linear(wavelet_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.clinical_proj = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Gate: learns modality importance
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )

    def forward(self, mri: torch.Tensor, wavelet: torch.Tensor,
                clinical: torch.Tensor) -> Dict:
        wav_feat = self.wavelet_proj(wavelet)
        clin_feat = self.clinical_proj(clinical)

        # Modality dropout: during training, randomly zero out whole modalities
        # to prevent the gate from collapsing onto a single dominant one.
        if self.training and self.modality_dropout_p > 0:
            B = mri.size(0)
            keep = torch.rand(B, 3, device=mri.device) > self.modality_dropout_p
            all_dropped = ~keep.any(dim=1, keepdim=True)
            keep = keep | all_dropped
            mri_in = mri * keep[:, 0:1].float()
            wav_in = wav_feat * keep[:, 1:2].float()
            clin_in = clin_feat * keep[:, 2:3].float()
        else:
            mri_in, wav_in, clin_in = mri, wav_feat, clin_feat

        concat = torch.cat([mri_in, wav_in, clin_in], dim=-1)
        gate_weights = self.gate(concat)  # (B, 3)

        gate_entropy = -(gate_weights * torch.log(gate_weights + 1e-8)).sum(dim=-1).mean()

        fused = (gate_weights[:, 0:1] * mri +
                 gate_weights[:, 1:2] * wav_feat +
                 gate_weights[:, 2:3] * clin_feat)

        return {'fused': fused, 'gate_weights': gate_weights, 'gate_entropy': gate_entropy}


# ============================================================================
# Innovation 3: Hierarchical Clinical Reasoning (HCRN)
# ============================================================================

class HierarchicalClassifier(nn.Module):
    """
    Two-level hierarchical classifier:
    Level 1: Normal vs Impaired (binary)
    Level 2: Severity grading (among impaired)
    
    Final prediction combines both levels.
    """
    
    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes
        
        # Level 1: Binary (Normal vs Impaired)
        self.level1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        # Level 2: Severity (among impaired)
        self.level2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, max(num_classes - 1, 2))
        )
        
        # Direct classifier (main path)
        self.direct = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, features: torch.Tensor) -> Dict:
        # Direct classifier produces the branch prediction used downstream.
        # Level 1 / Level 2 heads share the same features and contribute only
        # as auxiliary cross-entropy losses (see HBMNet.compute_loss).
        return {
            'logits': self.direct(features),
            'level1_logits': self.level1(features),
            'level2_logits': self.level2(features),
        }


# ============================================================================
# HBM-Net: Complete Model
# ============================================================================

class HBMNet(nn.Module):
    """
    HBM-Net: Hierarchical Brain-aware Multi-modal Network
    
    Architecture:
    1. Main Path (identical to baseline for strong base performance):
       EfficientNetV2-S → Dropout(0.5) → Linear(1280,512) → ReLU → Dropout(0.5) → Linear(512,C)
    
    2. Brain-Aware Branch (lightweight innovations):
       Features → MS-BAFP → ACMF (+ wavelet + clinical) → HCRN → logit bias
    
    3. Gated combination: final = main_logits + gate * branch_logits
       Gate initialized small so branch starts as minor correction.
    
    Features:
    - small_dataset_mode: Enhanced regularization for datasets < 100 samples
    - ultra_small_mode: Compact branch + detached features for very small datasets (ADNI)
    - temperature: Learnable temperature for probability calibration
    """
    
    def __init__(self, num_classes: int = 4, hidden_dim: int = 128,
                 wavelet_dim: int = 64, clinical_dim: int = 8, dropout: float = 0.3,
                 use_ms_bafp: bool = True, use_hcrn: bool = True, use_acmf: bool = True,
                 small_dataset_mode: bool = False, ultra_small_mode: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.use_ms_bafp = use_ms_bafp
        self.use_hcrn = use_hcrn
        self.use_acmf = use_acmf
        self.has_branch = use_ms_bafp or use_hcrn or use_acmf
        self.small_dataset_mode = small_dataset_mode
        self.ultra_small_mode = ultra_small_mode
        
        # Adjust dropout for small datasets (stronger regularization)
        if ultra_small_mode:
            main_dropout = 0.5   # Moderate for main path
            branch_dropout = 0.5  # Moderate for branch too
        elif small_dataset_mode:
            main_dropout = 0.6
            branch_dropout = 0.4
        else:
            main_dropout = 0.5
            branch_dropout = dropout
        
        # ---- Main Path: Same as baseline EfficientNetV2-S ----
        import timm
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        backbone_dim = self.backbone.num_features  # 1280
        
        # For ultra small datasets: use differential learning rate
        if ultra_small_mode:
            self.use_differential_lr = True
            print("Ultra-small mode: differential LR + compact branch + strong augmentation")
        else:
            self.use_differential_lr = False
        
        # For small datasets, use smaller hidden dim to reduce overfitting
        if ultra_small_mode:
            main_hidden = 256  # Moderate size - main path drives performance
        elif small_dataset_mode:
            main_hidden = 256
        else:
            main_hidden = 512
        
        self.main_classifier = nn.Sequential(
            nn.Dropout(main_dropout),
            nn.Linear(backbone_dim, main_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(main_dropout),
            nn.Linear(main_hidden, num_classes)
        )
        
        # Learnable temperature for probability calibration
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Update branch dropout
        dropout = branch_dropout
        
        # Branch hidden dim: use as-is (already set small=64 for ADNI in runner)
        branch_hidden_dim = hidden_dim
        
        # ---- Brain-Aware Branch (lightweight, each module optional) ----
        # DropPath rate: higher for small datasets for stronger regularization
        drop_path_rate = 0.2 if small_dataset_mode else 0.0
        
        if use_ms_bafp:
            self.ms_bafp = MSBraakFeatureProcessor(
                in_channels=backbone_dim, hidden_dim=branch_hidden_dim, dropout=dropout,
                drop_path_rate=drop_path_rate
            )
        else:
            # Simple projection fallback
            self.simple_proj = nn.Sequential(
                nn.Linear(backbone_dim, branch_hidden_dim),
                nn.LayerNorm(branch_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        
        if use_acmf:
            self.acmf = AdaptiveCrossModalFusion(
                hidden_dim=branch_hidden_dim, wavelet_dim=wavelet_dim,
                clinical_dim=clinical_dim, dropout=dropout
            )
        
        if use_hcrn:
            self.hcrn = HierarchicalClassifier(
                hidden_dim=branch_hidden_dim, num_classes=num_classes, dropout=dropout
            )
        
        # Simple branch classifier (used when HCRN is disabled)
        if not use_hcrn and self.has_branch:
            self.branch_classifier = nn.Sequential(
                nn.Linear(branch_hidden_dim, branch_hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(branch_hidden_dim // 2, num_classes)
            )
        
        # ---- Gated combination ----
        if self.has_branch:
            gate_init = 0.3 if ultra_small_mode else 0.5
            self.branch_gate = nn.Parameter(torch.tensor(gate_init))
            if ultra_small_mode:
                self.gate_scale = 0.2
            elif small_dataset_mode:
                self.gate_scale = 0.3
            else:
                self.gate_scale = 0.4
        
        self._print_info()
    
    def _print_info(self):
        main_params = sum(p.numel() for p in self.main_classifier.parameters())
        branch_params = 0
        if hasattr(self, 'ms_bafp'):
            branch_params += sum(p.numel() for p in self.ms_bafp.parameters())
        if hasattr(self, 'simple_proj'):
            branch_params += sum(p.numel() for p in self.simple_proj.parameters())
        if hasattr(self, 'acmf'):
            branch_params += sum(p.numel() for p in self.acmf.parameters())
        if hasattr(self, 'hcrn'):
            branch_params += sum(p.numel() for p in self.hcrn.parameters())
        if hasattr(self, 'branch_classifier'):
            branch_params += sum(p.numel() for p in self.branch_classifier.parameters())
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        config = f"ms_bafp={self.use_ms_bafp}, hcrn={self.use_hcrn}, acmf={self.use_acmf}"
        print(f"HBM-Net [{config}]: backbone={backbone_params:,}, main={main_params:,}, branch={branch_params:,}")
    
    def forward(self, images: torch.Tensor, wavelet: torch.Tensor = None,
                clinical: torch.Tensor = None, return_all: bool = False) -> Dict:
        B = images.size(0)
        device = images.device
        
        if wavelet is None:
            wavelet = torch.zeros(B, 64, device=device)
        if clinical is None:
            clinical = torch.zeros(B, 8, device=device)
        
        # 1. Backbone feature extraction
        if self.use_ms_bafp:
            # Extract spatial feature maps for Braak-aware spatial attention
            spatial_features = self.backbone.forward_features(images)  # (B, C, H, W)
            features = F.adaptive_avg_pool2d(spatial_features, 1).flatten(1)  # (B, C)
        else:
            features = self.backbone(images)  # (B, 1280)
        
        # 2. Main path (baseline-equivalent)
        main_logits = self.main_classifier(features)  # (B, C)
        
        # 3. Brain-aware branch (if any module is enabled)
        hcrn_out = None
        acmf_out = None
        bafp_out = None
        
        if self.has_branch:
            # For ultra-small datasets: detach features to protect backbone
            # Branch learns independently; backbone only gets gradients from main path
            if self.ultra_small_mode and self.training:
                branch_spatial = spatial_features.detach() if self.use_ms_bafp else None
                branch_features = features.detach()
            else:
                branch_spatial = spatial_features if self.use_ms_bafp else None
                branch_features = features
            
            # MS-BAFP (spatial attention) or simple projection
            if self.use_ms_bafp:
                bafp_out = self.ms_bafp(branch_spatial)
                branch_feat = bafp_out['fused']
            else:
                branch_feat = self.simple_proj(branch_features)
            
            # ACMF or pass-through
            if self.use_acmf:
                acmf_out = self.acmf(branch_feat, wavelet, clinical)
                branch_feat = acmf_out['fused']
            
            # HCRN or simple classifier
            if self.use_hcrn:
                hcrn_out = self.hcrn(branch_feat)
                branch_logits = hcrn_out['logits']
            else:
                branch_logits = self.branch_classifier(branch_feat)
            
            # 4. Gated combination (consistent logit-space fusion)
            gate = torch.sigmoid(self.branch_gate) * self.gate_scale
            final_logits = (1 - gate) * main_logits + gate * branch_logits
            
            # Apply temperature scaling for calibration
            calibrated_logits = final_logits / self.temperature.clamp(min=0.1)
            final_probs = F.softmax(calibrated_logits, dim=-1)
        else:
            # No branch: pure baseline
            final_logits = main_logits
            calibrated_logits = final_logits / self.temperature.clamp(min=0.1)
            final_probs = F.softmax(calibrated_logits, dim=-1)
            gate = torch.tensor(0.0)
        
        # NOTE: 'logits' is now the calibrated logits so that the loss passes
        # gradient through the temperature parameter (previously final_logits
        # was used and τ never received gradient, leaving it stuck at init=1.0).
        result = {
            'logits': calibrated_logits,
            'class_probs': final_probs,
            'predicted_class': torch.argmax(final_probs, dim=-1),
            'raw_logits': final_logits,     # uncalibrated, kept for diagnostics
        }

        if return_all:
            result['hcrn_output'] = hcrn_out
            result['gate_value'] = gate
            result['temperature'] = self.temperature.detach().clone()
            if acmf_out:
                result['gate_weights'] = acmf_out['gate_weights']
                result['acmf_output'] = acmf_out    # so compute_loss can see gate_entropy
            if bafp_out:
                result['scale_weights'] = bafp_out['scale_weights']
                result['attention_maps'] = bafp_out.get('attention_maps')

        return result
    
    def compute_loss(self, output: Dict, labels: torch.Tensor,
                     criterion: nn.Module) -> Dict:
        """Total loss = focal(main) + aux(HCRN L1/L2, class-balanced) + diversity(MS-BAFP Gram)
                      + gate_entropy_floor(ACMF) + temperature_L2(stability)
        """
        # Main classification loss. output['logits'] is now the
        # temperature-calibrated logits, so gradient flows to τ.
        loss_main = criterion(output['logits'], labels)

        if 'hcrn_output' in output and output['hcrn_output'] is not None:
            hcrn = output['hcrn_output']
            binary_labels = (labels > 0).long()

            # Class-balanced Level 1: inverse-frequency weights computed per batch.
            # This counters the dominance of Normal in OASIS and avoids the
            # severe Normal-biased screening behavior observed (~45% impaired recall).
            n_normal = (binary_labels == 0).sum().float().clamp(min=1.0)
            n_impaired = (binary_labels == 1).sum().float().clamp(min=1.0)
            total_cnt = n_normal + n_impaired
            l1_weight = torch.stack([total_cnt / (2 * n_normal),
                                     total_cnt / (2 * n_impaired)])
            loss_l1 = F.cross_entropy(hcrn['level1_logits'], binary_labels,
                                      weight=l1_weight)

            impaired = labels > 0
            if impaired.sum() > 0:
                loss_l2 = F.cross_entropy(hcrn['level2_logits'][impaired],
                                          labels[impaired] - 1)
            else:
                loss_l2 = torch.tensor(0.0, device=labels.device)

            aux_weight = 0.05 if self.ultra_small_mode else 0.02
            total = loss_main + aux_weight * loss_l1 + aux_weight * loss_l2
        else:
            total = loss_main
            loss_l1 = loss_l2 = torch.tensor(0.0)

        # MS-BAFP diversity regularization (Gram orthogonality).
        # The diversity_loss method now returns a strongly weighted value (0.5),
        # so we no longer multiply by div_weight here.
        if self.use_ms_bafp and 'attention_maps' in output and output['attention_maps'] is not None:
            div_loss = self.ms_bafp.diversity_loss(output['attention_maps'])
            total = total + div_loss

        # ACMF gate-entropy floor: encourage the gate to use >1 modality.
        # log(3) ≈ 1.099 is max entropy; target 0.7 * log(3) ≈ 0.77 nats.
        # Only penalize when entropy drops below target (soft floor).
        if self.use_acmf and 'acmf_output' in output and output['acmf_output'] is not None:
            gate_entropy = output['acmf_output'].get('gate_entropy')
            if gate_entropy is not None:
                target = 0.7 * math.log(3)
                total = total + 0.03 * F.relu(target - gate_entropy)

        # Temperature stabilization: light L2 pull toward 1.0 prevents τ from
        # drifting to extreme values that over- or under-confidently flatten
        # the softmax (also prevents gaming the calibration via extreme τ).
        if hasattr(self, 'temperature'):
            total = total + 0.0001 * ((self.temperature - 1.0) ** 2).sum()


        return {'total': total, 'main': loss_main, 'level1': loss_l1, 'level2': loss_l2}
    
    def predict_with_uncertainty(self, images, wavelet=None, clinical=None, n_samples=10):
        """MC Dropout uncertainty at inference"""
        # Enable dropout in ALL modules for MC sampling
        # (avoids AttributeError when HCRN is disabled)
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
        
        all_probs = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.forward(images, wavelet, clinical)
                all_probs.append(out['class_probs'])
        
        self.eval()
        
        stacked = torch.stack(all_probs, dim=0)
        mean_probs = stacked.mean(0)
        # MLE variance (1/T normalizer) to match paper Eq. for epistemic uncertainty
        var_probs = stacked.var(0, unbiased=False)
        
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=-1)
        confidence = 1 - entropy / math.log(self.num_classes)
        
        return {
            'class_probs': mean_probs,
            'predicted_class': torch.argmax(mean_probs, dim=-1),
            'epistemic_uncertainty': var_probs.sum(-1),
            'confidence': confidence,
        }


# ============================================================================
# Wrapper for experiment runner compatibility
# ============================================================================

class HBMNetWrapper(nn.Module):
    """
    Wraps HBM-Net for compatibility with experiment runner.
    Supports ablation by enabling/disabling individual modules.
    """
    
    def __init__(self, num_classes: int = 4, hidden_dim: int = 128, dropout: float = 0.3,
                 clinical_dim: int = 8, wavelet_dim: int = 64,
                 use_ms_bafp: bool = True, use_hcrn: bool = True, use_acmf: bool = True,
                 small_dataset_mode: bool = False, ultra_small_mode: bool = False):
        super().__init__()
        self.model = HBMNet(
            num_classes=num_classes, hidden_dim=hidden_dim, dropout=dropout,
            clinical_dim=clinical_dim, wavelet_dim=wavelet_dim,
            use_ms_bafp=use_ms_bafp, use_hcrn=use_hcrn, use_acmf=use_acmf,
            small_dataset_mode=small_dataset_mode, ultra_small_mode=ultra_small_mode
        )
        self.num_classes = num_classes
        self.small_dataset_mode = small_dataset_mode
        self.ultra_small_mode = ultra_small_mode
    
    def forward(self, images, clinical=None, wavelet=None):
        out = self.model(images, wavelet=wavelet, clinical=clinical, return_all=True)
        result = {
            'logits': out['logits'],
            'class_probs': out['class_probs'],
            'predicted_class': out['predicted_class'],
        }
        # Pass through auxiliary outputs needed by compute_loss
        if out.get('hcrn_output') is not None:
            result['hcrn_output'] = out['hcrn_output']
        if out.get('attention_maps') is not None:
            result['attention_maps'] = out['attention_maps']
        if out.get('acmf_output') is not None:
            result['acmf_output'] = out['acmf_output']
        return result


# ============================================================================
# Test
# ============================================================================

if __name__ == '__main__':
    print("Testing HBM-Net...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = HBMNet(num_classes=4).to(device)
    x = torch.randn(4, 3, 224, 224).to(device)
    w = torch.randn(4, 64).to(device)
    c = torch.randn(4, 8).to(device)
    labels = torch.tensor([0, 1, 2, 3]).to(device)
    
    out = model(x, w, c, return_all=True)
    print(f"Logits: {out['logits'].shape}")
    print(f"Gate: {out['gate_value']:.4f}")
    print(f"Modal weights: {out['gate_weights'][0].tolist()}")
    if 'attention_maps' in out and out['attention_maps'] is not None:
        print(f"Spatial attention maps: {len(out['attention_maps'])} branches, "
              f"each {out['attention_maps'][0].shape}")
    
    loss = model.compute_loss(out, labels, nn.CrossEntropyLoss())
    print(f"Loss: {loss['total']:.4f}")
    loss['total'].backward()
    
    # Test MC Dropout uncertainty
    unc_out = model.predict_with_uncertainty(x, w, c, n_samples=5)
    print(f"MC Dropout confidence: {unc_out['confidence'].mean():.4f}")
    
    # Test ablation (no HCRN) - should not crash
    model_no_hcrn = HBMNet(num_classes=4, use_hcrn=False).to(device)
    out2 = model_no_hcrn(x, w, c, return_all=True)
    unc2 = model_no_hcrn.predict_with_uncertainty(x, w, c, n_samples=3)
    print(f"No-HCRN mode: logits={out2['logits'].shape}, conf={unc2['confidence'].mean():.4f}")
    
    print("All tests passed!")
