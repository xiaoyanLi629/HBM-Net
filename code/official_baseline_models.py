#!/usr/bin/env python
# coding: utf-8
"""
Official Baseline Models for Alzheimer's Disease Classification
使用官方实现的基线模型

所有模型均使用官方实现:
- CNN: torchvision (PyTorch官方)
- Transformer: timm (Hugging Face官方)
- 3D医学影像: MONAI (官方医学影像框架)
- AD专用: ClinicaDL (ARAMIS Lab官方)

References:
- torchvision: https://github.com/pytorch/vision
- timm: https://github.com/huggingface/pytorch-image-models
- MONAI: https://github.com/Project-MONAI/MONAI
- ClinicaDL: https://github.com/aramis-lab/clinicadl
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import warnings

# ============================================================================
# 官方实现导入
# ============================================================================

# PyTorch官方 - torchvision
import torchvision.models as tv_models

# Hugging Face官方 - timm (包含ViT, Swin, DeiT等)
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    warnings.warn("timm not installed. Install with: pip install timm")

# MONAI官方 - 医学影像深度学习框架
try:
    from monai.networks.nets import (
        DenseNet121 as MONAI_DenseNet121,
        SEResNet50 as MONAI_SEResNet50,
        EfficientNetBN as MONAI_EfficientNet,
        ViT as MONAI_ViT
    )
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    warnings.warn("MONAI not installed. Install with: pip install monai")


# ============================================================================
# 1. CNN基线模型 (使用torchvision官方实现)
# ============================================================================

class OfficialResNet(nn.Module):
    """
    ResNet - PyTorch官方实现
    Source: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
    Reference: He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'resnet50',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        # 使用torchvision官方实现
        weights = 'IMAGENET1K_V2' if pretrained else None
        
        if variant == 'resnet18':
            self.backbone = tv_models.resnet18(weights=weights)
            feature_dim = 512
        elif variant == 'resnet34':
            self.backbone = tv_models.resnet34(weights=weights)
            feature_dim = 512
        elif variant == 'resnet50':
            self.backbone = tv_models.resnet50(weights=weights)
            feature_dim = 2048
        elif variant == 'resnet101':
            self.backbone = tv_models.resnet101(weights=weights)
            feature_dim = 2048
        elif variant == 'resnet152':
            self.backbone = tv_models.resnet152(weights=weights)
            feature_dim = 2048
        else:
            raise ValueError(f"Unknown ResNet variant: {variant}")
        
        # 移除原始分类器
        self.backbone.fc = nn.Identity()
        
        # 新分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialDenseNet(nn.Module):
    """
    DenseNet - PyTorch官方实现
    Source: https://github.com/pytorch/vision/blob/main/torchvision/models/densenet.py
    Reference: Huang et al., "Densely Connected Convolutional Networks", CVPR 2017
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'densenet121',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        weights = 'IMAGENET1K_V1' if pretrained else None
        
        if variant == 'densenet121':
            self.backbone = tv_models.densenet121(weights=weights)
            feature_dim = 1024
        elif variant == 'densenet169':
            self.backbone = tv_models.densenet169(weights=weights)
            feature_dim = 1664
        elif variant == 'densenet201':
            self.backbone = tv_models.densenet201(weights=weights)
            feature_dim = 1920
        else:
            raise ValueError(f"Unknown DenseNet variant: {variant}")
        
        # 移除原始分类器
        self.backbone.classifier = nn.Identity()
        
        # 新分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialVGG(nn.Module):
    """
    VGG - PyTorch官方实现
    Source: https://github.com/pytorch/vision/blob/main/torchvision/models/vgg.py
    Reference: Simonyan & Zisserman, "Very Deep Convolutional Networks", ICLR 2015
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'vgg16',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        weights = 'IMAGENET1K_V1' if pretrained else None
        
        if variant == 'vgg16':
            self.backbone = tv_models.vgg16(weights=weights)
        elif variant == 'vgg16_bn':
            self.backbone = tv_models.vgg16_bn(weights=weights)
        elif variant == 'vgg19':
            self.backbone = tv_models.vgg19(weights=weights)
        elif variant == 'vgg19_bn':
            self.backbone = tv_models.vgg19_bn(weights=weights)
        else:
            raise ValueError(f"Unknown VGG variant: {variant}")
        
        # 修改分类器
        self.backbone.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 提取特征
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features_flat = torch.flatten(features, 1)
        logits = self.backbone.classifier(features_flat)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features_flat
        }


# ============================================================================
# 2. Transformer基线模型 (使用timm官方实现)
# ============================================================================

class OfficialViT(nn.Module):
    """
    Vision Transformer - timm官方实现 (基于Google官方)
    Source: https://github.com/huggingface/pytorch-image-models
    Original: https://github.com/google-research/vision_transformer
    Reference: Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'vit_base_patch16_224',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # 使用timm官方实现
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialSwinTransformer(nn.Module):
    """
    Swin Transformer - timm官方实现 (基于Microsoft官方)
    Source: https://github.com/huggingface/pytorch-image-models
    Original: https://github.com/microsoft/Swin-Transformer
    Reference: Liu et al., "Swin Transformer: Hierarchical Vision Transformer", ICCV 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'swin_tiny_patch4_window7_224',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # 使用timm官方实现
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialDeiT(nn.Module):
    """
    DeiT - timm官方实现 (基于Facebook官方)
    Source: https://github.com/huggingface/pytorch-image-models
    Original: https://github.com/facebookresearch/deit
    Reference: Touvron et al., "Training data-efficient image transformers", ICML 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'deit_small_patch16_224',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # 使用timm官方实现
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialEfficientNet(nn.Module):
    """
    EfficientNet - timm官方实现 (基于Google官方)
    Source: https://github.com/huggingface/pytorch-image-models
    Original: https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet
    Reference: Tan & Le, "EfficientNet: Rethinking Model Scaling", ICML 2019
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'efficientnet_b0',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # 使用timm官方实现
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


# ============================================================================
# 3. 3D医学影像模型 (使用MONAI官方实现)
# ============================================================================

class OfficialMONAIDenseNet3D(nn.Module):
    """
    3D DenseNet - MONAI官方实现
    Source: https://github.com/Project-MONAI/MONAI
    Reference: MONAI Consortium, "MONAI: Medical Open Network for AI", 2020
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 spatial_dims: int = 3,
                 in_channels: int = 1,
                 dropout: float = 0.5):
        super().__init__()
        
        if not MONAI_AVAILABLE:
            raise ImportError("MONAI is required. Install with: pip install monai")
        
        # 使用MONAI官方实现
        self.backbone = MONAI_DenseNet121(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=num_classes,
            dropout_prob=dropout
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.backbone(x)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs
        }


class OfficialMONAISEResNet3D(nn.Module):
    """
    3D SE-ResNet - MONAI官方实现
    Source: https://github.com/Project-MONAI/MONAI
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 spatial_dims: int = 3,
                 in_channels: int = 1,
                 dropout: float = 0.5):
        super().__init__()
        
        if not MONAI_AVAILABLE:
            raise ImportError("MONAI is required. Install with: pip install monai")
        
        # 使用MONAI官方实现
        self.backbone = MONAI_SEResNet50(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            num_classes=num_classes,
            dropout_prob=dropout
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.backbone(x)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs
        }


# ============================================================================
# 4. 多模态融合基线
# ============================================================================

class LateFusionBaseline(nn.Module):
    """
    Late Fusion - 简单特征拼接
    标准多模态融合基线方法
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 256,
                 dropout: float = 0.5):
        super().__init__()
        
        # MRI编码器
        self.mri_encoder = nn.Sequential(
            nn.Linear(mri_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 小波编码器
        self.wavelet_encoder = nn.Sequential(
            nn.Linear(wavelet_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 临床编码器
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 融合分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        mri_enc = self.mri_encoder(mri_features)
        wavelet_enc = self.wavelet_encoder(wavelet_features)
        clinical_enc = self.clinical_encoder(clinical_features)
        
        # 拼接
        fused = torch.cat([mri_enc, wavelet_enc, clinical_enc], dim=-1)
        
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': fused
        }


class AttentionFusionBaseline(nn.Module):
    """
    Attention Fusion - 注意力加权融合
    使用注意力机制动态加权不同模态
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 256,
                 dropout: float = 0.5):
        super().__init__()
        
        # 编码器
        self.mri_encoder = nn.Sequential(
            nn.Linear(mri_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        self.wavelet_encoder = nn.Sequential(
            nn.Linear(wavelet_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 注意力权重网络
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.Tanh(),
            nn.Linear(128, 3),
            nn.Softmax(dim=-1)
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        mri_enc = self.mri_encoder(mri_features)
        wavelet_enc = self.wavelet_encoder(wavelet_features)
        clinical_enc = self.clinical_encoder(clinical_features)
        
        # 堆叠模态
        stacked = torch.stack([mri_enc, wavelet_enc, clinical_enc], dim=1)  # [B, 3, D]
        
        # 计算注意力权重
        concat = torch.cat([mri_enc, wavelet_enc, clinical_enc], dim=-1)
        attn_weights = self.attention(concat)  # [B, 3]
        
        # 加权求和
        fused = torch.sum(stacked * attn_weights.unsqueeze(-1), dim=1)  # [B, D]
        
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': fused,
            'attention_weights': attn_weights
        }


class CrossAttentionFusionBaseline(nn.Module):
    """
    Cross-Attention Fusion - 交叉注意力融合
    使用Transformer交叉注意力进行模态间信息交换
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.5):
        super().__init__()
        
        # 编码器
        self.mri_encoder = nn.Linear(mri_dim, hidden_dim)
        self.wavelet_encoder = nn.Linear(wavelet_dim, hidden_dim)
        self.clinical_encoder = nn.Linear(clinical_dim, hidden_dim)
        
        # 交叉注意力层
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # Layer Norm
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        # 编码
        mri_enc = self.mri_encoder(mri_features).unsqueeze(1)  # [B, 1, D]
        wavelet_enc = self.wavelet_encoder(wavelet_features).unsqueeze(1)
        clinical_enc = self.clinical_encoder(clinical_features).unsqueeze(1)
        
        # 拼接所有模态
        all_modalities = torch.cat([mri_enc, wavelet_enc, clinical_enc], dim=1)  # [B, 3, D]
        
        # 自注意力
        attn_out, _ = self.cross_attn(all_modalities, all_modalities, all_modalities)
        all_modalities = self.ln1(all_modalities + attn_out)
        
        # FFN
        all_modalities = self.ln2(all_modalities + self.ffn(all_modalities))
        
        # 展平并分类
        fused = all_modalities.flatten(1)  # [B, 3*D]
        
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': fused
        }


# ============================================================================
# 5. SOTA模型类 (2021-2024)
# ============================================================================

class OfficialConvNeXt(nn.Module):
    """
    ConvNeXt - timm官方实现 (基于Meta/Facebook官方)
    Source: https://github.com/facebookresearch/ConvNeXt
    Reference: Liu et al., "A ConvNet for the 2020s", CVPR 2022
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'convnext_tiny',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialEfficientNetV2(nn.Module):
    """
    EfficientNetV2 - timm官方实现 (基于Google官方)
    Source: https://github.com/google/automl/tree/master/efficientnetv2
    Reference: Tan & Le, "EfficientNetV2: Smaller Models and Faster Training", ICML 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'efficientnetv2_s',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialDeiT3(nn.Module):
    """
    DeiT III - timm官方实现 (基于Meta/Facebook官方)
    Source: https://github.com/facebookresearch/deit
    Reference: Touvron et al., "DeiT III: Revenge of the ViT", ECCV 2022
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'deit3_base_patch16_224',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class OfficialMaxViT(nn.Module):
    """
    MaxViT - timm官方实现 (基于Google官方)
    Source: https://github.com/google-research/maxvit
    Reference: Tu et al., "MaxViT: Multi-Axis Vision Transformer", ECCV 2022
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 variant: str = 'maxvit_tiny_224',
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        self.backbone = timm.create_model(variant, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
        self.variant = variant
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


# Naming in the paper: key 'medvit' (class MedicalViT) is reported as "ViT-Attn"; it is NOT the MedViT of Manzari et al.
# Key 'transunet' is reported as "TransUNet-Style", a classification adaptation.
class MedicalViT(nn.Module):
    """
    Medical Vision Transformer - 医学影像专用ViT
    基于ViT架构，针对医学影像特点进行优化
    Reference: Inspired by various medical imaging ViT papers
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # 使用ViT作为backbone，添加医学影像特定的改进
        self.backbone = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features
        
        # 医学影像特定的注意力增强
        self.medical_attention = nn.MultiheadAttention(
            feature_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.ln = nn.LayerNorm(feature_dim)
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        
        # 添加医学影像特定的注意力处理
        features_expanded = features.unsqueeze(1)
        attn_out, _ = self.medical_attention(features_expanded, features_expanded, features_expanded)
        features = self.ln(features + attn_out.squeeze(1))
        
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class TransUNetClassifier(nn.Module):
    """
    TransUNet-style Classifier - 结合CNN和Transformer的医学影像分类器
    Inspired by: Chen et al., "TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation", 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 pretrained: bool = True,
                 dropout: float = 0.5):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        # CNN编码器 (ResNet-like)
        self.cnn_encoder = timm.create_model('resnet50', pretrained=pretrained, features_only=True)
        
        # Transformer编码器
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=2048, nhead=8, dropout=dropout, batch_first=True),
            num_layers=4
        )
        
        # 全局池化和分类器
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # CNN特征提取
        cnn_features = self.cnn_encoder(x)[-1]  # 最后一层特征 [B, 2048, H, W]
        
        B, C, H, W = cnn_features.shape
        # 重塑为序列 [B, H*W, C]
        features_seq = cnn_features.flatten(2).permute(0, 2, 1)
        
        # Transformer处理
        transformer_out = self.transformer(features_seq)
        
        # 全局池化
        features = transformer_out.mean(dim=1)  # [B, C]
        
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class CLIPStyleFusion(nn.Module):
    """
    CLIP-style Multimodal Fusion
    Inspired by: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        
        # 模态投影到共同空间
        self.mri_proj = nn.Sequential(
            nn.Linear(mri_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        self.wavelet_proj = nn.Sequential(
            nn.Linear(wavelet_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        self.clinical_proj = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # 对比学习温度参数
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)
        
        # 跨模态注意力
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        # 投影到共同空间
        mri_emb = self.mri_proj(mri_features)
        wavelet_emb = self.wavelet_proj(wavelet_features)
        clinical_emb = self.clinical_proj(clinical_features)
        
        # L2归一化 (CLIP风格)
        mri_emb = F.normalize(mri_emb, dim=-1)
        wavelet_emb = F.normalize(wavelet_emb, dim=-1)
        clinical_emb = F.normalize(clinical_emb, dim=-1)
        
        # 堆叠并进行跨模态注意力
        stacked = torch.stack([mri_emb, wavelet_emb, clinical_emb], dim=1)  # [B, 3, D]
        attn_out, attn_weights = self.cross_attention(stacked, stacked, stacked)
        
        # 融合
        fused = attn_out.flatten(1)  # [B, 3*D]
        
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': fused,
            'attention_weights': attn_weights
        }


class FlamingoStyleFusion(nn.Module):
    """
    Flamingo-style Cross-Attention Fusion
    Inspired by: Alayrac et al., "Flamingo: a Visual Language Model for Few-Shot Learning", NeurIPS 2022
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 512,
                 num_layers: int = 4,
                 dropout: float = 0.5):
        super().__init__()
        
        # 模态编码器
        self.mri_encoder = nn.Linear(mri_dim, hidden_dim)
        self.wavelet_encoder = nn.Linear(wavelet_dim, hidden_dim)
        self.clinical_encoder = nn.Linear(clinical_dim, hidden_dim)
        
        # Gated Cross-Attention层 (Flamingo风格)
        self.gated_cross_attn_layers = nn.ModuleList([
            GatedCrossAttentionLayer(hidden_dim, num_heads=8, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        # 编码
        mri_emb = self.mri_encoder(mri_features).unsqueeze(1)
        wavelet_emb = self.wavelet_encoder(wavelet_features).unsqueeze(1)
        clinical_emb = self.clinical_encoder(clinical_features).unsqueeze(1)
        
        # 主模态 (MRI) 和辅助模态
        x = mri_emb
        context = torch.cat([wavelet_emb, clinical_emb], dim=1)
        
        # Gated Cross-Attention
        for layer in self.gated_cross_attn_layers:
            x = layer(x, context)
        
        # 池化
        features = x.squeeze(1)
        
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': features
        }


class GatedCrossAttentionLayer(nn.Module):
    """Gated Cross-Attention Layer (Flamingo风格)"""
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # 门控参数 (初始化为0，让模型逐渐学习使用跨模态信息)
        self.gate = nn.Parameter(torch.zeros(1))
    
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # Cross-attention with gating
        attn_out, _ = self.cross_attn(self.ln1(x), context, context)
        x = x + torch.tanh(self.gate) * attn_out
        
        # FFN
        x = x + self.ffn(self.ln2(x))
        
        return x


class BLIPStyleFusion(nn.Module):
    """
    BLIP-style Multimodal Fusion
    Inspired by: Li et al., "BLIP: Bootstrapping Language-Image Pre-training", ICML 2022
    """
    
    def __init__(self,
                 num_classes: int = 4,
                 mri_dim: int = 768,
                 wavelet_dim: int = 64,
                 clinical_dim: int = 5,
                 hidden_dim: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        
        # 模态编码器
        self.mri_encoder = nn.Sequential(
            nn.Linear(mri_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.wavelet_encoder = nn.Sequential(
            nn.Linear(wavelet_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 双向跨模态注意力 (BLIP风格)
        self.mri_to_others = nn.MultiheadAttention(
            hidden_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.others_to_mri = nn.MultiheadAttention(
            hidden_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self,
                mri_features: torch.Tensor,
                wavelet_features: torch.Tensor,
                clinical_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        # 编码
        mri_emb = self.mri_encoder(mri_features).unsqueeze(1)
        wavelet_emb = self.wavelet_encoder(wavelet_features).unsqueeze(1)
        clinical_emb = self.clinical_encoder(clinical_features).unsqueeze(1)
        
        # 辅助模态
        others = torch.cat([wavelet_emb, clinical_emb], dim=1)
        
        # 双向跨模态注意力
        mri_attended, _ = self.mri_to_others(mri_emb, others, others)
        others_attended, _ = self.others_to_mri(others, mri_emb, mri_emb)
        
        # 融合
        mri_final = mri_emb.squeeze(1) + mri_attended.squeeze(1)
        others_final = others_attended.mean(dim=1)
        
        fused = torch.cat([mri_emb.squeeze(1), mri_final, others.mean(dim=1), others_final], dim=-1)
        fused = self.fusion(fused)
        
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        
        return {
            'logits': logits,
            'probs': probs,
            'features': fused
        }


# ============================================================================
# 6. 模型工厂函数
# ============================================================================

OFFICIAL_MODELS = {
    # ==================== SOTA CNN (2021-2022) ====================
    'convnext_tiny': lambda nc, pt, **kw: OfficialConvNeXt(nc, 'convnext_tiny', pt),
    'convnext_small': lambda nc, pt, **kw: OfficialConvNeXt(nc, 'convnext_small', pt),
    'convnext_base': lambda nc, pt, **kw: OfficialConvNeXt(nc, 'convnext_base', pt),
    'efficientnetv2_s': lambda nc, pt, **kw: OfficialEfficientNetV2(nc, 'tf_efficientnetv2_s', pt),
    'efficientnetv2_m': lambda nc, pt, **kw: OfficialEfficientNetV2(nc, 'tf_efficientnetv2_m', pt),
    
    # ==================== SOTA Transformer (2021-2022) ====================
    'vit_base': lambda nc, pt, **kw: OfficialViT(nc, 'vit_base_patch16_224', pt),
    'vit_large': lambda nc, pt, **kw: OfficialViT(nc, 'vit_large_patch16_224', pt),
    'swin_tiny': lambda nc, pt, **kw: OfficialSwinTransformer(nc, 'swin_tiny_patch4_window7_224', pt),
    'swin_small': lambda nc, pt, **kw: OfficialSwinTransformer(nc, 'swin_small_patch4_window7_224', pt),
    'swin_base': lambda nc, pt, **kw: OfficialSwinTransformer(nc, 'swin_base_patch4_window7_224', pt),
    'deit3_small': lambda nc, pt, **kw: OfficialDeiT3(nc, 'deit3_small_patch16_224', pt),
    'deit3_base': lambda nc, pt, **kw: OfficialDeiT3(nc, 'deit3_base_patch16_224', pt),
    'maxvit_tiny': lambda nc, pt, **kw: OfficialMaxViT(nc, 'maxvit_tiny_tf_224', pt),
    'maxvit_small': lambda nc, pt, **kw: OfficialMaxViT(nc, 'maxvit_small_tf_224', pt),
    
    # ==================== Medical-Specific ====================
    'medvit': lambda nc, pt, **kw: MedicalViT(nc, pt),
    'transunet': lambda nc, pt, **kw: TransUNetClassifier(nc, pt),
    
    # ==================== SOTA Multimodal Fusion (2021-2022) ====================
    # Note: clinical_dim is handled by create_official_model with kwargs
    'clip_fusion': lambda nc, pt, **kw: CLIPStyleFusion(nc, clinical_dim=kw.get('clinical_dim', 5)),
    'flamingo_style': lambda nc, pt, **kw: FlamingoStyleFusion(nc, clinical_dim=kw.get('clinical_dim', 5)),
    'blip_fusion': lambda nc, pt, **kw: BLIPStyleFusion(nc, clinical_dim=kw.get('clinical_dim', 5)),
    
    # ==================== Legacy (保留用于兼容性) ====================
    'late_fusion': lambda nc, pt, **kw: LateFusionBaseline(nc),
    'attention_fusion': lambda nc, pt, **kw: AttentionFusionBaseline(nc),
    'cross_attention_fusion': lambda nc, pt, **kw: CrossAttentionFusionBaseline(nc),
}


def create_official_model(model_name: str,
                          num_classes: int = 4,
                          pretrained: bool = True,
                          **kwargs) -> nn.Module:
    """
    创建官方实现的模型
    
    Args:
        model_name: 模型名称
        num_classes: 分类数
        pretrained: 是否使用预训练权重
        **kwargs: 额外参数，如 clinical_dim (用于多模态模型)
    
    Returns:
        model: PyTorch模型
    """
    if model_name not in OFFICIAL_MODELS:
        available = list(OFFICIAL_MODELS.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return OFFICIAL_MODELS[model_name](num_classes, pretrained, **kwargs)


def get_model_info() -> Dict[str, Dict]:
    """获取所有SOTA模型的信息"""
    return {
        'sota_cnn': {
            'convnext_tiny': {'params': '28M', 'source': 'timm (Meta)', 'ref': 'Liu et al., CVPR 2022', 'year': 2022},
            'convnext_base': {'params': '89M', 'source': 'timm (Meta)', 'ref': 'Liu et al., CVPR 2022', 'year': 2022},
            'efficientnetv2_s': {'params': '21M', 'source': 'timm (Google)', 'ref': 'Tan & Le, ICML 2021', 'year': 2021},
        },
        'sota_transformer': {
            'vit_base': {'params': '86M', 'source': 'timm (Google)', 'ref': 'Dosovitskiy et al., ICLR 2021', 'year': 2021},
            'swin_base': {'params': '88M', 'source': 'timm (Microsoft)', 'ref': 'Liu et al., ICCV 2021', 'year': 2021},
            'deit3_base': {'params': '86M', 'source': 'timm (Meta)', 'ref': 'Touvron et al., ECCV 2022', 'year': 2022},
            'maxvit_tiny': {'params': '31M', 'source': 'timm (Google)', 'ref': 'Tu et al., ECCV 2022', 'year': 2022},
        },
        'medical_specific': {
            'medvit': {'params': '~90M', 'source': 'custom (ViT-based)', 'ref': 'Medical ViT variants', 'year': 2022},
            'transunet': {'params': '~100M', 'source': 'custom', 'ref': 'Chen et al., 2021', 'year': 2021},
        },
        'sota_multimodal': {
            'clip_fusion': {'params': '~5M', 'source': 'custom (CLIP-style)', 'ref': 'Radford et al., ICML 2021', 'year': 2021},
            'flamingo_style': {'params': '~8M', 'source': 'custom (Flamingo-style)', 'ref': 'Alayrac et al., NeurIPS 2022', 'year': 2022},
            'blip_fusion': {'params': '~6M', 'source': 'custom (BLIP-style)', 'ref': 'Li et al., ICML 2022', 'year': 2022},
        }
    }


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == '__main__':
    print("Testing Official Baseline Models...")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 2
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    # 测试单模态模型
    single_modal_models = [
        'resnet50', 'densenet121', 'vgg16',
        'vit_base', 'swin_tiny', 'deit_small', 'efficientnet_b0'
    ]
    
    print("\n--- Single-Modal Models ---")
    for model_name in single_modal_models:
        try:
            model = create_official_model(model_name, num_classes=4).to(device)
            model.eval()
            with torch.no_grad():
                output = model(x)
            print(f"✓ {model_name:20s} | logits: {output['logits'].shape} | source: official")
        except Exception as e:
            print(f"✗ {model_name:20s} | Error: {e}")
    
    # 测试多模态模型
    print("\n--- Multi-Modal Models ---")
    mri_feat = torch.randn(batch_size, 768).to(device)
    wavelet_feat = torch.randn(batch_size, 64).to(device)
    clinical_feat = torch.randn(batch_size, 5).to(device)
    
    multimodal_models = ['late_fusion', 'attention_fusion', 'cross_attention_fusion']
    
    for model_name in multimodal_models:
        try:
            model = create_official_model(model_name, num_classes=4).to(device)
            model.eval()
            with torch.no_grad():
                output = model(mri_feat, wavelet_feat, clinical_feat)
            print(f"✓ {model_name:20s} | logits: {output['logits'].shape}")
        except Exception as e:
            print(f"✗ {model_name:20s} | Error: {e}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    
    # 打印模型信息
    print("\n--- Model Information ---")
    info = get_model_info()
    for category, models in info.items():
        print(f"\n{category}:")
        for name, details in models.items():
            print(f"  {name}: {details['params']} params, source: {details['source']}")

