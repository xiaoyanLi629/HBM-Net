#!/usr/bin/env python
# coding: utf-8
"""
OASIS Dataset Loader
OASIS数据集加载器

支持OASIS-1 Cross-sectional数据集的加载和预处理
- 加载3D MRI影像 (Analyze格式 .hdr/.img)
- 加载临床数据 (Excel)
- 提取2D切片或3D体积
- 数据增强

数据结构:
/OASIS/
├── disc1-12/           # MRI影像目录
│   └── OAS1_XXXX_MR1/
│       └── PROCESSED/MPRAGE/T88_111/
│           └── *_masked_gfc.hdr/.img  # 预处理后的MRI
├── oasis_cross-sectional-*.xlsx       # 临床数据
"""

from paths import ROOT, SCRATCH
import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# 医学影像处理
try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False
    warnings.warn("nibabel not installed. Install with: pip install nibabel")

# 图像处理
try:
    from scipy import ndimage
    from scipy.ndimage import zoom
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class OASISMRIDataset(Dataset):
    """
    OASIS-1 Cross-sectional MRI Dataset
    
    加载真实的OASIS MRI影像数据和临床信息
    
    Args:
        data_dir: OASIS数据根目录
        mode: '2d' (提取2D切片) 或 '3d' (完整3D体积)
        slice_axis: 2D模式下的切片轴 ('axial', 'coronal', 'sagittal')
        num_slices: 2D模式下每个样本提取的切片数
        image_size: 输出图像大小
        transform: 数据增强变换
        include_clinical: 是否包含临床数据
        include_wavelet: 是否包含小波特征
    """
    
    def __init__(self,
                 data_dir: Union[str, Path],
                 mode: str = '2d',
                 slice_axis: str = 'axial',
                 num_slices: int = 3,
                 image_size: int = 224,
                 transform: Optional[transforms.Compose] = None,
                 include_clinical: bool = True,
                 include_wavelet: bool = True,
                 use_cache: bool = True):
        
        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel is required. Install with: pip install nibabel")
        
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.slice_axis = slice_axis
        self.num_slices = num_slices
        self.image_size = image_size
        self.transform = transform
        self.include_clinical = include_clinical
        self.include_wavelet = include_wavelet
        self.use_cache = use_cache
        
        # 缓存已加载的影像
        self._cache = {}
        
        # CDR-to-label mapping (3-class, Moderate merged into Mild).
        # CDR=0 → 0 (Normal), CDR=0.5 → 1 (Very Mild), CDR=1 or 2 → 2 (Mild/Moderate).
        # Rationale: only 2 OASIS subjects have CDR=2, which cannot be stratified
        # across 5 CV folds. Merging CDR=2 into CDR=1 gives a 3-class benchmark
        # (Normal / Very Mild / Mild-or-Moderate) with sample counts 135/70/30
        # that is cleanly amenable to stratified k-fold.
        self.cdr_to_label = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 2}
        self.label_to_name = {
            0: 'Normal',
            1: 'Very Mild Dementia',
            2: 'Mild/Moderate Dementia',
        }
        
        # 加载临床数据
        self.clinical_df = self._load_clinical_data()
        
        # 扫描所有MRI文件并匹配临床数据
        self.samples = self._prepare_samples()
        
        print(f"OASIS Dataset initialized:")
        print(f"  Mode: {mode}")
        print(f"  Total samples: {len(self.samples)}")
        print(f"  Image size: {image_size}")
        self._print_class_distribution()
    
    def _load_clinical_data(self) -> pd.DataFrame:
        """加载临床数据Excel文件"""
        # 查找Excel文件
        excel_files = list(self.data_dir.glob('*.xlsx'))
        
        if not excel_files:
            raise FileNotFoundError(f"No Excel file found in {self.data_dir}")
        
        # 使用第一个找到的Excel文件（排除reliability文件）
        excel_file = None
        for f in excel_files:
            if 'reliability' not in f.name.lower():
                excel_file = f
                break
        
        if excel_file is None:
            excel_file = excel_files[0]
        
        print(f"Loading clinical data from: {excel_file.name}")
        df = pd.read_excel(excel_file)
        
        return df
    
    def _find_mri_file(self, subject_id: str) -> Optional[Path]:
        """查找指定患者的MRI文件"""
        # 搜索所有disc目录
        for disc_dir in sorted(self.data_dir.glob('disc*')):
            subject_dir = disc_dir / subject_id
            if subject_dir.exists():
                # 查找预处理后的masked MRI文件
                mri_pattern = subject_dir / 'PROCESSED' / 'MPRAGE' / 'T88_111' / '*_masked_gfc.hdr'
                mri_files = list(subject_dir.glob('PROCESSED/MPRAGE/T88_111/*_masked_gfc.hdr'))
                
                if mri_files:
                    return mri_files[0]
                
                # 如果没有masked版本，尝试非masked版本
                mri_files = list(subject_dir.glob('PROCESSED/MPRAGE/T88_111/*_gfc.hdr'))
                if mri_files:
                    return mri_files[0]
        
        return None
    
    def _prepare_samples(self) -> List[Dict]:
        """准备样本列表，匹配MRI文件和临床数据"""
        samples = []
        
        for idx, row in self.clinical_df.iterrows():
            subject_id = row['ID']
            cdr = row.get('CDR')
            
            # 跳过没有CDR值的样本
            if pd.isna(cdr):
                continue
            
            # 跳过不在映射中的CDR值
            if cdr not in self.cdr_to_label:
                continue
            
            # 查找MRI文件
            mri_path = self._find_mri_file(subject_id)
            if mri_path is None:
                continue
            
            # 提取临床特征
            clinical_features = {
                'age': row.get('Age', 70),
                'gender': 1 if row.get('M/F') == 'M' else 0,
                'educ': row.get('Educ', 12) if pd.notna(row.get('Educ')) else 12,
                'ses': row.get('SES', 3) if pd.notna(row.get('SES')) else 3,
                'mmse': row.get('MMSE', 28) if pd.notna(row.get('MMSE')) else 28,
                'etiv': row.get('eTIV', 1500) if pd.notna(row.get('eTIV')) else 1500,
                'nwbv': row.get('nWBV', 0.75) if pd.notna(row.get('nWBV')) else 0.75,
                'asf': row.get('ASF', 1.2) if pd.notna(row.get('ASF')) else 1.2,
            }
            
            samples.append({
                'id': subject_id,
                'mri_path': mri_path,
                'label': self.cdr_to_label[cdr],
                'cdr': cdr,
                'clinical': clinical_features
            })
        
        return samples
    
    def _print_class_distribution(self):
        """打印类别分布"""
        labels = [s['label'] for s in self.samples]
        unique, counts = np.unique(labels, return_counts=True)
        
        print("  Class distribution:")
        for label, count in zip(unique, counts):
            name = self.label_to_name.get(label, f'Class {label}')
            print(f"    {name}: {count} ({count/len(labels)*100:.1f}%)")
    
    def _load_mri(self, mri_path: Path) -> np.ndarray:
        """加载MRI影像"""
        # 检查缓存
        cache_key = str(mri_path)
        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        # 加载Analyze格式影像
        img = nib.load(str(mri_path))
        data = img.get_fdata()
        
        # 移除多余的维度 (176, 208, 176, 1) -> (176, 208, 176)
        if data.ndim == 4:
            data = data.squeeze(-1)
        
        # 归一化到 [0, 1]
        data = (data - data.min()) / (data.max() - data.min() + 1e-8)
        
        # 缓存
        if self.use_cache:
            self._cache[cache_key] = data.copy()
        
        return data
    
    def _extract_slices(self, volume: np.ndarray) -> np.ndarray:
        """从3D体积中提取2D切片"""
        # 获取体积的中心区域
        if self.slice_axis == 'axial':
            # 轴向切片 (z轴)
            axis = 2
        elif self.slice_axis == 'coronal':
            # 冠状切片 (y轴)
            axis = 1
        elif self.slice_axis == 'sagittal':
            # 矢状切片 (x轴)
            axis = 0
        else:
            axis = 2
        
        n_slices_total = volume.shape[axis]
        center = n_slices_total // 2
        
        # 提取中心附近的切片
        half_num = self.num_slices // 2
        start = max(0, center - half_num)
        end = min(n_slices_total, center + half_num + 1)
        
        slices = []
        indices = np.linspace(start, end - 1, self.num_slices, dtype=int)
        
        for idx in indices:
            if axis == 0:
                slice_2d = volume[idx, :, :]
            elif axis == 1:
                slice_2d = volume[:, idx, :]
            else:
                slice_2d = volume[:, :, idx]
            
            # 调整大小
            slice_2d = self._resize_slice(slice_2d)
            slices.append(slice_2d)
        
        # 堆叠为多通道图像 [num_slices, H, W]
        return np.stack(slices, axis=0)
    
    def _resize_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """调整切片大小"""
        if CV2_AVAILABLE:
            resized = cv2.resize(slice_2d.astype(np.float32), 
                               (self.image_size, self.image_size),
                               interpolation=cv2.INTER_LINEAR)
        elif SCIPY_AVAILABLE:
            zoom_factors = (self.image_size / slice_2d.shape[0],
                          self.image_size / slice_2d.shape[1])
            resized = zoom(slice_2d, zoom_factors, order=1)
        else:
            # 简单的最近邻插值
            resized = np.array(
                [[slice_2d[int(i * slice_2d.shape[0] / self.image_size),
                          int(j * slice_2d.shape[1] / self.image_size)]
                  for j in range(self.image_size)]
                 for i in range(self.image_size)]
            )
        
        return resized
    
    def _resize_volume(self, volume: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
        """调整3D体积大小"""
        if SCIPY_AVAILABLE:
            zoom_factors = tuple(t / s for t, s in zip(target_shape, volume.shape))
            return zoom(volume, zoom_factors, order=1)
        else:
            raise ImportError("scipy is required for 3D volume resizing")
    
    def _compute_wavelet_features(self, volume: np.ndarray) -> np.ndarray:
        """计算小波特征"""
        try:
            import pywt
            
            # 对中心切片进行2D小波变换
            center_slice = volume[:, :, volume.shape[2] // 2]
            
            # 多级小波分解
            coeffs = pywt.wavedec2(center_slice, 'db4', level=3)
            
            # 提取特征
            features = []
            for i, coeff in enumerate(coeffs):
                if i == 0:
                    # 近似系数
                    features.extend([coeff.mean(), coeff.std()])
                else:
                    # 细节系数 (LH, HL, HH)
                    for detail in coeff:
                        features.extend([detail.mean(), detail.std(), 
                                       np.abs(detail).mean()])
            
            # 固定长度
            features = np.array(features[:64])
            if len(features) < 64:
                features = np.pad(features, (0, 64 - len(features)))
            
            return features.astype(np.float32)
            
        except ImportError:
            # 如果没有pywt，返回统计特征
            return self._compute_statistical_features(volume)
    
    def _compute_statistical_features(self, volume: np.ndarray) -> np.ndarray:
        """计算统计特征作为小波特征的替代"""
        features = []
        
        # 全局统计
        features.extend([volume.mean(), volume.std(), volume.min(), volume.max()])
        
        # 分区域统计
        d, h, w = volume.shape
        regions = [
            volume[:d//2, :h//2, :w//2],
            volume[:d//2, :h//2, w//2:],
            volume[:d//2, h//2:, :w//2],
            volume[:d//2, h//2:, w//2:],
            volume[d//2:, :h//2, :w//2],
            volume[d//2:, :h//2, w//2:],
            volume[d//2:, h//2:, :w//2],
            volume[d//2:, h//2:, w//2:],
        ]
        
        for region in regions:
            features.extend([region.mean(), region.std()])
        
        # 梯度特征
        if SCIPY_AVAILABLE:
            grad_x = ndimage.sobel(volume, axis=0)
            grad_y = ndimage.sobel(volume, axis=1)
            grad_z = ndimage.sobel(volume, axis=2)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
            features.extend([grad_mag.mean(), grad_mag.std()])
        
        # 填充到64维
        features = np.array(features[:64])
        if len(features) < 64:
            features = np.pad(features, (0, 64 - len(features)))
        
        return features.astype(np.float32)
    
    def _prepare_clinical_features(self, clinical: Dict) -> np.ndarray:
        """准备临床特征向量"""
        features = np.array([
            clinical['age'] / 100.0,           # 归一化年龄
            clinical['gender'],                 # 性别 (0/1)
            clinical['educ'] / 20.0,           # 归一化教育年限
            clinical['ses'] / 5.0,             # 归一化社会经济状态
            clinical['mmse'] / 30.0,           # 归一化MMSE
            clinical['etiv'] / 2000.0,         # 归一化颅内体积
            clinical['nwbv'],                   # 归一化全脑体积 (已归一化)
            clinical['asf'] / 2.0,             # 归一化ASF
        ], dtype=np.float32)
        
        return features
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # 加载MRI
        volume = self._load_mri(sample['mri_path'])
        
        # 根据模式处理影像
        if self.mode == '2d':
            # 提取2D切片
            image = self._extract_slices(volume)  # [num_slices, H, W]
            
            # 如果切片数不是3，调整为3通道
            if image.shape[0] != 3:
                if image.shape[0] == 1:
                    image = np.repeat(image, 3, axis=0)
                elif image.shape[0] > 3:
                    # 取中间3个切片
                    center = image.shape[0] // 2
                    image = image[center-1:center+2]
                else:
                    # 填充到3通道
                    padding = np.zeros((3 - image.shape[0], image.shape[1], image.shape[2]))
                    image = np.concatenate([image, padding], axis=0)
            
            image = torch.from_numpy(image).float()
            
        else:  # 3d mode
            # 调整3D体积大小
            target_shape = (96, 96, 96)  # 标准3D输入大小
            volume = self._resize_volume(volume, target_shape)
            image = torch.from_numpy(volume).float().unsqueeze(0)  # [1, D, H, W]
        
        # 应用数据增强
        if self.transform is not None:
            image = self.transform(image)
        
        # 准备输出
        output = {
            'image': image,
            'label': sample['label'],
            'id': sample['id']
        }
        
        # 临床特征
        if self.include_clinical:
            clinical = self._prepare_clinical_features(sample['clinical'])
            output['clinical'] = torch.from_numpy(clinical)
        
        # 小波特征
        if self.include_wavelet:
            wavelet = self._compute_wavelet_features(volume)
            output['wavelet'] = torch.from_numpy(wavelet)
        
        return output
    
    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重用于处理不平衡数据"""
        labels = [s['label'] for s in self.samples]
        unique, counts = np.unique(labels, return_counts=True)
        
        # 计算权重 (逆频率)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(unique)
        
        # 创建完整的权重张量 (3-class after Moderate merge)
        full_weights = np.ones(3)
        for label, weight in zip(unique, weights):
            full_weights[label] = weight
        
        return torch.tensor(full_weights, dtype=torch.float32)
    
    def get_sample_weights(self) -> torch.Tensor:
        """获取每个样本的权重用于WeightedRandomSampler"""
        class_weights = self.get_class_weights()
        sample_weights = [class_weights[s['label']].item() for s in self.samples]
        return torch.tensor(sample_weights, dtype=torch.float32)


class OASISDataAugmentation:
    """OASIS数据增强"""
    
    @staticmethod
    def get_train_transforms(image_size: int = 224) -> transforms.Compose:
        """训练时的数据增强"""
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    @staticmethod
    def get_val_transforms(image_size: int = 224) -> transforms.Compose:
        """验证/测试时的变换"""
        return transforms.Compose([
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])


def create_oasis_dataloaders(
    data_dir: Union[str, Path],
    batch_size: int = 16,
    num_workers: int = 4,
    mode: str = '2d',
    image_size: int = 224,
    val_split: float = 0.2,
    seed: int = 42
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, int]:
    """
    创建OASIS数据加载器
    
    Returns:
        train_loader, val_loader, num_classes
    """
    from sklearn.model_selection import train_test_split
    from torch.utils.data import Subset, WeightedRandomSampler
    
    # 创建完整数据集
    full_dataset = OASISMRIDataset(
        data_dir=data_dir,
        mode=mode,
        image_size=image_size,
        include_clinical=True,
        include_wavelet=True
    )
    
    # 分层划分训练集和验证集
    labels = [s['label'] for s in full_dataset.samples]
    indices = list(range(len(full_dataset)))
    
    train_indices, val_indices = train_test_split(
        indices, 
        test_size=val_split,
        stratify=labels,
        random_state=seed
    )
    
    # 创建子集
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    # 计算训练集的采样权重
    train_labels = [labels[i] for i in train_indices]
    class_counts = np.bincount(train_labels, minlength=4)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, 3  # 3 类 (Moderate 并入 Mild)


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == '__main__':
    import sys
    
    # 测试数据集
    data_dir = Path(str(ROOT / 'data' / 'OASIS'))
    
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        sys.exit(1)
    
    print("Testing OASIS Dataset...")
    print("=" * 60)
    
    # 创建数据集
    dataset = OASISMRIDataset(
        data_dir=data_dir,
        mode='2d',
        num_slices=3,
        image_size=224,
        include_clinical=True,
        include_wavelet=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # 测试加载样本
    print("\nTesting sample loading...")
    sample = dataset[0]
    
    print(f"  Image shape: {sample['image'].shape}")
    print(f"  Image dtype: {sample['image'].dtype}")
    print(f"  Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
    print(f"  Label: {sample['label']} ({dataset.label_to_name[sample['label']]})")
    print(f"  ID: {sample['id']}")
    
    if 'clinical' in sample:
        print(f"  Clinical features shape: {sample['clinical'].shape}")
    
    if 'wavelet' in sample:
        print(f"  Wavelet features shape: {sample['wavelet'].shape}")
    
    # 测试类别权重
    print(f"\nClass weights: {dataset.get_class_weights()}")
    
    # 测试DataLoader
    print("\nTesting DataLoader...")
    from torch.utils.data import DataLoader
    
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    
    print(f"  Batch image shape: {batch['image'].shape}")
    print(f"  Batch labels: {batch['label']}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")

