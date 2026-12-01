"""HBM-Net v2.
Changes w.r.t. hbmnet.py:
  * ACMF is split into (a) feature-level gated fusion of the two imaging-derived streams (MRI + wavelet) and
    (b) decision-level fusion of an imaging expert and a clinical expert, each with its own supervised head.
    In v1 the clinical vector entered only a branch that contributed <=25% of the logits through a 3-way convex
    gate with modality dropout, and was effectively ignored.
  * The fusion weights of (b) are calibrated on the held-out validation split (two scalars), never on test data.
MS-BAFP and HCRN are reused unchanged from hbmnet.py.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from hbmnet import MSBraakFeatureProcessor, HierarchicalClassifier

class ImagingGate(nn.Module):
    def __init__(self, hidden, wavelet_dim=64, dropout=0.3):
        super().__init__()
        self.wavelet_proj = nn.Sequential(nn.Linear(wavelet_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 2), nn.Softmax(-1))
    def forward(self, mri, wavelet):
        w = self.wavelet_proj(wavelet); g = self.gate(torch.cat([mri, w], -1))
        ent = -(g * torch.log(g + 1e-8)).sum(-1).mean()
        return g[:, :1] * mri + g[:, 1:] * w, g, ent

class HBMNetV2(nn.Module):
    def __init__(self, num_classes=3, hidden_dim=128, wavelet_dim=64, clinical_dim=8, dropout=0.3,
                 use_ms_bafp=True, use_hcrn=True, use_acmf=True, use_clin=True, eta=0.02, clin_hidden=0):
        super().__init__()
        import timm
        self.use_ms_bafp, self.use_hcrn, self.use_acmf, self.use_clin, self.eta = use_ms_bafp, use_hcrn, use_acmf, use_clin, eta
        self.has_branch = use_ms_bafp or use_hcrn or use_acmf
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        d = self.backbone.num_features
        self.main_classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, 512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        if use_ms_bafp: self.ms_bafp = MSBraakFeatureProcessor(d, hidden_dim, dropout)
        else: self.simple_proj = nn.Sequential(nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        if use_acmf: self.img_gate = ImagingGate(hidden_dim, wavelet_dim, dropout)
        if use_hcrn: self.hcrn = HierarchicalClassifier(hidden_dim, num_classes, dropout)
        elif self.has_branch: self.branch_classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, num_classes))
        self.branch_gate = nn.Parameter(torch.tensor(0.5)); self.gate_scale = 0.4
        if use_clin:
            self.clin_head = nn.Linear(clinical_dim, num_classes) if clin_hidden == 0 else nn.Sequential(
                nn.Linear(clinical_dim, clin_hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(clin_hidden, num_classes))
    def clinical_parameters(self): return list(self.clin_head.parameters()) if self.use_clin else []
    def forward(self, images, wavelet, clinical):
        out = {}
        if self.use_ms_bafp:
            sp = self.backbone.forward_features(images); feat = F.adaptive_avg_pool2d(sp, 1).flatten(1)
        else: feat = self.backbone(images)
        z = self.main_classifier(feat)
        if self.has_branch:
            if self.use_ms_bafp:
                b = self.ms_bafp(sp); bf = b['fused']; out['attention_maps'] = b['attention_maps']
            else: bf = self.simple_proj(feat)
            if self.use_acmf: bf, out['gate_weights'], out['gate_entropy'] = self.img_gate(bf, wavelet)
            if self.use_hcrn:
                h = self.hcrn(bf); zb = h['logits']; out['hcrn_output'] = h
            else: zb = self.branch_classifier(bf)
            g = torch.sigmoid(self.branch_gate) * self.gate_scale; z = (1 - g) * z + g * zb
        out['logits_img'] = z / self.temperature.clamp(min=0.1)
        out['logits_clin'] = self.clin_head(clinical) if self.use_clin else torch.zeros_like(z)
        out['logits'] = out['logits_img'] + out['logits_clin']
        return out
    def compute_loss(self, out, labels, crit):
        total = crit(out['logits_img'], labels)
        if self.use_clin: total = total + crit(out['logits_clin'], labels) + crit(out['logits'], labels)
        if out.get('hcrn_output') is not None:
            h = out['hcrn_output']; bl = (labels > 0).long()
            n0 = (bl == 0).sum().float().clamp(min=1); n1 = (bl == 1).sum().float().clamp(min=1); t = n0 + n1
            l1 = F.cross_entropy(h['level1_logits'], bl, weight=torch.stack([t / (2 * n0), t / (2 * n1)]))
            imp = labels > 0
            l2 = F.cross_entropy(h['level2_logits'][imp], labels[imp] - 1) if imp.sum() > 0 else 0.0
            total = total + self.eta * (l1 + l2)
        if self.use_ms_bafp and out.get('attention_maps') is not None: total = total + self.ms_bafp.diversity_loss(out['attention_maps'])
        if out.get('gate_entropy') is not None: total = total + 0.03 * F.relu(0.7 * math.log(2) - out['gate_entropy'])
        return total + 0.0001 * ((self.temperature - 1.0) ** 2).sum()
