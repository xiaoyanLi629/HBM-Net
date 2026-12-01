"""HBM-Net v3 (dual path, as in the manuscript):
  main path   : EfficientNetV2-S on tri-planar medial-temporal slices -> z_cnn
  brain branch: MS-BAFP  = atlas-guided Braak-stage processing. Regional tissue fractions (GM, CSF) pooled inside
                           Harvard-Oxford ROIs (warped to the OASIS grid) are grouped into Braak I-II / III-IV / V-VI,
                           each group has its own encoder; a learned stage attention fuses the three stage tokens.
                HCRN     = hierarchical head used AT INFERENCE: P(c) = P(impaired) * P(severity | impaired).
  ACMF        : decision-level fusion of the imaging experts (z_cnn, z_branch) and a clinical expert, each supervised.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class StageEncoder(nn.Module):
    def __init__(s, n_in, h, p):
        super().__init__(); s.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(n_in, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p))
    def forward(s, x): return s.net(x)

class HBMNetV3(nn.Module):
    def __init__(s, stage_idx, clin_dim, num_classes=3, hidden=32, dropout=0.3, use_cnn=True, use_roi=True, use_stage=True,
                 use_hcrn=True, use_clin=True, eta=0.0, wav_dim=0):
        super().__init__()
        s.use_cnn, s.use_roi, s.use_stage, s.use_hcrn, s.use_clin, s.eta = use_cnn, use_roi, use_stage, use_hcrn, use_clin and clin_dim > 0, eta
        s.stage_idx = [torch.as_tensor(i) for i in stage_idx]
        if use_cnn:
            import timm
            s.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
            s.main_classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(s.backbone.num_features, 512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, num_classes))
        if use_roi:
            if use_stage:
                s.enc = nn.ModuleList([StageEncoder(len(i), hidden, dropout) for i in s.stage_idx]); s.att = nn.Linear(hidden, 1)
            else:
                s.enc_flat = StageEncoder(sum(len(i) for i in s.stage_idx), hidden, dropout)
            s.l1 = nn.Linear(hidden, 2); s.l2 = nn.Linear(hidden, num_classes - 1); s.direct = nn.Linear(hidden, num_classes)
        if s.use_clin: s.clin_head = nn.Linear(clin_dim, num_classes)
        s.use_wav = wav_dim > 0   # additional control only (MRI + wavelet descriptor); not part of the proposed model
        if s.use_wav: s.wav_head = nn.Linear(wav_dim, num_classes)
    def cnn_parameters(s): return (list(s.backbone.parameters()) + list(s.main_classifier.parameters())) if s.use_cnn else []
    def forward(s, images, roi, clinical, wav=None):
        out = {}; zs = []
        if s.use_cnn: out['z_cnn'] = s.main_classifier(s.backbone(images)); zs.append(out['z_cnn'])
        if s.use_roi:
            if s.use_stage:
                H = torch.stack([e(roi[:, i.to(roi.device)]) for e, i in zip(s.enc, s.stage_idx)], 1)   # (B, n_stage, hidden)
                a = torch.softmax(s.att(H).squeeze(-1), -1); h = (a.unsqueeze(-1) * H).sum(1); out['stage_att'] = a
            else:
                h = s.enc_flat(torch.cat([roi[:, i.to(roi.device)] for i in s.stage_idx], 1))
            if s.use_hcrn:
                a1 = F.log_softmax(s.l1(h), -1); a2 = F.log_softmax(s.l2(h), -1)
                out['z_roi'] = torch.cat([a1[:, :1], a1[:, 1:] + a2], 1)          # log P(c) through the hierarchy
            else:
                out['z_roi'] = s.direct(h)
            zs.append(out['z_roi'])
        if s.use_clin: out['z_clin'] = s.clin_head(clinical); zs.append(out['z_clin'])
        if s.use_wav: out['z_wav'] = s.wav_head(wav); zs.append(out['z_wav'])
        out['logits'] = torch.stack(zs, 0).sum(0)
        return out
    def compute_loss(s, out, labels, crit):
        parts = [out[k] for k in ('z_cnn', 'z_roi', 'z_clin', 'z_wav') if k in out]
        return crit(out['logits'], labels) + (sum(crit(p, labels) for p in parts) if len(parts) > 1 else 0.0)
