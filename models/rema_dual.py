"""
REMA-Net dual-stream model (RGB + caption), as described in the paper and as
stored in the released checkpoints (no optical-flow stream).

Parameter names are identical to the released checkpoints, so
`REMADual(num_classes).load_state_dict(ckpt, strict=True)` works after
dropping thop counters (see `load_released_checkpoint`).

Heads
    spatial_stream.fc : RGB student logits S_o  (deployed alone, no captions)
    caption_classifier: caption teacher logits T_o
    fused_classifier  : gated RGB+caption logits F_o

REMA-Net student of the paper (backbone="x3d_s"; method `student`):
    clip (B, 20, 3, 160, 160)
      -> frame_features : X3D-S trunk (Kinetics-400 init., stride 1 in time) + pooled projection -> (B, 20, 512)
      -> rgb_features   : + sinusoidal positional encoding, Transformer self-attention layer, LayerNorm,
                          mean over frames -> F_rgb (B, 512)
      -> spatial_stream.fc -> S_o (logits)
The video teacher is a separate network (tools/train_video_teacher.py: VideoTeacher). The caption stream, gate and
fused head below belong to the caption-guided variant; they are not used by the deployed student.

Ablation switches (all default to the full model)
    use_pe    : sinusoidal positional encoding in the RGB temporal transformer
    use_sa    : self-attention (transformer encoder in RGB stream, MHA in caption stream)
    use_gate  : learned gate sigma = MLP([F_rgb; F_cap]); if False sigma = 0.5 (equal-weight fusion)
    use_fused : build/predict with the fused head
"""
import torch
import torch.nn as nn

from .streams import MultiHeadAttention, SpatialStream, CaptionGating
from config.default import SPATIAL_DIM, CAPTION_DIM


class REMADual(nn.Module):
    def __init__(self, num_classes, pretrained=True, num_heads=8,
                 use_pe=True, use_sa=True, use_gate=True, use_fused=True, backbone="resnet18", sem_dim=CAPTION_DIM):
        super().__init__()
        self.use_pe, self.use_sa, self.use_gate, self.use_fused = use_pe, use_sa, use_gate, use_fused
        self.backbone_name = backbone
        self.spatial_stream = SpatialStream(num_classes, pretrained and backbone == "resnet18", num_heads)
        if backbone == "x3d_s":
            self._build_x3d(pretrained)
        elif backbone != "resnet18":
            raise ValueError(backbone)
        # semantic stream: BLIP-caption BERT-tiny embeddings (sem_dim 128, original) or frozen CLIP image
        # embeddings (sem_dim 512, CLIP variant); attribute names kept for checkpoint compatibility
        self.caption_attention = MultiHeadAttention(sem_dim, num_heads=num_heads)
        self.caption_classifier = nn.Linear(sem_dim, num_classes)
        self.caption_gating = CaptionGating(SPATIAL_DIM, sem_dim)
        self.fused_classifier = nn.Linear(sem_dim, num_classes)

    def _build_x3d(self, pretrained):
        """X3D-S (Kinetics-400, pytorchvideo, Apache-2.0) replaces the per-frame ResNet-18.
        The trunk keeps the temporal axis (stride 1 in time), so it yields one 192-d x 7x7 map per frame
        (at 224^2; 5x5 at 160^2). Per frame: the pretrained head projection 192->432 (conv+BN+ReLU),
        spatial average pool, pretrained 432->2048 (conv+ReLU), then a new Linear 2048->512 feeds the
        unchanged REMA temporal transformer (sinusoidal PE + self-attention), caption teacher and gate."""
        from pytorchvideo.models.x3d import create_x3d
        m = create_x3d(input_clip_length=13, input_crop_size=160, depth_factor=2.2, model_num_class=400)
        if pretrained:
            import os
            w = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "checkpoints_pretrained", "X3D_S_kinetics400.pyth")
            sd = torch.load(w, map_location="cpu", weights_only=False)
            m.load_state_dict(sd.get("model_state", sd), strict=True)
        del self.spatial_stream.backbone  # ResNet-18 unused with this backbone
        self.x3d_trunk = nn.Sequential(*m.blocks[:-1])
        pp = m.blocks[-1].pool
        self.x3d_pre = nn.Sequential(pp.pre_conv, pp.pre_norm, pp.pre_act)
        self.x3d_post = nn.Sequential(pp.post_conv, pp.post_act)
        self.x3d_to_d = nn.Linear(2048, self.spatial_stream.feature_dim)

    def frame_features(self, rgb):
        """(B,T,3,H,W) -> (B,T,512) per-frame features before the temporal transformer."""
        ss = self.spatial_stream
        B, T, C, H, W = rgb.shape
        if self.backbone_name == "x3d_s":
            f = self.x3d_pre(self.x3d_trunk(rgb.permute(0, 2, 1, 3, 4)))  # (B,432,T,h,w)
            f = self.x3d_post(f.mean(dim=(3, 4), keepdim=True))            # (B,2048,T,1,1)
            return self.x3d_to_d(f.flatten(2).transpose(1, 2))             # (B,T,512)
        return ss.global_pool(ss.backbone(rgb.reshape(B * T, C, H, W))).reshape(B, T, ss.feature_dim)

    # ---- RGB student -------------------------------------------------------
    def rgb_features(self, rgb):
        ss = self.spatial_stream
        f = self.frame_features(rgb)
        tt = ss.temporal_transformer
        if self.use_pe:
            f = tt.pos_encoder(f)
        if self.use_sa:
            f = tt.transformer_encoder(f)
        f = tt.norm(f)
        return f.mean(dim=1)

    def student(self, rgb):
        """Deployed path: RGB only, no captions."""
        feat = self.rgb_features(rgb)
        return self.spatial_stream.fc(feat), feat

    # ---- caption teacher ---------------------------------------------------
    def caption_features(self, emb):
        if emb.dim() == 4:
            emb = emb.squeeze(2)
        if self.use_sa:
            emb = self.caption_attention(emb)
        return emb.mean(dim=1)

    def forward(self, rgb, emb):
        s_out, s_feat = self.student(rgb)
        c_feat = self.caption_features(emb)
        c_out = self.caption_classifier(c_feat)
        if self.use_gate:
            f_feat, gate = self.caption_gating(s_feat, c_feat)
        else:
            gate = torch.full((rgb.shape[0], 1), 0.5, device=rgb.device, dtype=s_feat.dtype)
            f_feat = gate * c_feat + (1 - gate) * self.caption_gating.rgb_proj(s_feat)
        f_out = self.fused_classifier(f_feat) if self.use_fused else None
        return {"spatial": s_out, "caption": c_out, "fused": f_out, "gate": gate.squeeze(1),
                "rgb_feat": s_feat, "cap_feat": c_feat}


def load_released_checkpoint(model, path):
    """Strictly load one of the released checkpoints (drops thop counters)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    sd = {k: v for k, v in sd.items() if not k.endswith(("total_ops", "total_params"))}
    model.load_state_dict(sd, strict=True)
    return model


def count_parameters(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
