"""Register Sonar-FERT with the official RT-DETR code (``rtdetrv2_pytorch``, pinned commit).

Import this only after the RT-DETR directory is on ``sys.path`` (``uatd.sonar_fert.launch``
does that). It registers three classes that the YAML config refers to by name:

* ``SonarFERT``: RT-DETR model that also hands the input image to the decoder (for EGA).
* ``SonarFERTEncoder``: RT-DETR v1 ``HybridEncoder``; with ``use_fmd_lka`` its AIFI layer uses
  FMD-LKA instead of multi-head self-attention.
* ``SonarFERTDecoder``: RT-DETR v1 ``RTDETRTransformer``; with ``use_ega`` every decoder layer
  reads EGA-refined encoder memory (its own EGA) as cross-attention Key/Value.

With both switches off the model is exactly RT-DETR-R18, which gives the ablation baseline.
No file of the RT-DETR repo is modified.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.core import register  # type: ignore[import-not-found]
from src.zoo.rtdetr.denoising import (  # type: ignore[import-not-found]
    get_contrastive_denoising_training_group,
)
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder  # type: ignore[import-not-found]
from src.zoo.rtdetr.rtdetr import RTDETR  # type: ignore[import-not-found]
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer  # type: ignore[import-not-found]
from src.zoo.rtdetr.utils import get_activation, inverse_sigmoid  # type: ignore[import-not-found]

from .layers import EdgeGuidedAttention, FMDLKAEncoderLayer, make_laplace, render_prediction_map

__all__ = ["SonarFERT", "SonarFERTEncoder", "SonarFERTDecoder"]


@register()
class SonarFERT(RTDETR):
    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(self, backbone: nn.Module, encoder: nn.Module, decoder: nn.Module):
        super().__init__(backbone, encoder, decoder)

    def forward(self, x, targets=None):
        feats = self.encoder(self.backbone(x))
        return self.decoder(feats, targets, images=x)


@register()
class SonarFERTEncoder(HybridEncoder):
    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[512, 1024, 2048],  # noqa: B006 - same signature as HybridEncoder
        feat_strides=[8, 16, 32],  # noqa: B006
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],  # noqa: B006
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        eval_spatial_size=None,
        version="v1",
        use_fmd_lka=True,
    ):
        super().__init__(
            in_channels, feat_strides, hidden_dim, nhead, dim_feedforward, dropout, enc_act,
            use_encoder_idx, num_encoder_layers, pe_temperature, expansion, depth_mult, act,
            eval_spatial_size, version,
        )  # fmt: skip
        self.use_fmd_lka = use_fmd_lka
        if use_fmd_lka:
            # same container layout (encoder.<i>.layers.<j>) so FFN/norm COCO weights load
            for enc in self.encoder:
                act_fn = get_activation(enc_act)
                enc.layers = nn.ModuleList(
                    FMDLKAEncoderLayer(hidden_dim, dim_feedforward, dropout, act_fn)
                    for _ in range(num_encoder_layers)
                )

    def forward(self, feats):
        if not self.use_fmd_lka:
            return super().forward(feats)
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        for i, enc_ind in enumerate(self.use_encoder_idx):
            h, w = proj_feats[enc_ind].shape[2:]
            src = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
            for layer in self.encoder[i].layers:
                src = layer(src, h, w)
            proj_feats[enc_ind] = src.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w)
        return self._fuse(proj_feats)

    def _fuse(self, proj_feats):
        """CCFF part of HybridEncoder.forward (top-down FPN + bottom-up PAN), unchanged."""
        n = len(self.in_channels)
        inner_outs = [proj_feats[-1]]
        for idx in range(n - 1, 0, -1):
            feat_high = self.lateral_convs[n - 1 - idx](inner_outs[0])
            inner_outs[0] = feat_high
            up = F.interpolate(feat_high, scale_factor=2.0, mode="nearest")
            inner_outs.insert(
                0, self.fpn_blocks[n - 1 - idx](torch.concat([up, proj_feats[idx - 1]], dim=1))
            )
        outs = [inner_outs[0]]
        for idx in range(n - 1):
            down = self.downsample_convs[idx](outs[-1])
            outs.append(self.pan_blocks[idx](torch.concat([down, inner_outs[idx + 1]], dim=1)))
        return outs


@register()
class SonarFERTDecoder(RTDETRTransformer):
    __share__ = ["num_classes"]

    def __init__(
        self,
        num_classes=80,
        hidden_dim=256,
        num_queries=300,
        position_embed_type="sine",
        feat_channels=[512, 1024, 2048],  # noqa: B006 - same signature as RTDETRTransformer
        feat_strides=[8, 16, 32],  # noqa: B006
        num_levels=3,
        num_points=4,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        num_denoising=100,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learnt_init_query=False,
        eval_spatial_size=None,
        eval_idx=-1,
        eps=1e-2,
        aux_loss=True,
        version="v1",
        use_ega=True,
    ):
        super().__init__(
            num_classes, hidden_dim, num_queries, position_embed_type, feat_channels,
            feat_strides, num_levels, num_points, nhead, num_layers, dim_feedforward, dropout,
            activation, num_denoising, label_noise_ratio, box_noise_scale, learnt_init_query,
            eval_spatial_size, eval_idx, eps, aux_loss, version,
        )  # fmt: skip
        self.use_ega = use_ega
        if use_ega:
            self.ega = nn.ModuleList(EdgeGuidedAttention(hidden_dim) for _ in range(num_layers))

    # -- EGA helpers ---------------------------------------------------------------------
    @staticmethod
    def _image_edge_prior(images: torch.Tensor) -> torch.Tensor:
        """MegaNet's edge feature: a Laplacian-pyramid level of the (grey) input image."""
        grey = images.float().mean(dim=1, keepdim=True)
        half = F.interpolate(grey, scale_factor=0.5, mode="bilinear", align_corners=False)
        return make_laplace(half)  # pyramid level 1 (MegaNet passes edge_feature[1])

    def _ega_memory(self, i, memory, spatial_shapes, edge, boxes, scores):
        """Apply EGA_i to every level of the flattened memory [B, sum(HW), C]."""
        b, _, c = memory.shape
        out, start = [], 0
        for h, w in spatial_shapes:
            f = memory[:, start : start + h * w].transpose(1, 2).reshape(b, c, h, w)
            pred = render_prediction_map(boxes, scores, h, w).to(f.dtype)
            f = self.ega[i](f, edge.to(f.dtype), pred)
            out.append(f.flatten(2).transpose(1, 2))
            start += h * w
        return torch.cat(out, dim=1)

    # -- forward: RTDETRTransformer.forward with the decoder loop inlined ----------------
    def forward(self, feats, targets=None, images=None):
        if not self.use_ega:
            return super().forward(feats, targets)
        if images is None:
            raise ValueError("SonarFERTDecoder with use_ega needs the input images")

        memory, spatial_shapes, level_start_index = self._get_encoder_input(feats)
        if self.training and self.num_denoising > 0:
            dn_class, dn_bbox_unact, attn_mask, dn_meta = get_contrastive_denoising_training_group(
                targets, self.num_classes, self.num_queries, self.denoising_class_embed,
                num_denoising=self.num_denoising, label_noise_ratio=self.label_noise_ratio,
                box_noise_scale=self.box_noise_scale,
            )  # fmt: skip
        else:
            dn_class, dn_bbox_unact, attn_mask, dn_meta = None, None, None, None
        num_dn = dn_meta["dn_num_split"][0] if dn_meta is not None else 0

        target, ref_unact, enc_topk_bboxes, enc_topk_logits = self._get_decoder_input(
            memory, spatial_shapes, dn_class, dn_bbox_unact
        )
        edge = self._image_edge_prior(images)

        # loop of TransformerDecoder.forward, plus: EGA on the memory before each layer,
        # with the prediction map of the previous layer (first layer: encoder top-k)
        dec = self.decoder
        output = target
        dec_out_bboxes, dec_out_logits = [], []
        ref_points_detach = F.sigmoid(ref_unact)
        ref_points = ref_points_detach
        prev_boxes = enc_topk_bboxes.detach()
        prev_scores = enc_topk_logits.detach().sigmoid().amax(-1)
        for i, layer in enumerate(dec.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            query_pos_embed = self.query_pos_head(ref_points_detach)
            mem_i = self._ega_memory(i, memory, spatial_shapes, edge, prev_boxes, prev_scores)
            output = layer(output, ref_points_input, mem_i, spatial_shapes, level_start_index,
                           attn_mask, None, query_pos_embed)  # fmt: skip

            inter_ref_bbox = F.sigmoid(
                self.dec_bbox_head[i](output) + inverse_sigmoid(ref_points_detach)
            )
            logits = self.dec_score_head[i](output)
            if self.training:
                dec_out_logits.append(logits)
                if i == 0:
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    dec_out_bboxes.append(
                        F.sigmoid(self.dec_bbox_head[i](output) + inverse_sigmoid(ref_points))
                    )
            elif i == dec.eval_idx:
                dec_out_logits.append(logits)
                dec_out_bboxes.append(inter_ref_bbox)
                break

            prev_boxes = inter_ref_bbox[:, num_dn:].detach()
            prev_scores = logits[:, num_dn:].detach().sigmoid().amax(-1)
            ref_points = inter_ref_bbox
            ref_points_detach = inter_ref_bbox.detach() if self.training else inter_ref_bbox

        out_bboxes, out_logits = torch.stack(dec_out_bboxes), torch.stack(dec_out_logits)
        if self.training and dn_meta is not None:
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta["dn_num_split"], dim=2)

        out = {"pred_logits": out_logits[-1], "pred_boxes": out_bboxes[-1]}
        if self.training and self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(out_logits[:-1], out_bboxes[:-1])
            out["aux_outputs"].extend(self._set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))
            if dn_meta is not None:
                out["dn_aux_outputs"] = self._set_aux_loss(dn_out_logits, dn_out_bboxes)
                out["dn_meta"] = dn_meta
        return out
