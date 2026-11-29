"""Sonar-FERT building blocks (Sun & Lian, ICPR 2026, doi 10.1007/978-3-032-31397-3_46).

The authors released no code, so this is a re-implementation from the paper. Pure PyTorch
(+ torchvision.ops.deform_conv2d); no RT-DETR import, so it can be unit-tested alone.

* ``FMDLKA``: Frequency-Modulated Deformable Large Kernel Attention (paper Sec. 3.2, Fig. 2).
  It replaces the self-attention of RT-DETR's AIFI encoder layer.
    - FM branch: FFT -> Conv2D -> Sigmoid gives a learnable spectral mask H_LPF -> multiply
      -> IFFT (Eq. 1-2). The Conv2D sees the spectrum as [real, imag] channels (1x1 kernel).
    - DSA: D-LKA (Azad et al., WACV 2024) on the FM output F': deformable depth-wise 5x5,
      deformable depth-wise 7x7 with dilation 3, 1x1 conv; the result gates F' (Fig. 2), a
      final 1x1 conv projects it, and F' is added back (Eq. 5). Offsets are predicted by
      a conv with the same kernel as the deformable conv, as in the D-LKA code.
* ``EdgeGuidedAttention``: EGA from MegaNet (Bui et al., WACV 2024), applied to the encoder
  memory that a decoder layer's cross-attention reads (paper Sec. 3.3, Fig. 3, Eq. 6-9):
  fuse [Laplacian(image) * f, boundary(pred) * f, (1 - pred) * f] with a 3x3 conv,
  sigmoid attention mask, residual add, CBAM.

Where the paper is not specific, choices are marked "INTERPRETATION" below. They were
checked against the parameter counts in the paper's ablation (Table 3):
  RT-DETR-R18 baseline 20.1 M; + FMD-LKA 21.6 M (+1.5 M); + EGA 26.94 M (+5.34 M).
This implementation gives +1.57 M for FMD-LKA (the D-LKA core plus the FM conv, minus the
removed multi-head attention) and +5.34 M for EGA (one EGA per decoder layer, 3 layers).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

# ----------------------------------------------------------------------------- FMD-LKA


class FrequencyModulation(nn.Module):
    """F_FM = IFFT(H_LPF * FFT(F)), H_LPF = sigmoid(Conv2D(FFT(F))) (paper Eq. 1-2, Fig. 2).

    INTERPRETATION: the Conv2D is 1x1 on the stacked real and imaginary parts (2C -> C).
    It starts as a near pass-through (weight 0, bias 3 -> mask 0.95 everywhere) so the
    COCO-pretrained layers after it see familiar features; the mask is learned from there.
    The FFT runs in float32 (cuFFT half precision needs power-of-two sizes; AIFI is 20x20).
    """

    def __init__(self, channels: int, init_bias: float = 3.0):
        super().__init__()
        self.mask_conv = nn.Conv2d(2 * channels, channels, kernel_size=1)
        nn.init.zeros_(self.mask_conv.weight)
        nn.init.constant_(self.mask_conv.bias, init_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.fft.rfft2(x.float(), norm="ortho")
            mask = torch.sigmoid(self.mask_conv(torch.cat([spec.real, spec.imag], dim=1)))
            out = torch.fft.irfft2(spec * mask, s=(h, w), norm="ortho")
        return out.to(x.dtype)


class DeformableDWConv(nn.Module):
    """Depth-wise deformable conv with its own offset predictor (D-LKA ``DeformConv``)."""

    def __init__(self, channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = dilation * (kernel_size - 1) // 2
        self.offset_net = nn.Conv2d(
            channels,
            2 * kernel_size * kernel_size,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
        )
        nn.init.zeros_(self.offset_net.weight)  # start as a plain depth-wise conv
        nn.init.zeros_(self.offset_net.bias)
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_net(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = deform_conv2d(
                x.float(),
                offset.float(),
                self.weight.float(),
                self.bias.float(),
                padding=self.padding,
                dilation=self.dilation,
            )
        return out.to(x.dtype)


class FMDLKA(nn.Module):
    """FMD-LKA on a [B, C, H, W] map; same shape out (paper Fig. 2)."""

    def __init__(self, channels: int):
        super().__init__()
        self.fm = FrequencyModulation(channels)
        self.dw = DeformableDWConv(channels, kernel_size=5, dilation=1)
        self.dw_d = DeformableDWConv(channels, kernel_size=7, dilation=3)
        self.pw = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.fm(x)  # F' (noise-robust, low-pass)
        attn = self.pw(self.dw_d(self.dw(f)))  # deformable large-kernel attention map
        # Eq. 5: F_out = F'_DSA (x) A + F'. Fig. 2 draws no residual; the equation has one.
        return self.proj(f * attn) + f


class FMDLKAEncoderLayer(nn.Module):
    """RT-DETR AIFI layer with FMD-LKA in place of multi-head self-attention (Fig. 1).

    Same attribute names as RT-DETR's ``TransformerEncoderLayer`` for the parts that stay
    (``linear1``, ``linear2``, ``norm1``, ``norm2``), so their COCO weights still load.
    INTERPRETATION: the sine position embedding is not used; FMD-LKA is convolutional and
    sees positions through its kernels.
    """

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float, activation: nn.Module):
        super().__init__()
        self.self_attn = FMDLKA(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, src: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """src: [B, H*W, C] (row-major), returns the same shape."""
        b, n, c = src.shape
        x2d = src.transpose(1, 2).reshape(b, c, h, w)
        attn = self.self_attn(x2d).flatten(2).transpose(1, 2)
        src = self.norm1(src + self.dropout1(attn))
        ffn = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(ffn))


# ----------------------------------------------------------------------------- EGA


def _gauss_kernel(channels: int = 1, device=None, dtype=torch.float32) -> torch.Tensor:
    k = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )
    return (k / 256.0).expand(channels, 1, 5, 5)


def make_laplace(img: torch.Tensor) -> torch.Tensor:
    """One Laplacian-pyramid level: img - up(down(gauss(img))), as MegaNet's ``make_laplace``.

    Works on [B, C, H, W] (any H, W); signed high-frequency residual, same size as input.
    """
    c = img.shape[1]
    kernel = _gauss_kernel(c, img.device, img.dtype)
    blurred = F.conv2d(F.pad(img, (2, 2, 2, 2), mode="reflect"), kernel, groups=c)
    down = blurred[:, :, ::2, ::2]
    up = torch.zeros_like(img)
    up[:, :, ::2, ::2] = down * 4  # zero-insertion upsampling, then the same Gaussian
    up = F.conv2d(F.pad(up, (2, 2, 2, 2), mode="reflect"), kernel, groups=c)
    return img - up


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018), as used in MegaNet."""

    def __init__(self, channels: int, ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // ratio, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = torch.sigmoid(
            self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * ca
        sa = torch.sigmoid(
            self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1))
        )
        return x * sa


class EdgeGuidedAttention(nn.Module):
    """EGA (MegaNet) for one feature map: paper Eq. 6-9.

    f_e: encoder features [B, C, H, W]; edge: Laplacian prior of the input image
    [B, 1, h, w] (resized here); pred: prediction map in [0, 1], [B, 1, H, W].
    """

    def __init__(self, channels: int):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(channels, 1, 3, padding=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.cbam = CBAM(channels)

    def forward(self, f_e: torch.Tensor, edge: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        size = f_e.shape[-2:]
        edge = F.interpolate(edge, size=size, mode="bilinear", align_corners=True)
        reverse = 1.0 - pred  # reverse attention map f^r
        boundary = make_laplace(pred)  # boundary attention map f^b
        fused = self.fusion_conv(torch.cat([f_e * edge, f_e * boundary, f_e * reverse], dim=1))
        fused = fused * self.attention(fused)  # Eq. 7: A = sigma(Conv(f_c))
        return self.cbam(f_e + fused)  # Eq. 8-9


@torch.no_grad()
def render_prediction_map(
    boxes: torch.Tensor, scores: torch.Tensor, h: int, w: int
) -> torch.Tensor:
    """Prediction map for EGA from a decoder layer's queries.

    INTERPRETATION: MegaNet's prediction map is a segmentation output of the deeper stage.
    In a DETR the analogue is what the previous decoder layer predicts (the encoder's
    top-k query selection for the first layer): each query paints its box, softly edged
    (half a feature cell), weighted by its best class probability; the map is the maximum
    over queries. No extra loss is added (the paper names none). Denoising queries are
    excluded by the caller: they are built from ground truth during training only.

    boxes: [B, Q, 4] normalised cx, cy, w, h; scores: [B, Q] in [0, 1]. Returns [B, 1, h, w].
    """
    boxes = boxes.float()
    scores = scores.float()
    cx, cy, bw, bh = boxes.unbind(-1)
    x1, x2 = (cx - bw / 2)[..., None], (cx + bw / 2)[..., None]
    y1, y2 = (cy - bh / 2)[..., None], (cy + bh / 2)[..., None]
    xs = (torch.arange(w, device=boxes.device, dtype=boxes.dtype) + 0.5) / w
    ys = (torch.arange(h, device=boxes.device, dtype=boxes.dtype) + 0.5) / h
    tx, ty = 0.5 / w, 0.5 / h
    mx = torch.sigmoid((xs - x1) / tx) * torch.sigmoid((x2 - xs) / tx)  # [B, Q, w]
    my = torch.sigmoid((ys - y1) / ty) * torch.sigmoid((y2 - ys) / ty)  # [B, Q, h]
    heat = (scores[..., None, None] * my[..., :, None] * mx[..., None, :]).amax(dim=1)
    return heat[:, None]
