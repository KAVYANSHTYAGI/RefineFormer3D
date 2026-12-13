"""Three fusion stages, a final x2 upsampling stage and the segmentation heads."""
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import GhostConv3D
from ..functional import dynamic_group_norm, resize_logits
from .decoder_block3d import DecoderBlock3D


class RefinedDecoderHead3D(nn.Module):
    """Decode the four encoder features into full-resolution logits.

    Besides the main head there are two auxiliary 1x1x1 heads (decoder stages 2 and 3)
    used for deep supervision. ``final_up`` always uses a GhostConv3D, matching the
    trained model, regardless of the ``ghost`` switch of the other blocks.

    With ``full_res_channels > 0`` the final stage also receives full-resolution detail features, concatenated after
    the x2 up-sampling, so the last prediction is not made from up-sampled half-resolution features alone.
    """

    def __init__(self, encoder_channels: Sequence[int], decoder_channels: Sequence[int],
                 num_classes: int, ghost: bool = True, full_res_channels: int = 0):
        super().__init__()
        enc, dec = list(encoder_channels), list(decoder_channels)
        self.decode3 = DecoderBlock3D(enc[3], enc[2], dec[0], ghost=ghost)
        self.decode2 = DecoderBlock3D(dec[0], enc[1], dec[1], ghost=ghost)
        self.decode1 = DecoderBlock3D(dec[1], enc[0], dec[2], ghost=ghost)

        self.aux2 = nn.Conv3d(dec[1], num_classes, kernel_size=1)
        self.aux3 = nn.Conv3d(dec[2], num_classes, kernel_size=1)

        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            GhostConv3D(dec[2] + full_res_channels, dec[3], ratio=2, kernel_size=3, padding=1),
            dynamic_group_norm(dec[3]),
            nn.SiLU(),
            nn.Dropout3d(p=0.1),
        )
        self.seg_head = nn.Conv3d(dec[3], num_classes, kernel_size=1)

    def forward(self, features: List[torch.Tensor], out_size: Sequence[int],
                full_res: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        c1, c2, c3, c4 = features
        x = self.decode3(c4, c3)
        x = self.decode2(x, c2)
        aux2 = self.aux2(x)
        x = self.decode1(x, c1)
        aux3 = self.aux3(x)
        if full_res is not None:
            x = F.interpolate(x, size=full_res.shape[2:], mode="trilinear", align_corners=False)
            x = self.final_up[1:](torch.cat([x, full_res], dim=1))
        else:
            x = self.final_up(x)
        main = self.seg_head(x)
        return {
            "main": resize_logits(main, out_size),
            "aux2": resize_logits(aux2, out_size),
            "aux3": resize_logits(aux3, out_size),
        }
