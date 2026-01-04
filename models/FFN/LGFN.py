"""
Large-range Gated Feedforward Network Block
modified by: zhaohewellbeing@outlook.com 2026-01-02
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os


try:
    from ..DWT.DWTConv import WTConv2d
except ImportError:
    # If relative import fails (when run directly), add parent directory to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from models.DWT.DWTConv import WTConv2d


class LGFN_blk(nn.Module):
    def __init__(self, dim: int, kernel_size: int=3, 
                 ffn_expansion_factor: float=2.625, bias: bool=False):
        """
        Large-range Gated Feedforward Network Block
        IN-shape: [B, C, H, W] -> OUT-shape: [B, C, H, W]
        Args:
            dim: channel of input feature
            ffn_expansion_factor: expand factor δ in LGFN, δ / 2 == ffn_expansion_factor
            kernel_size: conv kernel size
            bias : conv bias
        """
        super().__init__()

        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias) # [b, c * 2 * δ, h, w]
        # Depth-wise Conv 
        self.dwconv_5 = nn.Conv2d(hidden_features//4, hidden_features//4, kernel_size=5, stride=1, padding=2, groups=hidden_features//4, bias=bias)
        # Wavelet Conv
        self.dwconv_dilated2_1=WTConv2d(in_channels=(hidden_features//4), out_channels=(hidden_features//4),
                                        wt_levels=2, kernel_size=kernel_size, bias=bias,
                                        wt_type='haar')

        self.p_unshuffle = nn.PixelUnshuffle(2)
        self.p_shuffle = nn.PixelShuffle(2)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B, C, H, W = x.shape
        x = self.project_in(x)  # [b, c*δ*2, h, w]
        x = self.p_shuffle(x)   # [b, c*δ*2//4, 2h, 2w], (δ*2//4) present ffn_expansion_factor

        x1, x2 = x.chunk(2, dim=1) # [b, c*δ//4, 2h, 2w]
        x1 = self.dwconv_5(x1)
        x2 = self.dwconv_dilated2_1(x2)
        x = F.mish(x2) * x1
        x = self.p_unshuffle(x)
        x = self.project_out(x)
        return x


if __name__ == '__main__':

    def count_parameters(model, output_file=None):
        """
        Calculate the number of trainable parameters (in millions, M)
        
        Returns:
            float: Number of trainable parameters in millions (M)
        """
        total_params = 0
        
        if output_file is not None:
            with open(output_file, 'w') as f:
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        num_params = param.numel()
                        f.write(f"{name}: {num_params}\n")
                        total_params += num_params
                f.write(f"Total Parameters: {total_params}\n")
        else:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    num_params = param.numel()
                    total_params += num_params
        
        return total_params / 10 ** 6


    x = torch.rand([1,32,256,256],dtype=torch.float32)
    blk = LGFN_blk(dim=32, kernel_size=3) 
    with torch.cuda.amp.autocast():
        x = blk(x)
    print(x.shape)
    para = count_parameters(blk, output_file=None)
    print(para)
