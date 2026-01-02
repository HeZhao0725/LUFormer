"""
Sorted Dilation Attention Block
modified by: zhaohewellbeing@outlook.com 2026-01-02
"""


import torch
import torch.nn as nn
from timm.layers import DropPath
from einops import rearrange


try:
    from ..FFN.LGFN import LGFN_blk
    from ...utils.cauculate_utils import count_parameters
except ImportError:
    import sys
    import os
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(cur_dir))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from models.FFN.LGFN import LGFN_blk 
    from utils.cauculate_utils import count_parameters


# ---------------------- #
#     Some components    #
# ---------------------- #
## Secondary components
class conv_proj(nn.Module):
    def __init__(self, dim: int, bias: bool=True):
        """
        ## convolution for patchEmbedding 
        Args:
            dim: Input feature dim
            bias: Whether to use bias in convolution
        """
        super().__init__()
        self.q1 = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias)
        self.q3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H = int(torch.sqrt(torch.tensor(N)).item())
        x = rearrange(x, 'b (h w) c -> b c h w', h=H).contiguous()
        x = self.q3(self.q2(self.q1(x))) # [b,c,h,w]
        x = rearrange(x,'b c h w -> b (h w) c').contiguous()
        return x


## Primary components
class CALayer(nn.Module):
    def __init__(self, channel: int=64, reduction: int=16, bias: bool=False):
        """
        IN-shpe: [b, c, h, w] -> OUT-shpe: [b, c, h, w]
        """
        super().__init__()
        # global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale 
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class Dilated_WinAttention(nn.Module):
    def __init__(self, dim: int=64,
                 num_heads: int=1, 
                 token_projection: str='conv', qkv_bias: bool=True, 
                 qk_scale: float=None, 
                 attn_drop: float=0.
                 ):
        """
        IN-shaop: [b * numW, Wh, Ww, c] -> OUT-shape: [b * numW, (Wh * Ww), c]
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # patch embedding
        if token_projection == 'conv':
            self.q = conv_proj(dim, qkv_bias)
            self.k = conv_proj(dim, qkv_bias)
            self.v = conv_proj(dim, qkv_bias)
        else:
            self.q = nn.Linear(dim, dim, bias=qkv_bias)
            self.k = nn.Linear(dim, dim, bias=qkv_bias)
            self.v = nn.Linear(dim, dim, bias=qkv_bias)
        
        # dropout in attention-map 
        self.attn_drop = nn.Dropout(attn_drop)

        # out
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        B_, _, _, C = q.shape # [b * numW, Wh, Ww, c] 

        # Q K V patchembedding
        q = rearrange(q, 'b wh ww c -> b (wh ww) c').contiguous() # [b * numW, (Wh * Ww), c]
        q = self.q(q)
        k = rearrange(kv,'b wh ww c -> b (wh ww) c').contiguous()
        k = self.k(k)
        v = rearrange(kv,'b wh ww c -> b (wh ww) c').contiguous()
        v = self.v(v)

        # multi head
        q = rearrange(q, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        q = q * self.scale
        k = rearrange(k, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        v = rearrange(v, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()

        # Attention
        attn = (q @ k.transpose(-2, -1))
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2) 
        x = rearrange(x, 'b n num_h d -> b n (num_h d)', num_h=self.num_heads).contiguous()
        x = self.proj(x) 
        return x # [b * numW, (Wh * Ww), c]


def window_partition(x: torch.Tensor, win_size: int=8):
    B, H, W, C = x.shape
    x = x.view(B, H // win_size, win_size, W // win_size, win_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win_size, win_size, C)  # B' ,Wh ,Ww ,C
    return windows
def window_reverse(windows: torch.Tensor, win_size: int=8, H: int=512, W: int=512):
    # B' ,Wh ,Ww ,C
    B = int(windows.shape[0] / (H * W / win_size / win_size))
    x = windows.view(B, H // win_size, W // win_size, win_size, win_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ------------ #
#     SDA      # 
# ------------ #
class SDA_blk(nn.Module):
    def __init__(self, dim: int=64, 
                 before_attn_dwconv: int=3,
                 cab_reduction: int=8, cab_bias: bool=True,
                 win_size: int=8, ratio: float=1.,
                 num_heads: int=1, token_projection: str='conv',
                 mlp_kernel: int=3, mlp_ratio: float=2.625,
                 drop_path: float=0.1):
        """
        IN-shpe: [b, c, h, w] -> OUT-shpe: [b, c, h, w]
        """
        super().__init__()
        self.dim = dim
        self.win_size = win_size
        self.overlap_win_size = int(ratio * win_size) + win_size

        # position encoding (conditional PE)
        self.pos_embed = nn.Conv2d(dim, dim, kernel_size=before_attn_dwconv, padding=1, groups=dim)
        # norm 1
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        # CAB
        self.cab = CALayer(channel=dim, reduction=cab_reduction, bias=cab_bias)
        # overlapping
        self.unfold = nn.Unfold(kernel_size=(self.overlap_win_size, self.overlap_win_size),
                                stride=self.win_size,
                                padding=(self.overlap_win_size - self.win_size) // 2
                                )
        # attention
        self.attn = Dilated_WinAttention(dim=dim, num_heads=num_heads,
                                     token_projection=token_projection,
                                     qkv_bias=True
                                    )
        # dropout in output of MSA / FFN
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # norm 2
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        # ffn s
        self.ffn = LGFN_blk(dim=dim, kernel_size=mlp_kernel, 
                           ffn_expansion_factor=mlp_ratio,
                           bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ## pos encoding
        x = x + self.pos_embed(x)
        short1 = rearrange(x, 'b c h w -> b h w c').contiguous()

        ## LN
        x = rearrange(x, 'b c h w -> b h w c').contiguous()
        x = self.norm1(x)  

        ## parallel branch 1 - CAB
        x1 = rearrange(x, 'b h w c -> b c h w').contiguous()
        x1 = self.cab(x1)  # [b,c,h,w]
        x1 = rearrange(x1, 'b c h w -> b h w c').contiguous()

        ## parallel branch 2 - SDA
        # SORT
        x_sort ,idx_h = x[:, :, :, : C // 2].sort(-3)
        x_sort ,idx_w = x_sort.sort(-2)
        x[:, :, :, :C // 2] = x_sort
        # partition windows for Q 
        x_windows_q = window_partition(x, self.win_size) # [b * nW, Wh, Ww, c]
        # partition windows for KV  
        #NOTE: The centers of num_win should be consistent; compared to Q, they only contain an additional portion of pixel content.
        x_windows_kv = rearrange(x, 'b h w c -> b c h w').contiguous()
        x_windows_kv = self.unfold(x_windows_kv) #! [b, c * over_win_size * over_win_size, nW]
        x_windows_kv = rearrange(x_windows_kv, 'b (c oh ow) numW -> (numW b) oh ow c',
                                 ow=self.overlap_win_size,
                                 oh=self.overlap_win_size,
                                 c=C
                                ).contiguous() # [b * nW, over_win_size, over_win_size, c]
        
        # W-MSA/SW-MSA & merge windows
        attn_windows = self.attn(x_windows_q, x_windows_kv)  # [b * numW, (Wh * Ww), c]
        attn_windows = attn_windows.view(-1, self.win_size, self.win_size, C).contiguous()
        out1 = window_reverse(attn_windows, self.win_size, H, W)  # [b, h, w, c]
        # Inverse-SORT
        out1_replace = out1[:, :, :, : C // 2]
        out1_replace = torch.scatter(out1_replace, -2, idx_w, out1_replace)
        out1_replace = torch.scatter(out1_replace, -3, idx_h, out1_replace)
        out1[:, :, :, : C // 2] = out1_replace # [b, h, w, c]
        # drop
        out1 = rearrange(out1, 'b h w c -> b (h w) c').contiguous()
        out1 = self.drop_path(out1)
        out1 = rearrange(out1, 'b (h w) c -> b h w c', h=H, w=W).contiguous()
        # merge
        out1 = x1 + short1 + out1 # [b, h, w, c]

        ## FFN
        # norm
        out2 = self.norm2(out1)  # [b, h, w, c]
        short2 = rearrange(out1, 'b h w c -> b c h w').contiguous()
        out2 = rearrange(out2, 'b h w c -> b c h w').contiguous()
        # ffn
        out2 = self.ffn(out2)
        # drop
        out2 = rearrange(out2, 'b c h w -> b (h w) c').contiguous()
        out2 = self.drop_path(out2)
        out2 = rearrange(out2, 'b (h w) c -> b c h w', h=H, w=W).contiguous()
        # merge
        out2 = out2 + short2
        return out2


if __name__ == '__main__':
    x = torch.rand([1, 32, 128, 128])
    blk = SDA_blk(dim=32)

    x = blk(x)
    print(x.shape)
    para = count_parameters(blk, output_file=None)
    print(para)