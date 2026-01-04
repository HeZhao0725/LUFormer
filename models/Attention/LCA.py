"""
Localized Compound Attention Block
modified by: zhaohewellbeing@outlook.com 2026-01-02
"""


import torch
import torch.nn as nn
from timm.layers import DropPath
from einops import rearrange
from functools import partial

try:
    from ..FFN.LGFN import LGFN_blk
    from .SDA import window_partition, window_reverse
    from ..DWT.DWTConv import create_wavelet_filter, wavelet_transform

except ImportError:
    import sys
    import os
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(cur_dir))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from models.FFN.LGFN import LGFN_blk
    from models.Attention.SDA import window_partition, window_reverse
    from models.DWT.DWTConv import create_wavelet_filter, wavelet_transform


# ------------------- #
#      Attention      #
# ------------------- #
class DWT_WinAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, 
                 qkv_bias: bool=True, wt_type: str='haar',
                 attn_drop: float=0., 
                ):
        """
        In-shape: [b * numW, Wh, Ww, C] -> Out-shape: [b * numW, C, Wh, Ww]
        dim: Channels of input feature
        num_heads: Number of heads
        qkv_bias: Whether to use bias in conv for qkv patch embedding
        wt_type: Wavelet basis type
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        # Learnable denominator in attention calculation 
        # self.scale = qk_scale or head_dim ** -0.5
        self.temperature1 = nn.Parameter(torch.ones(num_heads, 1, 1)) # α
        self.temperature2 = nn.Parameter(torch.ones(num_heads, 1, 1)) # β

        ## Patch Embedding
        self.qkv = nn.Conv2d(dim, dim*5, kernel_size=1, bias=qkv_bias)
        self.qkv_dwconv = nn.Conv2d(dim*5, dim*5, kernel_size=3, stride=1, padding=1, groups=dim*5, bias=qkv_bias)
        ## Wavelet Transform
        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_size=dim, out_size=dim, type=torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.wt_function = partial(wavelet_transform, filters=self.wt_filter)
        ## lepe for V
        self.lepe = nn.Conv2d(self.dim, self.dim, kernel_size=3, stride=1, padding=3//2, groups=self.dim)
        ## Out_proj
        # self.proj = nn.Linear(dim, dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        ## Others
        self.attn_drop = nn.Dropout(attn_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, Wh, Ww, C = x.shape
        # [b * numW, Wh, Ww, C]
        # Q K V patchembedding
        x = rearrange(x,'b h w c -> b c h w').contiguous()
        qkv = self.qkv_dwconv(self.qkv(x))  # [b*numW, 5c, Wh, Ww]
        q1, k1, q2, k2, v = qkv.chunk(5, dim=1) # [b*numW, c, Wh, Ww]

        # lepe
        lepe = self.lepe(v) 

        # Transform q2 and k2 to the wavelet low-frequency (LL) domain
        q2 = self.wt_function(q2)
        q2 = q2[:,:,0,:,:] # [b*numW, c, Wh/2, Ww/2]
        k2 = self.wt_function(k2)
        k2 = k2[:,:,0,:,:] # [b*numW, c, Wh/2, Ww/2]
        
        # reshape
        q1 = rearrange(q1,'b c h w -> b (h w) c').contiguous()
        k1 = rearrange(k1,'b c h w -> b (h w) c').contiguous()
        v  = rearrange(v, 'b c h w -> b (h w) c').contiguous()
        q2 = rearrange(q2,'b c h w -> b (h w) c').contiguous()
        k2 = rearrange(k2,'b c h w -> b (h w) c').contiguous()
        # multi head
        q1 = rearrange(q1, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        k1 = rearrange(k1, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        v  = rearrange(v,  'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        q2 = rearrange(q2, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        k2 = rearrange(k2, 'b n (num_h d) -> b num_h n d', num_h=self.num_heads).contiguous()
        # normalize 
        # Use a learnable temperature parameter, with prior normalization recommended to avoid unreasonable values in Softmax()
        q1 = torch.nn.functional.normalize(q1, dim=-1)
        k1 = torch.nn.functional.normalize(k1, dim=-1)
        v  = torch.nn.functional.normalize(v, dim=-1)
        q2 = torch.nn.functional.normalize(q2, dim=-1)
        k2 = torch.nn.functional.normalize(k2, dim=-1)

        # Attention--spatial part
        attn = (q1 @ k1.transpose(-2, -1)) * self.temperature1 #[b_, num_h, n, n]
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        out1 = (attn @ v).transpose(1, 2) # [b_, n, num_h, d]
        # Attention--dwt part
        attn2= (k2.transpose(-2, -1) @ q2) * self.temperature2 # [b_, num_h, d, d]
        attn2= self.softmax(attn2)
        attn2 = self.attn_drop(attn2)
        out2 = (attn2 @ v.transpose(-2, -1)) # [b_, num_h, d, n]
        
        # Fusion
        out1 = rearrange(out1,'b (h w) num_h d -> b (num_h d) h w', num_h=self.num_heads, h=Wh, w=Ww).contiguous()
        out2 = rearrange(out2,'b num_h d (h w) -> b (num_h d) h w', num_h=self.num_heads, h=Wh, w=Ww).contiguous()
        out  = out1 * out2 # [b*numW, c, Wh, Ww]

        # Out
        out = out + lepe
        out = self.proj(out) # [b*numW, c, Wh, Ww]
        return out


# -------------- #
#      LCA       #
# -------------- #
class LCA_blk(nn.Module):
    def __init__(self, dim: int,  
                 before_attn_dwconv: int=3,
                 wt_type: str='haar',
                 bias: bool=True,
                 win_size: int=8, num_heads: int=1,
                 mlp_kernel: int=3, mlp_ratio: float=2.625,
                 drop_path: float=0.1):
        """
        IN-shape: [B, C, H, W] -> OUT-shape: [B, C, H, W]
        dim: Channels of input feature 
        before_attn_dwconv: CPE convolution size
        """
        super().__init__()
        self.dim = dim
        self.win_size = win_size

        # position encoding
        self.pos_embed = nn.Conv2d(dim, dim, kernel_size=before_attn_dwconv, padding=1, groups=dim)
        # norm 1
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        # Attention
        self.attn = DWT_WinAttention(dim=dim, num_heads=num_heads, qkv_bias=bias, wt_type=wt_type)
        # drop
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # norm 2
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        # ffn
        self.ffn = LGFN_blk(dim=dim, kernel_size=mlp_kernel, ffn_expansion_factor=mlp_ratio, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ## pos encoding
        x = x + self.pos_embed(x)
        short1 = rearrange(x, 'b c h w -> b h w c').contiguous()
        ## norm
        x = rearrange(x, 'b c h w -> b h w c').contiguous()
        x = self.norm1(x)  #! [b,h,w,c]
        ## Attention
        # partition windows 
        x_windows = window_partition(x, self.win_size) # [B*numW, Wh, Ww, C]
        # W-MSA/SW-MSA && merge windows
        attn_windows = self.attn(x_windows)  # [B*numW, C, Wh, Ww]
        attn_windows = attn_windows.view(-1, self.win_size, self.win_size, C).contiguous()
        out1 = window_reverse(attn_windows, self.win_size, H, W)  # [B, H, W, C]
        ## drop
        out1 = rearrange(out1,'b h w c -> b (h w) c').contiguous()
        out1 = self.drop_path(out1)
        out1 = rearrange(out1,'b (h w) c -> b h w c', h=H, w=W).contiguous()
        # merge
        out1 = short1 + out1 # [B, H, W, C]
        ## Norm
        short2 = rearrange(out1,'b h w c -> b c h w').contiguous()
        out2 = self.norm2(out1)  # [b,h,w,c]
        out2 = rearrange(out2, 'b h w c -> b c h w').contiguous()
        ## FFN
        out2 = self.ffn(out2)
        ## drop
        out2 = rearrange(out2,'b c h w -> b (h w) c').contiguous()
        out2 = self.drop_path(out2)
        out2 = rearrange(out2,'b (h w) c -> b c h w', h=H, w=W).contiguous()
        # merge
        out2 = out2 + short2
        return out2


if __name__ == '__main__':
    x = torch.rand([1, 32, 128, 128])
    blk = LCA_blk(dim=32)
    x = blk(x)
    print(x.shape)