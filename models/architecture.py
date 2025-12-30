"""
Implementation details of the LUFormer model
modified by: zhaohewellbeing@outlook.com 2025-12-26
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch import einsum
import numpy as np
from typing import List, Union
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


# ------------------ #
#    RGB -> YCrCb    #
# ------------------ #
class RGB2YCbCr(nn.Module):
    def __init__(self, y_only: bool=True):
        super().__init__()
        self.y_only = y_only
        
        if y_only:
            # Extract only the Y-channel image features
            self.weight = torch.tensor([[65.481], [128.553], [24.966]]) # for R, G, B
            self.bias = 16.0
        else:
            self.weight = torch.tensor([[65.481, -37.797, 112.0], 
                                        [128.553, -74.203, -93.786], 
                                        [24.966, 112.0, -18.214]])
            self.bias = torch.tensor([16, 128, 128]).view(1, 3, 1, 1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(img.device)
        bias = self.bias
        if self.y_only:
            out_img = torch.matmul(img.permute(0, 2, 3, 1), weight).permute(0, 3, 1, 2) + bias
            out_img = out_img / 255.0
            return out_img[:, :1, :, :]
        else:
            bias = bias.to(img.device)
            out_img = torch.matmul(img.permute(0, 2, 3, 1), weight).permute(0, 3, 1, 2) + bias
            out_img = out_img / 255.0
            return out_img


# ----------------------- #
#    Input/Output Proj    #
# ----------------------- #
class InputProj(nn.Module):
    def __init__(self, in_channel: int=3, out_channel: int=64, 
                 kernel_size: int=3, stride: int=1, 
                 norm_layer=None, 
                 act_layer=nn.LeakyReLU):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=kernel_size // 2),
            act_layer()
        )
        if norm_layer is not None:
            self.norm = norm_layer(out_channel)
        else:
            self.norm = None
        self.in_channel = in_channel
        self.out_channel = out_channel

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x) 
        if self.norm is not None:
            x = self.norm(x)
        return x


# -------------------------------------------- #
#   DDHA  Dual Domain Hybrid Attention Block   #    
# -------------------------------------------- #
class DDHA(nn.Module):
    def __init__(self, dim: int, num_blocks: int=1,
                 cpe_kernel: int=3, 
                 cab_reduc: int=16, cab_bias: bool=True,
                 win_size: int=8, ratio: float=0.5, num_heads: int=1,
                 mlp_kernel: int=3, mlp_ratio: float=2.625,
                 drop_path: Union[float, List[float]]=0.1):
        """
        # Dual Domain Hybrid Attention Block
        ## IN-shape: [B, C, H, W] --> OUT-shape: [B, C, H, W]
        Args:
            dim: channel of the input feature
            num_blocks: in spatial-domain SDA is repeated r times, r == num_blocks
            cpe_kernel: Kernel size in CPE(conditional position encoding) 
            cab_reduc: Channel reduction ratio in CAB(channel attention block)
            cab_bias: Whether to enable bias bias in CAB
            win_size: window size in SDA/LCA
            num_heads: Number of heads of MSA in SDA/LCA
            ratio: the dilation ratio μ, μ == ratio
            mlp_kernel: kernel_size in LGFN
            mlp_ratio: expand factor δ in LGFN, δ / 2 == mlp_ratio
            drop_path: drop-rate of Dropout after MSA or FFN. Can be a single float or a list of floats.       
        """
        super().__init__() 
        # in spatial domain
        self.att1 = nn.Sequential(*[ 
            nn.Sequential(Overlap_WinAttention_blk(dim=dim,before_attn_dwconv=cpe_kernel,
                                                   cab_reduction=cab_reduc, cab_bias=cab_bias,
                                                   win_size=win_size, ratio=0.0,
                                                   num_heads=num_heads,
                                                   mlp_kernel=mlp_kernel, mlp_ratio=mlp_ratio,
                                                   drop_path=drop_path[0] if isinstance(drop_path, list) else drop_path),
                          Overlap_WinAttention_blk(dim=dim,before_attn_dwconv=cpe_kernel,
                                                   cab_reduction=cab_reduc, cab_bias=cab_bias,
                                                   win_size=win_size, ratio=ratio, # dilation ratio
                                                   num_heads=num_heads,
                                                   mlp_kernel=mlp_kernel, mlp_ratio=mlp_ratio,
                                                   drop_path=drop_path[1] if isinstance(drop_path, list) else drop_path)
                        ) 
            for i in range(num_blocks)
        ])
        # in frequency domain
        self.att2 = wtFormer_blk(dim=dim, before_attn_dwconv=cpe_kernel,
                                 wt_type='haar', bias=True,
                                 win_size=win_size, num_heads=num_heads, 
                                 mlp_kernel=mlp_kernel, mlp_ratio=mlp_ratio,
                                 drop_path=drop_path[1] if isinstance(drop_path, list)else drop_path)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.att2(self.att1(x))
        return x




# ------------------ #
#      LUFormer      #
# ------------------ #
class LUFormer(nn.Module):
    def __init__(self, in_ch: int=3, 
        embed_dim: int=32, out_chans: int=3,
        num_blocks: List[int]=[1,1,2,4,4,2,1,1],
        num_heads: List[int]=[1,2,4,8,8,4,2,1],
        cpe_kernel: int=3, cab_bias: bool=True,
        win_size: int=8, ratio: float=0.5, 
        mlp_kernel: int=3,
        drop_path: float=0.1):
        """
        Architecture of the LUFormer model.
        Args:
            in_ch: Number of channels of the input image
            out_chans: Number of channels of the output image
            embed_dim: 
            num_blocks:
            num_heads: 
        """
        super().__init__()

        ## drop_path initialize
        encode_dprate = [x.item() for x in torch.linspace(0, drop_path, steps=len(num_blocks))]
        decode_dprate = encode_dprate[::-1]
        
        ## get Y-channel
        self.get_Y = RGB2YCbCr()

        ## Input Proj
        self.inproj = InputProj(in_channel=self.in_ch, out_channel=embed_dim, 
                                kernel_size=3, stride=1, act_layer=nn.GELU)
        
        ## Encoder 
        self.encoder0 = DDHA(dim=embed_dim,
                              num_blocks=num_blocks[0],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=4, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[0],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=encode_dprate[0:2])
        self.downsample0 = Downsample(embed_dim,(2*embed_dim))

        self.encoder1 = DDHA(dim=(2*embed_dim),
                              num_blocks=num_blocks[1],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=8, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[1],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=encode_dprate[2:4])
        self.downsample1 = Downsample((2*embed_dim),(4*embed_dim))

        self.encoder2 = DDHA(dim=(4*embed_dim),
                              num_blocks=num_blocks[2],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=16, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[2],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=encode_dprate[4:6])
        self.downsample2 = Downsample((4*embed_dim),(8*embed_dim))

        self.encoder3 = DDHA(dim=(8*embed_dim),
                              num_blocks=num_blocks[3],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=16, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[3],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=encode_dprate[6:8])
        
        # Pooling_Branch
        self.in_Poo0 = SkipPatchEmbed(4,4)
        self.in_Poo1 = SkipPatchEmbed(4,4)
        self.in_Poo2 = SkipPatchEmbed(4,4)

        # 1x1conv reshape_channel
        self.re_ch_con_1 = nn.Conv2d((2*embed_dim+4),(2*embed_dim),kernel_size=1,bias=False)
        self.re_ch_con_2 = nn.Conv2d((4*embed_dim+4),(4*embed_dim),kernel_size=1,bias=False)
        self.re_ch_con_3 = nn.Conv2d((8*embed_dim+4),(8*embed_dim),kernel_size=1,bias=False)

        # Decoder
        self.decoder0 = DDHA(dim=(8*embed_dim),
                              num_blocks=num_blocks[4],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=16, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[4],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=decode_dprate[0:2])
        self.upsample0 = Upsample((8*embed_dim),(4*embed_dim))

        self.decoder1 = DDHA(dim=(4*embed_dim),
                              num_blocks=num_blocks[5],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=16, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[5],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=decode_dprate[2:4])
        self.upsample1 = Upsample((4*embed_dim),(2*embed_dim))

        self.decoder2 = DDHA(dim=(2*embed_dim),
                              num_blocks=num_blocks[6],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=8, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[6],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=decode_dprate[4:6])
        self.upsample2 = Upsample((2*embed_dim),(embed_dim))

        self.decoder3 = DDHA(dim=(embed_dim),
                              num_blocks=num_blocks[7],
                              cpe_kernel=cpe_kernel, 
                              cab_reduc=4, cab_bias=cab_bias,
                              win_size=win_size, ratio=ratio,
                              num_heads=num_heads[7],
                              mlp_kernel=mlp_kernel, mlp_ratio=2.625,
                              drop_path=decode_dprate[6:8])

        # 1x1conv reshape_channel
        self.re_ch_de_0 = nn.Conv2d((8*embed_dim),(4*embed_dim),kernel_size=1,bias=False)
        self.re_ch_de_1 = nn.Conv2d((4*embed_dim),(2*embed_dim),kernel_size=1,bias=False)
        self.re_ch_de_2 = nn.Conv2d((2*embed_dim),(embed_dim),kernel_size=1,bias=False)

        # high/low F
        self.get_high = Get_high()
        self.high     = High_Branch(n_feats=embed_dim,embed_dim=embed_dim,cab_reduction=4)

        # output
        self.outproj = OutputProj(in_channel=embed_dim, out_channel=out_chans, 
                                   kernel_size=3, stride=1)

        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)   

    def forward(self,x):
        identity = x 

        y = self.get_Y(x)                           # [b,1,h,w]
        x = torch.concat([x,y],dim=1)               # [b,4,h,w]

        encoder0_in = self.inproj(x)                # [b,32,h,w]
        encoder0_in = self.encoder0(encoder0_in)    #! [b,32,h,w]
        encoder0_ou = self.downsample0(encoder0_in) # [b,64,h/2,w/2]
        pool0       = self.in_Poo0(x)               # [b,4, h/2,w/2]

        encoder1_in = self.re_ch_con_1(torch.cat([encoder0_ou,pool0],dim=1))
                                                    # [b,64,h/2,w/2]
        encoder1_in = self.encoder1(encoder1_in)    #! [b,64,h/2,w/2]
        encoder1_ou = self.downsample1(encoder1_in) # [b,128,h/4,w/4]
        pool1       = self.in_Poo1(pool0)           # [b,4,h/4,w/4]

        encoder2_in = self.re_ch_con_2(torch.cat([encoder1_ou,pool1],dim=1))
                                                    # [b,128,h/4,w/4]
        encoder2_in = self.encoder2(encoder2_in)    #! [b,128,h/4,w/4]
        encoder2_ou = self.downsample2(encoder2_in) # [b,256,h/8,w/8]
        pool2       = self.in_Poo2(pool1)           # [b,4,h/8,w/8]

        encoder3_in = self.re_ch_con_3(torch.cat([encoder2_ou,pool2],dim=1))
                                                    # [b,256,h/8,w/8]
        decoder0_in = self.encoder3(encoder3_in)    # [b,256,h/8,w/8]
        #---------------------------------------
        decoder0_in = self.decoder0(decoder0_in)    # [b,256,h/8,w/8]

        decoder1_in = self.upsample0(decoder0_in)   # [b,128,h/4,w/4] 
        decoder1_in = torch.cat([decoder1_in,encoder2_in],dim=1)
        decoder1_in = self.re_ch_de_0(decoder1_in)  # [b,128,h/4,w/4]
        decoder1_in = self.decoder1(decoder1_in)    # [b,128,h/4,w/4]

        decoder2_in = self.upsample1(decoder1_in)   # [b,64,h/2,w/2]
        decoder2_in = torch.cat([decoder2_in,encoder1_in],dim=1)
        decoder2_in = self.re_ch_de_1(decoder2_in)  # [b,64,h/2,w/2]
        decoder2_in = self.decoder2(decoder2_in)    # [b,64,h/2,w/2]

        #todo 这里与原版的代码有一点出入 原本没有reshapechannel 并且 多一层refinment layer
        decoder3_in = self.upsample2(decoder2_in)   # [b,32,h,w]
        decoder3_in = torch.cat([decoder3_in,encoder0_in],dim=1)
        decoder3_in = self.re_ch_de_2(decoder3_in)  # [b,32,h,w]
        decoder3_in = self.decoder3(decoder3_in)    # [b,32,h,w]
        #---------------------------------------
        # get high Frequency
        x_high, x_low = self.get_high(decoder3_in) #![b,32,h,w]
        out = self.high(x_high,x_low)              #![b,32,h,w]

        #todo refinment part (attention)
        out = self.outproj(out) + identity
        return out 


