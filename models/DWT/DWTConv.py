"""
DWTConv
from paper: Wavelet Convolutions for Large Receptive Fields
modified by: zhaohewellbeing@outlook.com 2025-12-30
"""


import pywt
import torch
import torch.nn.functional as F
import torch.nn as nn
from functools import partial
from typing import List


#-------------------------#
#     Wavelat Tools       #
#-------------------------#
def create_wavelet_filter(wave: str, in_size, out_size, type=torch.float):
    """
    Obtain the wavelet transform filter
    Args:
        wave: Wavelet basis type
        in_size: channels of input feature
        out_size: channels of output feature, (according to the paper) must satisfy: in_channels==out_channels
    Returns:
        dec_filters: filters for forward wavelet transform
        rec_filters: filters for inverse wavelet transform
        out-shape: torch.Tensor([out/in_size * 4, 1, L, L]) 
            L: Different wavelet basis selections correspond to different filter sizes
    """
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters

def wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """
    IN-shape: 
        x: [B, C, H, W]
        filters: [C * 4, 1, L, L] (Grouped in fours)
    OUT-shape: 
        [B, C, 4, H/2, W/2], [:, :, 0/1/2/3, :, :] stand for (LL, LH, HL, HH)
    """
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    ## use preconfigured convolution kernels, and adopt F.conv2d here.
    # filter: wavelet-transform filter
    # stride == 2: Fixed value: Wavelet transform must ensure the output subband resolution is half of the input.
    # groups: Perform wavelet transform independently for each channel.
    x = F.conv2d(x, weight=filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x

def inverse_wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """
    IN-shape: 
        x: [B, C, 4, H/2, W/2]
        filter: [C * 4, 1, L, L]
        Ensure the order of LL, LH, HL, HH is consistent
    OUT-shape: 
        [B, C, H, W]
    """
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    # Ensure the order of LL, LH, HL, HH is consistent
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


class WaveletTransform(nn.Module):
    def __init__(self, filters: torch.Tensor):
        super().__init__()
        # self.register_buffer('filters', filters)  
        self.filters = nn.Parameter(filters, requires_grad=False)

    def forward(self, x: torch.Tensor):
        return wavelet_transform(x, self.filters)

class InverseWaveletTransform(nn.Module):
    def __init__(self, filters: torch.Tensor):
        super().__init__()
        # self.register_buffer('filters', filters)  
        self.filters = nn.Parameter(filters, requires_grad=False)
        
    def forward(self, x: torch.Tensor):
        return inverse_wavelet_transform(x, self.filters)


# ------------------------- #
#      Scale in Channel     #
# ------------------------- #
class _ScaleModule(nn.Module):
    def __init__(self, dims: List[int], init_scale: float=1.0, init_bias: float=0.):
        """
        IN-shape: [B, C, H, W] -> OUT-shape: [B, C, H, W]
        learn a weight for the feature map of each channel.
        Args:
            dims: List[int] represents the shape of the input tensor, suach as [1, in_channels, 1, 1]
            init_scale: Initialize weight values
        """
        super().__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None if init_bias <= 0 else init_bias
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.mul(self.weight, x)


# ------------------------- #
#         WTConv2d          #
# ------------------------- #
class WTConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int=5, bias: bool=True, 
                 wt_levels: int=1, 
                 wt_type: str='haar',
                 stride: int=1,):
        """
        IN-shape: [B, C, H, W] -> OUT-shape: [B, C, H, W]
        Args:
            in_channels: channels of input feature
            out_channels: channels of output feature, (according to the paper) must satisfy: in_channels==out_channels
            kernel_size: conv kernel size
            bias: conv bias
            wt_levels: Total number of wavelet transforms to perform
            wt_type: Wavelet basis type
            stride: if stride > 1, downsampling of the feature resolution is performed in the final output step
        """
        super().__init__()

        # validate input parameters
        assert in_channels == out_channels, f"in_channels ({in_channels}) must equal out_channels ({out_channels})"
        assert wt_levels > 0, f"wt_levels must be positive, got {wt_levels}"

        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        # get dwt filter
        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        #NOTE Convolution kernel registration is for model parameter traceability.
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False) 
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)
        # partial fixes the filter as a constant parameter to simplify function passing.
        self.wt_function = partial(wavelet_transform, filters = self.wt_filter)
        self.iwt_function = partial(inverse_wavelet_transform, filters = self.iwt_filter)
        # self.wt_function = WaveletTransform(self.wt_filter)
        # self.iwt_function = InverseWaveletTransform(self.iwt_filter)

        # skip connection 
        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', 
                                   stride=1, dilation=1, groups=in_channels, bias=bias)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        # in each level wt, use one set of convolutions to process the four frequencies of the wavelet transform
        self.wavelet_convs = nn.ModuleList([
            nn.Conv2d(in_channels*4, in_channels*4, kernel_size, padding='same', stride=1, dilation=1, groups=in_channels*4, bias=False) 
            for _ in range(self.wt_levels)
        ])
        # in each level wt, use _ScaleModule to earn weighting parameters along the channel dimension.
        self.wavelet_scale = nn.ModuleList([
            _ScaleModule([1, in_channels*4, 1, 1], init_scale=0.1) 
            for _ in range(self.wt_levels)
        ])

        # output project
        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride, groups=in_channels)
        else:
            self.do_stride = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x
        
        ## Forward transform
        for i in range(self.wt_levels):
            # In each level of the wavelet transform
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            # if H/W of curr_x_ll not an even number
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = self.wt_function(curr_x_ll) 
            # update curr_x_ll for next level
            shape_x = curr_x.shape # [b, c, 4, h', w']
            curr_x_ll = curr_x[:, :, 0, :, :] 
            
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4]) # [b, 4c, h', w']
            # convolution + scale_in_channelDimension
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)
            # save each level's output
            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :]) 

        ## Bottom2up inverse transform
        next_x_ll = 0
        for i in range(self.wt_levels-1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop() 
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0
        
        x = self.base_scale(self.base_conv(x))
        x = x + x_tag
        
        if self.do_stride is not None:
            x = self.do_stride(x)
        return x


if __name__ == '__main__':
    ## module test
    # create_wavelet_filter
    transform, inv_transform = create_wavelet_filter('haar', 3, 3)
    # print(transform, inv_transform)
    """
    tensor([
        [[[ 0.5000,  0.5000],
          [ 0.5000,  0.5000]]],
        [[[ 0.5000,  0.5000],
          [-0.5000, -0.5000]]],
        [[[ 0.5000, -0.5000],
          [ 0.5000, -0.5000]]],
        [[[ 0.5000, -0.5000],
          [-0.5000,  0.5000]]]
        ]) 
    tensor([
        [[[ 0.5000,  0.5000],
          [ 0.5000,  0.5000]]],
        [[[ 0.5000,  0.5000],
          [-0.5000, -0.5000]]],
        [[[ 0.5000, -0.5000],
          [ 0.5000, -0.5000]]],
        [[[ 0.5000, -0.5000],
          [-0.5000,  0.5000]]]
        ])
    """
    # test dwt
    origin_f = torch.rand([1, 3, 4, 4])
    output_f = wavelet_transform(origin_f, transform)
    output_f = inverse_wavelet_transform(output_f, inv_transform)

    print("origin shape:", origin_f.shape)
    print("output shape:", output_f.shape)

    is_equal = torch.equal(origin_f, output_f)
    print(f"torch.equal(): {is_equal}")

    origin_f_rounded = torch.round(origin_f * 10000) / 10000
    output_f_rounded = torch.round(output_f * 10000) / 10000
    is_equal_4dec = torch.equal(origin_f_rounded, output_f_rounded)
    print(f"torch.equal() (.0000): {is_equal_4dec}")

    ## WTConv2d
    blk = WTConv2d(in_channels=3, out_channels=3, wt_levels=4, stride=2)
    output_f = blk(output_f)
    print(output_f.shape) # torch.Size([1, 3, 2, 2])


    

