"""
Development of some model testing tools
modified by: zhaohewellbeing@outlook.com 2026-01-02
"""


from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
from thop import profile, clever_format
from ptflops import get_model_complexity_info


def count_parameters(model: nn.Module, output_file: Optional[str]=None) -> float:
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


def calculate_flops(model: nn.Module, 
                   input_shape: Tuple[int, ...],
                   method: str='thop',
                   verbose: bool=True) -> Union[float, Tuple[float, float]]:
    """
    Calculate FLOPs (Floating Point Operations) for a PyTorch model
    Args:
        model: PyTorch model
        input_shape: Input tensor shape (C, H, W) or (B, C, H, W)
                     If 3D, batch size will be set to 1
        method: Calculation method, 'thop' or 'ptflops'
        verbose: Whether to print detailed information
    Returns:
        float: FLOPs in GFLOPs (if method='thop')
        tuple: (FLOPs, Params) in GFLOPs and M (if method='ptflops')
    """
    model.eval()
    
    # Prepare input tensor
    if len(input_shape) == 3:
        # (C, H, W) -> (1, C, H, W)
        dummy_input = torch.randn(1, *input_shape)
    elif len(input_shape) == 4:
        # (B, C, H, W)
        dummy_input = torch.randn(*input_shape)
    else:
        raise ValueError(f"input_shape must be 3D (C,H,W) or 4D (B,C,H,W), got {len(input_shape)}D")
    
    if method == 'thop':
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        flops_gflops = flops / 1e9
        params_m = params / 1e6
        
        if verbose:
            print(f"FLOPs: {flops_gflops:.4f} GFLOPs")
            print(f"Parameters: {params_m:.4f} M")
        
        return flops_gflops
    
    elif method == 'ptflops':
        # ptflops expects (C, H, W)
        if len(input_shape) == 4:
            input_shape_3d = input_shape[1:]  # Remove batch dimension
        else:
            input_shape_3d = input_shape
        
        flops_str, params_str = get_model_complexity_info(
            model, 
            input_shape_3d, 
            as_strings=True, 
            print_per_layer_stat=verbose
        )
        
        if verbose:
            print(f"FLOPs: {flops_str}")
            print(f"Parameters: {params_str}")
        
        # Parse strings to floats
        flops_value = float(flops_str.replace('GMac', '').replace('MMac', '').strip())
        params_value = float(params_str.replace('M', '').replace('K', '').strip())
        
        return flops_value, params_value
    
    else:
        raise ValueError(f"Unknown method: {method}. Choose 'thop' or 'ptflops'")