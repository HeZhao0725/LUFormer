"""
Development of some model testing tools
modified by: zhaohewellbeing@outlook.com 2026-01-02
"""


from typing import Optional
import torch
import torch.nn as nn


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