"""
modified by: zhaohewellbeing@outlook.com 2025-12-22
"""


import torch
import os


### rotate and flip
class Augment_RGB_torch:
    def __init__(self):
        pass
    
    # 输入 tensor shape : 

    def transform0(self, input_feature: torch.Tensor):
        """ 无处理 """
        return input_feature   

    def transform1(self, input_feature: torch.Tensor):
        """ 顺时针旋转 90° """
        input_feature = torch.rot90(input_feature, k=1, dims=[-1,-2])
        return input_feature

    def transform2(self, input_feature: torch.Tensor):
        """  旋转 180° """
        input_feature = torch.rot90(input_feature, k=2, dims=[-1,-2])
        return input_feature

    def transform3(self, input_feature: torch.Tensor):
        """ 逆时针 90° """
        input_feature = torch.rot90(input_feature, k=3, dims=[-1,-2])
        return input_feature

    def transform4(self, input_feature: torch.Tensor):
        """ 上下翻转 """
        input_feature = input_feature.flip(-2)
        return input_feature

    # 其余组合
    def transform5(self, input_feature: torch.Tensor):
        input_feature = (torch.rot90(input_feature, k=1, dims=[-1,-2])).flip(-2)
        return input_feature
    def transform6(self, input_feature: torch.Tensor):
        input_feature = (torch.rot90(input_feature, k=2, dims=[-1,-2])).flip(-2)
        return input_feature
    def transform7(self, input_feature: torch.Tensor):
        input_feature = (torch.rot90(input_feature, k=3, dims=[-1,-2])).flip(-2)
        return input_feature