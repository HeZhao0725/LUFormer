"""
modified by: zhaohewellbeing@outlook.com 2025-12-22
"""


import numpy as np
import os
import random
from PIL import Image # For basic image processing
import cv2 
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from utils import Augment_RGB_torch # User-defined module


# ------------- #
#    Tools      #
# ------------- #
# image enforcement policy through : Augment_RGB_torch()
augment = Augment_RGB_torch()
transforms_aug = [
    method for method in dir(augment) 
    if callable(getattr(augment, method)) and not method.startswith('_')
] 

# check
def is_image_file(filename: str) -> bool:
    return any(filename.endswith(extension) for extension in ['jpeg', 'JPEG', 'jpg', 'png', 'JPG', 'PNG', 'gif'])

# load image (such as .png files)
def load_img(filepath: str) -> np.ndarray:
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError(f"Failed to load image from {filepath}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    img = img / 255.0
    return img


# -------------- #
#   DataLoader   #
# -------------- #
class DataLoaderTrain(Dataset):
    def __init__(self, rgb_dir: str, img_options: dict = {'patch_size': 512}, target_transform = None):
        """
        Args:
            rgb_dir: Input RGB image path
            img_options: Dictionary with image processing options, e.g., {'patch_size': 512}
            target_transform:  specific processing methods
        """
        super(DataLoaderTrain, self).__init__()
        
        # Check if rgb_dir exists
        if not os.path.exists(rgb_dir):
            raise ValueError(f"Directory does not exist: {rgb_dir}")
        
        # name of the subdirectory
        gt_dir = 'groundtruth'  
        input_dir = 'degraded_image'
        
        # Check if subdirectories exist
        gt_path = os.path.join(rgb_dir, gt_dir)
        input_path = os.path.join(rgb_dir, input_dir)
        if not os.path.exists(gt_path):
            raise ValueError(f"Groundtruth directory does not exist: {gt_path}")
        if not os.path.exists(input_path):
            raise ValueError(f"Input directory does not exist: {input_path}")
        
        # get all image file names
        clean_files = sorted(os.listdir(gt_path))
        noisy_files = sorted(os.listdir(input_path))
        
        self.target_transform = target_transform
        self.clean_filenames = [os.path.join(gt_path, x) for x in clean_files if is_image_file(x)] # full directory List
        self.noisy_filenames = [os.path.join(input_path, x) for x in noisy_files if is_image_file(x)]

        self.img_options = img_options 

        self.tar_size = len(self.clean_filenames)  # get the number of dataset

    def __len__(self) -> int:
        """Return the size of the dataset."""
        return self.tar_size

    def __getitem__(self, index: int) -> tuple:
        """
        Get a data sample from the dataset.
        
        Args:
            index: Index of the sample to retrieve
            
        Returns:
            tuple: (clean, noisy, clean_filename, noisy_filename)
                - clean: torch.Tensor, shape [C, H, W], pixel range [0, 1]
                - noisy: torch.Tensor, shape [C, H, W], pixel range [0, 1]
                - clean_filename: str, filename of clean image
                - noisy_filename: str, filename of noisy image
        """
        tar_index = index % self.tar_size
        clean = torch.from_numpy(np.float32(load_img(self.clean_filenames[tar_index]))) # numpy2tensor, pixel-range [0, 1]
        noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
        
        # h, w, c -> c, h, w
        clean = clean.permute(2, 0, 1)  # [chw]
        noisy = noisy.permute(2, 0, 1)

        # get image filename
        clean_filename = os.path.split(self.clean_filenames[tar_index])[-1]
        noisy_filename = os.path.split(self.noisy_filenames[tar_index])[-1]
        
        # Crop input paired-data
        if self.img_options is None:
            raise ValueError("img_options must be provided with 'patch_size' key")
        ps = self.img_options['patch_size']
        H = clean.shape[1]
        W = clean.shape[2]
        
        # Check if image is large enough for cropping
        if H < ps or W < ps:
            raise ValueError(f"Image size ({H}x{W}) is smaller than patch_size ({ps})")
        
        # Random crop
        if H == ps:
            r = 0
        else:
            r = np.random.randint(0, H - ps + 1)
        
        if W == ps:
            c = 0
        else:
            c = np.random.randint(0, W - ps + 1)
            
        clean = clean[:, r:r + ps, c:c + ps]
        noisy = noisy[:, r:r + ps, c:c + ps]

        # enforcement, such as clean = augment.transform0(clean)
        apply_trans = transforms_aug[random.getrandbits(3)]  # random 0-7
        clean = getattr(augment, apply_trans)(clean)
        noisy = getattr(augment, apply_trans)(noisy)  

        return clean, noisy, clean_filename, noisy_filename
        

class DataLoaderVal(Dataset):
    def __init__(self, rgb_dir):
        """
        Args:
            rgb_dir: Input RGB image path
        """
        super(DataLoaderVal, self).__init__()

        gt_dir = 'groundtruth' 
        input_dir = 'degraded_image'
        gt_path = os.path.join(rgb_dir, gt_dir)
        input_path = os.path.join(rgb_dir, input_dir)
        if not os.path.exists(gt_path):
            raise ValueError(f"Groundtruth directory does not exist: {gt_path}")
        if not os.path.exists(input_path):
            raise ValueError(f"Input directory does not exist: {input_path}")
        clean_files = sorted(os.listdir(gt_path))
        noisy_files = sorted(os.listdir(input_path))

        # self.target_transform = target_transform
        self.clean_filenames = [os.path.join(gt_path, x) for x in clean_files if is_image_file(x)]
        self.noisy_filenames = [os.path.join(input_path, x) for x in noisy_files if is_image_file(x)]
        
        self.tar_size = len(self.clean_filenames)  

    def __len__(self) -> int:
        """Return the size of the dataset (val)."""
        return self.tar_size

    def __getitem__(self, index) -> tuple:
        tar_index = index % self.tar_size
        clean = torch.from_numpy(np.float32(load_img(self.clean_filenames[tar_index])))
        noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
                
        clean_filename = os.path.split(self.clean_filenames[tar_index])[-1]
        noisy_filename = os.path.split(self.noisy_filenames[tar_index])[-1]

        clean = clean.permute(2,0,1)
        noisy = noisy.permute(2,0,1)

        return clean, noisy, clean_filename, noisy_filename



def get_training_data(rgb_dir: str, img_options: dict = None) -> DataLoaderTrain:
    assert os.path.exists(rgb_dir)
    return DataLoaderTrain(rgb_dir, img_options, None)


def get_validation_data(rgb_dir: str) -> DataLoaderVal:
    assert os.path.exists(rgb_dir)
    return DataLoaderVal(rgb_dir, None)