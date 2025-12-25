"""
This section of code is used to synthesize the dataset
Specifically adapted for one-click dataset generation via the command line
modified by: zhaohewellbeing@outlook.com 2025-12-25
"""


import os
import sys
from typing import Optional
from tqdm import tqdm
import random
import torchvision.transforms as transforms
from torchvision.utils import save_image
import torchvision.transforms.functional as TF
from merge_flareImage import Flare_Image_Loader

import argparse


# ------------ #
#     Tool     #   
# ------------ #
class MyTranslationTransform:
    def __init__(self, position):
        self.position = position

    def __call__(self, x):
        """
        Affine transformation of images
        The translation offset of the image is determined by self.position.
        """
        return TF.affine(x, angle=0, scale=1, shear=[0,0], translate = list(self.position))


# ----------------- #
#    Pre-Process    #
# ----------------- #
# transform for flareImages (only flare from Flare7Kpp)
transform_flare=transforms.Compose([
    transforms.RandomAffine(degrees=(0, 360), scale=(0.8, 1.5), translate=(300/1440, 300/1440), shear=(-20, 20)),
    transforms.CenterCrop((512, 512)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip()
])

# transform for backgroundImages (from Flickr 24K)
transform_base=transforms.Compose([
    transforms.RandomCrop((512, 512), pad_if_needed = True, padding_mode = 'reflect'),
    transforms.RandomHorizontalFlip()
])


# ---------------- #
#      ArgParse    #
# ---------------- #
def parse_args():
    """
    Read parse command line arguments.
    """
    ## initialize
    parser = argparse.ArgumentParser(
        description='Synthesize flare dataset by merging background and flare images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    ## Paremeters
    # Required input images path
    parser.add_argument('--base_img_path', type=str, required=True,
                        help='Path to background images (base images) directory')
    parser.add_argument('--flare7k_path', type=str, required=True,
                        help='Path to Flare7K Compound_Flare directory')
    parser.add_argument('--flarer_path', type=str, required=True,
                        help='Path to Flare-R Compound_Flare directory')
    # Flare_Image_Loader parameters
    parser.add_argument('--mask_type', type=str, default='luminance',
                        choices=['luminance', 'color', 'none'],
                        help='Mask type (luminance, color, or none)')
    # Dataset generation parameters
    parser.add_argument('--num_data', type=int, default=1200,
                        help='Number of synthetic images to generate')
    parser.add_argument('--output_path', type=str, default='flare_dataset',
                        help='Output directory to save generated dataset')
    parser.add_argument('--flare7k_weight', type=float, default=0.5,
                        help='Weight for Flare7K dataset (0.0-1.0)')
    parser.add_argument('--flarer_weight', type=float, default=0.5,
                        help='Weight for Flare-R dataset (0.0-1.0)')
    parser.add_argument('--merge_mode', type=str, default='loose',
                        choices=['loose', 'random', 'strict'],
                        help='Methods for controlling the generation of training data')
    # Transform parameters 
    parser.add_argument('--use_custom_transform_flare', action='store_true',
                        help='Use custom transform_flare instead of default None')
    
    args = parser.parse_args()
    
    ## Validation
    # Validate weights are non-negative
    if args.flare7k_weight < 0 or args.flarer_weight < 0:
        raise ValueError("Weights must be non-negative")
    # Validate and normalize weights 
    total_weight = args.flare7k_weight + args.flarer_weight
    if abs(total_weight) < 1e-6:
        raise ValueError("Weights cannot both be zero or near zero")
    if abs(total_weight - 1.0) > 1e-6:
        print(f"Warning: Weights sum to {total_weight}, normalizing to 1.0")
        args.flare7k_weight /= total_weight
        args.flarer_weight /= total_weight
    # Validate num_data
    if args.num_data <= 0:
        raise ValueError("num_data must be positive")
    # Convert 'none' string to None for mask_type
    if args.mask_type == 'none':
        args.mask_type = None
    
    return args


# ---------------- #
#      Merge       #
# ---------------- #
def generate_images(if_transform_flare: bool, 
                input_base_img_path: str, input_flare7k_path: str, input_flarer_path: str,
                mask_type: Optional[str],
                num_data: int, 
                weight1: float, weight2: float, mode: str,
                output_img_path: str):
    ## Initialize Flare_Image_Loader
    flare_transform = transform_flare if if_transform_flare else None
    flare_image_loader = Flare_Image_Loader(
        input_base_img_path,
        transform_base,
        transform_flare=flare_transform,
        mask_type=mask_type
    )
    num_bg_images = flare_image_loader.__len__()
    if num_bg_images == 0:
        raise ValueError(f"No background images found in {input_base_img_path}")
    print(f"Background images loaded: {num_bg_images}")

    ## Load all flare datasets once before the loop 
    print("Loading flare datasets...")
    flare_image_loader.load_scattering_flare('Flare7k', input_flare7k_path)
    flare_image_loader.load_scattering_flare('Flare-R', input_flarer_path)

    ## Create output directories if they don't exist
    os.makedirs(os.path.join(output_img_path, 'groundtruth'), exist_ok=True)
    os.makedirs(os.path.join(output_img_path, 'flare_image'), exist_ok=True)
    os.makedirs(os.path.join(output_img_path, 'degraded_image'), exist_ok=True)
    os.makedirs(os.path.join(output_img_path, 'mask_luminance'), exist_ok=True)

    ## Check if num_data exceeds available background images
    if num_data > num_bg_images:
        print(f"Warning: num_data ({num_data}) > available background images ({num_bg_images})")
        print(f"Background images will be reused (cycling through the dataset)")

    ## Merge Data
    print(f"Generating {num_data} synthetic images...")
    if mode == 'random':
        print('Randomly select flare images for synthesis completely at random...')
        for index in tqdm(range(num_data)):
            # Select flare dataset randomly
            a = random.choices(['Flare7k', 'Flare-R'])[0]
            flare_image_loader.set_current_flare(a)
            train_base_img, train_flare_img, train_merge_img, flare_mask, gamma = flare_image_loader[index]
            save_path = os.path.join(output_img_path, "groundtruth", "{:06d}.jpg".format(index))
            save_image(train_base_img, save_path)
            save_path = os.path.join(output_img_path, "flare_image", "{:06d}.jpg".format(index))
            save_image(train_flare_img, save_path)
            save_path = os.path.join(output_img_path, "degraded_image", "{:06d}.jpg".format(index))
            save_image(train_merge_img, save_path)
            save_path = os.path.join(output_img_path, "mask_luminance", "{:06d}.jpg".format(index))
            save_image(flare_mask, save_path)

    elif mode == 'loose':
        print('Select flare images according to probability...')
        weights = [weight1, weight2]
        print(f"Flare7K weight: {weight1:.2f}, Flare-R weight: {weight2:.2f}")
        for index in tqdm(range(num_data)):
            # Select flare dataset based on weights
            a = random.choices(['Flare7k', 'Flare-R'], weights=weights)[0]
            # Set current flare dataset to use
            flare_image_loader.set_current_flare(a)
            train_base_img, train_flare_img, train_merge_img, flare_mask, gamma = flare_image_loader[index]
            save_path = os.path.join(output_img_path, "groundtruth", "{:06d}.jpg".format(index))
            save_image(train_base_img, save_path)
            save_path = os.path.join(output_img_path, "flare_image", "{:06d}.jpg".format(index))
            save_image(train_flare_img, save_path)
            save_path = os.path.join(output_img_path, "degraded_image", "{:06d}.jpg".format(index))
            save_image(train_merge_img, save_path)
            save_path = os.path.join(output_img_path, "mask_luminance", "{:06d}.jpg".format(index))
            save_image(flare_mask, save_path)

    elif mode == 'strict':
        print('Strictly select flare images according to exact ratio...')
        weights = [weight1, weight2]
        print(f"Flare7K weight: {weight1:.2f}, Flare-R weight: {weight2:.2f}")
        # Calculate exact counts for strict ratio
        total_weight = weight1 + weight2
        count_flare7k = int(round(num_data * weight1 / total_weight))
        count_flarer = num_data - count_flare7k  
        print(f"Exact counts in strictMode: Flare7k={count_flare7k}, Flare-R={count_flarer}")
        # Create a list with exact counts
        flare_sequence = ['Flare7k'] * count_flare7k + ['Flare-R'] * count_flarer
        random.shuffle(flare_sequence)  # Shuffle to randomize order
        for index in tqdm(range(num_data)):
            a = flare_sequence[index]
            flare_image_loader.set_current_flare(a)
            train_base_img, train_flare_img, train_merge_img, flare_mask, gamma = flare_image_loader[index]
            save_path = os.path.join(output_img_path, "groundtruth", "{:06d}.jpg".format(index))
            save_image(train_base_img, save_path)
            save_path = os.path.join(output_img_path, "flare_image", "{:06d}.jpg".format(index))
            save_image(train_flare_img, save_path)
            save_path = os.path.join(output_img_path, "degraded_image", "{:06d}.jpg".format(index))
            save_image(train_merge_img, save_path)
            save_path = os.path.join(output_img_path, "mask_luminance", "{:06d}.jpg".format(index))
            save_image(flare_mask, save_path)
        
    else:
        raise ValueError(f'no {mode} in flare_image_loader!')

    print(f"Finish! Generated {num_data} images in {output_img_path}")


if __name__ == '__main__':
    # read 
    args = parse_args()

    generate_images(if_transform_flare=args.use_custom_transform_flare, 
                input_base_img_path=args.base_img_path, 
                input_flare7k_path=args.flare7k_path, 
                input_flarer_path=args.flarer_path,
                mask_type=args.mask_type,
                num_data=args.num_data, 
                mode=args.merge_mode,
                weight1=args.flare7k_weight, weight2=args.flarer_weight,
                output_img_path=args.output_path)
