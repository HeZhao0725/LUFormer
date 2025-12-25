"""
This section of code is used to synthesize the dataset
modified by: zhaohewellbeing@outlook.com 2025-12-22
"""


import os
import sys
from tqdm import tqdm
import random
import torchvision.transforms as transforms
from torchvision.utils import save_image
import torchvision.transforms.functional as TF
from merge_flareImage import Flare_Image_Loader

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
#   Merge images   #
# ---------------- #
base_img_path = 'background_images(base_image) file path'
flare7k_dir = 'Flare7Kpp/Flare7Kpp/Flare7K/Scattering_Flare/Compound_Flare'
# flare7k_ls_dir = 'Flare7Kpp/Flare7K/Scattering_Flare/Light_Source'
flarer_dir = 'Flare7Kpp/Flare7Kpp/Flare-R/Compound_Flare'
#flarer_ls_dir  = 'Flare7Kpp/Flare-R/Light_Source'

flare_image_loader = Flare_Image_Loader(base_img_path,
                                        transform_base,
                                        transform_flare = None,
                                        mask_type = 'luminance')


# --------------- #
#    generation   #
# --------------- #   
num_data = 1200 # size you need

for i in tqdm(range(num_data)):
    a = random.choices(['flare7k', 'flareR'], weights=[0.5, 0.5])[0] #! Customizable data ratio

    if a == 'flare7k':
        flare_image_loader.load_scattering_flare('Flare7k', flare7k_dir)
        test_base_img, test_flare_img, test_merge_img, flare_mask, gamma = flare_image_loader[i]

        save_path = "flare_dataset/groundtruth/{:06d}.jpg".format(i)
        save_image(test_base_img, save_path)
        save_path = "flare_dataset/flare_image/{:06d}.jpg".format(i)
        save_image(test_flare_img, save_path)
        # save_path = "flare_dataset/flare_lightsource/{:06d}.jpg".format(i)
        # save_image(test_flare_ls, save_path)
        # save_path = "flare_dataset/flare_wols/{:06d}.jpg".format(i)
        # save_image(test_flare_wols, save_path)
        save_path = "flare_dataset/degraded_image/{:06d}.jpg".format(i)
        save_image(test_merge_img, save_path)
        save_path = "flare_dataset/mask_luminance/{:06d}.jpg".format(i)
        save_image(flare_mask, save_path)

    elif a == 'flareR':
        flare_image_loader.load_scattering_flare('Flare-R', flarer_dir)
        test_base_img, test_flare_img, test_merge_img, flare_mask, gamma = flare_image_loader[i]

        save_path = "flare_dataset/groundtruth/{:06d}.jpg".format(i)
        save_image(test_base_img, save_path)
        save_path = "flare_dataset/flare_image/{:06d}.jpg".format(i)
        save_image(test_flare_img, save_path)
        # save_path = "flare_dataset/flare_lightsource/{:06d}.jpg".format(i)
        # save_image(test_flare_ls, save_path)
        # save_path = "flare_dataset/flare_wols/{:06d}.jpg".format(i)
        # save_image(test_flare_wols, save_path)
        save_path = "flare_dataset/degraded_image/{:06d}.jpg".format(i)
        save_image(test_merge_img, save_path)
        save_path = "flare_dataset/mask_luminance/{:06d}.jpg".format(i)
        save_image(flare_mask, save_path)

print("Finish!")