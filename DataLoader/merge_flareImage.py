"""
Training Dataset Synthesizer
modified by: zhaohewellbeing@outlook.com 2025-12-28
"""


# torch
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torch.distributions import Normal
# skimage
from skimage.measure import label
from skimage.morphology import disk
from skimage.measure import regionprops
# others
import numpy as np
from PIL import Image
import glob
import random
from scipy import ndimage


#--------------------------------#
#  Find Lightsource (base image) #
#--------------------------------#
def plot_light_pos(input_img: torch.Tensor, threshold: float) -> tuple:
    """
    Locate the position of the light source in the input image
    Args:
        # input should be a three channel tensor with shape [C, H, W], pixel-range [0, 255]
    Returns:
        the position (x,y) in int
    """
	# ITU-R BT.601 Y = 0.299 * R + 0.587 * G + 0.114 * B
    luminance = 0.3 * input_img[0] + 0.59 * input_img[1] + 0.11 * input_img[2]
    luminance_mask = luminance > threshold
    luminance_mask_np = luminance_mask.numpy()

    struc = disk(3)
    img_e = ndimage.binary_erosion(luminance_mask_np, structure = struc)
    img_ed = ndimage.binary_dilation(img_e, structure = struc)

    labels = label(img_ed)
    if labels.max() == 0:
        print("Light source not found.")
        return (255, 255) #! When no obvious light source is detected, add the flare directly to the center of the background.
    else:
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
        largestCC = largestCC.astype(int)
        properties = regionprops(largestCC, largestCC)
        weighted_center_of_mass = properties[0].weighted_centroid
        print("Light source detected in position: x:",int(weighted_center_of_mass[1]),",y:",int(weighted_center_of_mass[0]))
        return (int(weighted_center_of_mass[1]), int(weighted_center_of_mass[0]))


#--------------------------------#
#    Define Some Transform       # 
#--------------------------------#
## gamma transform
class RandomGammaCorrection:
    """
    Customize a gamma transformation for images
    """
    def __init__(self, gamma = None):
        self.gamma = gamma

    def __call__(self, image):
        if self.gamma == None:
            gammas = [0.5, 1, 2]
            self.gamma = random.choice(gammas)
            return TF.adjust_gamma(image, self.gamma, gain=1)
        elif isinstance(self.gamma, tuple):
            gamma=random.uniform(*self.gamma)
            return TF.adjust_gamma(image, gamma, gain=1)
        elif self.gamma == 0:
            return image
        else:
            return TF.adjust_gamma(image, self.gamma, gain=1)


## translation transform
class TranslationTransform:
    def __init__(self, position):
        self.position = position # target coordinates for translation

    def __call__(self, x):
        return TF.affine(x, angle=0, scale=1, shear=[0,0], translate= list(self.position))


## Weaken the background
def remove_background(image: torch.Tensor) -> torch.Tensor:
    """
    Weaken the black background of the image
    Args:
        image: torch.Tensor with shape [C, H, W], pixel range [0, 1]
    Returns:
        torch.Tensor with shape [C, H, W], pixel range [0, 1]
    """
    image = np.float32(np.array(image))  # [C, H, W]
    _EPS = 1e-7
    # Calculate max and min across spatial dimensions (H, W) for each channel
    rgb_max = np.max(image, axis=(1, 2), keepdims=True)  # [C, 1, 1]
    rgb_min = np.min(image, axis=(1, 2), keepdims=True)  # [C, 1, 1]
    image = (image - rgb_min) * rgb_max / (rgb_max - rgb_min + _EPS)
    image = torch.from_numpy(image)

    return image


# ------------------- #
#    Core Generator   #
# ------------------- #
class Flare_Image_Loader(data.Dataset):
    def __init__(self, image_path, transform_base=None, transform_flare=None, mask_type=None):
        """
        Args:
            image_path: Storage folder path for background images
            transform_base: 
            transform_flare:
        """
        # background path
        self.ext = ['png', 'jpeg', 'jpg', 'bmp', 'tif']
        self.data_list=[]
        [self.data_list.extend(glob.glob(image_path + '/*.' + e)) for e in self.ext]
        # flare path
        self.flare_dict={} # {dataset's name : List[str]}
        self.flare_list=[] # all flare images' pathes List[str]
        self.flare_name_list=[] # names of flare-dataset
        self.current_flare_name = None  # Current flare dataset to use 
        # reflective flare settings
        self.reflective_flag=False # if use reflective flare ?
        self.reflective_dict={}
        self.reflective_list=[]
        self.reflective_name_list=[]
        # mask type
        self.mask_type=mask_type # It is a str which may be None, "luminance" or "color"
        # transform settings
        self.transform_base=transform_base
        self.transform_flare=transform_flare

    def load_scattering_flare(self, flare_name: str, flare_path: str):
        """
        load scattering flare images (only flare)
        Args:
            flare_name: name of the dataset
            flare_path: path to the flare images directory
        """
        flare_list = []
        [flare_list.extend(glob.glob(flare_path + '/*.' + e)) for e in self.ext]

        self.flare_name_list.append(flare_name)
        self.flare_dict[flare_name] = flare_list
        self.flare_list.extend(flare_list)

        len_flare_list=len(self.flare_dict[flare_name])
        if len_flare_list == 0:
            print(f"ERROR: scattering flare images in {flare_name} are not loaded properly")
        else:
            print("Scattering Flare Image:", flare_name, " is loaded successfully with examples", str(len_flare_list))
        print("Now we have",len(self.flare_list),'scattering flare images')
    
    def set_current_flare(self, flare_name: str):
        """
        Set the current flare dataset to use for image generation.
        Args:
            flare_name: name of the flare dataset (must be already loaded)
        """
        if flare_name not in self.flare_dict:
            raise ValueError(f"Flare dataset '{flare_name}' not loaded. Please load it first using load_scattering_flare().")
        self.current_flare_name = flare_name

    def load_reflective_flare(self, reflective_name: str, reflective_path: str):
        self.reflective_flag=True
        reflective_list=[]
        [reflective_list.extend(glob.glob(reflective_path + '/*.' + e)) for e in self.ext]

        self.reflective_name_list.append(reflective_name)
        self.reflective_dict[reflective_name]=reflective_list
        self.reflective_list.extend(reflective_list)

        len_reflective_list=len(self.reflective_dict[reflective_name])
        if len_reflective_list == 0:
            print(f"ERROR: reflective flare images in {reflective_name} are not loaded properly")
        else:
            print("Reflective Flare Image:", reflective_name, " is loaded successfully with examples", str(len_reflective_list))
        print("Now we have",len(self.reflective_list),'refelctive flare images')

    ## Design dedicated transformations for flare image processing
    # To maintain the consistency of transformations between flare images and light source images, a dedicated function for invoking transformations is designed separately, following the process described in both the original paper and source code of Flare7K.
    def _process_for_flare(self, x: torch.Tensor,
                        hflip: bool = False,
                        vflip: bool = False,
                        angle: float = 0.0,
                        scale: float = 1.0,
                        shear: list = [0, 0],
                        translate: list = [0, 0],
                        color_brightness_factor: float = 1.0,
                        blur_sigma: float = 1.0,
                        flare_DC_offset: float = 0.0) -> torch.Tensor:
        """
        transformations for flare/ flare lightsource image using pre-generated random parameters
        Args:
            x: Images converted to the gamma domain
            hflip: Whether to apply horizontal flip (pre-generated)
            vflip: Whether to apply vertical flip (pre-generated)
            angle: Rotation angle (pre-generated)
            scale: Scale factor (pre-generated)
            shear: Shear parameters [x, y] (pre-generated)
            translate: Translation parameters [x, y] (pre-generated)
            color_brightness_factor: Brightness adjustment factor (pre-generated)
            blur_sigma: Gaussian blur sigma value (pre-generated)
            flare_DC_offset: DC offset value (pre-generated)
        """
        x = remove_background(x)
        # Apply consistent geometric transformations using pre-generated parameters
        if hflip:
            x = TF.hflip(x)
        if vflip:
            x = TF.vflip(x)
        x = TF.affine(x, angle=angle, scale=scale, shear=shear, translate=translate)
        # Center crop to (512, 512) for size matching
        x = TF.center_crop(x, (512, 512))
        # Apply consistent color adjustment
        x = TF.adjust_brightness(x, color_brightness_factor)
        # Apply consistent blur
        x = TF.gaussian_blur(x, kernel_size=21, sigma=[blur_sigma, blur_sigma])
        # Apply consistent DC offset
        x = x + flare_DC_offset
        x = torch.clamp(x, min=0, max=1)
        return x 

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        """
        Automatically generate training images from the loaded image list.
        Returns:
            gt, flare_img, merge_img(degraded iamge): torch.Tensor, [C, H, W], [0., 1.] for train 
            flare_mask: torch.Tensor, [C, H, W], 0/1
            gamma: np.random.uniform(1.8, 2.2) 
        """
        ## load background image
        # Use modulo to handle cases where index >= len(self.data_list)
        bg_index = index % len(self.data_list)
        img_path = self.data_list[bg_index]
        base_img = Image.open(img_path)
        to_tensor = transforms.ToTensor()
        base_img = to_tensor(base_img)

        ## transform (data augmentation) for background image
        gamma = np.random.uniform(1.8, 2.2) 
        adjust_gamma = RandomGammaCorrection(gamma)
        adjust_gamma_reverse = RandomGammaCorrection(1 / gamma)
        # An in-verse gamma correction with γ ~ U (1.8, 2.2) is first applied
        base_img = adjust_gamma(base_img) 
        # Crop to (512, 512)
        if self.transform_base is not None:
            base_img = self.transform_base(base_img)
        # add a Gaussian noise with variance sampled from a scaled chi-square distribution σ2 ∼ 0.01χ2
        sigma_chi = 0.01 * np.random.chisquare(df=1) 
        base_img = Normal(base_img, sigma_chi).sample() 
        # randomly multiply the RGB values with U (0.5, 1.2)
        gain = np.random.uniform(0.5, 1.2)
        base_img = gain * base_img
        # normalization
        base_img = torch.clamp(base_img, min=0, max=1)

        ## get lightsource from background image
        light_pos = plot_light_pos(base_img, 0.97**gamma)  
        light_pos = [light_pos[0] - 256, light_pos[1] - 256] 

        ## load flare images
        # Select flare from current flare dataset if specified, otherwise from all flares
        if self.current_flare_name is not None and self.current_flare_name in self.flare_dict:
            flare_path = random.choice(self.flare_dict[self.current_flare_name])
        else:
            flare_path = random.choice(self.flare_list)
        flare_ls_path = flare_path.replace("Compound_Flare", "LightSource") 
        flare_img = Image.open(flare_path)
        flare_ls_img = Image.open(flare_ls_path)
        if self.reflective_flag:
            reflective_path = random.choice(self.reflective_list)
            reflective_img = Image.open(reflective_path)
        flare_img = to_tensor(flare_img)
        flare_ls_img = to_tensor(flare_ls_img)

        ## Generate random parameters 
        if self.transform_flare is None:
            # normal processing
            hflip = random.random() < 0.5  # 50% probability for horizontal flip
            vflip = random.random() < 0.5  # 50% probability for vertical flip
            angle = random.uniform(0, 360)  
            scale = random.uniform(0.8, 1.5)  
            shear_x = random.uniform(-20, 20)  
            shear_y = random.uniform(-20, 20)
            translate = list(light_pos)  # Translation to light source position
        else:
            # If custom transform is provided, transform will be handled by self.transform_flare
            # We still need to generate other random parameters for color, blur, and offset
            hflip = False
            vflip = False
            angle = 0.0
            scale = 1.0
            shear_x = 0.0
            shear_y = 0.0
            translate = [0, 0]
        
        ## some other augmentation process
        color_brightness_factor = random.uniform(0.8, 3.0)  # Random brightness factor
        # random blur the flare image with the kernel size in U (0.1, 3)
        blur_sigma = random.uniform(0.1, 3.0)  
        # the offset in U (−0.02, 0.02) to control the brightness of the entire image.
        flare_DC_offset = np.random.uniform(-0.02, 0.02)  

        ## Official augmentation
        flare_img = adjust_gamma(flare_img) 
        if self.reflective_flag:
            reflective_img = to_tensor(reflective_img)
            reflective_img = adjust_gamma(reflective_img)
            flare_img = torch.clamp(flare_img + reflective_img, min=0, max=1)
        if self.transform_flare is not None:
            # Use custom transform 
            flare_img = remove_background(flare_img)
            flare_img = self.transform_flare(flare_img)
            # Apply consistent color, blur, and offset
            flare_img = TF.adjust_brightness(flare_img, color_brightness_factor)
            flare_img = TF.gaussian_blur(flare_img, kernel_size=21, sigma=[blur_sigma, blur_sigma])
            flare_img = flare_img + flare_DC_offset
            flare_img = torch.clamp(flare_img, min=0, max=1)
        else:
            flare_img = self._process_for_flare(flare_img, 
                                              hflip=hflip, vflip=vflip, 
                                              angle=angle, scale=scale, 
                                              shear=[shear_x, shear_y], 
                                              translate=translate,
                                              color_brightness_factor=color_brightness_factor,
                                              blur_sigma=blur_sigma,
                                              flare_DC_offset=flare_DC_offset)

        ## Same to light source
        flare_ls_img = adjust_gamma(flare_ls_img)
        # Apply the SAME transformations using the same pre-generated random parameters
        if self.transform_flare is not None:
            # Use custom transform 
            flare_ls_img = remove_background(flare_ls_img)
            flare_ls_img = self.transform_flare(flare_ls_img)
            # Apply consistent color, blur, and offset
            flare_ls_img = TF.adjust_brightness(flare_ls_img, color_brightness_factor)
            flare_ls_img = TF.gaussian_blur(flare_ls_img, kernel_size=21, sigma=[blur_sigma, blur_sigma])
            flare_ls_img = flare_ls_img + flare_DC_offset
            flare_ls_img = torch.clamp(flare_ls_img, min=0, max=1)
        else:
            flare_ls_img = self._process_for_flare(flare_ls_img,
                                                 hflip=hflip, vflip=vflip,
                                                 angle=angle, scale=scale,
                                                 shear=[shear_x, shear_y],
                                                 translate=translate,
                                                 color_brightness_factor=color_brightness_factor,
                                                 blur_sigma=blur_sigma,
                                                 flare_DC_offset=flare_DC_offset)

        ## Merge in gamma domain
        merge_img = flare_img + base_img  
        merge_img = torch.clamp(merge_img, min=0, max=1)
        gt = flare_ls_img + base_img
        gt = torch.clamp(gt, min=0, max=1)

        ## get mask (in Flare7kpp, mask is uesed for 6-channel train)
        if not self.mask_type:
            # Return empty mask (all zeros) 
            flare_mask = torch.zeros_like(base_img)
            
        elif self.mask_type == "luminance":
            #calculate mask (the mask is 3 channel)
            one = torch.ones_like(base_img)
            zero = torch.zeros_like(base_img)

            luminance = 0.3 * flare_img[0] + 0.59 * flare_img[1] + 0.11 * flare_img[2]
            threshold_value = 0.99 ** gamma
            flare_mask = torch.where(luminance > threshold_value, one, zero)
            # tensor [c=3, h, w] torch.float32

            # If you want to obtain a noise-free mask that only contains the central region, you can configure certain parameters and apply an erosion operation to further refine the mask.
            flare_mask = flare_mask.numpy()
            for i in range(flare_mask.shape[0]):
                channel_image = flare_mask[i, :, :]
                channel_image = channel_image.astype(np.uint8)
                channel_image = ndimage.binary_erosion(channel_image, structure=np.ones((5, 5)))
                # channel_image = ndimage.binary_dilation(channel_image, structure=np.ones((3, 3)))
                flare_mask[i, :, :] = channel_image
            flare_mask = torch.from_numpy(flare_mask)
            
        elif self.mask_type == "color":
            one = torch.ones_like(base_img)
            zero = torch.zeros_like(base_img)

            threshold_value = 0.99 ** gamma
            flare_mask = torch.where(merge_img > threshold_value, one, zero)

        return adjust_gamma_reverse(gt), adjust_gamma_reverse(flare_img), adjust_gamma_reverse(merge_img), flare_mask, gamma