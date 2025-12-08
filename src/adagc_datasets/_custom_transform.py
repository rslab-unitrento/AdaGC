import collections
import collections.abc
import numbers
import random

import albumentations as A
import numpy as np
from cvtorchvision import cvtransforms

import adagc_datasets._transform_functions as F


class CutoutPIL(object):
    def __init__(self, cutout_factor=0.5):
        self.cutout_factor = cutout_factor

    def __call__(self, x):
        # img_draw = ImageDraw.Draw(x)
        h, w, c = x.shape  # x.size[0], x.size[1]  # HWC
        h_cutout = int(self.cutout_factor * h + 0.5)
        w_cutout = int(self.cutout_factor * w + 0.5)
        y_c = np.random.randint(h)
        x_c = np.random.randint(w)

        y1 = np.clip(y_c - h_cutout // 2, 0, h)
        y2 = np.clip(y_c + h_cutout // 2, 0, h)
        x1 = np.clip(x_c - w_cutout // 2, 0, w)
        x2 = np.clip(x_c + w_cutout // 2, 0, w)
        fill_color = [random.random() for _ in range(c)]
        # fill_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        rec_to_fill = np.ones((y2 - y1, x2 - x1, c)) * np.array(fill_color).reshape(1, 1, c)
        # img_draw.rectangle([x1, y1, x2, y2], fill=fill_color)
        x[y1:y2, x1:x2, :] = rec_to_fill

        return x


class Resize(object):
    """Resize the input PIL Image to the given size.

    Args:
        size (sequence or int): Desired output size. If size is a sequence like
            (h, w), output size will be matched to this. If size is an int,
            smaller edge of the image will be matched to this number.
            i.e, if height > width, then image will be rescaled to
            (size * height / width, size)
        interpolation (int, optional): Desired interpolation. Default is
            ``BILINEAR``
    """

    def __init__(self, size, interpolation="BILINEAR"):
        assert isinstance(size, int) or (isinstance(size, collections.abc.Iterable) and len(size) == 2)
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img):
        """
        Args:
            img (np.ndarray): Image to be scaled.

        Returns:
            np.ndarray: Rescaled image.
        """
        return F.resize(img, self.size, self.interpolation)

    def __repr__(self):
        interpolate_str = self.interpolation
        return self.__class__.__name__ + "(size={0}, interpolation={1})".format(self.size, interpolate_str)


class Lambda(object):
    """Apply a user-defined lambda as a transform.
    Attention: The multiprocessing used in dataloader of pytorch is not friendly with lambda function in Windows

    Args:
        lambd (function): Lambda/function to be used for transform.
    """

    def __init__(self, lambd):
        # assert isinstance(lambd, types.LambdaType)
        self.lambd = lambd
        # if 'Windows' in platform.system():
        #     raise RuntimeError("Can't pickle lambda funciton in windows system")

    def __call__(self, img):
        return self.lambd(img)

    def __repr__(self):
        return self.__class__.__name__ + "()"


class ColorJitter(object):
    """Randomly change the brightness and contrast of an image.

    Args:
        brightness (float): How much to jitter brightness. brightness_factor
            is chosen uniformly from [max(0, 1 - brightness), 1 + brightness].
        contrast (float): How much to jitter contrast. contrast_factor
            is chosen uniformly from [max(0, 1 - contrast), 1 + contrast].
        remove saturation and hue for multi-spectral images.
    """

    # GP: Changed defaults to 0. to make typecheking get this is float and not int
    def __init__(self, brightness=0.0, contrast=0.0, all_mode=True):

        assert isinstance(brightness, float)
        assert isinstance(contrast, float)

        self.brightness = brightness
        self.contrast = contrast
        self.all_mode = all_mode

    @staticmethod
    def get_params(brightness, contrast):  # , saturation, hue):
        """Get a randomized transform to be applied on image.

        Arguments are same as that of __init__.

        Returns:
            Transform which randomly adjusts brightness and contrast

        """
        transforms = []

        # if isinstance(brightness, numbers.Number):
        if brightness > 0:
            brightness_factor = random.uniform(max(0, 1 - brightness), 1 + brightness)
            transforms.append(Lambda(lambda img: F.adjust_brightness(img, brightness_factor)))

        if contrast > 0:
            contrast_factor = random.uniform(max(0, 1 - contrast), 1 + contrast)
            transforms.append(Lambda(lambda img: F.adjust_contrast(img, contrast_factor)))

        random.shuffle(transforms)
        transform = cvtransforms.Compose(transforms)

        return transform

    def __call__(self, img):
        """
        Args:
            img (np.ndarray): Input image.

        Returns:
            np.ndarray: Color jittered image.
        """
        transform = self.get_params(self.brightness, self.contrast)

        return transform(img)

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        format_string += "brightness={0}".format(self.brightness)
        format_string += ", contrast={0}".format(self.contrast)
        return format_string


class RandomGrayscale(object):
    """Randomly convert image to grayscale with a probability of p (default 0.1).

    Args:
        p (float): probability that image should be converted to grayscale.

    Returns:
        CV Image: Grayscale version of the input image with probability p and unchanged
        with probability (1-p).
        - If input image is 1 channel: grayscale version is 1 channel
        - If input image is 3 channel: grayscale version is 3 channel with r == g == b

    """

    def __init__(self, p=0.1, all_mode=True):
        self.p = p
        self.all_mode = all_mode

    def __call__(self, img):
        """
        Args:
            img (np.ndarray): Image to be converted to grayscale.

        Returns:
            np.ndarray: Randomly grayscaled image.
        """
        if random.random() < self.p:
            if self.all_mode:
                imgs = []
                imgs.append(np.mean(img[..., :2], axis=-1, keepdims=True).repeat(2, axis=-1))
                imgs.append(np.mean(img[..., 2:], axis=-1, keepdims=True).repeat(img.shape[-1] - 2, axis=-1))
                img = np.concatenate(imgs, axis=-1)
            else:
                img = np.mean(img, axis=-1, keepdims=True).repeat(img.shape[-1], axis=-1)
            return img
        return img

    def __repr__(self):
        return self.__class__.__name__ + "(p={0})".format(self.p)


# transform for weak and strong augmentations
class TransformUnlabeled_WS(object):
    def __init__(self, all_mode=True, resize=False, required_resize=-1):
        if required_resize > 0:
            resize_func = Resize((required_resize, required_resize)) if resize else Lambda(lambda x: x)
        else:
            resize_func = Resize((128, 128)) if resize else Lambda(lambda x: x)
        self.weak = cvtransforms.Compose(
            [
                cvtransforms.RandomHorizontalFlip(),
                cvtransforms.RandomVerticalFlip(),
                # transforms.Resize((args.img_size, args.img_size)),
                resize_func,
                cvtransforms.ToTensor(),
            ]
        )

        self.strong = cvtransforms.Compose(
            [
                cvtransforms.RandomHorizontalFlip(),
                cvtransforms.RandomVerticalFlip(),
                # transforms.Resize((args.img_size, args.img_size)),
                CutoutPIL(cutout_factor=0.5),
                cvtransforms.RandomApply([ColorJitter(0.4, 0.4)], p=0.8),  # , 0.4, 0.1)
                RandomGrayscale(p=0.1, all_mode=all_mode),
                cvtransforms.RandomApply(
                    [
                        cvtransforms.RandomChoice(
                            [
                                cvtransforms.RandomRotation(degrees=90),
                                cvtransforms.RandomRotation(degrees=180),
                                cvtransforms.RandomRotation(degrees=270),
                            ]
                        )
                    ],
                    p=0.5,
                ),
                cvtransforms.RandomApply(
                    [
                        cvtransforms.RandomChoice(
                            [
                                cvtransforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                                cvtransforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
                                cvtransforms.RandomAffine(degrees=0, shear=10),
                            ]
                        )
                    ],
                    p=0.8,
                ),
                resize_func,
                cvtransforms.ToTensor(),
                # RandAugment(),    # if not work, remove it
            ]
        )

    def __call__(self, x):
        weak = self.weak(x)
        strong = self.strong(x)
        return weak, strong


# new RandAugment for multi-spectral images with A
class MultiBandRandAugment(object):
    def __init__(self, num_ops=2, num_extra=1, resize=False, required_resize=-1):
        self.num_ops = num_ops  # Number of augmentations per image
        # self.magnitude = magnitude  # Strength of augmentations

        # Define a set of augmentations that work for multi-band RS images
        self.augmentations = [
            A.RandomRotate90(),  # Rotate by 90, 180, or 270 degrees
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),  # Brightness & contrast
            # A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
            A.Affine(scale=(0.8, 1.2), translate_percent=(0.05, 0.05), rotate=(-30, 30), p=0.5),
            A.ElasticTransform(alpha=80, sigma=50, p=0.5),
            A.GridDistortion(p=0.5),  # Geometric distortions
            A.GaussNoise(mean_range=(0.0, 0.0), std_range=(0.0, 0.02), p=0.5),  # RS noise by default
            A.Resize(128, 128) if resize else A.Lambda(),
        ]
        self.n_augs = len(self.augmentations)
        self.n_extra = num_extra
        self.required_resize = required_resize

    def __call__(self, data):
        """Applies RandAugment-like transformations to a multi-band image."""
        img = data["image"]
        # assert img.shape[0] == self.bands, f"Expected {self.bands} bands, got {img.shape[0]}"

        # Select `num_ops` random augmentations
        ops_ind = np.random.choice(self.n_augs, self.num_ops, replace=False)
        if self.required_resize > 0:
            ops = [self.augmentations[i] for i in ops_ind] + [A.Resize(self.required_resize, self.required_resize)]
        ops = [self.augmentations[i] for i in ops_ind] + [A.ToTensorV2()]

        # Apply selected augmentations
        aug_pipeline = A.Compose(ops)
        data["image"] = aug_pipeline(image=img)["image"]

        if self.n_extra > 0:
            # Apply extra augmentations
            for i in range(self.n_extra):
                extra_ops_ind = np.random.choice(self.n_augs, self.num_ops, replace=False)
                extra_ops = [self.augmentations[i] for i in extra_ops_ind] + [A.ToTensorV2()]
                extra_aug_pipeline = A.Compose(extra_ops)
                data[f"image{i+1}"] = extra_aug_pipeline(image=img)["image"]

        return data


class MultiBandRandAugment_with_weak(object):
    def __init__(self, num_ops=2, num_outs=2):
        self.num_ops = num_ops  # Number of augmentations per image
        self.num_outs = num_outs  # Number of RandAugmentations per image
        # self.magnitude = magnitude  # Strength of augmentations

        # Define a set of augmentations that work for multi-band RS images
        self.augmentations = [
            A.RandomRotate90(),  # Rotate by 90, 180, or 270 degrees
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),  # Brightness & contrast
            # A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
            A.Affine(scale=(0.8, 1.2), translate_percent=(0.05, 0.05), rotate=(-30, 30), p=0.5),
            A.ElasticTransform(alpha=80, sigma=50, p=0.5),
            A.GridDistortion(p=0.5),  # Geometric distortions
            A.GaussNoise(mean_range=(0.0, 0.0), std_range=(0.0, 0.02), p=0.5),  # RS noise by default
        ]
        self.n_augs = len(self.augmentations)

        self.weak_augmentations = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.ToTensorV2()])

    def __call__(self, data):
        """Applies RandAugment-like transformations to a multi-band image."""
        img = data["image"]

        # weak augmentation
        data["image"] = self.weak_augmentations(image=img)["image"]

        # Apply selected augmentations
        for i in range(self.num_outs):
            ops_ind = np.random.choice(self.n_augs, self.num_ops, replace=False)
            ops = [self.augmentations[i] for i in ops_ind] + [A.ToTensorV2()]
            aug_pipeline = A.Compose(ops)
            data[f"image{i+1}"] = aug_pipeline(image=img)["image"]

        return data
