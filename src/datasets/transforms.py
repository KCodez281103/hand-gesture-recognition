import random

import torch
from PIL import ImageEnhance, ImageOps
from torchvision.transforms import v2

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class RandomHistogramEqualization:
    """Applies PIL histogram equalisation with probability p.

    Spreads pixel intensities across the full range, simulating images
    captured under varying or poor lighting conditions. Applied before
    tensor conversion so it operates on the PIL image directly.
    """

    def __init__(self, p: float = 0.3) -> None:
        self.p = p

    def __call__(self, image):
        if random.random() < self.p:
            return ImageOps.equalize(image)
        return image


class RandomSharpening:
    """Randomly adjusts PIL image sharpness with probability p.

    factor=1.0 is the original image; <1.0 blurs, >1.0 sharpens.
    The wide range (0.3–3.5) spans blurry webcam frames through
    artificially over-sharpened shots, making the model robust to
    real-world camera quality variation.
    """

    def __init__(self, p: float = 0.5, min_factor: float = 0.3, max_factor: float = 3.5) -> None:
        self.p = p
        self.min_factor = min_factor
        self.max_factor = max_factor

    def __call__(self, image):
        if random.random() < self.p:
            factor = random.uniform(self.min_factor, self.max_factor)
            return ImageEnhance.Sharpness(image).enhance(factor)
        return image


class FixedSharpening:
    """Applies a deterministic sharpness boost to every image.

    Used in the eval transform to partially compensate for the blur
    introduced by WebRTC VP8/VP9 encoding in the live webcam stream.
    A factor of 1.8 noticeably sharpens blurry frames while leaving
    already-sharp validation images visually clean.
    """

    def __init__(self, factor: float = 1.8) -> None:
        self.factor = factor

    def __call__(self, image):
        return ImageEnhance.Sharpness(image).enhance(self.factor)


NORMALISATION_EXPLANATION = """
Normalisation for pretrained neural networks means putting input tensors onto the
same numeric scale and channel distribution the model saw during pretraining.
For torchvision ImageNet pretrained EfficientNet/ResNet models, images are first
converted to float tensors in [0, 1], then each RGB channel is transformed as:

    normalised_channel = (channel - ImageNet_mean) / ImageNet_std

We use ImageNet mean/std specifically because the pretrained convolution filters,
batch norm statistics, and classifier features were learned from ImageNet images
processed with that distribution. Matching it reduces distribution shift between
pretraining and fine-tuning.

If you skip normalisation, the input activations can be systematically shifted or
scaled compared with pretraining. Training may still run, but transfer learning is
usually less stable, convergence can be slower, and accuracy can drop because the
early and middle layers are receiving data unlike the data they were optimized for.
"""


ADVANCED_AUGMENTATION_NOTES = """
CutOut:
  Randomly masks a square/rectangular region of an image. It is useful when you
  want the model to stop relying on one small discriminative patch. For hand
  gestures it can help robustness to partial occlusion, but it can also hide the
  exact finger configuration that defines the class. RandomErasing is already a
  torchvision version of this idea, so start there with modest probability.

MixUp:
  Blends two images and blends their labels. It is useful for regularisation and
  smoother decision boundaries, especially with limited data. For hand gestures,
  it can help generalisation, but mixed labels such as 40% fist + 60% palm are not
  visually realistic. Use only after you have a strong baseline, and implement it
  in the training loop/collate step rather than in transforms.Compose.

AugMix:
  Creates several augmented variants, mixes them, and often uses consistency
  regularisation. It is useful for robustness to corruptions and real-world image
  variation. For hand gestures it can be appropriate if deployment images vary in
  lighting, blur, camera quality, or background. Keep severity moderate so the
  gesture shape remains readable.
"""


def get_train_transform() -> v2.Compose:
    return v2.Compose(
        [
            # Keep one canonical input size while allowing scale/translation variation.
            v2.RandomResizedCrop(
                size=(IMAGE_SIZE, IMAGE_SIZE),
                scale=(0.75, 1.0),
                ratio=(0.9, 1.1),
                antialias=True,
            ),
            # Mirrors left/right hand appearances (left vs right hand).
            v2.RandomHorizontalFlip(p=0.5),
            # Micro-shift only: finger configuration is orientation-sensitive, so large rotations mislead.
            v2.RandomRotation(degrees=5),
            # Simulates viewpoint changes when the hand is not parallel to the camera.
            v2.RandomPerspective(distortion_scale=0.25, p=0.3),
            # Perturbs lighting and color; saturation/hue have limited effect on grayscale inputs.
            v2.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.02,
            ),
            # Simulates images under poor or uneven lighting by spreading pixel intensities.
            RandomHistogramEqualization(p=0.3),
            # Simulates B&W camera feeds; 3-channel output preserved for pretrained backbone compatibility.
            v2.RandomGrayscale(p=0.1),
            # Simulates mild focus or motion blur; p=0.4 preserves fine finger detail on most samples.
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.4),
            # Spans blurry webcam frames to over-sharpened shots so the model handles any camera quality.
            RandomSharpening(p=0.5, min_factor=0.3, max_factor=3.5),
            # Convert PIL image or uint8 tensor to a float tensor in [0, 1].
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            # Match the channel statistics used by ImageNet pretrained weights.
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            # Randomly removes a small region so the model does not overfit to one patch.
            v2.RandomErasing(
                p=0.25,
                scale=(0.02, 0.12),
                ratio=(0.3, 3.3),
                value=0,
            ),
        ]
    )


def get_eval_transform() -> v2.Compose:
    return v2.Compose(
        [
            # Resize short edge to 256 then centre-crop to 224 — matches ImageNet eval protocol.
            v2.Resize(256, antialias=True),
            v2.CenterCrop(IMAGE_SIZE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_split_transform(split: str) -> v2.Compose:
    if split == "train":
        return get_train_transform()
    if split in {"val", "test"}:
        return get_eval_transform()
    raise ValueError(f"Unknown split: {split}")
