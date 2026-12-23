"""[A] Augmentation pipeline (albumentations).

Lưu ý: KHÔNG dùng HorizontalFlip/VerticalFlip vì làm ngược gương chữ số mệnh giá.
"""

from __future__ import annotations

from src.data.constants import IMAGENET_MEAN, IMAGENET_STD


def get_train_transforms(img_size: int = 224):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.5, 1.0)),
            A.Rotate(limit=20, p=0.5),
            A.RandomRotate90(p=0.3),
            A.Perspective(p=0.3),
            A.RandomBrightnessContrast(p=0.5),
            A.RandomGamma(p=0.3),
            A.HueSaturationValue(hue_shift_limit=5, p=0.3),
            A.OneOf([A.MotionBlur(), A.GaussianBlur()], p=0.3),
            A.CoarseDropout(p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_eval_transforms(img_size: int = 224):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
