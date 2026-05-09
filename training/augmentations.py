import albumentations as A


def get_training_augmentation():

    train_transform = A.Compose([

        A.HorizontalFlip(
            p=0.5
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.3
        ),

        A.Rotate(
            limit=10,
            p=0.3
        ),

        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=5,
            p=0.3
        ),

        A.Resize(
            height=256,
            width=256
        ),

        A.Normalize()

    ])

    return train_transform 