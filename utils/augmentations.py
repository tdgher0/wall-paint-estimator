import albumentations as A


def get_training_augmentation():

    train_transform = A.Compose([

        A.HorizontalFlip(
            p=0.5
        ),

        A.Rotate(
            limit=15,
            p=0.5
        ),

        A.RandomBrightnessContrast(
            p=0.5
        ),

        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.3
        ),

        A.Resize(
            height=512,
            width=512
        )

    ])

    return train_transform 