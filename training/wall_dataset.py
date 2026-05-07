import os
import cv2
import torch

from torch.utils.data import Dataset


class WallSegmentationDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        split_file,
        image_size=512,
        transform=None 
    ):

        self.image_dir = image_dir

        self.mask_dir = mask_dir

        self.image_size = image_size

        self.transform = transform

        # --------------------------------
        # LOAD ONLY VALID IMAGE-MASK PAIRS
        # --------------------------------
        with open( 
            split_file,
            "r"
            ) as f:
            
            self.image_names = [ 
                line.strip() 
                for line in f.readlines() 
                ]

        print(
            f"\nTotal Valid Samples: "
            f"{len(self.image_names)}"
        )

    def __len__(self):

        return len(self.image_names)

    def __getitem__(self, index):

        # --------------------------------
        # IMAGE PATH
        # --------------------------------
        image_name = self.image_names[index]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        # --------------------------------
        # MASK PATH
        # --------------------------------
        mask_name = image_name.replace(
            ".jpg",
            ".png"
        )

        mask_path = os.path.join(
            self.mask_dir,
            mask_name
        )

        # --------------------------------
        # READ IMAGE
        # --------------------------------
        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # --------------------------------
        # READ MASK
        # --------------------------------
        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        # --------------------------------
        # RESIZE
        # --------------------------------
        image = cv2.resize(
            image,
            (
                self.image_size,
                self.image_size
            )
        )

        mask = cv2.resize(
            mask,
            (
                self.image_size,
                self.image_size
            )
        )

        # --------------------------------
        
        # --------------------------------
        # AUGMENTATIONS 
        # -------------------------------- 
        if self.transform: 
            augmented = self.transform( 
                image=image, 
                mask=mask 
                ) 
            image = augmented["image"] 
            mask = augmented["mask"]

        # NORMALIZE IMAGE
        # --------------------------------
        image = image / 255.0

        # --------------------------------
        # NORMALIZE MASK
        # --------------------------------
        mask = mask / 255.0

        # --------------------------------
        # TO TENSOR
        # --------------------------------
        image = torch.tensor(
            image,
            dtype=torch.float32
        ).permute(2, 0, 1)

        mask = torch.tensor(
            mask,
            dtype=torch.float32
        ).unsqueeze(0)

        return image, mask 