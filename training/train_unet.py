import os
import sys
import torch
import segmentation_models_pytorch as smp

from tqdm import tqdm

from torch.utils.data import DataLoader

sys.path.append(
    os.path.abspath(".")
)

from training.dataset import (
    WallSegmentationDataset
)

from utils.config_utils import (
    load_config
)

from training.augmentations import (
    get_training_augmentation
)

# =========================================
# LOAD CONFIG
# =========================================
config = load_config(
    "configs/segmentation_config.yaml"
)

# =========================================
# DEVICE
# =========================================
device = torch.device(

    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {device}")

# =========================================
# DATASET
# =========================================
train_dataset = WallSegmentationDataset(

    image_dir=config[
        "TRAIN_IMAGE_DIR"
    ],

    mask_dir=config[
        "TRAIN_MASK_DIR"
    ],

    split_file="datasets/train.txt",

    image_size=config[
        "IMAGE_SIZE"
    ],

    transform=get_training_augmentation()
)

val_dataset = WallSegmentationDataset(

    image_dir=config[
        "TRAIN_IMAGE_DIR"
    ],

    mask_dir=config[
        "TRAIN_MASK_DIR"
    ],

    split_file="datasets/val.txt",

    image_size=config[
        "IMAGE_SIZE"
    ],

    transform=None
)

# =========================================
# DATALOADER
# =========================================
train_loader = DataLoader(

    train_dataset,

    batch_size=config[
        "BATCH_SIZE"
    ],

    shuffle=True,

    num_workers=0
)

val_loader = DataLoader(

    val_dataset,

    batch_size=config[
        "BATCH_SIZE"
    ],

    shuffle=False,

    num_workers=0
)

# =========================================
# MODEL
# =========================================
model = smp.Unet(

    encoder_name="resnet34",

    encoder_weights="imagenet",

    in_channels=3,

    classes=1
)

model = model.to(device)

# =========================================
# LOSS FUNCTION
# =========================================
loss_function = (
    torch.nn.BCEWithLogitsLoss()
)

# =========================================
# OPTIMIZER
# =========================================
optimizer = torch.optim.Adam(

    model.parameters(),

    lr=config[
        "LEARNING_RATE"
    ]
)

# =========================================
# CHECKPOINT DIRECTORY
# =========================================
os.makedirs(
    "checkpoints",
    exist_ok=True
)

# =========================================
# TRAINING LOOP
# =========================================
epochs = config["EPOCHS"]

best_val_loss = float("inf")

print("\nStarting Training...\n")

for epoch in range(epochs):

    # -------------------------------------
    # TRAINING
    # -------------------------------------
    model.train()

    running_loss = 0.0

    train_progress = tqdm(

        train_loader,

        desc=f"Epoch {epoch+1}/{epochs}"
    )

    for images, masks in train_progress:

        images = images.to(device)

        masks = masks.to(device)

        # ---------------------------------
        # FORWARD PASS
        # ---------------------------------
        outputs = model(images)

        loss = loss_function(
            outputs,
            masks
        )

        # ---------------------------------
        # BACKPROPAGATION
        # ---------------------------------
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        train_progress.set_postfix({

            "Train Loss":
            f"{loss.item():.4f}"
        })

    epoch_loss = (
        running_loss
        / len(train_loader)
    )

    # =====================================
    # VALIDATION
    # =====================================
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)

            masks = masks.to(device)

            outputs = model(images)

            loss = loss_function(
                outputs,
                masks
            )

            val_loss += loss.item()

    val_loss = (
        val_loss
        / len(val_loader)
    )

    # =====================================
    # PRINT RESULTS
    # =====================================
    print(
        f"\nEpoch [{epoch+1}/{epochs}] "
        f"| Train Loss: {epoch_loss:.4f} "
        f"| Val Loss: {val_loss:.4f}"
    )

    # =====================================
    # SAVE BEST MODEL
    # =====================================
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(

            model.state_dict(),

            "checkpoints/unet_wall_segmentation.pth"
        )

        print(
            "\nBest model updated."
        )

# =========================================
# TRAINING COMPLETE
# =========================================
print(
    "\nTraining completed successfully."
)

print(
    f"\nBest Validation Loss: "
    f"{best_val_loss:.4f}"
) 