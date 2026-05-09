import torch
import segmentation_models_pytorch as smp

# --------------------------------
# DEVICE
# --------------------------------
device = torch.device(

    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {device}")

# --------------------------------
# LOAD MODEL
# --------------------------------
model = smp.Unet(

    encoder_name="resnet34",

    encoder_weights="imagenet",

    in_channels=3,

    classes=1
)

model = model.to(device)

# --------------------------------
# TEST INPUT
# --------------------------------
dummy_input = torch.randn(
    4,
    3,
    512,
    512
).to(device)

# --------------------------------
# FORWARD PASS
# --------------------------------
output = model(dummy_input)

print("\nMODEL OUTPUT SHAPE:")
print(output.shape) 