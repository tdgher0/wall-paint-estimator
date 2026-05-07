import matplotlib.pyplot as plt


def show_image_and_mask(
    image,
    mask,
    title="Sample"
):

    plt.figure(figsize=(10, 5))

    # Image
    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(f"{title} - Image")

    plt.axis("off")

    # Mask
    plt.subplot(1, 2, 2)

    plt.imshow(mask, cmap="gray")

    plt.title(f"{title} - Mask")

    plt.axis("off")

    plt.tight_layout()

    plt.show() 