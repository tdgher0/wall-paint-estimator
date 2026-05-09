import matplotlib.pyplot as plt


def show_image_and_mask(
    image,
    mask,
    title="Sample"
):

    plt.figure(figsize=(10, 5))

    # =====================================
    # IMAGE
    # =====================================
    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(f"{title} - Image")

    plt.axis("off")

    # =====================================
    # MASK
    # =====================================
    plt.subplot(1, 2, 2)

    plt.imshow(
        mask,
        cmap="gray"
    )

    plt.title(f"{title} - Mask")

    plt.axis("off")

    plt.tight_layout()

    plt.show()


def show_multiple_images(
    images,
    titles,
    cols=3,
    figsize=(15, 10)
):

    rows = (
        len(images) + cols - 1
    ) // cols

    plt.figure(figsize=figsize)

    for i, image in enumerate(images):

        plt.subplot(
            rows,
            cols,
            i + 1
        )

        if len(image.shape) == 2:

            plt.imshow(
                image,
                cmap="gray"
            )

        else:

            plt.imshow(image)

        plt.title(titles[i])

        plt.axis("off")

    plt.tight_layout()

    plt.show() 