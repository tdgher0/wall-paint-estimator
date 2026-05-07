import numpy as np


def calculate_iou(pred_mask, true_mask):

    intersection = np.logical_and(
        pred_mask,
        true_mask
    )

    union = np.logical_or(
        pred_mask,
        true_mask
    )

    iou = np.sum(intersection) / (
        np.sum(union) + 1e-6
    )

    return iou


def calculate_dice(pred_mask, true_mask):

    intersection = np.sum(
        pred_mask * true_mask
    )

    dice = (
        2.0 * intersection
    ) / (
        np.sum(pred_mask)
        + np.sum(true_mask)
        + 1e-6
    )

    return dice


def calculate_pixel_accuracy(
    pred_mask,
    true_mask
):

    correct = np.sum(
        pred_mask == true_mask
    )

    total = true_mask.size

    accuracy = correct / total

    return accuracy


if __name__ == "__main__":

    true_mask = np.array([
        [1, 1, 0],
        [1, 0, 0],
        [1, 1, 1]
    ])

    pred_mask = np.array([
        [1, 1, 0],
        [1, 0, 0],
        [0, 1, 1]
    ])

    iou = calculate_iou(
        pred_mask,
        true_mask
    )

    dice = calculate_dice(
        pred_mask,
        true_mask
    )

    accuracy = calculate_pixel_accuracy(
        pred_mask,
        true_mask
    )

    print(f"IOU Score: {iou:.4f}")
    print(f"Dice Score: {dice:.4f}")
    print(f"Pixel Accuracy: {accuracy:.4f}") 