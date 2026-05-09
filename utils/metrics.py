import numpy as np


# =========================================
# IOU
# =========================================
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


# =========================================
# DICE SCORE
# =========================================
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


# =========================================
# PIXEL ACCURACY
# =========================================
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


# =========================================
# PRECISION
# =========================================
def calculate_precision(
    pred_mask,
    true_mask
):

    true_positive = np.sum(
        (pred_mask == 1)
        & (true_mask == 1)
    )

    false_positive = np.sum(
        (pred_mask == 1)
        & (true_mask == 0)
    )

    precision = true_positive / (
        true_positive
        + false_positive
        + 1e-6
    )

    return precision


# =========================================
# RECALL
# =========================================
def calculate_recall(
    pred_mask,
    true_mask
):

    true_positive = np.sum(
        (pred_mask == 1)
        & (true_mask == 1)
    )

    false_negative = np.sum(
        (pred_mask == 0)
        & (true_mask == 1)
    )

    recall = true_positive / (
        true_positive
        + false_negative
        + 1e-6
    )

    return recall


# =========================================
# F1 SCORE
# =========================================
def calculate_f1_score(
    pred_mask,
    true_mask
):

    precision = calculate_precision(
        pred_mask,
        true_mask
    )

    recall = calculate_recall(
        pred_mask,
        true_mask
    )

    f1 = (
        2 * precision * recall
    ) / (
        precision + recall + 1e-6
    )

    return f1 