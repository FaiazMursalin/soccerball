import torch

import torch

def calculate_IoU_metric(pred, target):
    # convert to same shape
    x1 = torch.max(pred[:, 0], target[:, 0])
    y1 = torch.max(pred[:, 1], target[:, 1])
    x2 = torch.min(pred[:, 2], target[:, 2])
    y2 = torch.min(pred[:, 3], target[:, 3])

    intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = pred_area + target_area - intersection + 1e-7
    iou = intersection / union
    return iou
def iou_loss(pred, target):
    # intersection
    x1 = torch.max(pred[:, 0], target[:, 0])
    y1 = torch.max(pred[:, 1], target[:, 1])
    x2 = torch.min(pred[:, 2], target[:, 2])
    y2 = torch.min(pred[:, 3], target[:, 3])

    intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)

    # union
    pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = pred_area + target_area - intersection + 1e-7

    iou = intersection / union
    return 1 - iou.mean()  # IoU loss



# def calculate_Iou(pred, target):
#     '''
#     as the prediction is a bounding box we are going to use iou loss for that we need a helper function to calculate
#     the iou
#     '''
#     x1 = torch.max(pred[:, 0], target[:, 0])
#     y1 = torch.max(pred[:, 1], target[:, 1])
#     x2 = torch.min(pred[:, 2], target[:, 2])
#     y2 = torch.min(pred[:, 3], target[:, 3])
#
#     # the intersection between the two boxes
#     intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
#
#     # we need to get the area for prediction and target now
#     pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
#     target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
#
#     # we need to calculate union but we need to deduct one intersection because that is present in both the boxes
#     union = pred_area + target_area - intersection
#
#     # iou is the intersectoin over union
#     iou = intersection / (union + 1e-7)
#
#     return iou

