"""
Metrics Module

This module contains functions for computing segmentation metrics including
Precision, Recall, Dice Coefficient, and IoU.

模块功能：
- compute_metrics: 计算多类别分割指标（Precision, Recall, Dice, IoU）
- print_and_return_best_metric: 打印指标并返回指定的指标值

使用示例：
    from src.metrics import compute_metrics, print_and_return_best_metric
    
    # 计算指标
    y_true = torch.randint(0, 3, (10, 224, 224))  # 真实标签
    y_pred = torch.randint(0, 3, (10, 224, 224))  # 预测标签
    metrics = compute_metrics(y_true, y_pred, num_classes=3)
    
    # 获取mIoU
    miou = print_and_return_best_metric(metrics, num_classes=3, return_metric='mean_iou')
"""

import torch
from typing import Dict, List


def compute_metrics(y_true: torch.Tensor, 
                   y_pred: torch.Tensor, 
                   num_classes: int, 
                   smooth: float = 1e-6) -> Dict:
    """
    计算多类别分割指标（Precision, Recall, Dice, IoU）。
    
    该函数为每个类别计算精确率、召回率、Dice系数和IoU，并计算所有类别的平均值。
    
    输入参数：
        y_true (torch.Tensor): 真实标签，形状为 [batch_size, H, W] 或 [H, W]
            示例: torch.randint(0, 3, (10, 224, 224))  # 10个224x224的图像，3个类别
            说明: 标签值应该在[0, num_classes-1]范围内
        
        y_pred (torch.Tensor): 预测标签，形状为 [batch_size, H, W] 或 [H, W]
            示例: torch.randint(0, 3, (10, 224, 224))  # 必须与y_true形状相同
            说明: 标签值应该在[0, num_classes-1]范围内
        
        num_classes (int): 类别数量
            示例: 3  # 3类：tumor, stroma, lymphocytes
            示例: 4  # 4类：tumor, stroma, lymphocytes, necrosis
        
        smooth (float): 用于数值稳定性的小值
            示例: 1e-6
            说明: 防止除零错误
            默认值: 1e-6
    
    输出结果：
        metrics (dict): 包含类别级别和平均指标的字典
            结构:
            {
                "class_wise": {
                    "precision": [0.85, 0.78, 0.82],  # 每个类别的精确率列表
                    "recall": [0.80, 0.75, 0.79],      # 每个类别的召回率列表
                    "dice": [0.82, 0.76, 0.80],        # 每个类别的Dice系数列表
                    "iou": [0.70, 0.62, 0.67]          # 每个类别的IoU列表
                },
                "mean": {
                    "precision": 0.82,  # 平均精确率（所有类别的平均值）
                    "recall": 0.78,      # 平均召回率
                    "dice": 0.79,        # 平均Dice系数
                    "iou": 0.66          # 平均IoU（mIoU）
                }
            }
        
        指标说明：
        - Precision (精确率): TP / (TP + FP)，预测为正例中真正为正例的比例
        - Recall (召回率): TP / (TP + FN)，真正例中被正确预测的比例
        - Dice (Dice系数): 2*TP / (2*TP + FP + FN)，衡量重叠程度
        - IoU (交并比): TP / (TP + FP + FN)，预测和真实的重叠区域比例
    
    使用示例：
        >>> y_true = torch.randint(0, 3, (10, 224, 224))
        >>> y_pred = torch.randint(0, 3, (10, 224, 224))
        >>> 
        >>> metrics = compute_metrics(y_true, y_pred, num_classes=3)
        >>> 
        >>> print(f"mIoU: {metrics['mean']['iou']:.4f}")  # 0.6600
        >>> print(f"类别0的IoU: {metrics['class_wise']['iou'][0]:.4f}")  # 0.7000
    """
    # Initialize lists for each metric
    precision_scores = []
    recall_scores = []
    dice_scores = []
    iou_scores = []
    
    # Compute metrics for each class
    for c in range(num_classes):
        pred_c = (y_pred == c).float()
        
        if num_classes == 2 and c == 1:
            true_c = (y_true != 0).float()
        else:
            true_c = (y_true == c).float()
        
        # True Positive, False Positive, False Negative
        true_positive = torch.sum(true_c * pred_c)
        false_positive = torch.sum((1 - true_c) * pred_c)
        false_negative = torch.sum(true_c * (1 - pred_c))
        
        # Precision
        precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
        precision_scores.append(precision)
        
        # Recall
        recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
        recall_scores.append(recall)
        
        # Dice Coefficient
        intersection = true_positive
        union_dice = torch.sum(true_c) + torch.sum(pred_c)
        dice = (2 * intersection + smooth) / (union_dice + smooth)
        dice_scores.append(dice)
        
        # IoU
        union_iou = torch.sum(true_c) + torch.sum(pred_c) - intersection
        iou = (intersection + smooth) / (union_iou + smooth)
        iou_scores.append(iou)
    
    # Compute mean values
    mean_precision = torch.mean(torch.tensor(precision_scores))
    mean_recall = torch.mean(torch.tensor(recall_scores))
    mean_dice = torch.mean(torch.tensor(dice_scores))
    mean_iou = torch.mean(torch.tensor(iou_scores))
    
    # Return structured results
    return {
        "class_wise": {
            "precision": precision_scores,
            "recall": recall_scores,
            "dice": dice_scores,
            "iou": iou_scores,
        },
        "mean": {
            "precision": mean_precision,
            "recall": mean_recall,
            "dice": mean_dice,
            "iou": mean_iou,
        },
    }


def print_and_return_best_metric(metrics: Dict, 
                                 num_classes: int, 
                                 return_metric: str = 'mean_iou') -> torch.Tensor:
    """
    打印多类别分割指标并返回指定的指标值。
    
    该函数会打印所有类别的详细指标和平均指标，然后返回用户指定的指标值。
    通常用于在评估过程中显示结果并选择最佳模型。
    
    输入参数：
        metrics (dict): 包含指标计算结果的字典
            示例: compute_metrics()的返回值
            说明: 必须包含'class_wise'和'mean'键
        
        num_classes (int): 类别数量
            示例: 3
            说明: 必须与compute_metrics中使用的num_classes一致
        
        return_metric (str): 要返回的指标名称
            可选值: 'mean_dice', 'mean_iou', 'mean_precision'
            示例: 'mean_iou'  # 返回平均IoU（mIoU）
            示例: 'mean_dice'  # 返回平均Dice系数
            默认值: 'mean_iou'
    
    输出结果：
        metric_value (torch.Tensor): 指定的指标值（标量张量）
            示例: torch.tensor(0.7234)  # mIoU为0.7234
            说明: 如果return_metric无效，默认返回mean_dice
    
    使用示例：
        >>> metrics = compute_metrics(y_true, y_pred, num_classes=3)
        >>> 
        >>> # 打印所有指标并返回mIoU
        >>> miou = print_and_return_best_metric(metrics, num_classes=3, return_metric='mean_iou')
        >>> # 输出:
        >>> # Class-wise Metrics:
        >>> # Class 0: Precision: 0.8500, Recall: 0.8000, Dice: 0.8200, IoU: 0.7000
        >>> # Class 1: Precision: 0.7800, Recall: 0.7500, Dice: 0.7600, IoU: 0.6200
        >>> # Class 2: Precision: 0.8200, Recall: 0.7900, Dice: 0.8000, IoU: 0.6700
        >>> # Mean Metrics: Precision: 0.8200, Recall: 0.7800, Dice: 0.7900, IoU: 0.6600
        >>> 
        >>> print(f"mIoU: {miou.item():.4f}")  # 0.6600
    """
    # Print class-wise metrics
    print("Class-wise Metrics:")
    for c in range(num_classes):
        print(f"Class {c}: Precision: {metrics['class_wise']['precision'][c]:.4f}, "
              f"Recall: {metrics['class_wise']['recall'][c]:.4f}, "
              f"Dice: {metrics['class_wise']['dice'][c]:.4f}, "
              f"IoU: {metrics['class_wise']['iou'][c]:.4f}")
    
    # Print mean metrics
    print("Mean Metrics:", end='  ')
    print(f"  Precision: {metrics['mean']['precision']:.4f}, "
          f"Recall: {metrics['mean']['recall']:.4f}, "
          f"Dice: {metrics['mean']['dice']:.4f}, "
          f"IoU: {metrics['mean']['iou']:.4f}")
    
    # Select and return metric
    if return_metric == 'mean_dice':
        return metrics['mean']['dice']
    elif return_metric == 'mean_iou':
        return metrics['mean']['iou']
    elif return_metric == 'mean_precision':
        return metrics['mean']['precision']
    else:
        print("Invalid return_metric, defaulting to 'mean_dice'.")
        return metrics['mean']['dice']

