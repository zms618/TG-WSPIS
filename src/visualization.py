"""
Visualization Module

This module contains functions for generating segmentation results and visualizing heatmaps.

模块功能：
- generate_segmentation_result: 从预测标签生成分割结果图像
- visualize_heatmap: 将热力图叠加到原始图像上进行可视化

使用示例：
    from src.visualization import generate_segmentation_result
    
    # 生成分割结果
    pred_labels = np.array([[0, 1, 2], [1, 0, 2]])  # 预测标签
    generate_segmentation_result(
        pred_labels=pred_labels,
        output_path="./results",
        filename="image_001.png",
        aug=(0, 0, 0)  # 无增强
    )
"""

import os
import numpy as np
import cv2
import torch
from PIL import Image
import torchvision.transforms.functional as FT


def generate_segmentation_result(pred_labels: np.ndarray,
                                output_path: str,
                                filename: str,
                                aug: tuple = (0, 0, 0)) -> None:
    """
    从预测标签生成分割结果图像。
    
    该函数将预测的分割标签转换为彩色图像，每个类别对应不同的颜色，
    并保存为PNG图像文件。支持反向数据增强（如果输入图像经过了增强）。
    
    输入参数：
        pred_labels (np.ndarray): 预测标签，形状为 [H, W]
            示例: np.array([[0, 1, 2], [1, 0, 2]])  # 2x3的标签数组
            说明: 标签值应该在[0, num_classes-1]范围内
            标签含义:
                - 0: Tumor (TUM) - 红色
                - 1: Stroma (STR) - 绿色
                - 2: Lymphocytic infiltrate (LYM) - 蓝色
                - 3: Necrosis (NEC) - 紫色
                - 4: Background/Exclude - 白色
        
        output_path (str): 结果保存目录
            示例: "./val_results"
            说明: 如果目录不存在会自动创建
        
        filename (str): 保存的图像文件名
            示例: "image_001.png"
            说明: 完整的保存路径为 {output_path}/{filename}
        
        aug (tuple): 数据增强参数元组 (hflip, vflip, angle)
            示例: (0, 0, 0)  # 无增强
            示例: (1, 0, 0)  # 水平翻转，需要反向翻转
            示例: (0, 1, 90)  # 垂直翻转并旋转90度，需要反向变换
            说明: 用于反向应用增强，使结果与原始图像对齐
            默认值: (0, 0, 0)
    
    输出结果：
        无返回值，但会在指定路径保存PNG图像文件
    
    颜色映射：
        - 类别0 (Tumor): RGB(255, 0, 0) - 红色
        - 类别1 (Stroma): RGB(0, 255, 0) - 绿色
        - 类别2 (Lymphocytes): RGB(0, 0, 255) - 蓝色
        - 类别3 (Necrosis): RGB(153, 0, 255) - 紫色
        - 类别4 (Background): RGB(255, 255, 255) - 白色
    
    使用示例：
        >>> import numpy as np
        >>> from src.visualization import generate_segmentation_result
        >>> 
        >>> # 预测标签（224x224）
        >>> pred_labels = np.random.randint(0, 3, (224, 224))
        >>> 
        >>> # 生成并保存分割结果
        >>> generate_segmentation_result(
        ...     pred_labels=pred_labels,
        ...     output_path="./val_results",
        ...     filename="image_001.png",
        ...     aug=(0, 0, 0)
        ... )
        >>> # 结果保存到: ./val_results/image_001.png
    """
    hflip, vflip, angle = aug
    output_path = os.path.join(output_path, filename)
    
    # Define label to color mapping
    label_to_color = {
        0: (255, 0, 0),      # Tumor (TUM), red
        1: (0, 255, 0),      # Stroma (STR), green
        2: (0, 0, 255),      # Lymphocytic infiltrate (LYM), blue
        3: (153, 0, 255),    # Necrosis (NEC), purple
        4: (255, 255, 255)   # White background or exclude, white
    }
    
    # Get dimensions
    height = len(pred_labels)
    width = len(pred_labels[0])
    
    # Create new RGB image
    result_image = Image.new("RGB", (width, height))
    
    # Convert pred_labels to RGB image
    for i in range(height):
        for j in range(width):
            label = pred_labels[i][j]
            color = label_to_color[label]
            result_image.putpixel((j, i), color)
    
    # Apply augmentations (reverse transformations)
    if hflip:
        result_image = FT.hflip(result_image)
    
    if vflip:
        result_image = FT.vflip(result_image)
    
    if angle:
        result_image = FT.rotate(result_image, 360 - angle)
    
    # Save the generated image
    result_image.save(output_path)


def visualize_heatmap(heatmap: torch.Tensor,
                    raw_image: Image.Image,
                    resize_op) -> np.ndarray:
    """
    通过将热力图叠加到原始图像上来可视化热力图。
    
    该函数将热力图调整为与原始图像相同的尺寸，应用颜色映射（JET colormap），
    然后与原始图像进行混合，生成可视化结果。
    
    输入参数：
        heatmap (torch.Tensor): 热力图张量，形状为 [H, W] 或 [feah, feaw]
            示例: torch.randn(14, 14)  # 14x14的热力图
            说明: 值越大表示该区域越重要
        
        raw_image (Image.Image): 原始PIL图像
            示例: Image.open("image.jpg")  # 打开的图像
            说明: 用于叠加热力图的原始图像
        
        resize_op: 调整大小的操作，用于将热力图调整为图像尺寸
            示例: T.Resize((224, 224))  # 调整到224x224
            说明: 应该是一个可调用对象，接受tensor并返回调整后的tensor
    
    输出结果：
        c_ret (np.ndarray): 可视化后的图像，形状为 [H, W, 3]，数据类型为uint8
            示例: np.array([224, 224, 3], dtype=np.uint8)
            说明: RGB格式的numpy数组，可以直接保存为图像或显示
    
    使用示例：
        >>> import torch
        >>> from PIL import Image
        >>> import torchvision.transforms as T
        >>> from src.visualization import visualize_heatmap
        >>> 
        >>> # 加载原始图像
        >>> raw_image = Image.open("image.jpg")
        >>> 
        >>> # 热力图（14x14）
        >>> heatmap = torch.randn(14, 14)
        >>> 
        >>> # 创建resize操作
        >>> resize_op = T.Resize((224, 224))
        >>> 
        >>> # 生成可视化结果
        >>> vis_image = visualize_heatmap(heatmap, raw_image, resize_op)
        >>> print(vis_image.shape)  # (224, 224, 3)
        >>> 
        >>> # 保存结果
        >>> Image.fromarray(vis_image).save("heatmap_vis.png")
    """
    image = np.asarray(raw_image.copy())
    map_resized = resize_op(heatmap.unsqueeze(0))[0].cpu().numpy()
    
    # Apply color map
    color = cv2.applyColorMap((map_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    
    # Blend with original image
    c_ret = np.clip(image * (1 - 0.5) + color * 0.5, 0, 255).astype(np.uint8)
    
    return c_ret

