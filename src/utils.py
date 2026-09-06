"""
Utility Functions Module

This module contains utility functions for checkpoint saving, logging, and other helper functions.

模块功能：
- save_checkpoint: 保存模型检查点
- load_checkpoint: 加载模型检查点
- get_device: 从字符串获取PyTorch设备对象
- format_model_name: 格式化模型名称（用于文件命名）

使用示例：
    from src.utils import save_checkpoint, load_checkpoint, get_device
    
    # 保存检查点
    checkpoint_path = save_checkpoint(
        model=model,
        epoch=0,
        checkpoint_dir="./ckpt",
        model_name="ViT-B/32",
        description="caption",
        optimizer=optimizer,
        scheduler=scheduler
    )
    
    # 加载检查点
    checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler)
"""

import os
import torch
from typing import Optional


def save_checkpoint(model: torch.nn.Module,
                   epoch: int,
                   checkpoint_dir: str,
                   model_name: str,
                   description: str,
                   dataset_name: str = "BCSS-T3G",
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                   additional_info: Optional[dict] = None) -> str:
    """
    保存模型检查点。
    
    该函数将模型状态、优化器状态、调度器状态等信息保存到文件中，
    用于训练中断后恢复训练或模型评估。
    
    输入参数：
        model (torch.nn.Module): 要保存的模型
            示例: clip.load("ViT-B/32")[0]
        
        epoch (int): 当前epoch编号
            示例: 0  # 第1个epoch
            示例: 22  # 第23个epoch
        
        checkpoint_dir (str): 检查点保存目录
            示例: "./ckpt"
            说明: 会在该目录下创建{description}子目录
        
        model_name (str): 模型名称
            示例: "ViT-B/32"
            说明: 会被格式化为文件名（如"ViT-B32"）
        
        description (str): 描述字符串，用于组织检查点
            示例: "caption"  # 使用caption训练的模型
            说明: 检查点会保存在 {checkpoint_dir}/{dataset_name}/{description}/ 目录下
        
        dataset_name (str): 数据集名称
            示例: "BCSS-T3G"  # BCSS数据集
            示例: "WSSS4LUAD-T3G"  # WSSS4LUAD数据集
            默认值: "BCSS-T3G"
            说明: 用于区分不同数据集的权重文件
        
        optimizer (Optional[torch.optim.Optimizer]): 优化器状态（可选）
            示例: torch.optim.Adam(model.parameters())
            说明: 如果提供，会保存优化器状态以便恢复训练
        
        scheduler (Optional[torch.optim.lr_scheduler._LRScheduler]): 调度器状态（可选）
            示例: torch.optim.lr_scheduler.StepLR(optimizer, step_size=666)
            说明: 如果提供，会保存调度器状态
        
        additional_info (Optional[dict]): 额外信息（可选）
            示例: {"metrics": {"loss": 0.5, "miou": 0.7}}
            说明: 可以保存任何额外的信息（如指标、配置等）
    
    输出结果：
        checkpoint_path (str): 保存的检查点文件路径
            示例: "./ckpt/BCSS-T3G/caption/ViT-B32_epoch_0.pth"
            说明: 文件格式为 {checkpoint_dir}/{dataset_name}/{description}/{model_name_clean}_epoch_{epoch}.pth
        
        保存的检查点字典结构：
        {
            'epoch': 0,
            'model_state_dict': {...},  # 模型参数
            'optimizer_state_dict': {...},  # 优化器状态（如果提供）
            'scheduler_state_dict': {...},  # 调度器状态（如果提供）
            ...  # additional_info中的内容
        }
    
    使用示例：
        >>> checkpoint_path = save_checkpoint(
        ...     model=model,
        ...     epoch=0,
        ...     checkpoint_dir="./ckpt",
        ...     model_name="ViT-B/32",
        ...     description="caption",
        ...     optimizer=optimizer,
        ...     scheduler=scheduler,
        ...     additional_info={"best_miou": 0.7}
        ... )
        >>> print(f"检查点已保存到: {checkpoint_path}")
    """
    # Create checkpoint directory with dataset name
    folder_path = os.path.join(checkpoint_dir, dataset_name, description)
    os.makedirs(folder_path, exist_ok=True)
    
    # Prepare checkpoint dictionary
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if additional_info is not None:
        checkpoint.update(additional_info)
    
    # Generate checkpoint filename
    model_name_clean = model_name.replace("/", "")
    checkpoint_filename = f"{model_name_clean}_epoch_{epoch}.pth"
    checkpoint_path = os.path.join(folder_path, checkpoint_filename)
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)
    
    return checkpoint_path


def load_checkpoint(checkpoint_path: str,
                   model: torch.nn.Module,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> dict:
    """
    加载模型检查点。
    
    该函数从文件中加载模型状态、优化器状态、调度器状态等信息，
    用于恢复训练或加载预训练模型。
    
    输入参数：
        checkpoint_path (str): 检查点文件路径
            示例: "./ckpt/caption/ViT-B32_epoch_0.pth"
        
        model (torch.nn.Module): 要加载权重的模型
            示例: clip.load("ViT-B/32")[0]
            说明: 模型结构必须与检查点中的模型结构匹配
        
        optimizer (Optional[torch.optim.Optimizer]): 要加载状态的优化器（可选）
            示例: torch.optim.Adam(model.parameters())
            说明: 如果提供，会加载优化器状态以恢复训练
        
        scheduler (Optional[torch.optim.lr_scheduler._LRScheduler]): 要加载状态的调度器（可选）
            示例: torch.optim.lr_scheduler.StepLR(optimizer, step_size=666)
            说明: 如果提供，会加载调度器状态
    
    输出结果：
        checkpoint (dict): 包含检查点信息的字典
            结构:
            {
                'epoch': 0,  # epoch编号
                'model_state_dict': {...},  # 模型参数（已加载到model中）
                'optimizer_state_dict': {...},  # 优化器状态（如果提供optimizer，已加载）
                'scheduler_state_dict': {...},  # 调度器状态（如果提供scheduler，已加载）
                ...  # 其他额外信息
            }
    
    使用示例：
        >>> # 恢复训练
        >>> checkpoint = load_checkpoint(
        ...     checkpoint_path="./ckpt/caption/ViT-B32_epoch_10.pth",
        ...     model=model,
        ...     optimizer=optimizer,
        ...     scheduler=scheduler
        ... )
        >>> start_epoch = checkpoint['epoch'] + 1  # 从第11个epoch继续训练
        >>> 
        >>> # 只加载模型权重（用于评估）
        >>> checkpoint = load_checkpoint(
        ...     checkpoint_path="./ckpt/caption/best_model.pth",
        ...     model=model
        ... )
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint


def get_device(device_str: str) -> torch.device:
    """
    从字符串获取PyTorch设备对象。
    
    该函数将设备字符串转换为torch.device对象，如果CUDA不可用则自动回退到CPU。
    
    输入参数：
        device_str (str): 设备字符串
            示例: "cuda:0"  # 使用第0块GPU
            示例: "cuda:3"  # 使用第3块GPU
            示例: "cpu"  # 使用CPU
            说明: 如果以"cuda"开头但CUDA不可用，会自动使用CPU
    
    输出结果：
        device (torch.device): PyTorch设备对象
            示例: torch.device("cuda:0")
            示例: torch.device("cpu")
    
    使用示例：
        >>> device = get_device("cuda:0")
        >>> model = model.to(device)
        >>> 
        >>> # 如果CUDA不可用，自动使用CPU
        >>> device = get_device("cuda:0")  # 返回 torch.device("cpu")
    """
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    else:
        return torch.device("cpu")


def format_model_name(model_name: str) -> str:
    """
    格式化模型名称，用于文件命名（移除特殊字符）。
    
    该函数将模型名称中的特殊字符（如"/"）移除，使其适合作为文件名。
    
    输入参数：
        model_name (str): 原始模型名称
            示例: "ViT-B/32"  # CLIP的模型名称
            示例: "ViT-B/16"
            说明: 可能包含"/"等不适合文件名的字符
    
    输出结果：
        formatted_name (str): 格式化后的模型名称
            示例: "ViT-B32"  # 移除了"/"
            示例: "ViT-B16"
    
    使用示例：
        >>> model_name = "ViT-B/32"
        >>> formatted = format_model_name(model_name)
        >>> print(formatted)  # "ViT-B32"
        >>> 
        >>> # 用于生成文件名
        >>> filename = f"{formatted}_epoch_0.pth"  # "ViT-B32_epoch_0.pth"
    """
    return model_name.replace("/", "")

