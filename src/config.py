"""
Configuration Module

This module contains all hyperparameters and configuration settings for training.

模块功能：
- TrainingConfig: 训练配置类，包含所有训练相关的超参数
- ModelConfig: 模型配置类，包含模型架构相关参数
- LossConfig: 损失函数配置类，包含损失函数相关参数

使用示例：
    from src.config import TrainingConfig, ModelConfig, LossConfig
    
    # 创建训练配置
    config = TrainingConfig(
        model_names=["ViT-B/32"],
        descriptions=["caption"],
        num_epochs=23,
        batch_size=32,
        learning_rate=1e-6,
        device="cuda:0"
    )
    
    # 创建损失配置
    loss_config = LossConfig(
        contrastive_temperature=0.8,
        loss1_weight=1.0,
        loss2_weight=1.0,
        loss3_weight=1.0
    )
"""

import argparse
from dataclasses import dataclass
from typing import List


@dataclass
class TrainingConfig:
    """
    训练配置参数类。
    
    该类使用dataclass装饰器，用于存储和管理训练过程中的所有超参数配置。
    
    属性说明：
        model_names (List[str]): 要训练的模型名称列表
            示例: ["ViT-B/32", "ViT-B/16"]  # 可以训练多个模型
            默认值: ["ViT-B/32"]
        
        descriptions (List[str]): 描述类型列表，用于区分不同的文本描述方式
            示例: ["caption"]  # 使用caption描述
            示例: ["caption", "description"]  # 使用多种描述方式
            默认值: ["caption"]
        
        dataset_name (str): 数据集名称
            示例: "BCSS"  # 使用BCSS数据集（4个类）
            示例: "WSSS4LUAD-T3G"  # 使用WSSS4LUAD-T3G数据集（3个类）
            默认值: "BCSS"
        
        num_epochs (int): 训练轮数
            示例: 23  # 训练23个epoch
            默认值: 23
        
        batch_size (int): 批次大小
            示例: 32  # 每个批次32个样本
            默认值: 32
        
        learning_rate (float): 学习率
            示例: 1e-6  # 0.000001
            默认值: 1e-6
        
        num_workers (int): 数据加载的进程数
            示例: 4  # 使用4个进程加载数据
            默认值: 4
        
        optimizer_type (str): 优化器类型
            示例: "Adam"  # 使用Adam优化器
            默认值: "Adam"
        
        scheduler_type (str): 学习率调度器类型
            示例: "StepLR"  # 使用步长衰减调度器
            默认值: "StepLR"
        
        scheduler_step_size (int): 学习率衰减的步长
            示例: 666  # 每666步衰减一次
            默认值: 666
        
        scheduler_gamma (float): 学习率衰减系数
            示例: 0.9  # 每次衰减为原来的0.9倍
            默认值: 0.9
        
        mutual_info_eta (float): 互信息损失的权重系数
            示例: 0.01  # 互信息损失权重为0.01
            默认值: 0.01
        
        mutual_info_start_epoch (int): 开始使用互信息损失的epoch
            示例: 12  # 从第12个epoch开始使用互信息损失
            默认值: 12
        
        device (str): 训练设备
            示例: "cuda:0"  # 使用第0块GPU
            示例: "cuda:3"  # 使用第3块GPU
            示例: "cpu"  # 使用CPU
            默认值: "cuda:3"
        
        checkpoint_dir (str): 检查点保存目录
            示例: "./ckpt"  # 保存在当前目录下的ckpt文件夹
            默认值: "./ckpt"
        
        save_every_epoch (bool): 是否每个epoch都保存检查点
            示例: True  # 每个epoch都保存
            示例: False  # 只保存最佳模型
            默认值: True
    
    使用示例：
        >>> from src.config import TrainingConfig
        >>> 
        >>> # 创建配置对象
        >>> config = TrainingConfig(
        ...     model_names=["ViT-B/32"],
        ...     descriptions=["caption"],
        ...     num_epochs=23,
        ...     batch_size=32,
        ...     learning_rate=1e-6,
        ...     device="cuda:0"
        ... )
        >>> 
        >>> # 访问配置参数
        >>> print(config.num_epochs)  # 23
        >>> print(config.device)  # cuda:0
    """
    # Model settings
    model_names: List[str] = None
    descriptions: List[str] = None
    dataset_name: str = "WSSS4LUAD-T3G"  # 数据集名称: "WSSS4LUAD-T3G" 或 "WSSS4LUAD-T3G"WSSS4LUAD
    
    # Training hyperparameters_
    num_epochs: int = 23
    batch_size: int = 32
    learning_rate: float = 1e-6
    num_workers: int = 4
    
    # Optimizer settings
    optimizer_type: str = "Adam"
    
    # Scheduler settings
    scheduler_type: str = "StepLR"
    scheduler_step_size: int = 666
    scheduler_gamma: float = 0.9
    
    # Loss function settings
    # NOTE: keep defaults consistent with the original paper code (CLIP/1train.py)
    mutual_info_eta: float = 0.0001
    mutual_info_start_epoch: int = 12
    
    # Device settings
    device: str = "cuda:0"
    
    # Checkpoint settings
    checkpoint_dir: str = "./ckpt"
    save_every_epoch: bool = True
    
    def __post_init__(self):
        """Initialize default values if not provided."""
        if self.model_names is None:
            self.model_names = ["ViT-B/32"]
        if self.descriptions is None:
            self.descriptions = ["caption"]


@dataclass
class ModelConfig:
    """
    模型架构配置类。
    
    用于配置CLIP模型的架构相关参数。
    
    属性说明：
        clip_model_name (str): CLIP模型名称
            示例: "ViT-B/32"  # Vision Transformer Base，patch size 32
            示例: "ViT-B/16"  # Vision Transformer Base，patch size 16
            示例: "ViT-L/14"  # Vision Transformer Large，patch size 14
            默认值: "ViT-B/32"
        
        normalize_features (bool): 是否对特征进行归一化
            示例: True  # 对特征进行L2归一化
            默认值: True
        
        feature_dim (int): 特征维度
            示例: 512  # ViT-B/32的特征维度为512
            示例: 768  # ViT-L/14的特征维度为768
            默认值: 512
    
    使用示例：
        >>> from src.config import ModelConfig
        >>> 
        >>> model_config = ModelConfig(
        ...     clip_model_name="ViT-B/32",
        ...     normalize_features=True,
        ...     feature_dim=512
        ... )
        >>> print(model_config.clip_model_name)  # ViT-B/32
    """
    # CLIP model settings
    clip_model_name: str = "ViT-B/32"
    
    # Feature normalization
    normalize_features: bool = True
    feature_dim: int = 512  # Default CLIP feature dimension


@dataclass
class LossConfig:
    """
    损失函数配置类。
    
    用于配置训练过程中使用的各种损失函数的参数。
    
    属性说明：
        contrastive_temperature (float): 对比学习的温度参数
            示例: 0.8  # 温度参数，用于缩放logits
            说明: 较小的温度值会使分布更尖锐，较大的值会使分布更平滑
            默认值: 0.8
        
        mi_epsilon (float): 互信息计算中的小值，用于数值稳定性
            示例: 1e-8  # 防止除零错误
            默认值: 1e-8
        
        loss1_weight (float): 第一个损失项的权重
            示例: 1.0  # 权重为1.0
            说明: 通常对应quantity（数量）相关的损失
            默认值: 1.0
        
        loss2_weight (float): 第二个损失项的权重
            示例: 1.0
            说明: 通常对应hot_zones（热点区域）相关的损失
            默认值: 1.0
        
        loss3_weight (float): 第三个损失项的权重
            示例: 1.0
            说明: 通常对应fusion（融合）相关的损失
            默认值: 1.0
    
    使用示例：
        >>> from src.config import LossConfig
        >>> 
        >>> loss_config = LossConfig(
        ...     contrastive_temperature=0.8,
        ...     loss1_weight=1.0,
        ...     loss2_weight=1.0,
        ...     loss3_weight=1.0
        ... )
        >>> 
        >>> # 总损失 = loss1_weight * loss1 + loss2_weight * loss2 + loss3_weight * loss3
        >>> total_loss = (loss_config.loss1_weight * loss1 + 
        ...               loss_config.loss2_weight * loss2 + 
        ...               loss_config.loss3_weight * loss3)
    """
    # Contrastive loss
    contrastive_temperature: float = 0.8
    
    # Mutual information
    mi_epsilon: float = 1e-8
    
    # Loss weights (can be adjusted)
    loss1_weight: float = 1.0
    loss2_weight: float = 1.0
    loss3_weight: float = 1.0



def parse_run_config(include_output=False):
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("BCSS-T3G", "WSSS4LUAD-T3G"), default=defaults.dataset_name)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--checkpoint-dir", default=defaults.checkpoint_dir)
    parser.add_argument("--epochs", type=int, default=defaults.num_epochs)
    if include_output:
        parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    config = TrainingConfig(dataset_name=args.dataset, device=args.device,
                            checkpoint_dir=args.checkpoint_dir, num_epochs=args.epochs)
    return config, args
