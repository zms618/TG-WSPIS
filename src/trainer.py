"""
Trainer Module

This module contains the Trainer class that encapsulates the training loop and logic.

模块功能：
- CLIPTrainer: CLIP模型训练器类，实现互学习训练策略
  - train_epoch: 训练一个epoch

使用示例：
    from src.trainer import CLIPTrainer
    from src.config import TrainingConfig, LossConfig
    
    # 创建配置
    config = TrainingConfig(num_epochs=23, batch_size=32)
    loss_config = LossConfig()
    
    # 创建训练器
    trainer = CLIPTrainer(
        model=model,
        dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        loss_config=loss_config,
        device=device
    )
    
    # 训练一个epoch
    metrics = trainer.train_epoch(epoch=0)
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import clip

from .losses import (
    compute_pmcc_similarity,
    compute_gaussian_mutual_information,
    compute_mse_loss
)
from .config import TrainingConfig, LossConfig
from .utils import save_checkpoint


class CLIPTrainer:
    """
    CLIP模型训练器类，实现互学习（Mutual Learning）训练策略。
    
    该训练器实现的训练策略包括：
    1. 使用多种caption类型（A, B, C）进行多模态学习
    2. 使用PMCC方法计算相似度矩阵
    3. 在后期epoch中应用互信息正则化
    
    训练流程：
        - 早期epoch（< mutual_info_start_epoch）：只使用MSE损失
        - 后期epoch（>= mutual_info_start_epoch）：添加互信息损失作为正则项
    """
    
    def __init__(self,
                 model: torch.nn.Module,
                 dataloader: DataLoader,
                 optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler._LRScheduler,
                 config: TrainingConfig,
                 loss_config: LossConfig,
                 device: torch.device):
        """
        初始化训练器。
        
        输入参数：
            model (torch.nn.Module): 要训练的CLIP模型
                示例: clip.load("ViT-B/32", device="cuda:0")[0]
            
            dataloader (DataLoader): 训练数据的DataLoader
                示例: DataLoader(train_dataset, batch_size=32, shuffle=True)
                说明: batch应包含images, captionA/B/C, 以及各种tensor
            
            optimizer (torch.optim.Optimizer): 优化器
                示例: torch.optim.Adam(model.parameters(), lr=1e-6)
            
            scheduler (torch.optim.lr_scheduler._LRScheduler): 学习率调度器
                示例: torch.optim.lr_scheduler.StepLR(optimizer, step_size=666, gamma=0.9)
            
            config (TrainingConfig): 训练配置对象
                示例: TrainingConfig(num_epochs=23, batch_size=32)
            
            loss_config (LossConfig): 损失函数配置对象
                示例: LossConfig(loss1_weight=1.0, loss2_weight=1.0, loss3_weight=1.0)
            
            device (torch.device): 训练设备
                示例: torch.device("cuda:0")
        
        使用示例：
            >>> trainer = CLIPTrainer(
            ...     model=model,
            ...     dataloader=train_dataloader,
            ...     optimizer=optimizer,
            ...     scheduler=scheduler,
            ...     config=config,
            ...     loss_config=loss_config,
            ...     device=device
            ... )
        """
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.loss_config = loss_config
        self.device = device
        
    def train_epoch(self, epoch: int) -> dict:

        self.model.train()
        self.model.float()
        
        total_loss = 0.0
        total_loss1 = 0.0
        total_loss2 = 0.0
        total_loss3 = 0.0
        total_mi_loss = 0.0
        
        num_batches = len(self.dataloader)
        
        with tqdm(total=num_batches, desc=f"Epoch {epoch+1}/{self.config.num_epochs}") as pbar:
            for batch_idx, batch in enumerate(self.dataloader):
                # Unpack batch data
                (images, captionA, captionB, captionC,
                 img_quantity_tensor, img_hot_zones_tensor, img_fusion_tensor,
                 cell_quantity_tensor, cell_hot_zones_tensor, cell_fusion_tensor) = batch
                
                # Move data to device
                images = images.to(self.device)
                img_quantity_tensor = img_quantity_tensor.to(self.device)
                img_hot_zones_tensor = img_hot_zones_tensor.to(self.device)
                img_fusion_tensor = img_fusion_tensor.to(self.device)
                cell_quantity_tensor = cell_quantity_tensor.to(self.device)
                cell_hot_zones_tensor = cell_hot_zones_tensor.to(self.device)
                cell_fusion_tensor = cell_fusion_tensor.to(self.device)
                
                # Tokenize text inputs
                text_inputs1 = clip.tokenize(captionA).to(self.device)
                text_inputs2 = clip.tokenize(captionB).to(self.device)
                text_inputs3 = clip.tokenize(captionC).to(self.device)
                
                # Forward pass: encode images and texts
                image_features = self.model.encode_image(images)
                text_features1 = self.model.encode_text(text_inputs1)
                text_features2 = self.model.encode_text(text_inputs2)
                text_features3 = self.model.encode_text(text_inputs3)
                
                # Normalize features
                image_features = F.normalize(image_features, p=2, dim=1).to(torch.float32)
                text_features1 = F.normalize(text_features1, p=2, dim=1).to(torch.float32)
                text_features2 = F.normalize(text_features2, p=2, dim=1).to(torch.float32)
                text_features3 = F.normalize(text_features3, p=2, dim=1).to(torch.float32)
                
                # Compute similarity logits
                logits_per_image1 = image_features @ text_features1.T  # [batch, batch]
                logits_per_image2 = image_features @ text_features2.T  # [batch, batch]
                logits_per_image3 = image_features @ text_features3.T  # [batch, batch]
                
                # Compute target similarity matrices using PMCC
                sim_matrix1 = compute_pmcc_similarity(img_quantity_tensor, cell_quantity_tensor)
                sim_matrix2 = compute_pmcc_similarity(img_hot_zones_tensor, cell_hot_zones_tensor)
                sim_matrix3 = compute_pmcc_similarity(img_fusion_tensor, cell_fusion_tensor)
                
                # Compute MSE losses
                loss1 = compute_mse_loss(logits_per_image1, sim_matrix1)
                loss2 = compute_mse_loss(logits_per_image2, sim_matrix2)
                loss3 = compute_mse_loss(logits_per_image3, sim_matrix3)
                
                # Compute mutual information losses (for mutual learning)
                loss_m13 = compute_gaussian_mutual_information(logits_per_image1, logits_per_image3)
                loss_m23 = compute_gaussian_mutual_information(logits_per_image2, logits_per_image3)
                
                # Combine losses based on epoch
                if epoch < self.config.mutual_info_start_epoch:
                    # Early epochs: only use MSE losses
                    loss = (self.loss_config.loss1_weight * loss1 +
                           self.loss_config.loss2_weight * loss2 +
                           self.loss_config.loss3_weight * loss3)
                    pbar.set_postfix({
                        "Loss": f"{loss.item():.6f}"
                    })
                else:
                    
                    eta = self.config.mutual_info_eta
                    # epoch_weight = epoch / self.config.num_epochs
                    mi_loss = eta * (loss_m13 + loss_m23)
                    
                    loss = (self.loss_config.loss1_weight * loss1 +
                           self.loss_config.loss2_weight * loss2 +
                           self.loss_config.loss3_weight * loss3 -
                           mi_loss)
                    
                    pbar.set_postfix({
                        "Loss": f"{loss.item():.4f}",
                        "L1": f"{loss1.item():.4f}",
                        "L2": f"{loss2.item():.4f}",
                        "L3": f"{loss3.item():.4f}",
                        "MI": f"{mi_loss.item():.6f}"
                    })
                    total_mi_loss += mi_loss.item()
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                
                # Update metrics
                total_loss += loss.item()
                total_loss1 += loss1.item()
                total_loss2 += loss2.item()
                total_loss3 += loss3.item()
                
                # Update progress bar
                pbar.update(1)
        
        # Compute average metrics
        metrics = {
            'loss': total_loss / num_batches,
            'loss1': total_loss1 / num_batches,
            'loss2': total_loss2 / num_batches,
            'loss3': total_loss3 / num_batches,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        if epoch >= self.config.mutual_info_start_epoch:
            metrics['mi_loss'] = total_mi_loss / num_batches
        
        return metrics

