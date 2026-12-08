"""
Evaluator Module

This module contains the Evaluator class for model validation and evaluation.

模块功能：
- CLIPEvaluator: CLIP模型评估器类，用于验证和评估训练好的模型
  - evaluate_epoch: 评估单个epoch的模型性能
  - find_best_checkpoint: 在所有epoch中寻找最佳检查点

使用示例：
    from src.evaluator import CLIPEvaluator
    import clip
    from torch.utils.data import DataLoader
    
    # 加载模型和数据
    model, _ = clip.load("ViT-B/32", device="cuda:0")
    dataloader = DataLoader(dataset, batch_size=1)
    
    # 创建评估器
    evaluator = CLIPEvaluator(
        model=model,
        dataloader=dataloader,
        device=torch.device("cuda:0"),
        num_classes=3
    )
    
    # 评估单个epoch
    metrics = evaluator.evaluate_epoch(
        epoch=0,
        checkpoint_path="./ckpt/caption/ViT-B32_epoch_0.pth",
        hot_map_method='Grad-Eclip'
    )
    
    # 寻找最佳检查点
    best_miou, best_epoch, best_path = evaluator.find_best_checkpoint(
        checkpoint_dir="./ckpt",
        description="caption",
        model_name="ViT-B/32",
        num_epochs=23
    )
"""

import torch
import torch.nn.functional as F
import clip
from torch.utils.data import DataLoader
from tqdm import tqdm
from itertools import chain
import torchvision.transforms as T

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.clip_encoder import clip_encode_dense
from src.heatmap import grad_eclip, grad_cam
from src.metrics import compute_metrics, print_and_return_best_metric
from src.utils import format_model_name


class CLIPEvaluator:
    """
    CLIP模型评估器类。
    
    该类用于验证和评估训练好的CLIP模型，主要功能包括：
    1. 加载训练好的模型检查点
    2. 使用Grad-Eclip或Grad-CAM生成热力图
    3. 计算分割指标（Precision, Recall, Dice, IoU）
    4. 在所有epoch中寻找最佳检查点
    
    使用流程：
        1. 初始化评估器（传入模型、数据加载器等）
        2. 调用evaluate_epoch评估单个epoch，或
        3. 调用find_best_checkpoint自动评估所有epoch并找到最佳模型
    """
    
    def __init__(self,
                 model: torch.nn.Module,
                 dataloader: DataLoader,
                 device: torch.device,
                 num_classes: int = 3,
                 cell_types: list = None,
                 dataset_name: str = "BCSS-T3G"):
        """
        初始化评估器。
        
        输入参数：
            model (torch.nn.Module): 要评估的CLIP模型
                示例: clip.load("ViT-B/32", device="cuda:0")[0]
                说明: 模型会被设置为eval模式
        
            dataloader (DataLoader): 验证数据的DataLoader
                示例: DataLoader(val_dataset, batch_size=1, shuffle=False)
                说明: 通常batch_size设为1，因为每个图像可能有不同数量的文本描述
        
            device (torch.device): 运行评估的设备
                示例: torch.device("cuda:0")
                示例: torch.device("cpu")
        
            num_classes (int): 分割类别数
                示例: 3  # 3类：tumor, stroma, normal
                示例: 4  # 4类：tumor, stroma, lymphocytes, necrosis
                默认值: 3
        
            cell_types (list, optional): 细胞类型名称列表
                示例: ["tumor", "stroma", "normal"]
                示例: ["tumor", "stroma", "lymphocytes", "necrosis"]
                默认值: None (根据dataset_name自动设置)
        
            dataset_name (str): 数据集名称
                示例: "BCSS-T3G"  # 4类：tumor, stroma, lymphocytes, necrosis
                示例: "WSSS4LUAD-T3G"  # 3类：tumor, stroma, normal
                默认值: "BCSS-T3G"
        
        使用示例：
            >>> import clip
            >>> from torch.utils.data import DataLoader
            >>> from src.evaluator import CLIPEvaluator
            >>> 
            >>> model, _ = clip.load("ViT-B/32", device="cuda:0")
            >>> dataloader = DataLoader(val_dataset, batch_size=1)
            >>> 
            >>> evaluator = CLIPEvaluator(
            ...     model=model,
            ...     dataloader=dataloader,
            ...     device=torch.device("cuda:0"),
            ...     num_classes=4,
            ...     dataset_name="BCSS-T3G"
            ... )
        """
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.num_classes = num_classes
        self.dataset_name = dataset_name
        
        # 根据数据集名称设置cell_types
        if cell_types is None:
            if dataset_name == 'BCSS-T3G':
                self.cell_types = ["tumor", "stroma", "lymphocytes", "necrosis"]
            elif dataset_name == 'WSSS4LUAD-T3G':
                self.cell_types = ["tumor", "stroma", "normal"]
            else:
                raise ValueError(f"Unsupported dataset name: {dataset_name}. Please use 'BCSS-T3G' or 'WSSS4LUAD-T3G'")
        else:
            self.cell_types = cell_types
        
        self.model.eval()
        self.clip_inres = model.visual.input_resolution
        self.clip_ksize = model.visual.conv1.kernel_size
    
    def evaluate_epoch(self,
                      epoch: int,
                      checkpoint_path: str,
                      hot_map_method: str = 'Grad-Eclip',
                      generate_seg_result: bool = False,
                      output_path: str = None,
                      aug: tuple = ("dir", 0, 0, 0)) -> dict:
        """
        评估单个epoch的模型性能。
        
        该函数会：
        1. 加载指定epoch的模型检查点
        2. 对验证集中的每个图像生成分割掩码
        3. 计算评估指标（Precision, Recall, Dice, IoU）
        4. 可选地保存分割结果图像
        
        输入参数：
            epoch (int): 要评估的epoch编号
                示例: 0  # 评估第0个epoch
                示例: 22  # 评估第22个epoch
            
            checkpoint_path (str): 模型检查点文件路径
                示例: "./ckpt/caption/ViT-B32_epoch_0.pth"
                说明: 可以是完整的state_dict或包含'model_state_dict'的字典
            
            hot_map_method (str): 热力图生成方法
                可选值: 'Grad-Eclip' 或 'Grad_CAM'
                示例: 'Grad-Eclip'  # 使用Grad-Eclip方法
                示例: 'Grad_CAM'  # 使用Grad-CAM方法
                默认值: 'Grad-Eclip'
            
            generate_seg_result (bool): 是否生成分割结果图像
                示例: True  # 生成并保存分割结果
                示例: False  # 只计算指标，不保存图像
                默认值: False
            
            output_path (str, optional): 分割结果保存路径
                示例: "./val_results"  # 保存到val_results目录
                说明: 仅在generate_seg_result=True时有效
                默认值: None
            
            aug (tuple): 数据增强参数元组 (file_dir, hflip, vflip, angle)
                示例: ("dir", 0, 0, 0)  # 无增强
                示例: ("hflip", 1, 0, 0)  # 水平翻转
                说明: 用于保存结果时的文件名标识
                默认值: ("dir", 0, 0, 0)
        
        输出结果：
            metrics (dict): 包含评估指标的字典
                结构:
                {
                    "class_wise": {
                        "precision": [0.85, 0.78, 0.82],  # 每个类别的精确率
                        "recall": [0.80, 0.75, 0.79],      # 每个类别的召回率
                        "dice": [0.82, 0.76, 0.80],        # 每个类别的Dice系数
                        "iou": [0.70, 0.62, 0.67]          # 每个类别的IoU
                    },
                    "mean": {
                        "precision": 0.82,  # 平均精确率
                        "recall": 0.78,      # 平均召回率
                        "dice": 0.79,        # 平均Dice系数
                        "iou": 0.66          # 平均IoU (mIoU)
                    }
                }
        
        使用示例：
            >>> metrics = evaluator.evaluate_epoch(
            ...     epoch=0,
            ...     checkpoint_path="./ckpt/caption/ViT-B32_epoch_0.pth",
            ...     hot_map_method='Grad-Eclip',
            ...     generate_seg_result=True,
            ...     output_path="./val_results"
            ... )
            >>> 
            >>> print(f"mIoU: {metrics['mean']['iou']:.4f}")  # 0.6600
            >>> print(f"mDice: {metrics['mean']['dice']:.4f}")  # 0.7900
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        # Extract model_state_dict if checkpoint is a dict with 'model_state_dict' key
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        results = []
        gts = []
        filenames = []
        
        for batch in tqdm(self.dataloader, desc=f"Evaluating epoch {epoch}"):
            images = batch['image'].to(self.device)
            gt = batch['gt']
            captions = batch['caption']
            cell_types = batch['cell_type']
            img_names = batch['img_name']
            
            gts.append(gt)
            
            # Encode images
            image_features = self.model.encode_image(images).float()
            image_features = F.normalize(image_features, p=2, dim=1).to(torch.float32)
            
            # Encode texts
            with torch.no_grad():
                text_features = clip.tokenize(captions).to(self.device)
                text_embedding = self.model.encode_text(text_features)
                text_features = F.normalize(text_embedding, p=2, dim=1).to(torch.float32)
            
            # Process each image in batch
            start = 0
            end = 0
            for num in range(len(cell_types)):
                end = start + len(cell_types[num])
                
                image_feature = image_features[num].unsqueeze(0)
                
                # Compute similarity scores
                sim_class = ((image_feature @ text_features[start:end].T).tolist())[0]
                
                # Dense encoding
                outputs, last_feat, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
                    images[num].unsqueeze(0), self.model, n=1, clip_inres=self.clip_inres
                )
                img_embedding = F.normalize(outputs[:, 0], dim=-1).to(torch.float32)
                cosine = (img_embedding @ text_features[start:end].T)[0]
                
                # Generate heatmaps
                cams = []
                for i, c in enumerate(cosine):
                    if hot_map_method == 'Grad-Eclip':
                        ex = grad_eclip(c, qs, ks, vs, atten_outs, map_size)
                    elif hot_map_method == 'Grad_CAM':
                        ex = grad_cam(c, last_feat, map_size)
                    else:
                        raise ValueError(f"Unknown heatmap method: {hot_map_method}")
                    
                    # Weight by similarity
                    ex = ex * sim_class[i]
                    
                    # Resize to 224x224
                    resize = T.Resize((224, 224))
                    ex = resize(ex.unsqueeze(0))[0]
                    cams.append(ex.detach().cpu())
                
                # Insert zeros for missing cell types
                for n in range(len(self.cell_types)):
                    if self.cell_types[n] not in cell_types[num]:
                        cams.insert(n, torch.full((224, 224), -1e9))
                        # cams.insert(n, torch.zeros(224, 224))
                
                cams = torch.stack(cams)
                results.append(torch.argmax(cams, dim=0).cpu())
                filenames.append(img_names)
                
                start = end
        
        # Concatenate results
        gts = torch.cat(gts)
        results = torch.stack(results)
        

        
        # Post-process predictions (handle background class)
        if self.num_classes == 3:
            results[gts.squeeze(1) == 3] = 3
        
        # Compute metrics
        metrics = compute_metrics(gts.squeeze(1), results, self.num_classes)
        
        # Generate segmentation results if requested
        if generate_seg_result and output_path:
            from .visualization import generate_segmentation_result
            file_dir, h, v, a = aug
            import os
            os.makedirs(output_path, exist_ok=True)
            
            filenames_flat = list(chain.from_iterable(filenames))
            for i in tqdm(range(len(filenames_flat)), desc="Generating segmentation results"):
                generate_segmentation_result(
                    results[i].cpu().numpy().astype('uint8'),
                    output_path,
                    filenames_flat[i],
                    (h, v, a)
                )
        
        return metrics
    
    def find_best_checkpoint(self,
                            checkpoint_dir: str,
                            description: str,
                            model_name: str,
                            dataset_name: str = "BCSS-T3G",
                            hot_map_method: str = 'Grad-Eclip',
                            num_epochs: int = 23) -> tuple:
        """
        通过评估所有epoch来寻找最佳检查点。
        
        该函数会：
        1. 遍历所有epoch的检查点文件
        2. 对每个epoch进行评估，计算mIoU
        3. 选择mIoU最高的epoch作为最佳模型
        4. 将最佳模型保存为单独的.pth文件
        
        输入参数：
            checkpoint_dir (str): 检查点文件所在目录
                示例: "./ckpt"
                说明: 检查点文件应位于 {checkpoint_dir}/{dataset_name}/{description}/ 目录下
            
            description (str): 描述字符串，用于检查点命名
                示例: "caption"  # 使用caption描述训练的模型
                说明: 用于构建检查点路径: {checkpoint_dir}/{dataset_name}/{description}/{model}_epoch_{epoch}.pth
            
            dataset_name (str): 数据集名称
                示例: "BCSS-T3G"  # BCSS数据集
                示例: "WSSS4LUAD-T3G"  # WSSS4LUAD数据集
                默认值: "BCSS-T3G"
                说明: 用于区分不同数据集的权重文件
            
            model_name (str): 模型名称
                示例: "ViT-B/32"
                示例: "ViT-B/16"
                说明: 会被格式化为文件名（如"ViT-B32"）
            
            hot_map_method (str): 热力图生成方法
                可选值: 'Grad-Eclip' 或 'Grad_CAM'
                示例: 'Grad-Eclip'
                默认值: 'Grad-Eclip'
            
            num_epochs (int): 要评估的epoch数量
                示例: 23  # 评估0-22共23个epoch
                默认值: 23
        
        输出结果：
            best_miou (torch.Tensor): 最佳模型的平均IoU值
                示例: torch.tensor(0.7234)  # mIoU为0.7234
            
            best_epoch (int): 最佳模型对应的epoch编号
                示例: 15  # 第15个epoch的模型最好
            
            best_checkpoint_path (str): 最佳检查点的文件路径
                示例: "./ckpt/BCSS-T3G/caption/ViT-B32_epoch_15.pth"
                说明: 如果所有检查点都不存在，返回None
        
        使用示例：
            >>> best_miou, best_epoch, best_path = evaluator.find_best_checkpoint(
            ...     checkpoint_dir="./ckpt",
            ...     description="caption",
            ...     model_name="ViT-B/32",
            ...     hot_map_method='Grad-Eclip',
            ...     num_epochs=23
            ... )
            >>> 
            >>> print(f"最佳mIoU: {best_miou.item():.4f}")  # 0.7234
            >>> print(f"最佳epoch: {best_epoch}")  # 15
            >>> print(f"最佳模型路径: {best_path}")  # ./ckpt/caption/ViT-B32_epoch_15.pth
            >>> 
            >>> # 最佳模型也会被保存为:
            >>> # ./ckpt/caption/best_Grad-EclipViT-B32.pth
        """
        model_name_clean = format_model_name(model_name)
        best_miou = torch.tensor(float("-inf"))
        best_epoch = 0
        best_checkpoint_path = None
        
        for epoch in range(num_epochs):
            checkpoint_path = f"{checkpoint_dir}/{dataset_name}/{description}/{model_name_clean}_epoch_{epoch}.pth"
            
            try:
                metrics = self.evaluate_epoch(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    hot_map_method=hot_map_method
                )
                
                miou = print_and_return_best_metric(metrics, self.num_classes, return_metric='mean_iou')
                
                if miou > best_miou:
                    best_miou = miou
                    best_epoch = epoch
                    best_checkpoint_path = checkpoint_path
                
                print(f"Epoch {epoch}: mIoU = {miou.item():.4f}")
                print(f"Best mIoU: {best_miou.item():.4f} at epoch {best_epoch}")
                
            except FileNotFoundError:
                # Backward compatible: try legacy path without dataset_name
                legacy_path = f"{checkpoint_dir}/{description}/{model_name_clean}_epoch_{epoch}.pth"
                try:
                    metrics = self.evaluate_epoch(
                        epoch=epoch,
                        checkpoint_path=legacy_path,
                        hot_map_method=hot_map_method
                    )
                    miou = print_and_return_best_metric(metrics, self.num_classes, return_metric='mean_iou')
                    if miou > best_miou:
                        best_miou = miou
                        best_epoch = epoch
                        best_checkpoint_path = legacy_path
                    print(f"Epoch {epoch}: mIoU = {miou.item():.4f}")
                    print(f"Best mIoU: {best_miou.item():.4f} at epoch {best_epoch}")
                except FileNotFoundError:
                    print(f"Checkpoint not found: {checkpoint_path} (also missing legacy: {legacy_path})")
                    continue
        
        if not best_checkpoint_path:
            raise FileNotFoundError(f"No checkpoints found for {dataset_name} in {checkpoint_dir}")

        # Save best model
        if best_checkpoint_path:
            import os
            best_model_path = os.path.join(
                checkpoint_dir, dataset_name, description,
                f'best_{hot_map_method}{model_name_clean}.pth'
            )
            checkpoint = torch.load(best_checkpoint_path, map_location=self.device)
            # Extract model_state_dict if checkpoint is a dict with 'model_state_dict' key
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            self.model.load_state_dict(state_dict)
            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            torch.save(self.model.state_dict(), best_model_path)
            print(f"Best model saved to: {best_model_path}")
        
        return best_miou, best_epoch, best_checkpoint_path

