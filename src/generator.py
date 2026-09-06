"""
Generator Module

This module contains the Generator class for generating pseudo-labels.

模块功能：
- CLIPGenerator: CLIP模型生成器类，用于生成伪标签
  - generate: 为测试集图像生成分割掩码（伪标签）

使用示例：
    from src.generator import CLIPGenerator
    import clip
    
    # 加载模型和数据
    model, _ = clip.load("ViT-B/32", device="cuda:0")
    test_dataloader = DataLoader(test_dataset, batch_size=1)
    
    # 创建生成器
    generator = CLIPGenerator(
        model=model,
        dataloader=test_dataloader,
        device=torch.device("cuda:0"),
        num_classes=4
    )
    
    # 生成伪标签
    generator.generate(
        checkpoint_path="./ckpt/caption/best_Grad-EclipViT-B32.pth",
        hot_map_method='Grad-Eclip',
        output_path="./pseudo_labels"
    )
"""

import torch
import torch.nn.functional as F
import clip
from torch.utils.data import DataLoader
from tqdm import tqdm
from itertools import chain
import torchvision.transforms as T
import os

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.clip_encoder import clip_encode_dense
from src.heatmap import grad_eclip, grad_cam
from src.metrics import compute_metrics, print_and_return_best_metric
from src.visualization import generate_segmentation_result
from src.utils import format_model_name


class CLIPGenerator:
    """
    CLIP模型生成器类，用于生成伪标签。
    
    该类用于使用训练好的CLIP模型为测试集图像生成分割掩码（伪标签），
    主要功能包括：
    1. 加载训练好的模型
    2. 为测试图像生成分割掩码
    3. 保存分割结果图像
    4. 支持多种数据增强方式
    """
    
    def __init__(self,
                 model: torch.nn.Module,
                 dataloader: DataLoader,
                 device: torch.device,
                 num_classes: int = 4,
                 cell_types: list = None,
                 dataset_name: str = "BCSS-T3G"):
        """
        初始化生成器。
        
        输入参数：
            model (torch.nn.Module): 用于生成的CLIP模型
                示例: clip.load("ViT-B/32", device="cuda:0")[0]
                说明: 模型会被设置为eval模式
        
            dataloader (DataLoader): 测试数据的DataLoader
                示例: DataLoader(test_dataset, batch_size=1, shuffle=False)
                说明: 通常batch_size设为1
        
            device (torch.device): 运行生成的设备
                示例: torch.device("cuda:0")
        
            num_classes (int): 分割类别数
                示例: 4  # 4类：tumor, stroma, lymphocytes, necrosis
                示例: 3  # 3类：tumor, stroma, normal
                默认值: 4
        
            cell_types (list, optional): 细胞类型名称列表
                示例: ["tumor", "stroma", "lymphocytes", "necrosis"]
                示例: ["tumor", "stroma", "normal"]
                默认值: None (根据dataset_name自动设置)
        
            dataset_name (str): 数据集名称
                示例: "BCSS-T3G"  # 4类：tumor, stroma, lymphocytes, necrosis
                示例: "WSSS4LUAD-T3G"  # 3类：tumor, stroma, normal
                默认值: "BCSS-T3G"
        
        使用示例：
            >>> generator = CLIPGenerator(
            ...     model=model,
            ...     dataloader=test_dataloader,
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
    
    def generate(self,
                checkpoint_path: str,
                hot_map_method: str = 'Grad-Eclip',
                output_path: str = None,
                aug: tuple = ("dir", 0, 0, 0)) -> dict:
        """
        为数据加载器中的所有图像生成伪标签。
        
        该函数会：
        1. 加载模型检查点
        2. 对每个测试图像生成分割掩码
        3. 将分割结果保存为彩色图像
        4. 如果提供了ground truth，计算评估指标
        
        输入参数：
            checkpoint_path (str): 模型检查点文件路径
                示例: "./ckpt/caption/best_Grad-EclipViT-B32.pth"
                说明: 应该是直接的state_dict文件（不是包含optimizer的完整checkpoint）
            
            hot_map_method (str): 热力图生成方法
                可选值: 'Grad-Eclip' 或 'Grad_CAM'
                示例: 'Grad-Eclip'
                默认值: 'Grad-Eclip'
            
            output_path (str, optional): 分割结果保存路径
                示例: "./pseudo_labels"  # 保存到pseudo_labels目录
                说明: 如果为None，则不保存结果
                默认值: None
            
            aug (tuple): 数据增强参数元组 (file_dir, hflip, vflip, angle)
                示例: ("dir", 0, 0, 0)  # 无增强，保存到output_path/dir/
                示例: ("hflip", 1, 0, 0)  # 水平翻转，保存到output_path/hflip/
                说明: file_dir用于创建子目录，hflip/vflip/angle用于反向变换
                默认值: ("dir", 0, 0, 0)
        
        输出结果：
            metrics (dict or None): 如果数据中包含ground truth，返回评估指标字典
                结构同evaluate_epoch的返回值
                如果无ground truth，返回None
        
        使用示例：
            >>> # 生成伪标签并保存
            >>> generator.generate(
            ...     checkpoint_path="./ckpt/caption/best_Grad-EclipViT-B32.pth",
            ...     hot_map_method='Grad-Eclip',
            ...     output_path="./pseudo_labels"
            ... )
            >>> 
            >>> # 结果会保存到: ./pseudo_labels/dir/*.png
            >>> # 每个图像对应一个分割掩码图像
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
        
        for batch in tqdm(self.dataloader, desc="Generating pseudo-labels"):
            images = batch['image'].to(self.device)
            gt = batch.get('gt', None)
            captions = batch['caption']
            cell_types = batch['cell_type']
            img_names = batch['img_name']
            
            if gt is not None:
                gts.append(gt)
            
            filenames.append(img_names)
            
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
                        cams.insert(n, torch.zeros(224, 224))
                
                cams = torch.stack(cams)
                results.append(torch.argmax(cams, dim=0).cpu())
                
                start = end
        
        # Concatenate results
        results = torch.stack(results)
        filenames_flat = list(chain.from_iterable(filenames))
        
        # Save segmentation results
        if output_path:
            file_dir, h, v, a = aug
            full_output_path = os.path.join(output_path, file_dir)
            
            if file_dir != 'dir' and not os.path.exists(full_output_path):
                os.makedirs(full_output_path)
            
            for i in tqdm(range(len(filenames_flat)), desc="Saving segmentation results"):
                generate_segmentation_result(
                    results[i].cpu().numpy().astype('uint8'),
                    full_output_path,
                    filenames_flat[i],
                    (h, v, a)
                )
        
        # Compute metrics if ground truth is available
        if gts:
            gts = torch.cat(gts)
            metrics = compute_metrics(gts.squeeze(1), results, self.num_classes)
            return metrics
        else:
            return None

