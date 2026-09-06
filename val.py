"""
Validation Main Script

This is the main entry point for validating CLIP models.
The script evaluates trained models and finds the best checkpoint.

Usage:
    python val.py
"""

import torch
import clip
from torch.utils.data import DataLoader
from itertools import chain
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import TrainingConfig
from src.evaluator import CLIPEvaluator
from src.utils import get_device, format_model_name
from src.datasets import T3G_Dataset


def collate_fn(batch):
    """Collate function for DataLoader."""
    images, gts, captions, cell_types, img_names = zip(*batch)
    return {
        "image": torch.stack(images),
        "gt": torch.stack(gts),
        "caption": list(chain.from_iterable(captions)),
        "cell_type": list(cell_types),
        "img_name": list(img_names)
    }


def main():
    """
    Main validation function.
    
    This function:
    1. Loads configuration
    2. Initializes model and dataset
    3. Evaluates all checkpoints
    4. Finds and saves the best model
    """
    # Configuration
    train_config = TrainingConfig()  # 使用配置类获取dataset_name
    descriptions = ['caption']
    model_names = ["ViT-B/32"]
    hot_maps = ['Grad-Eclip']
    device_str = "cuda:0"
    num_epochs = 23
    # 根据数据集设置类别数
    if train_config.dataset_name == 'BCSS-T3G':
        num_classes = 4
    elif train_config.dataset_name == 'WSSS4LUAD-T3G':
        num_classes = 3
    else:
        raise ValueError(f"Unsupported dataset name: {train_config.dataset_name}. Please use 'BCSS-T3G' or 'WSSS4LUAD-T3G'")
    checkpoint_dir = "./ckpt"
    
    device = get_device(device_str)
    print(f"Using device: {device}")
    
    model_best = []
    
    for model_name in model_names:
        description_best = []
        
        for description in descriptions:
            hot_maps_best = []
            
            for hot_map in hot_maps:
                print('=' * 60)
                print(f"Heatmap method: {hot_map}")
                print(f"Model: {model_name}")
                print(f"Description: {description}")
                print('=' * 60)
                
                # Load CLIP model
                model, preprocess = clip.load(model_name, device=device)
                model_name_clean = format_model_name(model_name)
                
                # Create dataset and data loader
                dataset = T3G_Dataset('test', description, (0, 0, 0), dataset_name=train_config.dataset_name)
                dataloader = DataLoader(
                    dataset,
                    batch_size=1,
                    shuffle=True,
                    num_workers=0,
                    collate_fn=collate_fn
                )
                
                # Create evaluator
                evaluator = CLIPEvaluator(
                    model=model,
                    dataloader=dataloader,
                    device=device,
                    num_classes=num_classes,
                    dataset_name=train_config.dataset_name
                )
                
                # Find best checkpoint
                best_miou, best_epoch, best_checkpoint = evaluator.find_best_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    description=description,
                    model_name=model_name,
                    dataset_name=train_config.dataset_name,
                    hot_map_method=hot_map,
                    num_epochs=num_epochs
                )
                
                print(f"\nBest mIoU: {best_miou.item():.4f} at epoch {best_epoch}")
                hot_maps_best.append(float(best_miou.item()))
            
            description_best.append(hot_maps_best)
            print(f'Description best: {description_best}')
        
        model_best.append(description_best)
        print(f'Model best: {model_best}')


if __name__ == "__main__":
    main()

