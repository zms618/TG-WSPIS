"""
Generation Main Script

This is the main entry point for generating pseudo-labels using trained CLIP models.

Usage:
    python gen_main.py
"""

import torch
import clip
from torch.utils.data import DataLoader
from itertools import chain
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import parse_run_config, TrainingConfig
from src.generator import CLIPGenerator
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
    Main generation function.
    
    This function:
    1. Loads configuration
    2. Initializes model and dataset
    3. Generates pseudo-labels for all test images
    4. Saves segmentation results
    """
    # Configuration
    train_config, args = parse_run_config(include_output=True)
    descriptions = ['caption']
    model_names = ["ViT-B/32"]
    hot_maps = ['Grad-Eclip']
    device_str = train_config.device
    dataset_name = train_config.dataset_name  # 数据集名称: "BCSS-T3G" 或 "WSSS4LUAD-T3G"
    # 根据数据集设置类别数
    if dataset_name == 'BCSS-T3G':
        num_classes = 4
    elif dataset_name == 'WSSS4LUAD-T3G':
        num_classes = 3
    else:
        raise ValueError(f"不支持的数据集名称: {dataset_name}")
    checkpoint_dir = train_config.checkpoint_dir
    output_base_path = os.path.join(args.output_dir, dataset_name)
    
    device = get_device(device_str)
    print(f"Using device: {device}")
    
    # Generate augmentation combinations
    fname = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P']
    
    model_best = []
    
    for model_name in model_names:
        model_name_clean = format_model_name(model_name)
        description_best = []
        
        for description in descriptions:
            hot_maps_best = []
            
            for hot_map in hot_maps:
                print('=' * 60)
                print(f"Heatmap method: {hot_map}")
                print(f"Model: {model_name}")
                print(f"Description: {description}")
                print('=' * 60)
                
                # Generate augmentation combinations
                augs = [
                    (os.path.join(model_name_clean, description, hot_map, fname[h * 8 + v * 4 + angle]),
                     h, v, angle * 90)
                    for h in range(2) for v in range(2) for angle in range(4)
                ]
                
                augs_best = []
                
                # Load CLIP model
                model, preprocess = clip.load(model_name, device=device)
                
                # Load best checkpoint
                checkpoint_path = os.path.join(
                    checkpoint_dir, dataset_name, description,
                    f'best_{hot_map}{model_name_clean}.pth'
                )
                
                if not os.path.exists(checkpoint_path):
                    raise FileNotFoundError(checkpoint_path)
                
                for aug in augs:
                    print(f"Processing augmentation: {aug[0]}")
                    
                    # Create dataset with augmentation
                    dataset = T3G_Dataset('test', description, (aug[1], aug[2], aug[3]), dataset_name=dataset_name)
                    dataloader = DataLoader(
                        dataset,
                        batch_size=1,
                        shuffle=True,
                        num_workers=0,
                        collate_fn=collate_fn
                    )
                    
                    # Create generator
                    generator = CLIPGenerator(
                        model=model,
                        dataloader=dataloader,
                        device=device,
                        num_classes=num_classes,
                        dataset_name=dataset_name
                    )
                    
                    # Generate pseudo-labels
                    metrics = generator.generate(
                        checkpoint_path=checkpoint_path,
                        hot_map_method=hot_map,
                        output_path=output_base_path,
                        aug=aug
                    )
                    
                    # Compute mIoU if metrics available
                    if metrics:
                        from src.metrics import print_and_return_best_metric
                        miou = print_and_return_best_metric(
                            metrics, num_classes, return_metric='mean_iou'
                        )
                        augs_best.append(float(miou.item()))
                    else:
                        augs_best.append(0.0)
                
                print(f"Augmentation results: {augs_best}")
                hot_maps_best.append(augs_best)
            
            description_best.append(hot_maps_best)
            print(f'Description best: {description_best}')
        
        model_best.append(description_best)
        print(f'Model best: {model_best}')


if __name__ == "__main__":
    main()

