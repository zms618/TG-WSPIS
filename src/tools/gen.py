# src/tools/gen_pseudo_labels.py
"""
Generate pseudo-labels (predicted segmentation masks) for a given epoch.

用法示例：
    cd TG-WSPIS
    # 例如用 WSSS4LUAD-T3G 的 epoch=12 给 val/test 生成伪标签
    python -m src.tools.gen_pseudo_labels --split val  --epoch 12 --out_dir ./pseudo_val_e12
    python -m src.tools.gen_pseudo_labels --split test --epoch 12 --out_dir ./pseudo_test_e12
"""

import os
import sys
import argparse
from itertools import chain

import torch
import clip
from torch.utils.data import DataLoader

# 把项目根目录加入 sys.path：.../TG-WSPIS
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.config import TrainingConfig
from src.datasets import T3G_Dataset
from src.evaluator import CLIPEvaluator
from src.utils import get_device, format_model_name


def collate_fn(batch):
    images, gts, captions, cell_types, img_names = zip(*batch)
    return {
        "image": torch.stack(images),
        "gt": torch.stack(gts),
        "caption": list(chain.from_iterable(captions)),
        "cell_type": list(cell_types),
        "img_name": list(img_names),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train"],
        help="which split to generate pseudo labels for",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        required=True,
        help="which epoch checkpoint to use (0-based)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="directory to save pseudo label masks",
    )
    parser.add_argument(
        "--hot_map",
        type=str,
        default="Grad-Eclip",
        choices=["Grad-Eclip", "Grad_CAM"],
        help="heatmap method (same as val.py)",
    )
    args = parser.parse_args()

    # 和 val.py 一样的配置入口
    train_config = TrainingConfig()
    descriptions = ["caption"]
    model_names = ["ViT-B/32"]
    device_str = "cuda:0"
    checkpoint_dir = "./ckpt"  # 和 val.py 一致

    # 类别数逻辑与 val.py 保持一致
    if train_config.dataset_name == "BCSS-T3G":
        num_classes = 4
    elif train_config.dataset_name == "WSSS4LUAD-T3G":
        num_classes = 3
    else:
        raise ValueError(
            f"Unsupported dataset name: {train_config.dataset_name}. "
            f"Please use 'BCSS-T3G' or 'WSSS4LUAD-T3G'"
        )

    device = get_device(device_str)
    print(f"Using device: {device}")
    print(f"Dataset: {train_config.dataset_name}, split: {args.split}")

    os.makedirs(args.out_dir, exist_ok=True)

    for model_name in model_names:
        for description in descriptions:
            print("=" * 60)
            print(f"Model: {model_name}")
            print(f"Description: {description}")
            print(f"Heatmap method: {args.hot_map}")
            print("=" * 60)

            # load CLIP model
            model, _ = clip.load(model_name, device=device)
            model_name_clean = format_model_name(model_name)

            # dataset + dataloader
            dataset = T3G_Dataset(
                args.split,
                description,
                (0, 0, 0),
                dataset_name=train_config.dataset_name,
            )
            dataloader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )

            evaluator = CLIPEvaluator(
                model=model,
                dataloader=dataloader,
                device=device,
                num_classes=num_classes,
                dataset_name=train_config.dataset_name,
            )

            # 构造 checkpoint 路径，与 val.py / save_checkpoint 一致
            ckpt_path = os.path.join(
                checkpoint_dir,
                train_config.dataset_name,
                description,
                f"{model_name_clean}_epoch_{args.epoch}.pth",
            )
            print(f"Using checkpoint: {ckpt_path}")

            # 真正生成伪标签：generate_seg_result=True，output_path=out_dir
            _ = evaluator.evaluate_epoch(
                epoch=args.epoch,
                checkpoint_path=ckpt_path,
                hot_map_method=args.hot_map,
                generate_seg_result=True,
                output_path=args.out_dir,
                aug=("dir", 0, 0, 0),
            )
            print(f"Pseudo labels saved under: {args.out_dir}")


if __name__ == "__main__":
    main()