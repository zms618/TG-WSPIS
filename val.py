"""Evaluate one released split with its published checkpoint."""

import argparse
import json
from itertools import chain
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets import T3G_Dataset
from src.per_image import PerImageEvaluator


RELEASE_EPOCHS = {
    "BCSS-T3G": {"val": 20, "test": 20},
    "WSSS4LUAD-T3G": {"val": 17, "test": 21},
}
PAPER_MIOU = {"BCSS-T3G": 0.7679, "WSSS4LUAD-T3G": 0.7535}
PAPER_CLASS_IOU = {
    "BCSS-T3G": [0.8433, 0.7744, 0.7068, 0.7471],
    "WSSS4LUAD-T3G": [0.7943, 0.7508, 0.7155],
}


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=RELEASE_EPOCHS, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/final_recheck"))
    parser.add_argument("--checkpoint", type=Path, help="Override the default release checkpoint path")
    args = parser.parse_args()

    data = T3G_Dataset(args.split, dataset_name=args.dataset)
    epoch = RELEASE_EPOCHS[args.dataset][args.split]
    default_checkpoint = Path("runs/ckpt") / args.dataset / "caption" / f"ViT-B32_epoch_{epoch}.pth"
    checkpoint = str(args.checkpoint or default_checkpoint)
    if len(data) != 2500:
        raise ValueError(f"Wrong dataset length for {args.dataset}/{args.split}")
    loader = DataLoader(data, batch_size=1, shuffle=False, collate_fn=collate_fn)
    device = torch.device("cuda:0")
    model, _ = clip.load("ViT-B/32", device=device)
    evaluator = PerImageEvaluator(model, loader, device, data.n_class, dataset_name=args.dataset)
    rows = evaluator.evaluate_epoch_per_image(epoch, checkpoint)
    names = [row["img_name"] for row in rows]
    if names != data.list:
        raise ValueError("Inference output did not cover the release manifest in order")
    confusion = np.stack([row["confusion"] for row in rows])
    tp, fp, fn = confusion.sum(axis=0).T
    class_iou = tp / np.maximum(tp + fp + fn, 1)
    target = np.asarray(PAPER_CLASS_IOU[args.dataset])
    paper_miou = PAPER_MIOU[args.dataset]
    result = {
        "dataset": args.dataset,
        "split": args.split,
        "image_count": len(names),
        "peak_epoch": epoch,
        "checkpoint": checkpoint,
        "class_order": data.classes,
        "class_iou": class_iou.tolist(),
        "paper_class_iou": target.tolist(),
        "class_iou_delta_pp": ((class_iou - target) * 100).tolist(),
        "miou": float(class_iou.mean()),
        "paper_miou": paper_miou,
        "miou_delta_pp": float((class_iou.mean() - paper_miou) * 100),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.dataset}_{args.split}_epoch{epoch}"
    output.with_suffix(".json.tmp").write_text(json.dumps(result, indent=2) + "\n")
    output.with_suffix(".json.tmp").replace(output.with_suffix(".json"))
    print(f"{args.dataset} {args.split}: mIoU {result['miou']:.2%}", flush=True)


if __name__ == "__main__":
    main()
