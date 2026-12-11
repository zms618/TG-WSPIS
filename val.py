"""Evaluate saved TG-WSPIS checkpoints in epoch order."""

import argparse
import json
import re
from itertools import chain
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import TrainingConfig
from src.datasets import T3G_Dataset
from src.per_image import PerImageEvaluator


EPOCH_CHECKPOINT = re.compile(r"ViT-B32_epoch_(\d+)\.pth")
PAPER_MIOU = {"BCSS-T3G": 0.7679, "WSSS4LUAD-T3G": 0.7535}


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


def find_checkpoints(directory):
    checkpoints = []
    for path in directory.glob("ViT-B32_epoch_*.pth"):
        match = EPOCH_CHECKPOINT.fullmatch(path.name)
        if match and path.is_file():
            checkpoints.append((int(match[1]), path))
    if not checkpoints:
        raise FileNotFoundError(f"No epoch checkpoints found in {directory}")
    return sorted(checkpoints)


def evaluate_checkpoint(args, data, evaluator, epoch, checkpoint):
    rows = evaluator.evaluate_epoch_per_image(epoch, str(checkpoint))
    names = [row["img_name"] for row in rows]
    if names != data.list:
        raise ValueError("Inference output did not cover the release manifest in order")
    confusion = np.stack([row["confusion"] for row in rows])
    tp, fp, fn = confusion.sum(axis=0).T
    class_precision = tp / np.maximum(tp + fp, 1)
    class_recall = tp / np.maximum(tp + fn, 1)
    class_dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    class_iou = tp / np.maximum(tp + fp + fn, 1)
    mprecision = float(class_precision.mean())
    mrecall = float(class_recall.mean())
    mdice = float(class_dice.mean())
    miou = float(class_iou.mean())
    paper_miou = PAPER_MIOU[args.dataset]
    result = {
        "dataset": args.dataset,
        "split": args.split,
        "image_count": len(names),
        "epoch": epoch,
        "checkpoint": str(checkpoint),
        "miou": miou,
        "class_iou": dict(zip(data.classes, class_iou.tolist())),
        "mdice": mdice,
        "mprecision": mprecision,
        "mrecall": mrecall,
        "paper_miou": paper_miou,
        "miou_delta_pp": (miou - paper_miou) * 100,
    }
    output = args.output / f"{args.dataset}_{args.split}_{checkpoint.stem}"
    output.with_suffix(".json.tmp").write_text(json.dumps(result, indent=2) + "\n")
    output.with_suffix(".json.tmp").replace(output.with_suffix(".json"))
    lines = ["", f"{args.dataset} | {args.split} | {checkpoint.stem}", "Class-wise Metrics:"]
    for index, (precision, recall, dice, iou) in enumerate(
        zip(class_precision, class_recall, class_dice, class_iou)
    ):
        lines.append(
            f"Class {index}: Precision: {precision:.4f}, Recall: {recall:.4f}, "
            f"Dice: {dice:.4f}, IoU: {iou:.4f}"
        )
    lines.append(
        f"Mean Metrics:  Precision: {mprecision:.4f}, Recall: {mrecall:.4f}, "
        f"Dice: {mdice:.4f}, IoU: {miou:.4f}"
    )
    print("\n".join(lines), flush=True)
    return miou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PAPER_MIOU, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(TrainingConfig().checkpoint_dir))
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a single checkpoint")
    parser.add_argument("--output", type=Path, default=Path("runs/eval"))
    parser.add_argument("--device", default=TrainingConfig().device)
    args = parser.parse_args()

    if args.checkpoint:
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {args.checkpoint}")
        match = EPOCH_CHECKPOINT.fullmatch(args.checkpoint.name)
        checkpoints = [(int(match[1]) if match else None, args.checkpoint)]
    else:
        directory = args.checkpoint_dir / args.dataset / "caption"
        checkpoints = find_checkpoints(directory)

    data = T3G_Dataset(args.split, dataset_name=args.dataset)
    if not len(data):
        raise ValueError(f"Empty dataset: {args.dataset}/{args.split}")
    loader = DataLoader(data, batch_size=1, shuffle=False, collate_fn=collate_fn)
    device = torch.device(args.device)
    model, _ = clip.load("ViT-B/32", device=device)
    evaluator = PerImageEvaluator(model, loader, device, data.n_class, dataset_name=args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)

    scores = []
    for epoch, checkpoint in checkpoints:
        miou = evaluate_checkpoint(args, data, evaluator, epoch, checkpoint)
        scores.append((miou, checkpoint))
    if len(scores) > 1:
        best_miou, best_checkpoint = max(scores, key=lambda item: item[0])
        print(f"{args.dataset} {args.split}: best mIoU {best_miou:.2%} ({best_checkpoint.stem})", flush=True)


if __name__ == "__main__":
    main()
