"""
Per-image evaluation utilities for CLIP segmentation.

不改动主项目的 `src/evaluator.py`，在 tools 目录下提供一个
专门用来导出「每张图像 TP/FP/FN」统计的评估器。
"""

from typing import List, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
import clip
import torchvision.transforms as T
from tqdm import tqdm

from src.evaluator import CLIPEvaluator
from src.clip_encoder import clip_encode_dense
from src.heatmap import grad_eclip, grad_cam


class PerImageEvaluator(CLIPEvaluator):
    """
    扩展版评估器：在不改变主项目评估脚本的前提下，
    提供一个专门返回「每张图像 TP/FP/FN」统计的方法。

    使用示例：

        evaluator = PerImageEvaluator(model, dataloader, device, num_classes=4, dataset_name="BCSS-T3G")
        per_img_stats = evaluator.evaluate_epoch_per_image(
            epoch=12,
            checkpoint_path="./ckpt/BCSS-T3G/caption/ViT-B32_epoch_12.pth",
            hot_map_method="Grad-Eclip",
            aug=("dir", 0, 0, 0),
        )

        # per_img_stats 形如：
        # [
        #   {
        #       "img_name": "xxx.png",
        #       "confusion": np.ndarray(shape=(num_classes, 3), dtype=int)  # [TP, FP, FN]
        #   },
        #   ...
        # ]
    """

    def evaluate_epoch_per_image(
        self,
        epoch: int,
        checkpoint_path: str,
        hot_map_method: str = "Grad-Eclip",
        aug: tuple = ("dir", 0, 0, 0),
    ) -> List[Dict[str, Any]]:
        """
        对单个 epoch 做评估，并返回每张图像对应的 TP/FP/FN 统计。

        注意：这里完全在 tools 里实现 per-image 逻辑，不依赖
        `CLIPEvaluator.evaluate_epoch` 额外的参数，避免改动主工程代码。
        """
        # 1. 加载 checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()

        per_image_stats: List[Dict[str, Any]] = []

        # 2. 遍历 dataloader，逐张图做预测并记录混淆矩阵
        for batch in tqdm(self.dataloader, desc=f"Evaluating epoch {epoch} (per-image)"):
            images = batch["image"].to(self.device)
            gt = batch["gt"]          # (B,1,H,W)
            captions = batch["caption"]
            cell_types = batch["cell_type"]
            img_names = batch["img_name"]

            # Encode images
            image_features = self.model.encode_image(images).float()
            image_features = F.normalize(image_features, p=2, dim=1).to(torch.float32)

            # Encode texts
            with torch.no_grad():
                text_tokens = clip.tokenize(captions).to(self.device)
                text_embedding = self.model.encode_text(text_tokens)
                text_features = F.normalize(text_embedding, p=2, dim=1).to(torch.float32)

            start = 0
            end = 0

            for num in range(len(cell_types)):
                end = start + len(cell_types[num])

                image_feature = image_features[num].unsqueeze(0)
                sim_class = ((image_feature @ text_features[start:end].T).tolist())[0]

                outputs, last_feat, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
                    images[num].unsqueeze(0), self.model, n=1, clip_inres=self.clip_inres
                )
                img_embedding = F.normalize(outputs[:, 0], dim=-1).to(torch.float32)
                cosine = (img_embedding @ text_features[start:end].T)[0]

                cams = {}
                for i, c in enumerate(cosine):
                    if hot_map_method == "Grad-Eclip":
                        ex = grad_eclip(c, qs, ks, vs, atten_outs, map_size)
                    elif hot_map_method == "Grad_CAM":
                        ex = grad_cam(c, last_feat, map_size)
                    else:
                        raise ValueError(f"Unknown heatmap method: {hot_map_method}")

                    ex = ex * sim_class[i]
                    resize = T.Resize((224, 224))
                    ex = resize(ex.unsqueeze(0))[0]
                    cams[cell_types[num][i]] = ex.detach().cpu()

                empty_cam = torch.zeros(224, 224)
                cams = torch.stack([cams.get(tissue, empty_cam) for tissue in self.cell_types])
                pred = torch.argmax(cams, dim=0).cpu()  # (H,W)

                gt_i = gt[num]
                if gt_i.dim() == 3:
                    gt_i = gt_i.squeeze(0)

                # 与主评估器一致：GT 为背景(3)的像素在 pred 中也标为 3，避免被算成前景类的 FP
                if self.num_classes == 3:
                    pred = pred.clone()
                    pred[gt_i == 3] = 3

                conf = []
                for c in range(self.num_classes):
                    gt_c = gt_i == c
                    pred_c = pred == c
                    tp = (gt_c & pred_c).sum().item()
                    fp = (~gt_c & pred_c).sum().item()
                    fn = (gt_c & ~pred_c).sum().item()
                    conf.append([tp, fp, fn])

                conf_arr = np.array(conf, dtype=np.int64)

                per_image_stats.append(
                    {
                        "img_name": img_names[num],
                        "confusion": conf_arr,
                    }
                )

                start = end

        return per_image_stats
