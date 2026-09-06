"""
简化版测试脚本 - 快速查看T3G_Dataset类的输出
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import random
from src.datasets import T3G_Dataset
import torch

# 测试BCSS-T3G数据集 - 训练模式
print("=" * 80)
print("【BCSS-T3G 训练模式 - caption】")
print("=" * 80)
dataset = T3G_Dataset(mode='train', description='caption', dataset_name='BCSS-T3G')#
print(f"数据集大小: {len(dataset)}, 类别数: {dataset.n_class}")
print(f"类别: {dataset.classes}")
# 生成随机索引
random_index = random.randint(0, len(dataset)-1)
sample = dataset[random_index]
image, captionA, captionB, captionC, img_q, img_hz, img_f, cell_q, cell_hz, cell_f = sample
print(f"\n样本0输出:")
print(f"  图像形状: {image.shape}")
print(f"  CaptionA: {captionA}")
print(f"  CaptionB: {captionB}")
print(f"  CaptionC: {captionC}")
print(f"  图像数量张量: {img_q}")
print(f"  细胞数量张量: {cell_q}")
print(f"  图像热点区域张量: {img_hz}")
print(f"  细胞热点区域张量: {cell_hz}")
print(f"  图像融合张量: {img_f}")
print(f"  细胞融合张量: {cell_f}")



# # 测试WSSS4LUAD-T3G数据集 - 验证模式
# print("\n" + "=" * 80)
# print("【WSSS4LUAD-T3G 验证模式 - captionC】")
# print("=" * 80)
# dataset2 = T3G_Dataset(mode='val', description='captionC', dataset_name='WSSS4LUAD-T3G')
# print(f"数据集大小: {len(dataset2)}, 类别数: {dataset2.n_class}")
# print(f"类别: {dataset2.classes}")

# sample2 = dataset2[0]
# image2, gt2, caption2, cell_type2, img_name2 = sample2
# print(f"\n样本0输出:")
# print(f"  图像名称: {img_name2}")
# print(f"  图像形状: {image2.shape}, GT形状: {gt2.shape}")
# print(f"  GT唯一值: {torch.unique(gt2).tolist()}")
# print(f"  细胞类型: {cell_type2}")
# for i, (ct, cap) in enumerate(zip(cell_type2, caption2)):
#     print(f"    [{i}] {ct}: {cap[:100]}")

# print("\n" + "=" * 80)
# print("✓ 所有测试通过！")
# print("=" * 80)

