"""
测试T3G_Dataset类的输出
用于验证数据集类的逻辑是否正确
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.datasets import T3G_Dataset
import torch

def test_dataset(dataset_name='BCSS-T3G', mode='train', description='caption'):
    """测试数据集类"""
    print("=" * 80)
    print(f"测试数据集: {dataset_name}")
    print(f"模式: {mode}")
    print(f"描述类型: {description}")
    print("=" * 80)
    
    # 实例化数据集
    try:
        dataset = T3G_Dataset(mode=mode, description=description, dataset_name=dataset_name)
        print(f"\n✓ 数据集实例化成功")
        print(f"  数据集大小: {len(dataset)}")
        print(f"  类别数: {dataset.n_class}")
        print(f"  类别列表: {dataset.classes}")
        print(f"  类别到索引映射: {dataset.classes_to_idx}")
        print(f"  颜色映射: {dataset.COLOR_MAPPING}")
        print(f"  图像路径: {dataset.path}")
        print(f"  标注路径: {dataset.gt_path}")
        print(f"  JSON路径: {dataset.path_caption}")
        
        # 获取几个样本
        print("\n" + "=" * 80)
        print("样本输出:")
        print("=" * 80)
        
        for i in range(min(3, len(dataset))):
            print(f"\n--- 样本 {i+1} (索引 {i}) ---")
            sample = dataset[i]
            
            if mode == 'train':
                if description == 'caption':
                    image, captionA, captionB, captionC, img_quantity_tensor, img_hot_zones_tensor, img_fusion_tensor, cell_quantity_tensor, cell_hot_zones_tensor, cell_fusion_tensor = sample
                    print(f"  图像形状: {image.shape}")
                    print(f"  CaptionA: {captionA}")
                    print(f"  CaptionB: {captionB}")
                    print(f"  CaptionC: {captionC}")
                    print(f"  图像数量张量形状: {img_quantity_tensor.shape}")
                    print(f"  图像数量张量值: {img_quantity_tensor}")
                    print(f"  图像热区张量形状: {img_hot_zones_tensor.shape}")
                    print(f"  图像热区张量非零值数量: {(img_hot_zones_tensor > 0).sum().item()}")
                    print(f"  图像融合张量形状: {img_fusion_tensor.shape}")
                    print(f"  细胞数量张量形状: {cell_quantity_tensor.shape}")
                    print(f"  细胞数量张量值: {cell_quantity_tensor}")
                    print(f"  细胞热区张量形状: {cell_hot_zones_tensor.shape}")
                    print(f"  细胞融合张量形状: {cell_fusion_tensor.shape}")
                else:
                    image, caption, tensor1, tensor2 = sample
                    print(f"  图像形状: {image.shape}")
                    print(f"  Caption ({description}): {caption}")
                    print(f"  张量1形状: {tensor1.shape}")
                    print(f"  张量1值: {tensor1}")
                    print(f"  张量2形状: {tensor2.shape}")
                    print(f"  张量2值: {tensor2}")
            else:  # val or test
                image, gt, caption, cell_type, img_name = sample
                print(f"  图像名称: {img_name}")
                print(f"  图像形状: {image.shape}")
                print(f"  GT形状: {gt.shape}")
                print(f"  GT唯一值: {torch.unique(gt).tolist()}")
                print(f"  细胞类型: {cell_type}")
                print(f"  Caption数量: {len(caption)}")
                for j, (ct, cap) in enumerate(zip(cell_type, caption)):
                    print(f"    [{j}] {ct}: {cap[:100]}..." if len(cap) > 100 else f"    [{j}] {ct}: {cap}")
            
            print()
        
        print("=" * 80)
        print("测试完成!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 测试BCSS-T3G数据集
    print("\n【测试1】BCSS-T3G - 训练模式 - caption")
    test_dataset('BCSS-T3G', 'train', 'caption')
    
    print("\n\n【测试2】BCSS-T3G - 训练模式 - captionA")
    test_dataset('BCSS-T3G', 'train', 'captionA')
    
    print("\n\n【测试3】BCSS-T3G - 验证模式 - captionC")
    test_dataset('BCSS-T3G', 'val', 'captionC')
    
    print("\n\n【测试4】WSSS4LUAD-T3G - 训练模式 - caption")
    test_dataset('WSSS4LUAD-T3G', 'train', 'caption')
    
    print("\n\n【测试5】WSSS4LUAD-T3G - 验证模式 - captionC")
    test_dataset('WSSS4LUAD-T3G', 'val', 'captionC')

