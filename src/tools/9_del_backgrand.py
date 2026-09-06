import os
import cv2
import numpy as np
from pathlib import Path

# 定义路径
mask_dir = Path(r"data/T3G/WSSS4LUAD-T3G/train/mask")
img_dir = Path(r"data/T3G/WSSS4LUAD-T3G/train/img")

# 目标RGB颜色
target_color = np.array([153, 0, 255], dtype=np.uint8)  # RGB格式
threshold_percentage = 0.7  # 50%阈值

# 检查文件夹是否存在
if not mask_dir.exists():
    print(f"错误: mask文件夹不存在 - {mask_dir}")
    exit(1)

if not img_dir.exists():
    print(f"错误: img文件夹不存在 - {img_dir}")
    exit(1)

# 获取所有mask文件
mask_files = list(mask_dir.glob("*.png")) + list(mask_dir.glob("*.jpg")) + \
             list(mask_dir.glob("*.jpeg")) + list(mask_dir.glob("*.bmp")) + \
             list(mask_dir.glob("*.tif")) + list(mask_dir.glob("*.tiff"))

if not mask_files:
    print(f"错误: mask文件夹中没有找到图片文件")
    exit(1)

print(f"在mask文件夹中找到 {len(mask_files)} 个图片文件")
print("=" * 60)

# 统计符合条件的图片
qualified_files = []
for mask_file in mask_files:
    try:
        # 读取mask图片
        mask = cv2.imread(str(mask_file))
        if mask is None:
            print(f"警告: 无法读取图片 {mask_file.name}")
            continue

        # 转换颜色空间 BGR -> RGB
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

        # 找出目标颜色的像素
        target_pixels = np.all(mask_rgb == target_color, axis=2)

        # 计算目标颜色像素的占比
        total_pixels = mask_rgb.shape[0] * mask_rgb.shape[1]
        target_pixel_count = np.sum(target_pixels)
        percentage = target_pixel_count / total_pixels

        # 如果占比大于50%，记录此文件
        if percentage > threshold_percentage:
            qualified_files.append({
                'mask_path': mask_file,
                'img_name': mask_file.stem,  # 去掉扩展名的文件名
                'percentage': percentage * 100
            })

    except Exception as e:
        print(f"处理图片 {mask_file.name} 时出错: {e}")

# 报告结果
print(f"\n{'=' * 60}")
print(f"分析完成！")
print(f"总计检查了 {len(mask_files)} 张mask图片")
print(f"RGB值为(153, 0, 255)的像素占比大于50%的图片数量: {len(qualified_files)}")
print(f"{'=' * 60}")

if qualified_files:
    print("\n符合条件的图片详情:")
    print("-" * 60)
    for i, file_info in enumerate(qualified_files[:10], 1):  # 只显示前10个
        print(f"{i}. {file_info['mask_path'].name}: {file_info['percentage']:.2f}%")

    if len(qualified_files) > 10:
        print(f"... 以及另外 {len(qualified_files) - 10} 个文件")

    print(f"\n{'=' * 60}")

    # 询问用户是否删除
    response = input(f"\n是否要从以下两个文件夹中删除这 {len(qualified_files)} 个文件？\n"
                     f"1. {mask_dir}\n"
                     f"2. {img_dir}\n\n"
                     f"请输入 'yes' 或 'y' 确认删除，或输入其他任何内容取消: ").strip().lower()

    if response in ['yes', 'y']:
        deleted_count = 0
        not_found_count = 0
        error_count = 0

        print(f"\n开始删除操作...")
        print("-" * 60)

        for file_info in qualified_files:
            mask_path = file_info['mask_path']
            img_name = file_info['img_name']

            # 删除mask文件
            try:
                if mask_path.exists():
                    os.remove(mask_path)
                    print(f"✓ 已删除mask: {mask_path.name}")
                else:
                    print(f"✗ mask文件不存在: {mask_path.name}")
                    not_found_count += 1
            except Exception as e:
                print(f"✗ 删除mask文件失败 {mask_path.name}: {e}")
                error_count += 1

            # 查找并删除对应的img文件
            # 尝试不同的图片格式
            img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
            img_found = False

            for ext in img_extensions:
                img_path = img_dir / f"{img_name}{ext}"
                if img_path.exists():
                    try:
                        os.remove(img_path)
                        print(f"✓ 已删除img: {img_path.name}")
                        img_found = True
                        break
                    except Exception as e:
                        print(f"✗ 删除img文件失败 {img_path.name}: {e}")
                        error_count += 1

            if not img_found:
                # 尝试使用mask文件的扩展名
                mask_ext = mask_path.suffix
                img_path = img_dir / f"{img_name}{mask_ext}"
                if img_path.exists():
                    try:
                        os.remove(img_path)
                        print(f"✓ 已删除img: {img_path.name}")
                        img_found = True
                    except Exception as e:
                        print(f"✗ 删除img文件失败 {img_path.name}: {e}")
                        error_count += 1

            if img_found:
                deleted_count += 1
            else:
                print(f"⚠ 未找到img文件夹中对应的图片文件: {img_name}.*")
                not_found_count += 1

        print(f"\n{'=' * 60}")
        print(f"删除操作完成!")
        print(f"成功删除: {deleted_count} 个文件对 (mask+img)")
        print(f"未找到文件: {not_found_count} 个")
        print(f"删除失败: {error_count} 个")
        print(f"{'=' * 60}")
    else:
        print("\n操作已取消。没有删除任何文件。")
else:
    print("没有符合条件的图片，无需删除。")

print(f"\n程序执行完成。")