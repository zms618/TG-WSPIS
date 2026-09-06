# import os
# import glob
# from collections import Counter
# import re
#
#
# def count_image_labels_by_slicing(directory_path):
#     """
#     使用切片方法统计图像级标签的数量
#     假设文件名格式: ..._[图像级标签].png
#     """
#     # 获取所有PNG文件
#     png_files = glob.glob(os.path.join(directory_path, "*.png"))
#
#     label_counter = Counter()
#     total_files = len(png_files)
#
#     print(f"开始分析目录: {directory_path}")
#     print(f"找到 {total_files} 个PNG文件")
#     print("=" * 50)
#
#     for filepath in png_files:
#         filename = os.path.basename(filepath)
#
#         # 方法1: 使用切片提取标签（推荐）
#         # 假设标签是文件名中最后一个下划线后的4位二进制数
#         # 正确方式：直接从 [] 中提取标签
#         if "[" in filename and "]" in filename:
#             start = filename.index("[") + 1
#             end = filename.index("]")
#             label = filename[start:end]
#
#             if len(label) == 4 and all(c in '01' for c in label):
#                 label_counter[label] += 1
#             else:
#                 print(f"警告: 文件 {filename} 的标签格式不正确: {label}")
#         else:
#             print(f"警告: 文件 {filename} 中未找到标签")
#
#     return label_counter, total_files
#
#
# def count_image_labels_by_regex(directory_path):
#     """
#     使用正则表达式方法统计图像级标签的数量（备选方法）
#     """
#     # 获取所有PNG文件
#     png_files = glob.glob(os.path.join(directory_path, "*.png"))
#
#     label_counter = Counter()
#     total_files = len(png_files)
#
#     # 正则表达式匹配 [...] 中的4位二进制数
#     pattern = r'\[([01]{4})\]'
#
#     for filepath in png_files:
#         filename = os.path.basename(filepath)
#
#         # 使用正则表达式匹配
#         match = re.search(pattern, filename)
#         if match:
#             label = match.group(1)
#             label_counter[label] += 1
#         else:
#             print(f"警告: 文件 {filename} 中没有找到有效的标签")
#
#     return label_counter, total_files
#
#
# def detailed_analysis(directory_path):
#     """
#     详细分析文件名结构，帮助诊断问题
#     """
#     png_files = glob.glob(os.path.join(directory_path, "*.png"))
#
#     print("文件名结构分析（前10个文件）:")
#     print("=" * 60)
#
#     for i, filepath in enumerate(png_files[:10]):
#         filename = os.path.basename(filepath)
#         print(f"{i + 1}. {filename}")
#
#         # 分析文件名各部分
#         if "_" in filename:
#             parts = filename.split("_")
#             print(f"   文件名被分割为 {len(parts)} 部分:")
#             for j, part in enumerate(parts):
#                 print(f"     部分 {j}: '{part}'")
#
#         # 尝试提取标签
#         if "[" in filename and "]" in filename:
#             start = filename.index("[") + 1
#             end = filename.index("]")
#             if end - start == 4:
#                 label = filename[start:end]
#                 print(f"   提取到标签: [{label}]")
#             else:
#                 print(f"   标签长度不正确: {filename[start:end]}")
#         else:
#             print(f"   文件名中没有方括号")
#         print()
#
#     return png_files
#
#
# # 主程序
# if __name__ == "__main__":
#     # 请修改为您的实际目录路径
#     # patch_directory = r"D:\Desktop\TG\WSSS4LUAD-T3G\train\img"  # 或者 masks 目录
#     patch_directory = r"D:\Desktop\TG3\BCSS-T3G\train\img"  # 或者 masks 目录
#
#
#     # 检查目录是否存在
#     if not os.path.exists(patch_directory):
#         print(f"错误: 目录不存在: {patch_directory}")
#         # 尝试查找可能的目录
#         parent_dir = os.path.dirname(patch_directory)
#         if os.path.exists(parent_dir):
#             print(f"在父目录中找到以下子目录:")
#             for item in os.listdir(parent_dir):
#                 item_path = os.path.join(parent_dir, item)
#                 if os.path.isdir(item_path):
#                     print(f"  - {item}")
#         exit(1)
#
#     # 先进行详细分析
#     all_files = detailed_analysis(patch_directory)
#
#     print("\n" + "=" * 60)
#     print("开始标签统计...")
#
#     # 使用方法1: 切片方法统计
#     labels_count, total_files = count_image_labels_by_slicing(patch_directory)
#
#     print("\n图像级标签统计结果（切片方法）:")
#     print("-" * 40)
#     for label, count in sorted(labels_count.items()):
#         percentage = (count / total_files) * 100
#         print(f"标签 [{label}]: {count} 个文件 ({percentage:.1f}%)")
#
#     print("-" * 40)
#     print(f"总标签类型数: {len(labels_count)}")
#     print(f"总文件数: {total_files}")
#
#     # 验证统计是否完整
#     if sum(labels_count.values()) == total_files:
#         print("✓ 所有文件都已正确统计")
#     else:
#         missing = total_files - sum(labels_count.values())
#         print(f"⚠ 有 {missing} 个文件未能统计到标签")
#
#         # 显示一些未能统计的文件名
#         print("\n未能统计标签的文件示例:")
#         count = 0
#         for filepath in all_files:
#             if count >= 5:  # 只显示前5个
#                 break
#             filename = os.path.basename(filepath)
#             if "[" not in filename or "]" not in filename:
#                 print(f"  - {filename}")
#                 count += 1
#
#     # 备选方法: 使用正则表达式统计
#     print("\n" + "=" * 60)
#     print("使用正则表达式方法验证...")
#
#     labels_count_regex, _ = count_image_labels_by_regex(patch_directory)
#
#     print("\n图像级标签统计结果（正则表达式方法）:")
#     print("-" * 40)
#     for label, count in sorted(labels_count_regex.items()):
#         print(f"标签 [{label}]: {count} 个文件")
#
#     print("-" * 40)
#     print(f"总标签类型数: {len(labels_count_regex)}")
#     print(f"总文件数: {sum(labels_count_regex.values())}")
#
#     # 比较两种方法的结果
#     if labels_count == labels_count_regex:
#         print("✓ 两种统计方法结果一致")
#     else:
#         print("⚠ 两种统计方法结果不一致")
#         # 找出差异
#         only_in_slice = set(labels_count.keys()) - set(labels_count_regex.keys())
#         only_in_regex = set(labels_count_regex.keys()) - set(labels_count.keys())
#
#         if only_in_slice:
#             print(f"切片方法独有的标签: {only_in_slice}")
#         if only_in_regex:
#             print(f"正则方法独有的标签: {only_in_regex}")


import os
import glob
from collections import Counter


def count_labels_fast(directory_path):
    # 1. 获取所有 png 文件
    # 使用 glob 获取路径，比 os.listdir 更方便过滤后缀
    png_files = glob.glob(os.path.join(directory_path, "*.png"))

    label_counter = Counter()
    total_files = len(png_files)

    print(f"正在分析目录: {directory_path}")
    print(f"共发现 {total_files} 个 PNG 文件")
    print("=" * 50)

    # 2. 遍历并切片
    for filepath in png_files:
        filename = os.path.basename(filepath)

        # 你的逻辑：
        # 第一步：filename[:-4] 去掉 ".png" 后缀
        # 第二步：[-5:-1] 取出倒数第5位到倒数第1位（不含最后一位']'）
        # 例子：..._y1774[1010].png -> ..._y1774[1010] -> 1010

        try:
            # 这里加个简单的容错，防止万一有文件名太短报错
            if len(filename) > 8:
                label = filename[:-4][-5:-1]
                label_counter[label] += 1
            else:
                print(f"跳过异常文件 (名字太短): {filename}")
        except Exception as e:
            print(f"处理文件出错: {filename}, 错误: {e}")

    # 3. 输出统计结果
    print("\n图像级标签统计结果:")
    print("-" * 40)

    # 按标签名称排序输出 (0000, 0001, ...)
    for label, count in sorted(label_counter.items()):
        # 计算百分比
        percentage = (count / total_files) * 100 if total_files > 0 else 0
        print(f"标签 [{label}]: {count} 个文件 ({percentage:.1f}%)")

    print("-" * 40)
    print(f"总标签类型数: {len(label_counter)}")
    print(f"总文件数: {total_files}")

    # 简单的完整性校验
    if sum(label_counter.values()) == total_files:
        print("✓ 所有文件都已正确统计")
    else:
        print(f"⚠ 注意: 有 {total_files - sum(label_counter.values())} 个文件可能格式不符未能统计")


if __name__ == "__main__":
    # -------------------------------------------------------
    # 在这里填入你的图片文件夹路径
    # img_dir = r"data/T3G/BCSS-T3G/train/img"
    img_dir = r"data/T3G/WSSS4LUAD-T3G/test/img"
    

    # -------------------------------------------------------

    if os.path.exists(img_dir):
        count_labels_fast(img_dir)
    else:
        print("路径不存在，请检查")