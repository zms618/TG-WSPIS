# import os
# import random
# import shutil
# from pathlib import Path
# import re
#
#
# def find_files_by_keyword(directory, keyword, case_sensitive=False):
#     """
#     在目录中查找包含关键词的文件
#
#     参数:
#         directory: 搜索目录
#         keyword: 关键词
#         case_sensitive: 是否区分大小写
#
#     返回:
#         匹配的文件路径列表
#     """
#     matched_files = []
#
#     for filename in os.listdir(directory):
#         # 检查是否包含关键词
#         if case_sensitive:
#             match = keyword in filename
#         else:
#             match = keyword.lower() in filename.lower()
#
#         if match:
#             matched_files.append(os.path.join(directory, filename))
#
#     return matched_files
#
#
# def find_files_by_pattern(directory, pattern):
#     """
#     使用正则表达式模式查找文件
#
#     参数:
#         directory: 搜索目录
#         pattern: 正则表达式模式
#
#     返回:
#         匹配的文件路径列表
#     """
#     matched_files = []
#     regex = re.compile(pattern)
#
#     for filename in os.listdir(directory):
#         if regex.search(filename):
#             matched_files.append(os.path.join(directory, filename))
#
#     return matched_files
#
#
# def delete_files_randomly(images_dir, masks_dir, keyword, n,
#                           case_sensitive=False, backup_dir=None,
#                           use_regex=False, dry_run=False):
#     """
#     根据关键词随机删除图像和对应的mask文件
#
#     参数:
#         images_dir: 图像文件目录
#         masks_dir: mask文件目录
#         keyword: 关键词或正则表达式模式
#         n: 要删除的文件数量
#         case_sensitive: 是否区分大小写
#         backup_dir: 备份目录（如果提供，则移动而非删除）
#         use_regex: 是否使用正则表达式模式
#         dry_run: 试运行模式（只显示将要删除的文件，不实际删除）
#
#     返回:
#         删除/移动的文件列表
#     """
#     # 查找匹配的图像文件
#     if use_regex:
#         image_files = find_files_by_pattern(images_dir, keyword)
#     else:
#         image_files = find_files_by_keyword(images_dir, keyword, case_sensitive)
#
#     print(f"找到 {len(image_files)} 个匹配关键词 '{keyword}' 的图像文件")
#
#     # 如果匹配文件数量为0，直接返回
#     if not image_files:
#         print("没有找到匹配的文件")
#         return []
#
#     # 如果n大于匹配文件数，则删除所有匹配文件
#     if n > len(image_files):
#         n = len(image_files)
#         print(f"警告: 要删除的数量超过匹配文件数，将删除所有 {n} 个匹配文件")
#
#     # 随机选择n个文件
#     files_to_delete = random.sample(image_files, n)
#
#     # 创建备份目录（如果需要）
#     if backup_dir and not dry_run:
#         os.makedirs(os.path.join(backup_dir, "images"), exist_ok=True)
#         os.makedirs(os.path.join(backup_dir, "masks"), exist_ok=True)
#
#     deleted_files = []
#
#     print(f"{'试运行模式' if dry_run else '执行模式'}: 将{'移动' if backup_dir else '删除'} {n} 个文件")
#     print("-" * 60)
#
#     for image_path in files_to_delete:
#         filename = os.path.basename(image_path)
#
#         # 构建对应的mask文件路径
#         mask_path = os.path.join(masks_dir, filename)
#
#         # 检查mask文件是否存在
#         if not os.path.exists(mask_path):
#             print(f"警告: 找不到对应的mask文件: {mask_path}")
#             continue
#
#         if dry_run:
#             # 试运行模式，只显示不执行
#             action = "移动到备份" if backup_dir else "删除"
#             print(f"[试运行] 将{action}: {filename}")
#             deleted_files.append((image_path, mask_path))
#         else:
#             # 实际执行
#             if backup_dir:
#                 # 移动到备份目录
#                 shutil.move(image_path, os.path.join(backup_dir, "images", filename))
#                 shutil.move(mask_path, os.path.join(backup_dir, "masks", filename))
#                 action = "已移动到备份"
#             else:
#                 # 直接删除
#                 os.remove(image_path)
#                 os.remove(mask_path)
#                 action = "已删除"
#
#             print(f"{action}: {filename}")
#             deleted_files.append((image_path, mask_path))
#
#     return deleted_files
#
#
# def analyze_dataset(images_dir, masks_dir, keywords=None):
#     """
#     分析数据集，显示各类文件的统计信息
#     """
#     # 获取所有图像文件
#     image_files = [f for f in os.listdir(images_dir)
#                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
#
#     mask_files = [f for f in os.listdir(masks_dir)
#                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
#
#     print("数据集分析报告:")
#     print("=" * 50)
#     print(f"图像文件总数: {len(image_files)}")
#     print(f"Mask文件总数: {len(mask_files)}")
#
#     # 检查文件对应关系
#     image_set = set(image_files)
#     mask_set = set(mask_files)
#
#     # 找到没有对应mask的图像文件
#     images_without_masks = image_set - mask_set
#     if images_without_masks:
#         print(f"警告: 有 {len(images_without_masks)} 个图像文件没有对应的mask")
#         print("前5个无对应mask的文件:")
#         for f in list(images_without_masks)[:5]:
#             print(f"  - {f}")
#
#     # 找到没有对应图像的mask文件
#     masks_without_images = mask_set - image_set
#     if masks_without_images:
#         print(f"警告: 有 {len(masks_without_images)} 个mask文件没有对应的图像")
#         print("前5个无对应图像的文件:")
#         for f in list(masks_without_images)[:5]:
#             print(f"  - {f}")
#
#     # 如果有提供关键词，分析关键词分布
#     if keywords:
#         print("\n关键词分析:")
#         print("-" * 30)
#         for keyword in keywords:
#             if isinstance(keyword, tuple) and len(keyword) == 2:
#                 # 正则表达式模式
#                 pattern, desc = keyword
#                 matched_files = find_files_by_pattern(images_dir, pattern)
#                 print(f"模式 '{pattern}' ({desc}): {len(matched_files)} 个文件")
#             else:
#                 # 普通关键词
#                 matched_files = find_files_by_keyword(images_dir, keyword)
#                 print(f"关键词 '{keyword}': {len(matched_files)} 个文件")
#
#
# def interactive_deletion(images_dir, masks_dir, backup_dir=None):
#     """
#     交互式删除工具
#     """
#     print("交互式文件删除工具")
#     print("=" * 50)
#
#     while True:
#         print("\n选项:")
#         print("1. 根据关键词删除文件")
#         print("2. 根据正则表达式删除文件")
#         print("3. 分析数据集")
#         print("4. 退出")
#
#         choice = input("请选择操作 (1-4): ").strip()
#
#         if choice == "1":
#             # 关键词删除
#             keyword = input("请输入关键词: ").strip()
#             if not keyword:
#                 print("关键词不能为空")
#                 continue
#
#             # 先显示匹配结果
#             matched_files = find_files_by_keyword(images_dir, keyword)
#             print(f"找到 {len(matched_files)} 个匹配文件")
#             if matched_files:
#                 print("前10个匹配文件:")
#                 for f in matched_files[:10]:
#                     print(f"  - {os.path.basename(f)}")
#
#             if len(matched_files) > 10:
#                 print(f"  ... 还有 {len(matched_files) - 10} 个文件")
#
#             # 询问删除数量
#             try:
#                 n = int(input(f"要删除多少个文件? (总共 {len(matched_files)} 个): "))
#             except ValueError:
#                 print("请输入数字")
#                 continue
#
#             # 确认操作
#             confirm = input(f"确认删除 {n} 个文件? (y/N): ").strip().lower()
#             if confirm == 'y':
#                 # 先试运行
#                 print("\n试运行结果:")
#                 delete_files_randomly(images_dir, masks_dir, keyword, n,
#                                       backup_dir=backup_dir, dry_run=True)
#
#                 # 确认执行
#                 confirm_final = input("\n确认执行删除操作? (y/N): ").strip().lower()
#                 if confirm_final == 'y':
#                     delete_files_randomly(images_dir, masks_dir, keyword, n,
#                                           backup_dir=backup_dir, dry_run=False)
#                     print("删除操作完成")
#             else:
#                 print("取消操作")
#
#         elif choice == "2":
#             # 正则表达式删除
#             pattern = input("请输入正则表达式: ").strip()
#             if not pattern:
#                 print("正则表达式不能为空")
#                 continue
#
#             # 先显示匹配结果
#             try:
#                 matched_files = find_files_by_pattern(images_dir, pattern)
#                 print(f"找到 {len(matched_files)} 个匹配文件")
#                 if matched_files:
#                     print("前10个匹配文件:")
#                     for f in matched_files[:10]:
#                         print(f"  - {os.path.basename(f)}")
#
#                 if len(matched_files) > 10:
#                     print(f"  ... 还有 {len(matched_files) - 10} 个文件")
#
#                 # 询问删除数量
#                 try:
#                     n = int(input(f"要删除多少个文件? (总共 {len(matched_files)} 个): "))
#                 except ValueError:
#                     print("请输入数字")
#                     continue
#
#                 # 确认操作
#                 confirm = input(f"确认删除 {n} 个文件? (y/N): ").strip().lower()
#                 if confirm == 'y':
#                     # 先试运行
#                     print("\n试运行结果:")
#                     delete_files_randomly(images_dir, masks_dir, pattern, n,
#                                           use_regex=True, backup_dir=backup_dir, dry_run=True)
#
#                     # 确认执行
#                     confirm_final = input("\n确认执行删除操作? (y/N): ").strip().lower()
#                     if confirm_final == 'y':
#                         delete_files_randomly(images_dir, masks_dir, pattern, n,
#                                               use_regex=True, backup_dir=backup_dir, dry_run=False)
#                         print("删除操作完成")
#                 else:
#                     print("取消操作")
#
#             except re.error as e:
#                 print(f"正则表达式错误: {e}")
#
#         elif choice == "3":
#             # 分析数据集
#             analyze_dataset(images_dir, masks_dir)
#
#         elif choice == "4":
#             print("退出程序")
#             break
#         else:
#             print("无效选择，请重新输入")
#
#
# def main():
#     """
#     主函数：设置路径参数并执行删除操作
#     """
#     # 设置路径参数
#     # images_dir = r"D:\Desktop\TG\WSSS4LUAD-T3G\train\img"  # 图像目录
#     # masks_dir = r"D:\Desktop\TG\WSSS4LUAD-T3G\train\mask"  # mask目录
#     # backup_dir = r"D:\Desktop\TG\WSSS4LUAD-T3G\backup"  # 备份目录（可选）
#     images_dir = r"D:\Desktop\TG3\BCSS-T3G\test\img"  # 图像目录
#     masks_dir = r"D:\Desktop\TG3\BCSS-T3G\test\mask"  # mask目录
#     backup_dir = r"D:\Desktop\TG3\BCSS-T3G\backup"  # 备份目录（可选）
#
#     # 创建备份目录
#     if backup_dir:
#         os.makedirs(backup_dir, exist_ok=True)
#
#     # 方法1: 直接执行删除（取消注释以下代码来使用）
#     """
#     # 设置删除参数
#     keyword = "1101"  # 要删除的文件包含的关键词
#     n = 100           # 要删除的文件数量
#
#     print("开始执行文件删除操作...")
#     print(f"图像目录: {images_dir}")
#     print(f"Mask目录: {masks_dir}")
#     print(f"关键词: '{keyword}'")
#     print(f"要删除的文件数量: {n}")
#     print("=" * 60)
#
#     # 先分析数据集
#     analyze_dataset(images_dir, masks_dir, keywords=[keyword])
#
#     # 执行删除（先试运行）
#     print("\n试运行模式（不实际删除）:")
#     deleted_files = delete_files_randomly(images_dir, masks_dir, keyword, n,
#                                          backup_dir=backup_dir, dry_run=True)
#
#     # 确认执行
#     if deleted_files and input("\n确认执行删除操作? (y/N): ").strip().lower() == 'y':
#         print("\n执行删除操作:")
#         delete_files_randomly(images_dir, masks_dir, keyword, n,
#                              backup_dir=backup_dir, dry_run=False)
#         print("删除操作完成")
#     else:
#         print("取消删除操作")
#     """
#
#     # 方法2: 使用交互式工具（推荐）
#     interactive_deletion(images_dir, masks_dir, backup_dir)
#
#
# if __name__ == "__main__":
#     main()


import os
import random
import shutil
from pathlib import Path
import re


def find_files_by_keyword(directory, keyword, case_sensitive=False):
    """
    在目录中查找包含关键词的文件
    """
    if not os.path.exists(directory):
        return []

    matched_files = []
    for filename in os.listdir(directory):
        # 检查是否包含关键词
        if case_sensitive:
            match = keyword in filename
        else:
            match = keyword.lower() in filename.lower()

        if match:
            matched_files.append(os.path.join(directory, filename))

    return matched_files


def find_files_by_pattern(directory, pattern):
    """
    使用正则表达式模式查找文件
    """
    if not os.path.exists(directory):
        return []

    matched_files = []
    try:
        regex = re.compile(pattern)
        for filename in os.listdir(directory):
            if regex.search(filename):
                matched_files.append(os.path.join(directory, filename))
    except re.error as e:
        print(f"正则表达式错误: {e}")

    return matched_files


def delete_files_randomly(images_dir, masks_dir, keyword, n,
                          case_sensitive=False, backup_dir=None,
                          use_regex=False, dry_run=False):
    """
    根据关键词随机删除/移动图像和对应的mask文件
    """
    # 查找匹配的图像文件
    if use_regex:
        image_files = find_files_by_pattern(images_dir, keyword)
    else:
        image_files = find_files_by_keyword(images_dir, keyword, case_sensitive)

    print(f"在源目录找到 {len(image_files)} 个匹配 '{keyword}' 的图像文件")

    if not image_files:
        print("没有找到匹配的文件")
        return []

    if n > len(image_files):
        n = len(image_files)
        print(f"警告: 要处理的数量超过匹配文件数，将处理所有 {n} 个匹配文件")

    # 随机选择n个文件
    files_to_process = random.sample(image_files, n)

    # 创建备份目录结构
    if backup_dir and not dry_run:
        os.makedirs(os.path.join(backup_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(backup_dir, "masks"), exist_ok=True)

    processed_files = []
    action_name = "移动到备份" if backup_dir else "永久删除"

    print(f"{'试运行模式' if dry_run else '执行模式'}: 将 {action_name} {n} 个文件")
    print("-" * 60)

    for image_path in files_to_process:
        filename = os.path.basename(image_path)
        mask_path = os.path.join(masks_dir, filename)

        if not os.path.exists(mask_path):
            print(f"跳过 (无Mask): {filename}")
            continue

        if dry_run:
            print(f"[试运行] {action_name}: {filename}")
            processed_files.append((image_path, mask_path))
        else:
            if backup_dir:
                # 移动到备份目录
                shutil.move(image_path, os.path.join(backup_dir, "images", filename))
                shutil.move(mask_path, os.path.join(backup_dir, "masks", filename))
                print(f"已备份: {filename}")
            else:
                # 直接删除
                os.remove(image_path)
                os.remove(mask_path)
                print(f"已删除: {filename}")

            processed_files.append((image_path, mask_path))

    return processed_files


def restore_files_from_backup(backup_dir, images_dir, masks_dir, keyword, n,
                              use_regex=False, dry_run=False):
    """
    从备份目录根据关键词随机恢复文件回源目录
    """
    backup_img_dir = os.path.join(backup_dir, "images")
    backup_mask_dir = os.path.join(backup_dir, "masks")

    if not os.path.exists(backup_img_dir):
        print(f"错误: 备份目录不存在: {backup_img_dir}")
        return []

    # 在备份目录查找
    if use_regex:
        backup_files = find_files_by_pattern(backup_img_dir, keyword)
    else:
        backup_files = find_files_by_keyword(backup_img_dir, keyword)

    print(f"在备份中找到 {len(backup_files)} 个匹配 '{keyword}' 的文件")

    if not backup_files:
        print("备份中没有找到匹配文件")
        return []

    if n > len(backup_files):
        n = len(backup_files)
        print(f"将恢复所有 {n} 个匹配文件")

    files_to_restore = random.sample(backup_files, n)
    restored_files = []

    print(f"{'试运行模式' if dry_run else '执行模式'}: 准备恢复 {n} 个文件")
    print("-" * 60)

    for src_img_path in files_to_restore:
        filename = os.path.basename(src_img_path)
        src_mask_path = os.path.join(backup_mask_dir, filename)

        # 目标路径
        dst_img_path = os.path.join(images_dir, filename)
        dst_mask_path = os.path.join(masks_dir, filename)

        # 检查对应Mask是否存在于备份
        if not os.path.exists(src_mask_path):
            print(f"警告: 备份中找不到对应的mask，跳过: {filename}")
            continue

        # 检查源目录是否已存在同名文件（防止覆盖）
        if os.path.exists(dst_img_path) or os.path.exists(dst_mask_path):
            print(f"警告: 源目录已存在同名文件，跳过恢复: {filename}")
            continue

        if dry_run:
            print(f"[试运行] 将恢复: {filename}")
            restored_files.append(filename)
        else:
            # 执行移动：从备份 -> 源目录
            shutil.move(src_img_path, dst_img_path)
            shutil.move(src_mask_path, dst_mask_path)
            print(f"已恢复: {filename}")
            restored_files.append(filename)

    return restored_files


def analyze_dataset(images_dir, masks_dir, keywords=None):
    """
    分析数据集
    """
    if not os.path.exists(images_dir) or not os.path.exists(masks_dir):
        print("目录不存在，无法分析")
        return

    image_files = [f for f in os.listdir(images_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    mask_files = [f for f in os.listdir(masks_dir)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    print("\n数据集分析报告:")
    print("=" * 50)
    print(f"当前图像总数: {len(image_files)}")
    print(f"当前Mask总数: {len(mask_files)}")

    # 简单的对应检查
    if len(image_files) != len(mask_files):
        print("注意: 图像和Mask数量不一致！")


def interactive_deletion(images_dir, masks_dir, backup_dir=None):
    """
    交互式删除工具
    """
    print("\n----------------------------------------")
    print("      数据集清洗与恢复工具 v2.0")
    print("----------------------------------------")
    print(f"图像目录: {images_dir}")
    print(f"备份目录: {backup_dir if backup_dir else '未设置 (危险!)'}")

    while True:
        print("\n请选择操作:")
        print("1. [删除] 根据关键词删除/备份文件")
        print("2. [删除] 根据正则表达式删除/备份文件")
        print("3. [查看] 分析当前数据集")
        print("4. [退出] 退出程序")
        if backup_dir:
            print("5. [恢复] 从备份中恢复文件 (后悔药)")

        choice = input("\n请输入选项 (1-5): ").strip()

        if choice == "1" or choice == "2":
            use_regex = (choice == "2")
            type_str = "正则表达式" if use_regex else "关键词"

            pattern = input(f"请输入{type_str}: ").strip()
            if not pattern: continue

            # 预览
            if use_regex:
                matched = find_files_by_pattern(images_dir, pattern)
            else:
                matched = find_files_by_keyword(images_dir, pattern)

            print(f"当前匹配到 {len(matched)} 个文件")
            if len(matched) == 0: continue

            try:
                n_str = input(f"要删除多少个? (回车默认全部删除, 输入数字): ").strip()
                n = int(n_str) if n_str else len(matched)
            except ValueError:
                print("无效数字")
                continue

            # 试运行
            print("\n>>> 正在试运行...")
            delete_files_randomly(images_dir, masks_dir, pattern, n,
                                  backup_dir=backup_dir, use_regex=use_regex, dry_run=True)

            if True:
                delete_files_randomly(images_dir, masks_dir, pattern, n,
                                      backup_dir=backup_dir, use_regex=use_regex, dry_run=False)
                print("操作完成!")

        elif choice == "3":
            analyze_dataset(images_dir, masks_dir)
            if backup_dir and os.path.exists(os.path.join(backup_dir, "images")):
                print(f"备份区图像数: {len(os.listdir(os.path.join(backup_dir, 'images')))}")

        elif choice == "4":
            print("再见！")
            break

        elif choice == "5" and backup_dir:
            print("\n--- 从备份恢复模式 ---")
            print("注意：将根据关键词从 backup 文件夹移回原文件夹")

            restore_type = input("匹配方式 (1:关键词, 2:正则): ").strip()
            use_regex = (restore_type == "2")

            pattern = input(f"请输入要恢复文件的{'正则' if use_regex else '关键词'}: ").strip()
            if not pattern: continue

            # 查找备份中的文件
            backup_img_path = os.path.join(backup_dir, "images")
            if use_regex:
                matched = find_files_by_pattern(backup_img_path, pattern)
            else:
                matched = find_files_by_keyword(backup_img_path, pattern)

            print(f"备份中找到 {len(matched)} 个可恢复文件")
            if len(matched) == 0: continue

            try:
                n_str = input(f"要恢复多少个? (回车默认全部恢复): ").strip()
                n = int(n_str) if n_str else len(matched)
            except ValueError:
                continue

            # 试运行恢复
            print("\n>>> 正在试运行恢复...")
            restore_files_from_backup(backup_dir, images_dir, masks_dir, pattern, n,
                                      use_regex=use_regex, dry_run=True)

            if input("确认执行恢复操作? (y/N): ").lower() == 'y':
                restore_files_from_backup(backup_dir, images_dir, masks_dir, pattern, n,
                                          use_regex=use_regex, dry_run=False)
                print("恢复完成!")

        else:
            print("无效输入")


def main():

    # images_dir = r"data/T3G/BCSS-T3G/train/img"
    # masks_dir = r"data/T3G/BCSS-T3G/train/mask"
    # # 务必设置备份目录，否则无法恢复！
    # backup_dir = r"data/T3G/BCSS-T3G/backup/train"


    images_dir = r"data/T3G/WSSS4LUAD-T3G/train/img"
    masks_dir = r"data/T3G/WSSS4LUAD-T3G/train/mask"
    # 务必设置备份目录，否则无法恢复！
    backup_dir = r"data/T3G/WSSS4LUAD-T3G/backup/train"

    # 确保目录存在
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)

    interactive_deletion(images_dir, masks_dir, backup_dir)


if __name__ == "__main__":
    main()