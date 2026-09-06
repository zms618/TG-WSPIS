"""
为 img/mask 中「未带 [xxx] 或 [xxxx] 图像级标签」的图片，根据 mask 生成标签并重命名。
先预览，确认后再执行重命名。

- BCSS-T3G：4 类 -> 标签 [xxxx]
- WSSS4LUAD-T3G：只看 3 类（tumor/stroma/normal），第 4 类不看 -> 标签 [xxx]

用法（项目根目录）:
    python -m src.tools.add_image_level_label --num_classes 3 --img_dir data/T3G/WSSS4LUAD-T3G/train/img
    python -m src.tools.add_image_level_label --num_classes 3 --img_dir data/T3G/WSSS4LUAD-T3G/train/img --apply
    python -m src.tools.add_image_level_label --convert_4to3 --img_dir ... --apply   # 把已有 [xxxx] 改为 [xxx]
"""
import os
import re
import argparse
from pathlib import Path

import cv2
import numpy as np

# 与 BCSS-T3G / WSSS4LUAD 一致（mask 里可能有 4 种颜色）
def get_color_to_class_map():
    color_to_class = {
        (255, 0, 0): 0,
        (0, 255, 0): 1,
        (0, 0, 255): 2,
        (153, 0, 255): 3,
    }
    class_order = [0, 1, 2, 3]
    return color_to_class, class_order


def generate_label_string(mask_path, color_tolerance=5, num_classes=4):
    """
    num_classes: 3 则只输出前 3 类 [xxx]（WSSS4LUAD 不看第 4 类）；4 则输出 [xxxx]。
    """
    mask = cv2.imread(mask_path)
    if mask is None:
        return None, None
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    color_to_class, class_order = get_color_to_class_map()
    class_presence = [0] * len(class_order)
    for color, class_idx in color_to_class.items():
        target_color = np.array(color)
        color_diff = np.abs(mask_rgb.astype(np.int16) - target_color)
        color_distance = np.sqrt(np.sum(color_diff ** 2, axis=2))
        if np.any(color_distance <= color_tolerance):
            class_presence[class_idx] = 1
    # 只取前 num_classes 位作为图像级标签（3 类则忽略第 4 类）
    use_presence = class_presence[:num_classes]
    label_str = "[" + "".join(str(p) for p in use_presence) + "]"
    return label_str, use_presence


def get_label_suffix_re(num_classes):
    """已有 [0/1]{n} 的视为已有标签"""
    return re.compile(r"\[[01]{" + str(num_classes) + r"}\]\.(png|jpg|jpeg|bmp|tiff)$", re.I)


# 文件名中 [xxxx] 四类标签的正则，用于 4->3 转换
FOUR_CLASS_LABEL_RE = re.compile(r"\[([01]{4})\]\.(png|jpg|jpeg|bmp|tiff)$", re.I)


def convert_4to3_main(args):
    """把已有 [xxxx] 的文件名改为 [xxx]（去掉第 4 位），img 与 mask 同步改名。"""
    img_dir = os.path.abspath(args.img_dir)
    mask_dir = args.mask_dir
    if mask_dir is None:
        mask_dir = os.path.join(os.path.dirname(img_dir), "mask")
    mask_dir = os.path.abspath(mask_dir)

    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        print("错误: img 或 mask 目录不存在")
        return

    all_files = [
        f for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f))
        and f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
    ]
    to_convert = []
    for f in all_files:
        m = FOUR_CLASS_LABEL_RE.search(f)
        if m:
            four_digits = m.group(1)
            three_digits = four_digits[:3]
            ext = m.group(2)
            new_name = f[:-len(m.group(0))] + f"[{three_digits}].{ext}"
            if new_name != f:
                to_convert.append((f, new_name))

    print(f"目录: {img_dir}")
    print(f"由 [xxxx] 转为 [xxx]（去掉第 4 类）")
    print(f"待转换文件数: {len(to_convert)}")

    if not to_convert:
        print("没有带 [xxxx] 的图片需要转换。")
        return

    print("\n" + "=" * 60)
    print("预览：以下将重命名（img + mask 同步）")
    print("=" * 60)
    for old, new in to_convert[:25]:
        print(f"  {old}  ->  {new}")
    if len(to_convert) > 25:
        print(f"  ... 共 {len(to_convert)} 个")

    if not args.apply:
        print("\n当前为预览。执行请加 --apply 并再次运行。")
        return

    confirm = input("\n确认执行重命名? (y/N): ").strip().lower()
    if confirm != "y":
        print("已取消。")
        return

    ok, fail = 0, 0
    for old_name, new_name in to_convert:
        img_old = os.path.join(img_dir, old_name)
        img_new = os.path.join(img_dir, new_name)
        mask_old = os.path.join(mask_dir, old_name)
        mask_new = os.path.join(mask_dir, new_name)
        try:
            os.rename(img_old, img_new)
            os.rename(mask_old, mask_new)
            ok += 1
        except Exception as e:
            print(f"失败: {old_name} -> {new_name}: {e}")
            fail += 1
    print(f"完成: 成功 {ok}, 失败 {fail}")


def main():
    p = argparse.ArgumentParser(description="为无 [xxx]/[xxxx] 标签的图片根据 mask 添加标签并重命名")
    p.add_argument(
        "--img_dir",
        default="data/T3G/WSSS4LUAD-T3G/train/img",
        help="图像目录",
    )
    p.add_argument(
        "--mask_dir",
        default=None,
        help="mask 目录，默认与 img_dir 同级的 mask",
    )
    p.add_argument(
        "--num_classes",
        type=int,
        choices=[3, 4],
        default=3,
        help="3=WSSS4LUAD 仅前3类 [xxx]，4=BCSS 四类 [xxxx]。默认 3",
    )
    p.add_argument(
        "--tolerance",
        type=int,
        default=5,
        help="颜色容差",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="执行重命名（先预览，再提示确认）",
    )
    p.add_argument(
        "--convert_4to3",
        action="store_true",
        help="把已有 [xxxx] 改为 [xxx]（去掉第4位），用于 WSSS4LUAD 只看3类",
    )
    args = p.parse_args()

    if args.convert_4to3:
        convert_4to3_main(args)
        return

    label_suffix_re = get_label_suffix_re(args.num_classes)

    img_dir = os.path.abspath(args.img_dir)
    mask_dir = args.mask_dir
    if mask_dir is None:
        mask_dir = os.path.join(os.path.dirname(img_dir), "mask")
    mask_dir = os.path.abspath(mask_dir)

    if not os.path.isdir(img_dir):
        print(f"错误: 目录不存在: {img_dir}")
        return
    if not os.path.isdir(mask_dir):
        print(f"错误: mask 目录不存在: {mask_dir}")
        return

    all_files = [
        f
        for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f))
        and f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
    ]
    without_label = [f for f in all_files if not label_suffix_re.search(f)]
    with_label = [f for f in all_files if label_suffix_re.search(f)]
    label_fmt = "[xxx]" if args.num_classes == 3 else "[xxxx]"

    print(f"目录: {img_dir}")
    print(f"标签格式: {args.num_classes} 类 -> {label_fmt}")
    print(f"总图片数: {len(all_files)}")
    print(f"已有 {label_fmt} 标签: {len(with_label)}")
    print(f"缺少标签（待处理）: {len(without_label)}")

    if not without_label:
        print("\n没有需要添加标签的图片。")
        return

    plan = []
    for img_file in sorted(without_label):
        mask_path = os.path.join(mask_dir, img_file)
        if not os.path.isfile(mask_path):
            print(f"警告: 无对应 mask，跳过: {img_file}")
            continue
        label_str, class_presence = generate_label_string(mask_path, args.tolerance, args.num_classes)
        if label_str is None:
            print(f"警告: 无法生成标签，跳过: {img_file}")
            continue
        stem = Path(img_file).stem
        ext = Path(img_file).suffix
        new_name = f"{stem}{label_str}{ext}"
        plan.append((img_file, new_name, class_presence))

    if not plan:
        print("没有可处理的文件（均缺 mask 或生成失败）。")
        return

    existing = set(all_files)
    conflicts = [(old, new) for old, new, _ in plan if new != old and new in existing]
    if conflicts:
        print("\n警告: 以下新文件名已存在，若执行会跳过以免覆盖:")
        for old, new in conflicts[:10]:
            print(f"  {old} -> {new}")
        if len(conflicts) > 10:
            print(f"  ... 共 {len(conflicts)} 个")
        plan = [(old, new, cp) for old, new, cp in plan if new not in existing or new == old]

    print("\n" + "=" * 60)
    print("预览：以下文件将被重命名（img + mask 同步改名）")
    print("=" * 60)
    label_counts = {}
    for old, new, class_presence in plan[:30]:
        key = "".join(str(p) for p in class_presence)
        label_counts[key] = label_counts.get(key, 0) + 1
        print(f"  {old}")
        print(f"    -> {new}")
    if len(plan) > 30:
        print(f"  ... 共 {len(plan)} 个文件（仅显示前 30）")
    print("\n标签分布（待添加）:")
    for label in sorted(label_counts.keys()):
        print(f"  [{label}]: {label_counts[label]} 个")

    if not args.apply:
        print("\n当前为预览模式。要执行重命名，请加上 --apply 并再次运行。")
        return

    confirm = input("\n确认执行以上重命名? (y/N): ").strip().lower()
    if confirm != "y":
        print("已取消。")
        return

    ok, fail = 0, 0
    for old_name, new_name, _ in plan:
        if old_name == new_name:
            continue
        img_old = os.path.join(img_dir, old_name)
        img_new = os.path.join(img_dir, new_name)
        mask_old = os.path.join(mask_dir, old_name)
        mask_new = os.path.join(mask_dir, new_name)
        try:
            os.rename(img_old, img_new)
            os.rename(mask_old, mask_new)
            ok += 1
        except Exception as e:
            print(f"失败: {old_name} -> {new_name}: {e}")
            fail += 1
    print(f"\n完成: 成功 {ok}, 失败 {fail}")


if __name__ == "__main__":
    main()
