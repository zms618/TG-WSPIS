"""
去掉文件名中的 4 类图像级标签 [xxxx]。若有则去掉，没有则保持不变。
img 与 mask 同步改名。

用法（项目根目录）:
    python -m src.tools.remove_4class_label --img_dir data/T3G/WSSS4LUAD-T3G/train/img   # 预览
    python -m src.tools.remove_4class_label --img_dir data/T3G/WSSS4LUAD-T3G/train/img --apply
"""
import os
import re
import argparse

# 匹配末尾的 [0000]~[1111].扩展名
FOUR_CLASS_LABEL_RE = re.compile(r"\[[01]{4}\]\.(png|jpg|jpeg|bmp|tiff)$", re.I)


def main():
    p = argparse.ArgumentParser(description="去掉文件名中的 [xxxx]，无则不变")
    p.add_argument(
        "--img_dir",
        default="data/T3G/WSSS4LUAD-T3G/test/img",
        help="图像目录，默认 data/T3G/WSSS4LUAD-T3G/val/img",
    )
    p.add_argument("--mask_dir", default=None, help="mask 目录，默认 img_dir 同级的 mask")
    p.add_argument("--apply", action="store_true", help="执行重命名；不加则仅预览")
    args = p.parse_args()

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

    to_rename = []
    for f in all_files:
        if FOUR_CLASS_LABEL_RE.search(f):
            # 去掉 [xxxx] -> 只保留 .扩展名
            new_name = FOUR_CLASS_LABEL_RE.sub(r".\1", f)
            to_rename.append((f, new_name))

    print(f"目录: {img_dir}")
    print(f"去掉 [xxxx] 标签：有则去掉，无则不变")
    print(f"待重命名: {len(to_rename)} 个（共 {len(all_files)} 个文件）")

    if not to_rename:
        print("没有带 [xxxx] 的文件，无需改动。")
        return

    print("\n预览：")
    for old, new in to_rename[:30]:
        print(f"  {old}  ->  {new}")
    if len(to_rename) > 30:
        print(f"  ... 共 {len(to_rename)} 个")

    if not args.apply:
        print("\n仅预览。执行请加 --apply")
        return

    confirm = input("\n确认执行? (y/N): ").strip().lower()
    if confirm != "y":
        print("已取消。")
        return

    ok, fail = 0, 0
    for old_name, new_name in to_rename:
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


if __name__ == "__main__":
    main()
