import os
import cv2
import numpy as np
import json
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

GRID_NAME_MAP = {
    1: "northwest", 2: "north", 3: "northeast",
    4: "west", 5: "central", 6: "east",
    7: "southwest", 8: "south", 9: "southeast"
}
number_to_word = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty",21: "twenty-one", 22: "twenty-two", 23: "twenty-three", 24: "twenty-four", 25: "twenty-five", 26: "twenty-six", 27: "twenty-seven", 28: "twenty-eight", 29: "twenty-nine", 30: "thirty"
}

def get_category_proportion_description(proportion):
    """根据比例返回类别占比的描述"""

    # def get_distribution_text(proportion):
    # 0. 绝对无
    if proportion == 0:
        return "absent"  # 比 "none" 好
    elif proportion > 99:
        return "all"  # 比 "none" 好

    # 1. 极高 (Dominant)
    elif proportion > 80:
        return "diffuse"  # 或 "predominant" (弥漫性/主导性)

    # 2. 高 (High)
    elif proportion > 60:
        return "extensive"  # 或 "abundant" (广泛/丰富), 别用 "large"

    # 3. 中 (Medium)
    elif proportion > 40:
        return "moderate"  # 中等

    # 4. 低 (Low) - 这里的界限很重要
    elif proportion > 20:
        return "sparse"  # 稀疏, 比 "scattered" 在40%以下更准确

    # 5. 极低 (Trace)
    elif proportion > 0:
        return "rare"  # 或 "focal" (偶见/局灶)

    return "absent"

def generate_english_description(class_data, class_name, proportion):
    pat=['northwest', 'north', 'northeast', 'west', 'central', 'east', 'southwest', 'south', 'southeast']
    hot_zones=list(class_data['hot_zones'].keys())
    for n in range(len(pat)):
        if pat[n] not in hot_zones:
            pat[n]="none"
    # print(pat)
    # print('2')
    """为单个类别生成英文描述"""
    # 基本数量描述
    desc = f"This histopathological image contains {get_category_proportion_description(proportion)} {class_name} regions. Total {number_to_word[class_data['total']]} distinct areas, "
    # desc = f" {get_category_proportion_description(proportion)} {class_name} {number_to_word[class_data['total']]} areas, "

    # 实例区域描述
    instances_desc = []
    for idx, inst in enumerate(class_data['instances'], 1):
        regions = inst['covered_grids']
        if len(regions) == 1:
            region_desc = f"{regions[0]}"

        else:
            region_desc = " ".join(regions)


        instances_desc.append(f"{inst['quantity']} [ {region_desc} ]")

    # 类名
    desc1=f"{class_name} are {get_category_proportion_description(proportion)} distincted. "
    #类名+程度
    desc2=f"{class_name} located in grids "+' '.join(pat)+". "
    #类名+程度+块数
    #类名+程度+块数+位置
    desc3=f"{class_name} are {get_category_proportion_description(proportion)} distincted, located in grids "+' '.join(pat)+". "

    # desc1 = f"Overall {class_name} abundance is {get_category_proportion_description(proportion)}."
    # desc2 = f"{class_name} presence is localized in grid regions {' '.join(hot_zones)}."
    # desc3 = f"Overall {class_name} abundance is {get_category_proportion_description(proportion)} and localized in grid regions {' '.join(hot_zones)}."

    desc1 = f"Overall {class_name} abundance is {get_category_proportion_description(proportion)}."
    desc2 = f"{class_name} presence is localized in grid regions {' '.join(pat)}."
    # desc3 = f"Overall {class_name} abundance is {get_category_proportion_description(proportion)} and localized in grid regions {' '.join(pat)}."
    desc3=desc1+' '+desc2
    return desc1,desc2,desc3

def enhance_report(report_data):
    """为报告添加英文描述"""
    enhanced = {}
    for filename, classes in report_data.items():
        enhanced[filename] = {}
        for cls, data in classes.items():
            enhanced_cls = data.copy()
            proportion = data.get('proportion', 0)  # 获取比例
            enhanced_cls["captionA"],enhanced_cls["captionB"],enhanced_cls["captionC"] = generate_english_description(data, cls, proportion)
            enhanced[filename][cls] = enhanced_cls
    return enhanced

def debug_show(mask, title):
    """调试函数：显示掩膜图像"""
    cv2.imshow(title, cv2.resize(mask, (600, 600)))
    cv2.waitKey(200)
    cv2.destroyAllWindows()

def analyze_image(image_path, color_to_class):
    """分析图像并生成类别信息"""
    print(f"\n正在分析: {Path(image_path).name}")
    image = cv2.imread(image_path)
    if image is None:
        print("错误：图像加载失败")
        return {}

    # 转换为RGB处理
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    print(f"图像尺寸: {w}x{h}")

    # 构建网格坐标
    grid_size = 3
    cell_w, cell_h = w // grid_size, h // grid_size
    coord_grid = np.zeros((h, w), dtype=int)

    for i in range(grid_size):
        for j in range(grid_size):
            y_start, y_end = i * cell_h, (i + 1) * cell_h
            x_start, x_end = j * cell_w, (j + 1) * cell_w
            coord_grid[y_start:y_end, x_start:x_end] = i * grid_size + j + 1

    result = defaultdict(dict)

    for color, class_name in color_to_class.items():
        print(f"\n分析类别: {class_name} (期望颜色: {color})")

        # 动态颜色范围 (RGB顺序)
        lower = np.array([max(0, color[0] - 15), max(0, color[1] - 15), max(0, color[2] - 15)], dtype=np.uint8)
        upper = np.array([min(255, color[0] + 15), min(255, color[1] + 15), min(255, color[2] + 15)], dtype=np.uint8)

        # 生成颜色掩膜
        mask = cv2.inRange(image_rgb, lower, upper)
        # debug_show(mask, f"Mask_{class_name}")  # 调试显示

        # 形态学处理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 连通区域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        print(f"发现{num_labels - 1}个实例")

        if num_labels < 2:
            continue

        instances = []
        n=1
        for idx in range(1, num_labels):
            # 计算实例覆盖区域
            instance_mask = labels == idx
            covered_grids = np.unique(coord_grid[instance_mask])
            grid_names = [GRID_NAME_MAP[g] for g in covered_grids if g in GRID_NAME_MAP]

            # 计算质心位置
            y_center, x_center = centroids[idx]
            grid_x = int(x_center // cell_w)
            grid_y = int(y_center // cell_h)
            main_grid = GRID_NAME_MAP.get(grid_y * 3 + grid_x + 1, "unknown")

            covered_grids=sorted(grid_names, key=lambda x: list(GRID_NAME_MAP.values()).index(x))
            instance_area=int(stats[idx][4])
            #当covered_grids != []并且像素数量大于100才算一个实例
            if covered_grids != [] and int(stats[idx][4])>100:
                instance_proportion = (instance_area / float(h * w)) * 100  # 计算类别占比

                # 根据占比返回类别描述
                instance_quantity = get_category_proportion_description(instance_proportion)
                instances.append({
                    "id": f"{class_name}_{n}",
                    "quantity": instance_quantity,
                    "covered_grids": covered_grids,
                    "area": instance_area,
                    "centroid": (float(x_center), float(y_center)),
                    "main_grid": main_grid
                })
                n=n+1


        # 计算类别实例的总面积
        category_area = sum(inst['area'] for inst in instances)  # 所有实例的总面积
        proportion = (category_area / float(h * w)) * 100  # 计算类别占比

        # 根据占比返回类别描述
        quantity = get_category_proportion_description(proportion)

        grid_dist = defaultdict(int)
        for inst in instances:
            for grid in inst["covered_grids"]:
                grid_dist[grid] += 1

        hot_zones=dict(grid_dist)
        #当hot_zones != {}才算有效
        if hot_zones != {}:
            result[class_name] = {
                "quantity": quantity,
                "total": len(instances),
                "hot_zones": dict(grid_dist),
                "instances": instances,
                "proportion": proportion  # 将比例添加到结果中
            }

    return dict(result)


def generate_report(image_paths, color_map, output_file):
    """生成报告并保存"""
    report = {}
    deleted = 0
    delete_errors = 0

    for path in tqdm(image_paths, desc="Processing images", unit="img"):
        if not Path(path).exists():
            print(f"文件不存在: {path}")
            continue

        analysis = analyze_image(path, color_map)
        if analysis:
            report[Path(path).name] = analysis
            print(Path(path).name)
        else:
            # 保护：如果该图片没有生成任何有效类别信息（即不会生成任何描述），
            # 那么删除它，避免出现「目录里有图片但json中没有对应条目」的情况。
            print(f"警告: {Path(path).name} 无有效数据，将删除该文件以避免json不匹配")
            try:
                mask_path = Path(path)
                # 尝试删除 mask 文件本身
                if mask_path.exists():
                    mask_path.unlink()
                # 同时尝试删除对应的 img 文件（同名，目录 mask -> img）
                # 例如：.../test/mask/xxx.png -> .../test/img/xxx.png
                if mask_path.parent.name == "mask":
                    img_path = mask_path.parent.parent / "img" / mask_path.name
                    if img_path.exists():
                        img_path.unlink()
                deleted += 1
            except Exception as e:
                delete_errors += 1
                print(f"删除失败: {Path(path).name} ({e})")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 添加描述并保存
    enhanced_report = enhance_report(report)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(enhanced_report, f, ensure_ascii=False, indent=2)

    if deleted or delete_errors:
        print(f"\n清理完成：已删除无有效数据文件 {deleted} 个，删除失败 {delete_errors} 个。")

if __name__ == "__main__":

    COLOR_MAPPING = {
        (255, 0, 0): "tumor",  # 红色
        (0, 255, 0): "stroma",  # 绿色
        (0, 0, 255): "normal"  # 蓝色
        # (153, 0, 255): "背景"  # 紫色
    }

    # image_dir = r'data/T3G/WSSS4LUAD-T3G/train/mask'


    # image_files = [
    #     os.path.join(image_dir, f)
    #     for f in os.listdir(image_dir)
    #     if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    # ]

    # if not image_files:
    #     print("错误：未找到图像文件")
    # else:
    #     generate_report(
    #         image_paths=image_files,
    #         color_map=COLOR_MAPPING,
    #         output_file="data/T3G/WSSS4LUAD-T3G/train/train.json"
    #     )

    
    image_dir = r'data/T3G/WSSS4LUAD-T3G/test/mask'


    image_files = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not image_files:
        print("错误：未找到图像文件1")
    else:
        generate_report(
            image_paths=image_files,
            color_map=COLOR_MAPPING,
            output_file="data/T3G/WSSS4LUAD-T3G/test/test.json"
        )


    image_dir = r'data/T3G/WSSS4LUAD-T3G/val/mask'


    image_files = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not image_files:
        print("错误：未找到图像文件2")
    else:
        generate_report(
            image_paths=image_files,
            color_map=COLOR_MAPPING,
            output_file="data/T3G/WSSS4LUAD-T3G/val/val.json"
        )
        

        # BCSS
    COLOR_MAPPING = {
        (255, 0, 0): "tumor",  # 红色
        (0, 255, 0): "stroma",  # 绿色
        (0, 0, 255): "lymphocytes",  # 蓝色
        (153, 0, 255): "necrosis"  # 紫色
    }

    # image_dir = r'data/T3G/WSSS4LUAD-T3G/train/mask'


    # image_files = [
    #     os.path.join(image_dir, f)
    #     for f in os.listdir(image_dir)
    #     if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    # ]

    # if not image_files:
    #     print("错误：未找到图像文件")
    # else:
    #     generate_report(
    #         image_paths=image_files,
    #         color_map=COLOR_MAPPING,
    #         output_file="data/T3G/WSSS4LUAD-T3G/train/train.json"
    #     )

    
    image_dir = r'data/T3G/BCSS-T3G/test/mask'


    image_files = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not image_files:
        print("错误：未找到图像文件1")
    else:
        generate_report(
            image_paths=image_files,
            color_map=COLOR_MAPPING,
            output_file="data/T3G/BCSS-T3G/test/test.json"
        )


    image_dir = r'data/T3G/BCSS-T3G/val/mask'


    image_files = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not image_files:
        print("错误：未找到图像文件2")
    else:
        generate_report(
            image_paths=image_files,
            color_map=COLOR_MAPPING,
            output_file="data/T3G/BCSS-T3G/val/val.json"
        )
