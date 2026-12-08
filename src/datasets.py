import os
import torchvision.transforms as transforms
from skimage import io
from torch.utils.data import Dataset
import numpy as np
import json
from PIL import Image
import random
import torch
from torchvision.transforms import functional as F


class T3G_Dataset(Dataset):
    def __init__(self, mode='train', description='caption', val_aug=(0, 0, 0), dataset_name='BCSS-T3G'):
        """
        初始化T3G_Dataset
        
        Args:
            mode: 数据集模式 ('train', 'val', 'test')
            description: 描述类型 ('caption', 'captionA', 'captionB', 'captionC')
            val_aug: 验证时的数据增强参数 (hflip, vflip, angle)
            dataset_name: 数据集名称 ('BCSS-T3G' 或 'WSSS4LUAD-T3G')
        """
        super(T3G_Dataset, self).__init__()
        self.description = description
        self.mode = mode
        self.dataset_name = dataset_name
        if self.mode != 'train' and self.description == 'caption':
            self.description = 'captionC'
        self.val_aug = val_aug
        
        if dataset_name not in {"BCSS-T3G", "WSSS4LUAD-T3G"}:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {mode}")
        split_dir = os.path.join(os.environ.get("TG_WSPIS_DATA_ROOT", "data/T3G"), dataset_name, mode)
        self.path = os.path.join(split_dir, "img")
        self.gt_path = os.path.join(split_dir, "mask")
        self.path_caption = os.path.join(split_dir, f"{mode}.json")
        with open(self.path_caption, encoding="utf-8") as source:
            self.captions = json.load(source)
        self.list = sorted(self.captions)
        self.num = len(self.list)
        self.size = 224
        
        # 根据数据集设置类别和颜色映射
        if dataset_name == 'BCSS-T3G':
            # BCSS-T3G数据集有4个类
            self.COLOR_MAPPING = {
                (255, 0, 0): "tumor",      # 红色
                (0, 255, 0): "stroma",     # 绿色
                (0, 0, 255): "lymphocytes", # 蓝色
                (153, 0, 255): "necrosis"   # 紫色
            }
            self.classes = ["tumor", "stroma", "lymphocytes", "necrosis"]
            self.classes_to_idx = {"tumor": 0, "stroma": 1, "lymphocytes": 2, "necrosis": 3}
            self.n_class = 4
            # palette用于rgb_to_class_index，映射RGB值到类别索引
            self.palette = {
                (255, 0, 0): 0,        # tumor -> 0
                (0, 255, 0): 1,        # stroma -> 1
                (0, 0, 255): 2,        # lymphocytes -> 2
                (153, 0, 255): 3,     # necrosis -> 3
            }
        elif dataset_name == 'WSSS4LUAD-T3G':
            # WSSS4LUAD-T3G数据集有3个类
            self.COLOR_MAPPING = {
                (255, 0, 0): "tumor",   # 红色
                (0, 255, 0): "stroma",  # 绿色
                (0, 0, 255): "normal",  # 蓝色
                (153, 0, 255): "background"    # background/exclude
            }
            self.classes = ["tumor", "stroma", "normal"]
            self.classes_to_idx = {"tumor": 0, "stroma": 1, "normal": 2, "background": 3}
            self.n_class = 3
            # palette用于rgb_to_class_index，映射RGB值到类别索引
            self.palette = {
                (255, 0, 0): 0,        # tumor -> 0
                (0, 255, 0): 1,        # stroma -> 1
                (0, 0, 255): 2,        # normal -> 2
                (153, 0, 255): 3,      # background/exclude
                (255, 255, 255): 4,    # background/exclude
            }
        
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])
        ])

        self.GRID_TO_NAME = {
            1: "northwest", 2: "north", 3: "northeast",
            4: "west", 5: "central", 6: "east",
            7: "southwest", 8: "south", 9: "southeast"
        }
        self.NAME_TO_GRID = {name: idx for idx, name in self.GRID_TO_NAME.items()}

        # 与原版保持一致：quantity 词汇映射
        self.PROPORTION_MAP = {
            "all": 1.0,         # >99%
            "diffuse": 0.9,     # 80~99%
            "extensive": 0.7,  # 60~80%
            "moderate": 0.5,   # 40~60%
            "sparse": 0.3,      # 20~40%
            "rare": 0.1,        # 0~20%
            "absent": 0.0       # 0%
        }
            

    def __getitem__(self, index):
        if self.mode == 'train':
            hflip = random.randint(0, 1)
            vflip = random.randint(0, 1)
            angle = random.choice((0, 90, 180, 270))
        else:
            hflip, vflip, angle = self.val_aug

        if self.mode == "train":
            image = self.read(self.path, self.gt_path, self.list[index], self.mode, (hflip, vflip, angle))
        else:
            image, gt = self.read(self.path, self.gt_path, self.list[index], self.mode, (hflip, vflip, angle))

        img_name = self.list[index]
        img_infos = self.captions[img_name]

        hot_zones = {}
        quantity = {}
        cell_type = list(img_infos.keys())
        for cell_name in cell_type:
            cell_infos = img_infos[cell_name]
            # 与原版一致：hot_zones 同步增强（九宫格）
            hot_zones[cell_name] = tuple(self.transform_grids(list(cell_infos['hot_zones'].keys()), (hflip, vflip, angle)))
            quantity[cell_name] = cell_infos['quantity']

        if self.mode == "train":
            cell = random.choice(cell_type)
        if self.mode == "train" and self.description == 'caption':
            # 与原版一致：caption 由规则生成（不直接读JSON caption字段）
            captionA = self.generate_descriptions('captionA', cell, quantity[cell], hot_zones[cell])
            captionB = self.generate_descriptions('captionB', cell, quantity[cell], hot_zones[cell])
            captionC = self.generate_descriptions('captionC', cell, quantity[cell], hot_zones[cell])

            img_quantity_tensor, img_hot_zones_tensor = self.generate_img_tensor(cell_type, hot_zones, quantity, fusion=False)
            img_quantity_tensor, img_fusion_tensor = self.generate_img_tensor(cell_type, hot_zones, quantity, fusion=True)

            cell_quantity_tensor, cell_hot_zones_tensor = self.generate_cell_tensor(img_quantity_tensor, img_hot_zones_tensor, self.classes_to_idx[cell])
            cell_quantity_tensor, cell_fusion_tensor = self.generate_cell_tensor(img_quantity_tensor, img_fusion_tensor, self.classes_to_idx[cell])

            return image, captionA, captionB, captionC, img_quantity_tensor, img_hot_zones_tensor, img_fusion_tensor, cell_quantity_tensor, cell_hot_zones_tensor, cell_fusion_tensor
        elif self.mode == "train":
            fusion = False
            if self.description == 'captionC':
                fusion = True
            caption = self.generate_descriptions(self.description, cell, quantity[cell], hot_zones[cell])
            img_quantity_tensor, img_hot_zones_tensor = self.generate_img_tensor(cell_type, hot_zones, quantity, fusion=fusion)
            cell_quantity_tensor, cell_hot_zones_tensor = self.generate_cell_tensor(img_quantity_tensor, img_hot_zones_tensor, self.classes_to_idx[cell])
            if self.description == 'captionA':
                return image, caption, img_quantity_tensor, cell_quantity_tensor
            else:
                return image, caption, img_hot_zones_tensor, cell_hot_zones_tensor
        else:
            caption = []
            for cell_name in cell_type:
                stored = img_infos[cell_name].get(self.description)
                if stored is not None and (hflip, vflip, angle) == (0, 0, 0):
                    caption.append(stored)
                else:
                    caption.append(self.generate_descriptions(
                        self.description, cell_name, quantity[cell_name], hot_zones[cell_name]
                    ))
            return image, gt, caption, cell_type, img_name

    def __len__(self):
        return self.num

    def transform_grids(self, names, aug):
        if aug == (0, 0, 0):
            return names
        hflip, vflip, angle = aug
        rotate_k = angle // 90

        def apply(r, c):
            if hflip:
                c = 2 - c
            if vflip:
                r = 2 - r
            for _ in range(rotate_k):
                r, c = 2 - c, r
            return r, c

        out = []
        for name in names:
            idx = self.NAME_TO_GRID[name]
            r, c = divmod(idx - 1, 3)
            r2, c2 = apply(r, c)
            idx2 = r2 * 3 + c2 + 1
            out.append(self.GRID_TO_NAME[idx2])
        return out

    # Annotations use a 99% cutoff for 'all' to tolerate a few anomalous pixels.
    def generate_descriptions(self, description, cell, quantity, hot_zones):
        if description == "description1":
            return f"{cell.capitalize()}."
        abundance = f"Overall {cell} abundance is {quantity}"
        if description == "captionA":
            return f"{abundance}."
        grids = " ".join(str(index) for index in sorted(self.NAME_TO_GRID[zone] for zone in hot_zones))
        if description == "captionB":
            return (f"{cell.capitalize()} presence is localized in grid regions {grids}."
                    if grids else f"{cell.capitalize()} has no localized grid regions.")
        if description == "captionC":
            return (f"{abundance} and localized in grid regions {grids}."
                    if grids else f"{abundance}.")
        raise ValueError(f"Unsupported description: {description}")

    def generate_img_tensor(self, cell_type, hot_zones, quantity, fusion=False):
        img_quantity_tensor = torch.zeros(len(self.classes) * 9, dtype=torch.float32)
        img_hot_zones_tensor = torch.zeros(len(self.classes) * 9, dtype=torch.float32)
        for i, cell in enumerate(self.classes):
            if cell in cell_type:
                start_idx = i * 9
                img_quantity_tensor[start_idx:start_idx + 9] = self.PROPORTION_MAP[quantity[cell]] / 9
                cell_hot_zones = hot_zones.get(cell, [])
                for zone_name in cell_hot_zones:
                    idx = self.NAME_TO_GRID[zone_name]
                    if fusion:
                        img_hot_zones_tensor[start_idx + idx - 1] = self.PROPORTION_MAP[quantity[cell]] / len(cell_hot_zones)
                    else:
                        img_hot_zones_tensor[start_idx + idx - 1] = 1 / 9
        return img_quantity_tensor, img_hot_zones_tensor



    def generate_cell_tensor(self, img_quantity_tensor, img_hot_zones_tensor, idx):
        cell_quantity_tensor = torch.zeros(len(self.classes) * 9, dtype=torch.float32)
        cell_hot_zones_tensor = torch.zeros(len(self.classes) * 9, dtype=torch.float32)
        cell_grid = slice(idx * 9, (idx + 1) * 9)
        cell_quantity_tensor[cell_grid] = img_quantity_tensor[cell_grid]
        cell_hot_zones_tensor[idx * 9:(idx + 1) * 9] = img_hot_zones_tensor[idx * 9:(idx + 1) * 9]
        return cell_quantity_tensor, cell_hot_zones_tensor

    def read(self, path, gt_path, name, mode, aug=(0, 0, 0)):
        img = io.imread(os.path.join(path, name))[:, :, 0:3]
        img = Image.fromarray(img.astype('uint8'))
        if aug != (0, 0, 0):
            img = self.augment_image(img, aug)
        image = self.preprocess(img)

        if mode != "train":
            img = io.imread(os.path.join(gt_path, name))[:, :, 0:3]
            img = Image.fromarray(img.astype('uint8'))
            if aug != (0, 0, 0):
                img = self.augment_image(img, aug)
            img = np.array(img)
            img = self.rgb_to_class_index(img)
            gt = torch.from_numpy(img).long()
            return image, gt

        return image

    def augment_image(self, image, aug):
        if aug[0]:
            image = F.hflip(image)
        if aug[1]:
            image = F.vflip(image)
        if aug[2]:
            image = F.rotate(image, aug[2])
        return image

    def rgb_to_class_index(self, img):
        class_img = np.zeros((img.shape[0], img.shape[1]), dtype=np.int64)
        for color, class_idx in self.palette.items():
            mask = np.all(img == np.array(color), axis=-1)
            class_img[mask] = class_idx
        return class_img
