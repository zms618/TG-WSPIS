# TG-WSPIS

Official repository for **TG-WSPIS: Multi-Granular Text-Guided Weakly Supervised Pathology Image Segmentation**, accepted at the **2026 IEEE International Conference on Multimedia & Expo (ICME 2026)**.

[[Paper](https://zms618.github.io/papers/tg-wspis-icme-2026.pdf)] [[Poster](https://zms618.github.io/posters/tg-wspis-icme-2026.pdf)]

TG-WSPIS implements multi-granular text-guided weakly supervised pathology image segmentation with CLIP, PMCC and Grad-Eclip.

![TG-WSPIS framework](assets/method-overview.png)

## Installation

From the repository root, create a Conda environment and install the dependencies, including the bundled CLIP package.

~~~bash
conda create -n tg-wspis python=3.10 -y
conda activate tg-wspis
python -m pip install -r requirements.txt
~~~

Experiments used PyTorch 2.6 and torchvision 0.21. For GPU use, install builds compatible with your CUDA environment.

## Datasets

Download both ZIP files from [Baidu Netdisk](https://pan.baidu.com/s/1WgojKJ6iLxD7xnlhnLujDw?pwd=yfrr) using extraction code **yfrr**. Place **BCSS-T3G.zip** and **WSSS4LUAD-T3G.zip** in `data/T3G/`, then extract them there.

~~~bash
unzip data/T3G/BCSS-T3G.zip -d data/T3G
unzip data/T3G/WSSS4LUAD-T3G.zip -d data/T3G
~~~

~~~text
data/T3G/
├── BCSS-T3G/
│   ├── train/  (img/, mask/, train.json)
│   ├── val/    (img/, mask/, val.json)
│   └── test/   (img/, mask/, test.json)
└── WSSS4LUAD-T3G/
    ├── train/  (img/, mask/, train.json)
    ├── val/    (img/, mask/, val.json)
    └── test/   (img/, mask/, test.json)
~~~

Each benchmark contains 23,000 training, 2,500 validation, and 2,500 test patches. The JSON files include all three caption types.

## Reproduction

~~~bash
python train.py --dataset BCSS-T3G
python val.py --dataset BCSS-T3G
~~~

Use `WSSS4LUAD-T3G` for the lung benchmark. Evaluation reports mIoU, mDice, mPrecision, mRecall, and per-class IoU on the test split. Add `--split val` for validation. To evaluate pretrained checkpoints, place them in `runs/ckpt/<dataset>/caption/`.

## Authors

Cheng He, Yunhang Shen, Sheng Lian, Jipeng Wu, Chunxu Yang, Fufeng Chen, Xuri Ge, and Fuhai Chen.

## Acknowledgments

TG-WSPIS builds on [CLIP](https://github.com/openai/CLIP) for image–text alignment and uses [Grad-ECLIP](https://github.com/Cyang-Zhao/Grad-Eclip) to generate class-specific heatmaps. We thank the authors of both projects for making their code publicly available.

## Contact

For questions about the project, please contact [Cheng He](mailto:241027149@fzu.edu.cn).
