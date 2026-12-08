# TG-WSPIS

Official repository for **TG-WSPIS: Multi-Granular Text-Guided Weakly Supervised Pathology Image Segmentation**, accepted at the **2026 IEEE International Conference on Multimedia & Expo (ICME 2026)**.

[[Paper](https://zms618.github.io/papers/tg-wspis-icme-2026.pdf)] [[Poster](https://zms618.github.io/posters/tg-wspis-icme-2026.pdf)] [[Project Page](https://zms618.github.io/#publication-tg-wspis)]

TG-WSPIS implements multi-granular text-guided weakly supervised pathology image segmentation with CLIP, PMCC and Grad-Eclip.

![TG-WSPIS framework](assets/method-overview.png)

## Environment

Use Python 3.10. Install PyTorch and torchvision for your accelerator, then run the commands below from this directory. The server training environment uses PyTorch 2.6 and torchvision 0.21.

~~~sh
pip install -r requirements.txt
export PYTHONPATH="$PWD/CLIP${PYTHONPATH:+:$PYTHONPATH}"
~~~

## Download and place the datasets

Download the T3G dataset archive and extract it into the project root's data directory. The dataset root should be data/T3G, with BCSS-T3G and WSSS4LUAD-T3G directly inside it.

~~~text
TG-WSPIS/
└── data/
    └── T3G/
        ├── BCSS-T3G/
        │   ├── train/
        │   │   ├── img/
        │   │   ├── mask/
        │   │   └── train.json
        │   ├── val/
        │   │   ├── img/
        │   │   ├── mask/
        │   │   └── val.json
        │   └── test/
        │       ├── img/
        │       ├── mask/
        │       └── test.json
        └── WSSS4LUAD-T3G/
            ├── train/
            │   ├── img/
            │   ├── mask/
            │   └── train.json
            ├── val/
            │   ├── img/
            │   ├── mask/
            │   └── val.json
            └── test/
                ├── img/
                ├── mask/
                └── test.json
~~~

Each dataset contains 23,000 training patches, 2,500 validation patches, and 2,500 test patches. Each split JSON maps image filenames to tissue-level captions and annotations. If you keep the data elsewhere, set TG_WSPIS_DATA_ROOT to the T3G directory.

## Captions

The released JSON files already contain all three captions. For sparse tumor in the top row, Figure 2 gives the following prompts.

| Branch | Prompt |
|---|---|
| Global proportion | Overall tumor abundance is sparse. |
| Spatial distribution | Tumor presence is localized in grid regions 1 2 3. |
| Fused | Overall tumor abundance is sparse and localized in grid regions 1 2 3. |

Grid numbers are row-major from 1 to 9. During training, prompts are rendered from the same transformed grids used by the PMCC targets.

## Training

~~~sh
python train.py --dataset BCSS-T3G
python train.py --dataset WSSS4LUAD-T3G
~~~

Training saves one checkpoint per epoch under runs/ckpt/<dataset>/caption/.

## Inference and evaluation

~~~sh
python val.py --dataset BCSS-T3G
python val.py --dataset WSSS4LUAD-T3G
~~~

By default, val.py evaluates the test split using every available epoch checkpoint in order. Add --split val to evaluate the validation split. The script prints mIoU for each checkpoint and the best mIoU among those evaluated. JSON reports in runs/eval include per-class IoU.

Place the released data under data/T3G and the released checkpoints under runs/ckpt/<dataset>/caption/. A freshly trained model produces 23 checkpoints. If only the released checkpoints are present, val.py evaluates those files. The test-set best mIoU summarizes this sweep over the released test set.

## Authors

Cheng He, Yunhang Shen, Sheng Lian, Jipeng Wu, Chunxu Yang, Fufeng Chen, Xuri Ge, and Fuhai Chen.

## Third-Party Notice

Third-party components retain their original licenses. The vendored `CLIP/` directory follows the original MIT license; see [CLIP/LICENSE](CLIP/LICENSE).

## Contact

For questions about the project, please contact [Cheng He](mailto:241027149@fzu.edu.cn).
