# TG-WSPIS

Official repository for **TG-WSPIS: Multi-Granular Text-Guided Weakly Supervised Pathology Image Segmentation**, accepted at the **2026 IEEE International Conference on Multimedia & Expo (ICME 2026)**.

> **Code coming soon.** The training and evaluation code will be released after it has been cleaned and documented.

[[Paper](https://zms618.github.io/papers/tg-wspis-icme-2026.pdf)] [[Poster](https://zms618.github.io/posters/tg-wspis-icme-2026.pdf)] [[Project Page](https://zms618.github.io/#publication-tg-wspis)]

## Overview

Pixel-level annotations for pathology image segmentation are expensive and time-consuming to obtain. Conventional weakly supervised approaches typically rely on image-level labels or generic class prompts, which provide limited information about heterogeneous cellular distributions.

TG-WSPIS introduces an image-specific, multi-granular text supervision paradigm for weakly supervised pathology image segmentation. Each image is paired with three complementary descriptions for every cell or tissue type:

- **Global proportion**, describing overall abundance;
- **Spatial distribution**, describing where the target appears;
- **Fused information**, jointly describing abundance and location.

![Overview of the TG-WSPIS framework](assets/method-overview.png)

The framework contains two central components:

1. **Pathology Multimodal Cell Consensus (PMCC)** provides soft, quantifiable alignment between pathology images and structured textual descriptions, capturing partial semantic agreement across cell types, locations, and abundance levels.
2. **Gaussian mutual-information collaborative learning** transfers complementary knowledge from the global-proportion and spatial-distribution branches to the fused branch, improving cross-granularity consistency and pseudo-mask quality.

The learned image-text alignment is converted into class-specific attention maps and refined pseudo-masks for downstream segmentation.

## Benchmarks

We construct two text-guided weakly supervised pathology segmentation benchmarks by augmenting public datasets with image-specific, multi-granular descriptions:

- **BCSS-T3G**, derived from BCSS;
- **WSSS4LUAD-T3G**, derived from WSSS4LUAD.

Both benchmarks use WSI-level data splits to prevent leakage between training, validation, and test sets.

## Main Results

TG-WSPIS achieves **76.79% mIoU on BCSS-T3G** and **75.35% mIoU on WSSS4LUAD-T3G**, outperforming the compared weakly supervised segmentation methods in the paper. A U-Net trained from TG-WSPIS pseudo-labels reaches **77.26% mIoU on BCSS-T3G**, indicating that the generated masks provide useful dense supervision.

Please refer to the paper for complete experimental settings, comparisons, ablations, and limitations.

## Authors

Cheng He, Yunhang Shen, Sheng Lian, Jipeng Wu, Chunxu Yang, Fufeng Chen, Xuri Ge, and Fuhai Chen.

## Citation

The BibTeX entry will be added when the official proceedings metadata becomes available.

## Release Plan

This repository currently hosts the project overview. We plan to add:

- training and evaluation code;
- data preparation and caption-generation instructions;
- configuration files and environment requirements;
- pretrained checkpoints, where permitted;
- benchmark access details and evaluation scripts.

## Contact

For questions about the project, please contact [Cheng He](mailto:241027149@fzu.edu.cn).

