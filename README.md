# language_guide_semseg# Category-Adaptive Language-Guided Cross-Attention for Long-Tailed Point Cloud Semantic Segmentation

**Xiaozheng Gan, Chengtian Song, Lizhi Pan, Keyu Xu, and Mengqian Deng**

This framework uses language-derived category prototypes to refine point cloud features for long-tailed semantic segmentation. It builds on Point Transformer V3 (PTv3) and is evaluated on indoor ScanNet200 scenes and outdoor nuScenes-lidarseg scans.

## Method
![overall architeture](assert/main_image_1.png)

- **Category-adaptive semantic prototypes.** A frozen CLIP ViT-B/16 text encoder embeds frequency-specific prompt sets. Head and common classes use base prompts, while tail-class prompts emphasize 3D structure, geometry, or scanning context. Prompt embeddings are averaged and normalized to obtain one cached prototype per class.
- **Category-Aware Language-Guided Cross-Attention (CLGCA).** The module runs between the final PTv3 decoder stage and the linear segmentation head. Category prototypes query geometric features to refine voxel representations.
- **Long-tail adaptive optimization.** Training combines category-weighted focal loss, Lovász–Softmax loss, and an auxiliary semantic alignment loss. Inference uses cached text prototypes and maps voxel predictions back to the original points by inverse indexing. The auxiliary alignment branch is used during training only.

## Benchmark results

### ScanNet200 validation

| Method | Head mIoU (%) | Common mIoU (%) | Tail mIoU (%) | All mIoU (%) | All Recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PTv3 baseline | 56.5 | 30.1 | 19.3 | 35.3 | 46.0 |
| **Proposed framework** | **57.2** | **30.6** | **23.4** | **37.0** | **46.2** |

The framework improves overall and tail-category mIoU by 1.7 and 4.1 percentage points, respectively.

### nuScenes-lidarseg

| Method | mIoU over 16 classes (%) |
| --- | ---: |
| PTv3 baseline (Pointcept) | 80.32 |
| **Proposed framework** | **81.03** |

Both models are trained and evaluated under the same Pointcept protocol on nuScenes-lidarseg.

## Data and experimental setup

- **Datasets.** [ScanNet200](https://www.scan-net.org/) and [nuScenes-lidarseg](https://www.nuscenes.org/).
![scannet head ](assert/scannet200_wordcloud_1.png)
![scannet head ](assert/single_dataset_histogram.jpg)

# Class distribution of the 200 semantic categories in ScanNet200. Top: Per-class sample frequency illustrating the pronounced long-tailed imbalance across training observations. Bottom: Word cloud of the 200 categories colored according to the official Head (66), Common (68), and Tail (66) split. The scarcity of training observations for tail categories motivates incorporating category-level semantic priors to supplement geometric point features.

## Visualization Result
![Qualitative LiDAR segmentation results on scannet200](assert/result_1.png)


Qualitative semantic segmentation comparisons on ScanNet200 indoor scenes, rendered with the official ScanNet200 color palette. Compared with the Point Transformer V3 baseline, the proposed method achieves improved fine-grained semantic discrimination (e.g., for small objects and complex boundaries) and better preserves structural integrity.



