# language_guide_semseg# Category-Adaptive Language-Guided Cross-Attention for Long-Tailed Point Cloud Semantic Segmentation

**Xiaozheng Gan, Chengtian Song, Lizhi Pan, Keyu Xu, and Mengqian Deng**

This framework uses language-derived category prototypes to refine point cloud features for long-tailed semantic segmentation. It builds on Point Transformer V3 (PTv3) and is evaluated on indoor ScanNet200 scenes and outdoor nuScenes-lidarseg scans.

## Method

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
- **ScanNet200 optimization.** PyTorch, AdamW with weight decay of `0.05`, and OneCycleLR with cosine annealing and 5% warm-up. Peak learning rates are `0.006` for PTv3 and `0.0006` for the cross-modal modules.
- **ScanNet200 training budget.** 800 epochs with a total batch size of 24 across two NVIDIA A100 GPUs.
- **ScanNet200 loss settings.** The loss weights for category-weighted focal loss, Lovász–Softmax loss, and semantic alignment loss are `1.0`, `1.0`, and `0.5`, respectively. The focal focusing parameter is `2.0`.

<!-- Export the manuscript figures to PNG, commit them under assets/, and uncomment this section once the files are present.

## Visualization

![Qualitative point cloud segmentation results on ScanNet200](assets/scannet200_qualitative.png)

![Qualitative LiDAR segmentation results on nuScenes-lidarseg](assets/nuscenes_lidarseg_qualitative.png)

-->

## Code and checkpoints

Source code and pretrained models are planned for release in the [project repository](https://github.com/xzExertion/language_guide_semseg).

## Citation

```bibtex
@unpublished{gan_category_adaptive_language_guided,
  title  = {Category-Adaptive Language-Guided Cross-Attention for Long-Tailed Point Cloud Semantic Segmentation},
  author = {Gan, Xiaozheng and Song, Chengtian and Pan, Lizhi and Xu, Keyu and Deng, Mengqian},
  note   = {Manuscript}
}
```


This is the experimental log, where you can view my results. I will release the code promptly once the paper is accepted.
