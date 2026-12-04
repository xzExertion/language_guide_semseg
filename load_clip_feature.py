import os
import torch

def load_clip_anchor_feature(clip_model="ViT-B/16"):
    base_dir = "/gemini/code/Pointcept/clip_feature/"
    clip_anchor_path = os.path.join(base_dir, "scannet200_clip_anchor_feats_xz.pt")
    
    # 检查文件是否存在
    if not os.path.exists(clip_anchor_path):
        raise FileNotFoundError(f"CLIP anchor feature file not found: {clip_anchor_path}")
    
    try:
        # 加载特征
        clip_anchor_feature = torch.load(clip_anchor_path)
        
        # 验证加载的数据
        if clip_anchor_feature is None:
            raise ValueError("Loaded CLIP anchor feature is None")
        
        # 移动到 GPU
        if torch.cuda.is_available():
            clip_anchor_feature = clip_anchor_feature.cuda()
        else:
            print("Warning: CUDA not available, using CPU")
        
        # 打印成功信息和形状
        print(f"✓ Successfully loaded CLIP anchor features from {clip_anchor_path}")
        print(f"  Shape: {clip_anchor_feature.shape}")
        print(f"  Device: {clip_anchor_feature.device}")
        print(f"  Dtype: {clip_anchor_feature.dtype}")
        
        # 可选：验证期望的形状（根据你的注释，应该是 [13, 512]）
        expected_shape = (13, 512)
        if clip_anchor_feature.shape != expected_shape:
            print(f"Warning: Expected shape {expected_shape}, but got {clip_anchor_feature.shape}")
        
        return clip_anchor_feature
        
    except Exception as e:
        raise RuntimeError(f"Failed to load CLIP anchor features: {str(e)}")

load_clip_anchor_feature()
