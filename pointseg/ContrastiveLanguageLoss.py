

import os
import time
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import multiprocessing
from joblib import Parallel, delayed

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLanguageLoss0106(nn.Module):
    def __init__(
        self,
        config,
        num_labels,
        temperature=0.07,
        base_temperature=0.07,
        reduction='mean',
        feature_dim=512,
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 1e-7
        self.num_labels = num_labels

        # buffer 用于 uniform 负采样
        self.register_buffer("clip_candidates", torch.arange(num_labels, dtype=torch.long))

        self.register_buffer(
            "confusion_hist",
            torch.zeros((num_labels, num_labels), dtype=torch.long),
            persistent=False,
        )

        self.num_negative_samples = (
            config.num_negative_samples if config.num_negative_samples > -1 else num_labels
        )
        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight
        self.reduction = reduction

        # 负样本距离分块大小，默认 128，可通过 config 自定义
        self.neg_chunk_size = max(1, getattr(config, "contrast_neg_chunk_size", 128))

    # 计算逐点与参考向量集合之间的距离（返回 (n_points, n_refs)）
    def _pairwise_distance(self, feats, refs):
        # feats: (n, d), refs: (n, m, d)
        if self.config.representation_distance_type == "l2":
            diff = feats.unsqueeze(1) - refs
            dist = torch.sqrt(torch.clamp(diff.pow(2).sum(dim=-1), min=self.eps))
        elif self.config.representation_distance_type == "l1":
            diff = feats.unsqueeze(1) - refs
            dist = diff.sum(dim=-1)  # 与原实现保持一致（未取绝对值）
        elif self.config.representation_distance_type == "cos":
            feats_norm = F.normalize(feats, p=2, dim=1)
            refs_norm = F.normalize(refs, p=2, dim=2)
            sim = torch.bmm(
                feats_norm.unsqueeze(1), refs_norm.transpose(1, 2)
            ).squeeze(1)  # (n, m)
            dist = 1 - sim
        else:
            raise ValueError(
                f"Unsupported representation_distance_type={self.config.representation_distance_type}"
            )
        return dist

    def forward(self, features, labels, anchor_feats, preds=None):
        if features.dim() != 2:
            raise ValueError("`features` needs to be [n_points, feat_dim]")
        if labels.dim() != 1:
            raise NotImplementedError("Attribute-based sampling is not implemented.")

        device = features.device
        dtype = features.dtype
        n_points, feat_dim = features.shape

        # 处理 anchor feats 使其形状为 (num_labels, feat_dim)
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats[:, 0, :]
        if anchor_feats.dim() != 2:
            raise ValueError("`anchor_feats` must be of shape [num_labels, feat_dim].")
        if anchor_feats.size(0) != self.num_labels:
            raise ValueError("`anchor_feats` first dimension must equal `num_labels`.")

        if anchor_feats.device != device or anchor_feats.dtype != dtype:
            anchor_feats = anchor_feats.to(device=device, dtype=dtype)

        labels = labels.to(device)
        valid_mask = labels != self.ignore_label

        pos_distances = features.new_zeros(n_points)
        neg_distances = features.new_zeros(n_points)

        if valid_mask.any():
            unique_targets = labels[valid_mask].unique()

            for cls_id in unique_targets.tolist():
                cls_id = int(cls_id)
                cls_mask = labels == cls_id
                cls_points = features[cls_mask]
                if cls_points.numel() == 0:
                    continue

                # 正样本距离
                pos_anchor = anchor_feats[cls_id].view(1, 1, feat_dim).expand(
                    cls_points.size(0), 1, feat_dim
                )
                pos_dist = self._pairwise_distance(cls_points, pos_anchor).squeeze(1)
                pos_distances[cls_mask] = pos_dist

                # 负样本距离
                if self.num_negative_samples > 0:
                    if getattr(self.config, "clip_uniform_sampling", False):
                        candidates = self.clip_candidates[self.clip_candidates != cls_id]
                    else:
                        candidates = unique_targets[unique_targets != cls_id]
                    candidates = candidates.to(device=device)
                    if candidates.numel() == 0:
                        neg_distances[cls_mask] = 0.0
                        continue

                    rand_idx = torch.randint(
                        0,
                        candidates.size(0),
                        (cls_points.size(0), self.num_negative_samples),
                        device=device,
                        dtype=torch.long,
                    )
                    neg_indices = candidates[rand_idx]

                    distance_sum = cls_points.new_zeros(cls_points.size(0))
                    chunk_size = min(self.neg_chunk_size, self.num_negative_samples)

                    for start in range(0, self.num_negative_samples, chunk_size):
                        end = start + chunk_size
                        chunk_idx = neg_indices[:, start:end]  # (cls_points, chunk_len)
                        chunk_refs = anchor_feats.index_select(
                            0, chunk_idx.reshape(-1)
                        ).view(cls_points.size(0), -1, feat_dim)
                        distance_sum += self._pairwise_distance(cls_points, chunk_refs).sum(
                            dim=1
                        )

                    neg_distances[cls_mask] = distance_sum / float(self.num_negative_samples)
                else:
                    neg_distances[cls_mask] = 0.0

        pos_loss = F.relu(pos_distances - self.pos_thresh)
        neg_loss = F.relu(self.neg_thresh - neg_distances)

        pos_loss[~valid_mask] = 0.0
        neg_loss[~valid_mask] = 0.0

        if self.reduction == "mean":
            loss = pos_loss.mean() + neg_loss.mean() * self.neg_weight
        else:
            loss = pos_loss + neg_loss * self.neg_weight

        return loss, pos_loss, neg_loss


class HybridContrastiveLoss(nn.Module):
    def __init__(
        self, 
        config, 
        num_labels, 
        warmup_steps=2000,     # 预热步数（根据数据集大小调整）
        tail_power=0.5, 
        temperature=0.07,
        min_temp=0.03,
        reduction='mean'
    ):
        super().__init__()
        self.num_labels = num_labels
        self.warmup_steps = warmup_steps
        self.temperature = temperature
        self.min_temp = min_temp
        self.tail_power = tail_power
        self.ignore_label = getattr(config, 'ignore_label', -1)
        self.max_samples = getattr(config, 'max_contrast_samples', 20480)
        self.hard_k = getattr(config, 'Top_k', 5)

        # 步数计数器
        self.register_buffer("iter_count", torch.tensor(0))
        # 频率统计缓冲
        self.register_buffer("class_freq", torch.ones(num_labels))

    @torch.no_grad()
    def _update_freq(self, labels):
        mask = (labels != self.ignore_label) & (labels >= 0) & (labels < self.num_labels)
        if mask.sum() == 0: return
        bincount = torch.bincount(labels[mask], minlength=self.num_labels).float()
        # EMA 更新
        self.class_freq.mul_(0.99).add_(0.01 * bincount)

    def forward(self, features, labels, anchor_feats):
        self.iter_count += 1
        device = features.device

        # 1. 有效性筛选与采样
        mask = (labels != self.ignore_label) & (labels >= 0) & (labels < self.num_labels)
        valid_idx = torch.where(mask)[0]
        if len(valid_idx) == 0:
            return (features.sum() + anchor_feats.sum()) * 0, torch.tensor(0.0), torch.tensor(0.0)

        if len(valid_idx) > self.max_samples:
            valid_idx = valid_idx[torch.randperm(len(valid_idx), device=device)[:self.max_samples]]

        v_feat = F.normalize(features[valid_idx], dim=1)
        v_label = labels[valid_idx]
        
        # 确保 anchor 是 [C, D]
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats.squeeze(1)
        v_anchor = F.normalize(anchor_feats, dim=1)

        # 2. 计算相似度矩阵 [N, C]
        sim = torch.matmul(v_feat, v_anchor.T).float()
        
        # 3. 提取正负样本
        pos_sim = sim.gather(1, v_label.unsqueeze(1))
        
        label_mask = torch.zeros_like(sim, dtype=torch.bool).scatter_(1, v_label.unsqueeze(1), True)
        sim_neg = sim.masked_fill(label_mask, -1e9)
        hard_sim, _ = torch.topk(sim_neg, k=min(self.hard_k, self.num_labels-1), dim=1)

        logits = torch.cat([pos_sim, hard_sim], dim=1)

        
        if self.iter_count < self.warmup_steps:
            # 预热期：使用全局统一温度
            curr_temp = self.temperature
        else:
            
            self._update_freq(v_label)
            with torch.no_grad():
                # 归一化频率，计算每个样本的自适应温度
                freq = self.class_freq[v_label]
                freq = freq / (self.class_freq.max() + 1e-6)
                temp_scale = freq.pow(self.tail_power)
                curr_temp = (self.temperature * temp_scale).clamp(min=self.min_temp).unsqueeze(1)

       
        logits = logits / curr_temp
        target = torch.zeros(logits.size(0), dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, target)

        return loss, pos_sim.mean(), hard_sim.mean()




#2025.01.15 融合放在512维可用的版本de loss
class ContrastiveInfoLanguageLoss2(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, reduction='mean'):
        super().__init__()
        self.config = config
        self.num_labels = num_labels
        self.temperature = temperature
        self.reduction = reduction
        
        self.ignore_label = getattr(config, 'ignore_label', -1)

        #self.logit_scale = nn.Parameter(torch.ones([]) * 2.659)
        
        raw_samples = getattr(config, 'max_contrast_samples', 10240)
        self.max_samples = raw_samples if isinstance(raw_samples, int) else 10240
        self.hard_neg_weight = 1.0
        
        self.hard_k = getattr(config, 'Top_k', 5)            

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats: torch.Tensor):
        device = features.device
        # 注意：不再需要检查 features.dtype，因为我们会在下面统一转为 float32
        #temperature = torch.clamp(self.logit_scale.exp(), max=100)
        #logits = logits * temperature #

        # 1. 有效 mask
        mask = (labels != self.ignore_label) & (labels >= 0) & (labels < self.num_labels)
        valid_indices = torch.where(mask)[0]

        if len(valid_indices) == 0:
            # 返回零 Loss，保持梯度图完整
            loss = 0.0 * features.sum() + 0.0 * anchor_feats.sum()
            
            return loss, torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

        # 2. 子采样 (Subsampling)
        if len(valid_indices) > self.max_samples:
            perm = torch.randperm(len(valid_indices), device=device)[:self.max_samples]
            valid_indices = valid_indices[perm]

        valid_features = features[valid_indices]
        valid_labels = labels[valid_indices]
        n_samples = len(valid_features)

        # 3. anchor 处理 (确保 anchor 维度为 [num_labels, dim])
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats.squeeze(1) if anchor_feats.size(1) == 1 else anchor_feats[:, 0, :]

        # 4. 规范化与相似度计算
        valid_features = F.normalize(valid_features, dim=1)
        anchor_feats = F.normalize(anchor_feats, dim=1)
        
        # [N, num_labels]
        sim = torch.matmul(valid_features, anchor_feats.T) 

        # =========== 关键修改 ===========
        # 立即转为 float32。
        # 1. 解决 masked_fill 使用 -1e9 导致的溢出问题。
        # 2. 确保 pos_sim 和 hard_sim 数据类型一致，避免 cat 报错。
        sim = sim.float() 
        # ===============================

        # 5. 提取正样本相似度 (此时已经是 float32)
        pos_sim = sim.gather(1, valid_labels.unsqueeze(1)) # [N, 1]

        # 6. 屏蔽正样本类，提取 Top-K 负样本
        label_mask = torch.zeros_like(sim, dtype=torch.bool)
        label_mask.scatter_(1, valid_labels.unsqueeze(1), True)
        
        # 使用 Float32 的安全填充值
        fill_value = -1e9
        sim_neg = sim.masked_fill(label_mask, fill_value)

        actual_k = min(self.hard_k, self.num_labels - 1)
        hard_sim, _ = torch.topk(sim_neg, k=actual_k, dim=1) # [N, actual_k]

        # 7. 拼接 Logits
        # 正样本在第 0 列，负样本在后面
        logits = torch.cat([pos_sim, hard_sim], dim=1) # [N, actual_k + 1]

        # 8. 权重处理
        h_weight = float(self.hard_neg_weight) 
        
        if h_weight != 1.0:
            weights = torch.ones_like(logits)
            weights[:, 1:] = h_weight 
            logits = logits * weights

        # 9. 计算 Cross Entropy
        logits = logits / self.temperature
        
        # 目标 label 永远是 0 (因为我们将正样本放在了 logits 的第 0 列)
        target_labels = torch.zeros(n_samples, dtype=torch.long, device=device)
        
        loss = F.cross_entropy(logits, target_labels, reduction=self.reduction)

        return loss, pos_sim.mean(), hard_sim.mean()



#2025.01.15 融合放在64维可用的版本
class ContrastiveInfoLanguageLoss(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, reduction='mean'):
        super().__init__()
        self.config = config
        self.num_labels = num_labels
        self.temperature = temperature
        self.reduction = reduction
        
      
        self.ignore_label = getattr(config, 'ignore_label', -1)

       
        raw_samples = getattr(config, 'max_contrast_samples', 10240)
        self.max_samples = raw_samples if isinstance(raw_samples, int) else 10240
        self.hard_neg_weight=1.0

        
        self.hard_k = getattr(config, 'Top_k', 5)            


    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats: torch.Tensor):
        device = features.device
        dtype = features.dtype # 获取当前张量精度

        # 1. 有效 mask
        mask = (labels != self.ignore_label) & (labels >= 0) & (labels < self.num_labels)
        valid_indices = torch.where(mask)[0]

        if len(valid_indices) == 0:
            return features.new_zeros(1), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

        # 2. 子采样 (Subsampling)
        if len(valid_indices) > self.max_samples:
            perm = torch.randperm(len(valid_indices), device=device)[:self.max_samples]
            valid_indices = valid_indices[perm]

        valid_features = features[valid_indices]
        valid_labels = labels[valid_indices]
        n_samples = len(valid_features) # 这里定义样本数量

        # 3. anchor 处理 (确保 anchor 维度为 [num_labels, dim])
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats.squeeze(1) if anchor_feats.size(1) == 1 else anchor_feats[:, 0, :]

        # 4. 规范化与相似度计算
        valid_features = F.normalize(valid_features, dim=1)
        anchor_feats = F.normalize(anchor_feats, dim=1)
        sim = torch.matmul(valid_features, anchor_feats.T) # [N, num_labels]

        # 5. 提取正样本相似度
        pos_sim = sim.gather(1, valid_labels.unsqueeze(1)) # [N, 1]

        # 6. 屏蔽正样本类，提取 Top-K 负样本
        label_mask = torch.zeros_like(sim, dtype=torch.bool)
        label_mask.scatter_(1, valid_labels.unsqueeze(1), True)
        
        fill_value = -1e4 if dtype == torch.float16 else -1e9
        #sim_neg = sim.masked_fill(label_mask, fill_value)
        sim = sim.float()
        fill_value=-1e9
        sim_neg = sim.masked_fill(label_mask, fill_value)

        actual_k = min(self.hard_k, self.num_labels - 1)
        hard_sim, _ = torch.topk(sim_neg, k=actual_k, dim=1) # [N, actual_k]

        # 7. 拼接 Logits: 第 0 列是正样本，后面是难负样本
        logits = torch.cat([pos_sim, hard_sim], dim=1) # [N, actual_k + 1]

        # 8. 权重处理 (修复 TypeError 和 NameError)
        # 确保从 config 拿到的 weight 是 float
        h_weight = float(self.hard_neg_weight) 
        
        if h_weight != 1.0:
            # 创建权重矩阵 [N, actual_k + 1]
            weights = torch.ones_like(logits)
            # weights[:, 0] 是正样本权重，weights[:, 1:] 是负样本权重
            # 如果你想加强“推开”力度，通常是给负样本加权：
            weights[:, 1:] = h_weight 
            logits = logits * weights

        # 9. 计算 Cross Entropy
        logits = logits / self.temperature
        # 目标永远是 0，因为正样本在第 0 位
        target_labels = torch.zeros(n_samples, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, target_labels, reduction=self.reduction)

        return loss, pos_sim.mean(), hard_sim.mean()




class ContrastiveLanguageLoss(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean', feature_dim=64):
        super(ContrastiveLanguageLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 10e-5
        self.num_labels = num_labels
        # 将 candidates 注册为 buffer，自动处理 device 转换
        self.register_buffer('clip_candidates', torch.arange(num_labels))

        self.register_buffer('confusion_hist', torch.zeros((num_labels, num_labels)).long())
        self.num_negative_samples = config.num_negative_samples if config.num_negative_samples > -1 else num_labels

        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight
        self.top_k = config.constrast_topk if hasattr(config, 'constrast_topk') else 5

        self.reduction = reduction

    def feat_dist(self, A, B, target):
        # A: (n_points, feat_dim)
        # B: (n_points, num_samples, feat_dim)
        
        dist_type = self.config.representation_distance_type
        if dist_type == 'l2':
            if B.shape[1] > 0:
                # 使用 (A-B)^2 = A^2 + B^2 - 2AB 在点数多时更稳健，但此处直接减法更直观
                D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                loss = torch.sqrt(D2 + 1e-7)
            else:
                loss = A.new_zeros(A.shape[0])
        elif dist_type == 'l1':
            loss = (A.unsqueeze(1) - B).abs().sum(dim=-1)
        elif dist_type == 'cos':
            A_norm = F.normalize(A, p=2, dim=1).unsqueeze(1) # (N, 1, D)
            B_norm = F.normalize(B, p=2, dim=2).transpose(1, 2) # (N, D, K)
            # bmm 结果为 (N, 1, K) -> mean(-1) -> (N, 1) -> squeeze() -> (N)
            loss = 1 - torch.bmm(A_norm, B_norm).squeeze(1)
        else:
            raise ValueError(f"Unknown distance type: {dist_type}")

        # 这里的 target == ignore 处理
        loss = loss.clone() # 避免 inplace 修改可能导致的反向传播问题
        loss[target == self.ignore_label] = 0.
        return loss

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):
        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')

        point_num = features.shape[0]
        feat_dim = features.shape[1]
        device = features.device



        device = features.device
        dtype = features.dtype
        # 1. 预处理 anchor_feats
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats[:, 0, :].squeeze(1) # (num_labels, feat_dim)
        anchor_feats = anchor_feats.to(device=device, dtype=dtype)
       

        # 2. 初始化容器（修复了 FloatTensor 警告）
        # 使用 new_zeros 确保与 features 处于同一设备和数据类型
        pos_samples = features.new_zeros((point_num, 1, feat_dim))
        neg_samples = features.new_zeros((point_num, self.num_negative_samples, feat_dim))

        # 3. 矢量化填充正样本
        valid_mask = labels != self.ignore_label
        # 排除越界的 label (防御性编程)
        valid_mask = valid_mask & (labels >= 0) & (labels < self.num_labels)
        
        if valid_mask.any():
            # 一次性提取所有点的正样本 anchor
            pos_samples[valid_mask] = anchor_feats[labels[valid_mask]].unsqueeze(1)

            # 4. 矢量化填充负样本
            # 找到所有需要计算的点索引
            valid_inds = torch.where(valid_mask)[0]
            valid_labels = labels[valid_mask]

            # 构造采样概率矩阵
            if self.config.clip_uniform_sampling:
                # 均匀采样：从所有类别中排除当前类别
                probs = torch.ones((len(valid_labels), self.num_labels), device=device)
            else:
                # 仅从当前 batch 出现的类别中采样 (需根据逻辑调整，此处暂按全部类别演示)
                probs = torch.ones((len(valid_labels), self.num_labels), device=device)
            
            # 将正样本类别的概率设为 0，防止采样到正样本
            probs.scatter_(1, valid_labels.unsqueeze(1), 0.0)
            
            # 使用 multinomial 进行批量采样
            sampled_neg_indices = torch.multinomial(probs, self.num_negative_samples, replacement=True) # (N_valid, K)
            
            # 填充负样本
            neg_samples[valid_mask] = anchor_feats[sampled_neg_indices]

        # 5. 计算 Loss
        pos_dist = self.feat_dist(features, pos_samples, labels)
        neg_dist = self.feat_dist(features, neg_samples, labels)

        pos_loss = F.relu(pos_dist - self.pos_thresh)
        neg_loss_raw = F.relu(self.neg_thresh - neg_dist)

        if self.top_k < self.num_negative_samples:
            neg_loss_topk, _ = torch.topk(neg_loss_raw, self.top_k, largest=True, sorted=False)
            neg_loss = neg_loss_topk.mean(dim=1)
        else:
            neg_loss = neg_loss_raw.mean(dim=1)


        if self.reduction == 'mean':
            # 只对非 ignore 区域求平均
            n_valid = valid_mask.sum().clamp(min=1)
            loss = (pos_loss.sum() + neg_loss.sum() * self.neg_weight) / n_valid
        else:
            loss = pos_loss + neg_loss * self.neg_weight

        return loss, pos_loss, neg_loss



class ContrastiveLanguageLoss0115(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean', feature_dim=512):
        super(ContrastiveLanguageLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 1e-5
        self.num_labels = num_labels
        
        # 负样本采样逻辑在矩阵运算中变为mask操作
        self.num_negative_samples = config.num_negative_samples if config.num_negative_samples > -1 else num_labels
        
        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight
        self.reduction = reduction

        def feat_dist(self, A, B, target):
            # takes two feature vectors and compute the point_wise distances
            # A = (n_points, feat_dim)
            # B = (n_points, num_samples, feat_dim)
            # Add zero loss to ignore labels
            #   # Add zero loss to ignore labels

            if self.config.representation_distance_type == 'l2':  # L2 dist
                if B.shape[1] > 0:
                    D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                    loss = torch.sqrt(D2 + 1e-7).mean(1)
                else:
                    loss = torch.zeros((A.size()))
            elif self.config.representation_distance_type == 'l1':  # L1 dist
                loss = (A.unsqueeze(1) - B).sum(dim=-1).mean(1)
            elif self.config.representation_distance_type == 'cos':  # Cos/Dot product dist
                # Multiply for batches as points
                loss = 1 - torch.bmm(F.normalize(A, p=2, dim=1).unsqueeze(1),
                                    F.normalize(B, p=2, dim=2).transpose(1, 2)).mean(-1).squeeze()  # (n_points, 1, feat_dim) @ (n_points, feat_dim, num_samples) = (n_points, 1, num_samples)
            else:
                return None  # Will throw error as it is not allowed

            loss[target == self.ignore_label] = 0.
            return loss

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):
        """
        features: [N, C]
        labels: [N]
        anchor_feats: [L, C] (Total classes, e.g. 13)
        """
        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')
            
        # 0. 预处理 anchor
        # 假设 anchor_feats 是 [L, C] 或者 [1, L, C]
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats.squeeze(0) # 确保是 [L, C]

        # 1. 计算全量距离矩阵 [N, L]
        # 这一步只占用 N * 13 的显存，非常小
        dist_matrix = self.feat_dist(features, anchor_feats, labels)
        
        # 2. 准备 Mask
        # 有效的点 (非 ignore_label)
        valid_mask = (labels != self.ignore_label) & \
                     (labels >= 0) & \
                     (labels < self.num_labels)


        if torch.any(labels < 0) or torch.any(labels >= anchor_feats.shape[0]):
            print("🔥 Invalid labels detected!")
            print("labels min:", labels.min().item())
            print("labels max:", labels.max().item())
            print("num_classes:", anchor_feats.shape[0])
            raise RuntimeError("Label out of range")


        if not valid_mask.any():
            return torch.tensor(0.0, device=features.device, requires_grad=True), None, None
            
        features = features[valid_mask]
        labels = labels[valid_mask]
        dist_matrix = dist_matrix[valid_mask] # [N_valid, L]

       
        pos_indices = labels.view(-1, 1).long()
        pos_dist = dist_matrix.gather(1, pos_indices).squeeze(1) # [N]
        
       
        neg_dist_matrix = dist_matrix.clone()
        neg_dist_matrix.scatter_(1, pos_indices, 100.0) 
        loss_pos_val = F.relu(pos_dist - self.pos_thresh)
        loss_neg_matrix = F.relu(self.neg_thresh - neg_dist_matrix)
        
       
        if self.reduction == 'mean':
            l_pos = loss_pos_val.mean()
            num_neg_samples = loss_neg_matrix.numel() - labels.shape[0] 
            l_neg = loss_neg_matrix.sum() / (num_neg_samples + 1e-6)
            loss = l_pos + l_neg * self.neg_weight
        else:
            loss = loss_pos_val.sum() + loss_neg_matrix.sum() * self.neg_weight
            if loss > 1000:
                loss = loss / (labels.shape[0] + 1e-6)
            
        return loss, loss_pos_val.mean(), loss_neg_matrix.mean()


"""


class ContrastiveLanguageLoss(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean', feature_dim=512):
        super(ContrastiveLanguageLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 1e-5
        self.num_labels = num_labels
        
        if config.num_negative_samples > -1:
            self.num_negative_samples = config.num_negative_samples
        else:
            self.num_negative_samples = num_labels

        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight
        self.reduction = reduction

        # 辅助模块
        self.augment_categories = torch.empty(0)
        self.attributes = np.array(['A red ', 'A green ', 'A blue ', 'A yellow ', 'A dark ', 'A bright ', 'A big ', 'A small '])
        self.augment_probability = config.instance_augmentation_color_aug_prob
        self.projection_model = AttributeFittingModel(feature_dim, feature_dim, self.attributes.shape[0])

    def feat_dist(self, A, B, target):
        # A: [N, C], B: [N, K, C]
        if self.config.representation_distance_type == 'l2':
            if B.shape[1] > 0:
                D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                loss = torch.sqrt(D2 + 1e-7).mean(1)
            else:
                loss = torch.zeros(A.size(0), device=A.device)
        elif self.config.representation_distance_type == 'l1':
            loss = (A.unsqueeze(1) - B).sum(dim=-1).mean(1)
        elif self.config.representation_distance_type == 'cos':
            #loss = 1 - torch.bmm(F.normalize(A, p=2, dim=1, eps=1e-6).unsqueeze(1),F.normalize(B, p=2, dim=2, eps=1e-6).transpose(1, 2)).mean(-1).squeeze()  # (n_points, 1, feat_dim) @ (n_points, feat_dim, num_samples) = (n_points, 1, num_samples)

            A_norm = F.normalize(A, p=2, dim=1, eps=1e-6).unsqueeze(1)
            B_norm = F.normalize(B, p=2, dim=2, eps=1e-6).transpose(1, 2)
            sim = torch.bmm(A_norm, B_norm).squeeze(1) 
            sim = torch.clamp(sim, min=-1.0, max=1.0)
            loss = (1 - sim).mean(-1)
        else:
            raise ValueError("Unknown representation_distance_type")

        if target.dim() == 1:
            loss[target == self.ignore_label] = 0.
        return loss

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):
        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')

        device = features.device
        
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats[:, 0, :].squeeze()
        anchor_feats = anchor_feats.to(dtype=features.dtype, device=device)

        if device != self.augment_categories.device:
            self.augment_categories = self.augment_categories.to(device)
        if device != next(self.projection_model.parameters()).device:
            self.projection_model = self.projection_model.to(device)

        if labels.dim() == 1:
            SAMPLES_PER_CLASS = 8192
            
            unique_labels = labels.unique()
            sampled_indices_list = []

            for label in unique_labels:
                if label == self.ignore_label: continue
                
                # 找到当前类别的所有索引
                inds = (labels == label).nonzero(as_tuple=True)[0]
                
                if len(inds) > SAMPLES_PER_CLASS:
                    # 如果该类点多 (如墙面)，随机只取 1024 个
                    # randperm 保证了随机性
                    sub_inds = inds[torch.randperm(len(inds), device=device)[:SAMPLES_PER_CLASS]]
                else:
                    # 如果该类点少 (如开关)，全部保留！保证小物体精度不丢失
                    sub_inds = inds
                
                sampled_indices_list.append(sub_inds)
            
            if len(sampled_indices_list) > 0:
                sampled_indices = torch.cat(sampled_indices_list)
                
                # [关键] 更新 features 和 labels，只保留采样的点
                features = features[sampled_indices]
                labels = labels[sampled_indices]
                
                # 更新点数
                point_num = features.shape[0]
            else:
                # 极端情况：全是 ignore_label
                return torch.tensor(0.0, device=device, requires_grad=True), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)       
        if labels.dim() == 1:             
            num_classes = anchor_feats.size(0)         
            pos_samples = anchor_feats[labels.clamp(0, num_classes-1)].unsqueeze(1)           
            neg_indices = torch.randint(0, num_classes, (point_num, self.num_negative_samples), device=device)            
            collision_mask = (neg_indices == labels.unsqueeze(1))
            if collision_mask.any():
                neg_indices[collision_mask] = (neg_indices[collision_mask] + 1) % num_classes           
            neg_samples = anchor_feats[neg_indices]            
            pos_dist = self.feat_dist(features, pos_samples, labels)
            neg_dist = self.feat_dist(features, neg_samples, labels)
            pos_loss = F.relu(pos_dist - self.pos_thresh)
            neg_loss = F.relu(self.neg_thresh - neg_dist)
            loss = pos_loss.mean() + neg_loss.mean() * self.neg_weight            
        else:
             loss = torch.tensor(0.0, device=device, requires_grad=True)
             pos_loss = torch.tensor(0.0, device=device)
             neg_loss = torch.tensor(0.0, device=device)

        return loss, pos_loss, neg_loss
"""

"""
class ContrastiveLanguageLoss(nn.Module):

    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean', feature_dim=512):

        super(ContrastiveLanguageLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 10e-5
        self.num_labels = num_labels
        self.clip_candidates = np.arange(num_labels)

        self.register_buffer('confusion_hist', torch.zeros((num_labels, num_labels)).long())
        if config.num_negative_samples > -1:
            self.num_negative_samples = config.num_negative_samples
        else:
            self.num_negative_samples = num_labels

        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight

       
        self.reduction = reduction

        # The projection model that does the latent augmentation
        self.augment_categories = torch.empty(0)  # here we will store the category ids to be sampled for augmentation
        self.attributes = np.array(['A red ', 'A green ', 'A blue ', 'A yellow ', 'A dark ', 'A bright ', 'A big ', 'A small '])  # these are the allowed attributes
        self.augment_probability = config.instance_augmentation_color_aug_prob   # with this probability we will pick every instance to be augmented
        self.projection_model = AttributeFittingModel(feature_dim, feature_dim, self.attributes.shape[0])  # the pretrained model with the learned rotations as attributes

    def feat_dist(self, A, B, target):
        # takes two feature vectors and compute the point_wise distances
        # A = (n_points, feat_dim)
        # B = (n_points, num_samples, feat_dim)
        # Add zero loss to ignore labels

        if self.config.representation_distance_type == 'l2':  # L2 dist
            if B.shape[1] > 0:
                D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                loss = torch.sqrt(D2 + 1e-7).mean(1)
            else:
                loss = torch.zeros((A.size()))
        elif self.config.representation_distance_type == 'l1':  # L1 dist
            loss = (A.unsqueeze(1) - B).sum(dim=-1).mean(1)
        elif self.config.representation_distance_type == 'cos':  # Cos/Dot product dist
            # Multiply for batches as points
            #loss = 1 - torch.bmm(F.normalize(A, p=2, dim=1).unsqueeze(1),F.normalize(B, p=2, dim=2).transpose(1, 2)).mean(-1).squeeze()  # (n_points, 1, feat_dim) @ (n_points, feat_dim, num_samples) = (n_points, 1, num_samples)
            A_norm = F.normalize(A, p=2, dim=1).unsqueeze(1)
            B_norm = F.normalize(B, p=2, dim=2).transpose(1, 2)
            sim = torch.bmm(A_norm, B_norm).squeeze(1) 
            loss = (1 - sim).mean(-1)
        
        else:
            return None  # Will throw error as it is not allowed

        loss[target == self.ignore_label] = 0.
        return loss

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):

        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')

        # Push params to device after init
        if features.device != self.augment_categories.device:
            self.augment_categories = self.augment_categories.to(features.device)
        if features.device != next(self.projection_model.parameters()).device:
            self.projection_model = self.projection_model.to(features.device)

        point_num = features.shape[0]
        feat_dim = features.shape[1]

        # Init container for contrast tensors
        device = anchor_feats.device
        dtype = anchor_feats.dtype
        pos_samples = torch.zeros(point_num, 1, feat_dim, dtype=dtype, device=device)  
        neg_samples = torch.zeros(point_num, self.num_negative_samples, feat_dim, dtype=dtype, device=device)
        #pos_samples = torch.cuda.FloatTensor(point_num, 1, feat_dim).fill_(0)  # we have only 1 positive
        #neg_samples = torch.cuda.FloatTensor(point_num, self.num_negative_samples, feat_dim).fill_(0)  # but can sample multiple negatives
        chunk_size = 40960
        
        total_pos_loss = 0.0
        total_neg_loss = 0.0
        total_valid_samples = 0
        num_classes = anchor_feats.size(0)
        # Find feature samples for all labels


        for start_idx in range(0, point_num, chunk_size):
            end_idx = min(start_idx + chunk_size, point_num)
            chunk_len = end_idx - start_idx
            
            # [关键步骤] 切片! 只取一小块数据
            feat_chunk = features[start_idx:end_idx]  # [Chunk, 512]
            label_chunk = labels[start_idx:end_idx]   # [Chunk]

            if labels.dim() == 1:
                valid_mask = (label_chunk != self.ignore_label)

                safe_labels = label_chunk.clone()
                safe_labels[~valid_mask] = 0
                safe_labels[safe_labels >= num_classes] = 0 
                safe_labels = safe_labels.long()
                
                pos_samples = anchor_feats[safe_labels].unsqueeze(1)
                neg_indices = torch.randint(0, num_classes, (chunk_len, self.num_negative_samples), device=device)
                collision_mask = (neg_indices == safe_labels.unsqueeze(1))
                if collision_mask.any():
                    neg_indices[collision_mask] = (neg_indices[collision_mask] + 1) % num_classes
                
                neg_samples = anchor_feats[neg_indices]

                pos_dist = self.feat_dist(feat_chunk, pos_samples, label_chunk)
                neg_dist = self.feat_dist(feat_chunk, neg_samples, label_chunk)

                pos_loss_val = F.relu(pos_dist - self.pos_thresh)
                neg_loss_val = F.relu(self.neg_thresh - neg_dist)

                total_pos_loss += pos_loss_val[valid_mask].sum()
                total_neg_loss += neg_loss_val[valid_mask].sum()
                total_valid_samples += valid_mask.sum()

            else:  # In this case every target has a category and an attribute
                raise NotImplementedError("Currently only support labels.dim() == 1 (no attributes)")
           
        # Return weighted means
        if total_valid_samples > 0:
            avg_pos_loss = total_pos_loss / total_valid_samples
            avg_neg_loss = total_neg_loss / total_valid_samples
            
            loss = avg_pos_loss + avg_neg_loss * self.neg_weight
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            avg_pos_loss = torch.tensor(0.0, device=device)
            avg_neg_loss = torch.tensor(0.0, device=device)

        return loss, avg_pos_loss, avg_neg_loss
"""



"""



class ContrastiveLanguageLoss(nn.Module):
    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean', feature_dim=512):
        super(ContrastiveLanguageLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_label = config.ignore_label
        self.config = config
        self.eps = 1e-5
        self.num_labels = num_labels
        
        # 记录负样本数量
        if config.num_negative_samples > -1:
            self.num_negative_samples = config.num_negative_samples
        else:
            self.num_negative_samples = num_labels

        self.neg_thresh = config.contrast_neg_thresh
        self.pos_thresh = config.contrast_pos_thresh
        self.neg_weight = config.contrast_neg_weight
        self.reduction = reduction

        # 投影模型相关的属性 (保持不变，以备将来使用 latent augmentation)
        self.augment_categories = torch.empty(0)
        self.attributes = np.array(['A red ', 'A green ', 'A blue ', 'A yellow ', 'A dark ', 'A bright ', 'A big ', 'A small '])
        self.augment_probability = config.instance_augmentation_color_aug_prob
        self.projection_model = AttributeFittingModel(feature_dim, feature_dim, self.attributes.shape[0])

    def feat_dist(self, A, B, target):
        # A: [N, C]
        # B: [N, K, C]
        # 计算特征距离，保持原逻辑不变
        if self.config.representation_distance_type == 'l2':
            if B.shape[1] > 0:
                D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                loss = torch.sqrt(D2 + 1e-7).mean(1)
            else:
                loss = torch.zeros(A.size(0), device=A.device)
        elif self.config.representation_distance_type == 'l1':
            loss = (A.unsqueeze(1) - B).sum(dim=-1).mean(1)
        elif self.config.representation_distance_type == 'cos':
          
            A_norm = F.normalize(A, p=2, dim=1).unsqueeze(1)
            
            B_norm = F.normalize(B, p=2, dim=2).transpose(1, 2)
            
            sim = torch.bmm(A_norm, B_norm).squeeze(1) 
            loss = (1 - sim).mean(-1) 
        else:
            raise ValueError("Unknown representation_distance_type")

        # 将 ignore_label 的 loss 置为 0
        if target.dim() == 1:
            loss[target == self.ignore_label] = 0.
        return loss

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):
        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')

        device = features.device
        point_num, feat_dim = features.shape

        # -------------------------------------------------------------------------
        # 1. 预处理 Anchor 特征 (对齐设备与类型)
        # -------------------------------------------------------------------------
        if anchor_feats.dim() == 3:
            anchor_feats = anchor_feats[:, 0, :].squeeze()
        
        # 确保 dtype 一致
        anchor_feats = anchor_feats.to(dtype=features.dtype, device=device)

        # 同步辅助模块
        if device != self.augment_categories.device:
            self.augment_categories = self.augment_categories.to(device)
        if device != next(self.projection_model.parameters()).device:
            self.projection_model = self.projection_model.to(device)

      
        chunk_size = 50000 
        
        total_loss = 0.0
        total_pos_loss = 0.0
        total_neg_loss = 0.0
        total_valid_samples = 0
        
        # 主循环：分段处理
        for start_idx in range(0, point_num, chunk_size):
            end_idx = min(start_idx + chunk_size, point_num)
            
           
            feat_chunk = features[start_idx:end_idx]
            label_chunk = labels[start_idx:end_idx]
            chunk_len = end_idx - start_idx

            if labels.dim() == 1:
                # --- [A] 正样本采样 (Chunk) ---
                valid_mask = (label_chunk != self.ignore_label)
                
                # 安全索引处理
                safe_labels = label_chunk.clone()
                safe_labels[~valid_mask] = 0
                safe_labels[safe_labels >= anchor_feats.size(0)] = 0
                safe_labels = safe_labels.long()

                # 获取正样本: [B, 1, 512]
                pos_samples = anchor_feats[safe_labels].unsqueeze(1)

                # --- [B] 负样本采样 (Chunk) ---
                num_classes = anchor_feats.size(0)
                neg_indices = torch.randint(0, num_classes, (chunk_len, self.num_negative_samples), device=device)
                
                # 碰撞处理
                collision_mask = (neg_indices == safe_labels.unsqueeze(1))
                if collision_mask.any():
                    neg_indices[collision_mask] = (neg_indices[collision_mask] + 1) % num_classes
                
                neg_samples = anchor_feats[neg_indices]

                # --- [C] 计算当前块的 Loss ---
                # feat_dist 内部会处理 ignore_label (置为0)
                pos_dist = self.feat_dist(feat_chunk, pos_samples, label_chunk)
                neg_dist = self.feat_dist(feat_chunk, neg_samples, label_chunk)

                pos_loss_val = F.relu(pos_dist - self.pos_thresh)
                neg_loss_val = F.relu(self.neg_thresh - neg_dist)

                valid_pos_loss = pos_loss_val[valid_mask].sum()
                valid_neg_loss = neg_loss_val[valid_mask].sum()
                
                current_valid_count = valid_mask.sum()
                
               
                total_pos_loss += valid_pos_loss
                total_neg_loss += valid_neg_loss
                total_valid_samples += current_valid_count
                
            else:
                continue

       
        if total_valid_samples > 0:
            avg_pos_loss = total_pos_loss / total_valid_samples
            avg_neg_loss = total_neg_loss / total_valid_samples
            
            if self.reduction == 'mean':
                loss = avg_pos_loss + avg_neg_loss * self.neg_weight
            else:
                loss = total_pos_loss + total_neg_loss * self.neg_weight
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            avg_pos_loss = torch.tensor(0.0, device=device)
            avg_neg_loss = torch.tensor(0.0, device=device)

        return loss, avg_pos_loss, avg_neg_loss

"""


class ContrastiveLanguageCELoss(ContrastiveLanguageLoss):

    def __init__(self, config, num_labels, temperature=0.07, base_temperature=0.07, reduction='mean'):

        super(ContrastiveLanguageCELoss, self).__init__(config, num_labels, temperature, base_temperature, reduction)

        self.criterion = nn.CrossEntropyLoss(ignore_index=config.ignore_label, reduction=reduction)


    def feat_dist(self, A, B, target):

        if self.config.representation_distance_type == 'l2':
            if B.shape[1] > 0:
                D2 = (A.unsqueeze(1) - B).pow(2).sum(dim=-1)
                output = torch.sqrt(D2 + 1e-7)
            else:
                output = torch.zeros((A.size()))
        # Cos/Dot product dist
        elif self.config.representation_distance_type == 'cos':
            # Multiply for batches as points
            An = F.normalize(A, p=2, dim=1)
            output = torch.bmm(An.unsqueeze(1), B.transpose(1, 2)).squeeze()   # (n_points, 1, feat_dim) @ (n_points, feat_dim, num_samples) = (n_points, 1, num_samples)
        else:
            return None  # Will throw error as it is not allowed

        return output

    def forward(self, features: torch.Tensor, labels: torch.Tensor, anchor_feats, preds=None):

        if len(features.shape) != 2:
            raise ValueError('`features` needs to be [n_points, feat_dim]')

        point_num = features.shape[0]
        feat_dim = features.shape[1]

        # Calculate feature distance with all anchors
        br_anchors = F.normalize(anchor_feats, p=2, dim=1).unsqueeze(0).expand(point_num, self.num_labels, feat_dim)
        dist_outputs = self.feat_dist(features, br_anchors, labels)

        loss = self.criterion(dist_outputs, labels)

        return loss, torch.zeros(1), loss

class AttributeFittingModel(nn.Module):
    def __init__(self, inputSize, outputSize, num_attributes):
        super(AttributeFittingModel, self).__init__()

        self.input_size = inputSize
        self.output_size = outputSize
        self.num_attributes = num_attributes

        self.attr_linears = nn.ModuleList([nn.Linear(inputSize, outputSize) for i in range(num_attributes)])

    def forward(self, x):
        # x = num_cats x num_attrs x num_dims
        out = torch.cuda.FloatTensor(x.shape[0], self.num_attributes, self.output_size).fill_(0)  # type: torch.FloatTensor
        for i in range(len(self.attr_linears)):
            out[:, i, :] = self.attr_linears[i](x)

        return out

class AttributeFittingModel(nn.Module):
    def __init__(self, inputSize, outputSize, num_attributes):
        super(AttributeFittingModel, self).__init__()

        self.input_size = inputSize
        self.output_size = outputSize
        self.num_attributes = num_attributes

        self.attr_linears = nn.ModuleList([nn.Linear(inputSize, outputSize) for i in range(num_attributes)])

    def forward(self, x):
        # x = num_cats x num_attrs x num_dims
        out = torch.cuda.FloatTensor(x.shape[0], self.num_attributes, self.output_size).fill_(0)  # type: torch.FloatTensor
        for i in range(len(self.attr_linears)):
            out[:, i, :] = self.attr_linears[i](x)

        return out

