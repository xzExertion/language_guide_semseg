"""
Misc Losses

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .builder import LOSSES
from typing import Optional, Sequence


from torch import Tensor
from torch import nn
from torch.nn import functional as F


@LOSSES.register_module()
class CrossEntropyLoss(nn.Module):
    def __init__(
        self,
        weight=None,
        size_average=None,
        reduce=None,
        reduction="mean",
        label_smoothing=0.0,
        loss_weight=1.0,
        ignore_index=-1,
    ):
        super(CrossEntropyLoss, self).__init__()
        weight = torch.tensor(weight).cuda() if weight is not None else None
      
        """
        #Gxz modify start
        if weight is None:
            pre_train_s3dis_weights = [1.0, 1.0, 1.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            print(f"Force loading manual class weights: {pre_train_s3dis_weights}")
            weight = torch.tensor(pre_train_s3dis_weights).float()

            
            #fine_tune_s3dis_weights = [1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            #weight = torch.tensor(fine_tune_s3dis_weights).float()
            #print(f"Force loading manual class weights: {fine_tune_s3dis_weights}")
        else:
            weight = torch.tensor(weight).float()
            
        if torch.cuda.is_available():
            weight = weight.cuda()
        #Gxz modfiy end
        """
       
        self.loss_weight = loss_weight
        self.loss = nn.CrossEntropyLoss(
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )

    def forward(self, pred, target):
        return self.loss(pred, target) * self.loss_weight


@LOSSES.register_module()
class SmoothCELoss(nn.Module):
    def __init__(self, smoothing_ratio=0.1):
        super(SmoothCELoss, self).__init__()
        self.smoothing_ratio = smoothing_ratio

    def forward(self, pred, target):
        eps = self.smoothing_ratio
        n_class = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, target.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = F.log_softmax(pred, dim=1)
        loss = -(one_hot * log_prb).total(dim=1)
        loss = loss[torch.isfinite(loss)].mean()
        return loss


@LOSSES.register_module()
class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.5, logits=True, reduce=True, loss_weight=1.0):
        """Binary Focal Loss
        <https://arxiv.org/abs/1708.02002>`
        """
        super(BinaryFocalLoss, self).__init__()
        assert 0 < alpha < 1
        self.gamma = gamma
        self.alpha = alpha
        self.logits = logits
        self.reduce = reduce
        self.loss_weight = loss_weight

    def forward(self, pred, target, **kwargs):
        """Forward function.
        Args:
            pred (torch.Tensor): The prediction with shape (N)
            target (torch.Tensor): The ground truth. If containing class
                indices, shape (N) where each value is 0≤targets[i]≤1, If containing class probabilities,
                same shape as the input.
        Returns:
            torch.Tensor: The calculated loss
        """
        if self.logits:
            bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        else:
            bce = F.binary_cross_entropy(pred, target, reduction="none")
        pt = torch.exp(-bce)
        alpha = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_loss = alpha * (1 - pt) ** self.gamma * bce

        if self.reduce:
            focal_loss = torch.mean(focal_loss)
        return focal_loss * self.loss_weight



@LOSSES.register_module()
class FocalLoss(nn.Module):
    def __init__(
        self, gamma=2.0, alpha=0.5, reduction="mean", loss_weight=1.0, ignore_index=-1
    ):
        """Focal Loss
        <https://arxiv.org/abs/1708.02002>`
        """
        super(FocalLoss, self).__init__()
        assert reduction in (
            "mean",
            "sum",
        ), "AssertionError: reduction should be 'mean' or 'sum'"
        assert isinstance(
            alpha, (float, list)
        ), "AssertionError: alpha should be of type float"
        assert isinstance(gamma, float), "AssertionError: gamma should be of type float"
        assert isinstance(
            loss_weight, float
        ), "AssertionError: loss_weight should be of type float"
        assert isinstance(ignore_index, int), "ignore_index must be of type int"
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index

    def forward(self, pred, target, **kwargs):
        """Forward function.
        Args:
            pred (torch.Tensor): The prediction with shape (N, C) where C = number of classes.
            target (torch.Tensor): The ground truth. If containing class
                indices, shape (N) where each value is 0≤targets[i]≤C−1, If containing class probabilities,
                same shape as the input.
        Returns:
            torch.Tensor: The calculated loss
        """
        # [B, C, d_1, d_2, ..., d_k] -> [C, B, d_1, d_2, ..., d_k]
        pred = pred.transpose(0, 1)
        # [C, B, d_1, d_2, ..., d_k] -> [C, N]
        pred = pred.reshape(pred.size(0), -1)
        # [C, N] -> [N, C]
        pred = pred.transpose(0, 1).contiguous()
        # (B, d_1, d_2, ..., d_k) --> (B * d_1 * d_2 * ... * d_k,)
        target = target.view(-1).contiguous()
        assert pred.size(0) == target.size(
            0
        ), "The shape of pred doesn't match the shape of target"
        valid_mask = target != self.ignore_index
        target = target[valid_mask]
        pred = pred[valid_mask]

        if len(target) == 0:
            return 0.0

        num_classes = pred.size(1)
        target = F.one_hot(target, num_classes=num_classes)

        alpha = self.alpha
        if isinstance(alpha, list):
            alpha = pred.new_tensor(alpha)
        pred_sigmoid = pred.sigmoid()
        target = target.type_as(pred)
        one_minus_pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
        focal_weight = (alpha * target + (1 - alpha) * (1 - target)) * one_minus_pt.pow(
            self.gamma
        )

        loss = (
            F.binary_cross_entropy_with_logits(pred, target, reduction="none")
            * focal_weight
        )
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.total()
        return self.loss_weight * loss



@LOSSES.register_module()
class DiceLoss(nn.Module):
    def __init__(self, smooth=1, exponent=2, loss_weight=1.0, ignore_index=-1):
        """DiceLoss.
        This loss is proposed in `V-Net: Fully Convolutional Neural Networks for
        Volumetric Medical Image Segmentation <https://arxiv.org/abs/1606.04797>`_.
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.exponent = exponent
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index

    def forward(self, pred, target, **kwargs):
        # [B, C, d_1, d_2, ..., d_k] -> [C, B, d_1, d_2, ..., d_k]
        pred = pred.transpose(0, 1)
        # [C, B, d_1, d_2, ..., d_k] -> [C, N]
        pred = pred.reshape(pred.size(0), -1)
        # [C, N] -> [N, C]
        pred = pred.transpose(0, 1).contiguous()
        # (B, d_1, d_2, ..., d_k) --> (B * d_1 * d_2 * ... * d_k,)
        target = target.view(-1).contiguous()
        assert pred.size(0) == target.size(
            0
        ), "The shape of pred doesn't match the shape of target"
        valid_mask = target != self.ignore_index
        target = target[valid_mask]
        pred = pred[valid_mask]

        pred = F.softmax(pred, dim=1)
        num_classes = pred.shape[1]
        target = F.one_hot(
            torch.clamp(target.long(), 0, num_classes - 1), num_classes=num_classes
        )

        total_loss = 0
        for i in range(num_classes):
            if i != self.ignore_index:
                num = torch.sum(torch.mul(pred[:, i], target[:, i])) * 2 + self.smooth
                den = (
                    torch.sum(
                        pred[:, i].pow(self.exponent) + target[:, i].pow(self.exponent)
                    )
                    + self.smooth
                )
                dice_loss = 1 - num / den
                total_loss += dice_loss
        loss = total_loss / num_classes
        return self.loss_weight * loss





import torch
import sys
import os
import pickle
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, '/gemini/code/Pointcept')
from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import VALID_CLASS_IDS_200 as VALID_IDS

@LOSSES.register_module()
class CW_FocalLoss(nn.Module):
    def __init__(
        self, gamma=2.0, alpha=0.5, reduction="mean", loss_weight=1.0, ignore_index=-1
    ):
        super(FocalLoss, self).__init__()
        assert reduction in ("mean", "sum"), "AssertionError: reduction should be 'mean' or 'sum'"
        assert isinstance(gamma, float), "AssertionError: gamma should be of type float"
        assert isinstance(loss_weight, float), "AssertionError: loss_weight should be of type float"
        assert isinstance(ignore_index, int), "ignore_index must be of type int"
        
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.NUM_LABELS = 200
        
       
        self.label_map = self.gen_label_dict()

        category_weights_path = "/gemini/code/Pointcept/clip_feature/scannet200_category_weights.pkl"
        weights_tensor = torch.ones(self.NUM_LABELS, dtype=torch.float32)
        if category_weights_path and os.path.isfile(category_weights_path):
            with open(category_weights_path, "rb") as input_file:
                weights_dict = pickle.load(input_file)
            for cat_id, cat_value in weights_dict.items():
                if cat_id > 0:
                    mapped_id = self.label_map[cat_id] 
                    weights_tensor[mapped_id] = cat_value
        self.register_buffer('category_weights', weights_tensor)
        #elif self.alpha is not None:
            #self.category_weights = torch.tensor(self.alpha)


    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.ndimension() > 2:
            # 假设 pred 是 (B, C, N) 或 (N, C)
            if pred.size(1) == self.NUM_LABELS: 
                # 标准形状 (N, C) 或 (B, C, L) -> 调整为 (N_total, C)
                pred = pred.transpose(1, -1).reshape(-1, self.NUM_LABELS)
            else:
                pred = pred.view(-1, self.NUM_LABELS)
                
            target = target.view(-1)
        
        target = target.long()
        
       
        valid_mask = target != self.ignore_index
        target = target[valid_mask]
        pred = pred[valid_mask]

        if len(target) == 0:
            return torch.tensor(0.0, device=pred.device)

        # 3. 计算 Log Softmax
        # log(p)
        log_probs = F.log_softmax(pred, dim=1) 
        
        # 4. 获取对应 Target 类别的 Log 概率 (log(p_t))
        # 我们可以直接使用 nll_loss(reduction='none') 来挑选出 target 对应的 log_prob
        # NLLLoss(x, y) = -x[y]
        # 所以 -NLLLoss = x[y] = log(p_t)
        ce_loss = F.nll_loss(
            log_probs, 
            target, 
            weight=None, # 这里先不加类别权重，后面手动加
            reduction='none'
        )
        
        # ce_loss 现在是 -log(p_t)
        pt = torch.exp(-ce_loss) # 得到 p_t
        if self.category_weights.device != target.device:
            self.category_weights = self.category_weights.to(target.device)
       
        if self.category_weights is not None:
            # 根据 target 索引取出对应的权重
            alpha = self.category_weights[target]
        else:
            alpha = 1.0
            
        # 6. 计算 Focal Loss 公式
        # Loss = - alpha * (1 - p_t)^gamma * log(p_t)
        # 也就是： alpha * (1 - p_t)^gamma * ce_loss
        focal_loss = alpha * ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


    def gen_label_dict(self):
        label_map = {}
        inverse_label_map = {}
        n_used = 0
        NUM_LABELS_SCANNET200 = 1358
        VALID_CLASS_IDS_200 = VALID_IDS
        IGNORE_LABELS = tuple(set(range(NUM_LABELS_SCANNET200)) - set(VALID_CLASS_IDS_200))    
        ignore_mask=-1
        for l in range(NUM_LABELS_SCANNET200):
            if l in IGNORE_LABELS:
                    label_map[l] = ignore_mask
            else:
                label_map[l] = n_used
                inverse_label_map[n_used] = l
                n_used += 1
        label_map[ignore_mask] = ignore_mask
        inverse_label_map[ignore_mask] = 0
        label_map = label_map
        inverse_label_map = inverse_label_map
        return label_map

