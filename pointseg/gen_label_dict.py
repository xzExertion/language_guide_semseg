"""
import torch
import sys
import os
sys.path.insert(0, '/gemini/code/Pointcept')
from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import VALID_CLASS_IDS_200 as VALID_IDS


VALID_CLASS_IDS_200 = VALID_IDS
#print(f"{VALID_CLASS_IDS_200}")
NUM_LABELS = 1358
IGNORE_LABELS = tuple(set(range(NUM_LABELS)) - set(VALID_CLASS_IDS_200))
ignore_mask=-1

label_map = {}
inverse_label_map = {}
n_used = 0
for l in range(NUM_LABELS):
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

NUM_LABELS -= len(IGNORE_LABELS)

print(f"label_map: {label_map}")
"""
import torch
import sys
import os
import pickle
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, '/gemini/code/Pointcept')
from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import VALID_CLASS_IDS_200 as VALID_IDS


class FocalLoss(nn.Module):
    def __init__(
        self, gamma=2.0, alpha=0.5, reduction="mean", loss_weight=1.0, ignore_index=-1
    ):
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
        
        self.category_weights = torch.ones(self.NUM_LABELS)
        self.label_map = self.gen_label_dict()

        category_weights_path = "/gemini/code/Pointcept/clip_feature/scannet200_category_weights.pkl"

        if category_weights_path and os.path.isfile(category_weights_path):
            with open(category_weights_path, "rb") as input_file:
                category_weights = pickle.load(input_file)
            print(f'Loaded category weights from {category_weights_path}')

            for cat_id, cat_value in category_weights.items():
                if cat_id > 0:
                    mapped_id = self.label_map[cat_id]  # 假设label_map已经初始化
                    self.category_weights[mapped_id] = cat_value

        elif self.alpha is not None:  # alpha 为 None 时不加载 pkl，直接用 alpha
            self.category_weights = torch.tensor(self.alpha)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.ndimension() > 2:
            N, C = pred.shape[:2]
            pred = pred.view(-1, C)
            target = target.view(-1)
        valid_mask = target != self.ignore_index
        target = target[valid_mask]
        pred = pred[valid_mask]
        if len(target) == 0:
            return torch.tensor(0.0, device=pred.device)
        num_classes = pred.size(1)
        target = F.one_hot(target, num_classes=num_classes).float()


        if self.category_weights is not None:
            weights = self.category_weights[target]
        else:
            weights = torch.ones_like(target)

        pred_sigmoid = torch.sigmoid(pred)
        one_minus_pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
        focal_weight = (weights * one_minus_pt.pow(self.gamma))

        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none") * focal_weight

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss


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

