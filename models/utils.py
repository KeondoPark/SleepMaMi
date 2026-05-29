# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# Position embedding utils
# --------------------------------------------------------

import numpy as np
import torch
from lifelines.utils import concordance_index
import math
from torchmetrics import Metric, MetricCollection
from torchmetrics.utilities import dim_zero_cat
from torch.optim.lr_scheduler import StepLR, _LRScheduler


# --------------------------------------------------------
# 2D sine-cosine position embedding
# References:
# Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
# MoCo v3: https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

def get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    # grid = grid.reshape([2, 1, grid_size, grid_size])
    grid = np.arange(grid_size, dtype=np.float32)
    grid = grid.reshape([1, 1, grid_size])
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


# --------------------------------------------------------
# Interpolate position embeddings for high-resolution
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(model, checkpoint_model):
    if 'pos_embed' in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model['pos_embed']
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        # height (== width) for the new position embedding
        new_size = int(num_patches ** 0.5)
        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model['pos_embed'] = new_pos_embed


def flip_padded_sequences(batch, mask):
    """
    Flips the valid part of each sequence in a padded batch, keeping pads at the end.
    
    Args:
        batch (Tensor): Input tensor of size (B, L).
        lengths (Tensor, optional): Lengths of size (B,). If None, calc from mask.
        padding_value (int): Value used for padding.
        
    Returns:
        Tensor: The flipped batch.
    """
    B, L, D = batch.shape
    device = batch.device
    
    # 1. Get Sequence Lengths
    lengths = mask.sum(dim=1).long()
    
    # 2. Generate Index Grid
    # Shape: (L,) -> [0, 1, 2, ..., L-1]
    range_tensor = torch.arange(L, device=device)
    
    # Expand to (B, L)
    # [[0, 1, ...], [0, 1, ...], ...]
    idx_grid = range_tensor.unsqueeze(0).expand(B, L)
    
    # 3. Calculate "Inverse" Indices for valid positions
    # If len=3, indices [0, 1, 2] should become [2, 1, 0]
    # Formula: flipped_index = (Length - 1) - current_index
    lens_expanded = lengths.unsqueeze(1)
    flipped_indices = (lens_expanded - 1) - idx_grid
    
    # 4. Create the final Gather Indices
    # We only want to use the flipped indices where the data is valid.
    # Where it is padding, we keep the original index (so we just gather the 0s back).
    mask = idx_grid < lens_expanded
    
    # Use torch.where: if valid, use flipped_indices, else use original idx_grid
    gather_indices = torch.where(mask, flipped_indices, idx_grid)
    
    # 5. Gather
    result = torch.gather(batch, 1, gather_indices.unsqueeze(-1).repeat(1, 1, D))
    
    return result


def cox_ph_loss(hazards, event_times, is_event):
    # Sort event times and get corresponding indices for sorting other tensors
    event_times, sorted_idx = event_times.sort(dim=0, descending=True)
   

    # Make gathering robust: if sorted_idx is 1D and hazards/is_event are 2D,
    # use advanced indexing; otherwise fall back to gather which requires
    # the index tensor to have the same number of dimensions as input.
    if sorted_idx.dim() == 1 and hazards.dim() == 2:
        hazards = hazards[sorted_idx]
        is_event = is_event[sorted_idx]
    else:
        hazards = hazards.gather(0, sorted_idx)
        is_event = is_event.gather(0, sorted_idx)

    log_cumulative_hazard = torch.logcumsumexp(hazards.float(), dim=0)

    # Calculate losses for all labels simultaneously
    losses = (hazards - log_cumulative_hazard) * is_event
    losses = -losses  # Negative for maximization

    # Average loss per label
    label_loss = losses.sum(dim=0) / (is_event.sum(dim=0) + 1e-9)  # Avoid division by zero

    # Average across labels
    total_loss = label_loss.mean()

    return total_loss


def c_index_torch(scores, event_times, is_event):    
    return float(concordance_index(event_times, -scores, is_event))



class CIndex(Metric):
    def __init__(self, num_classes=6, **kwargs):
        super().__init__(**kwargs)
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("event_time", default=[], dist_reduce_fx="cat")
        self.add_state("is_event", default=[], dist_reduce_fx="cat")
        self.num_classes = num_classes

    def update(self, score, t, e) -> None:
        self.scores.append(score)
        self.event_time.append(t)
        self.is_event.append(e)

    def compute(self):

        # parse inputs
        # Convert to float32 before numpy() since numpy doesn't support BFloat16
        scores = dim_zero_cat(self.scores).detach().cpu().float().numpy()
        event_time = dim_zero_cat(self.event_time).detach().cpu().float().numpy()
        is_event = dim_zero_cat(self.is_event).detach().cpu().float().numpy()
        
        from lifelines.utils import concordance_index
        cindex = []
        for i in range(self.num_classes):
            try:
                c = concordance_index(event_time[:,i], -scores[:,i], is_event[:,i])
                cindex.append(c)
            except (ZeroDivisionError, ValueError):
                # Not enough admissible pairs (common during sanity check or with small batches)
                # Return 0.5 (random predictor) as default
                cindex.append(0.5)
        return torch.tensor(cindex)
    
class AUROC(Metric):
    def __init__(self, num_classes=6, **kwargs):
        super().__init__(**kwargs)
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("event_time", default=[], dist_reduce_fx="cat")
        self.add_state("is_event", default=[], dist_reduce_fx="cat")
        self.num_classes = num_classes
        self.measure_date = 365 * 6 # at 6 years

    def update(self, score, t, e) -> None:
        self.scores.append(score)
        self.event_time.append(t)
        self.is_event.append(e)

    def compute(self):

        # parse inputs
        # Convert to float32 before numpy() since numpy doesn't support BFloat16
        scores = dim_zero_cat(self.scores).detach().cpu().float().numpy()
        event_time = dim_zero_cat(self.event_time).detach().cpu().float().numpy()
        is_event = dim_zero_cat(self.is_event).detach().cpu().float().numpy()
        
        from sklearn.metrics import roc_auc_score, roc_curve
        # auroc = []
        # # For each disease, calculate AUROC
        # for i in range(self.num_classes):
        #     y_true = (event_time[:,i] <= self.measure_date).astype(int)
        #     y_scores = scores[:,i]
        #     try:
        #         c = roc_auc_score(y_true, y_scores)
        #         auroc.append(c)
        #     except (ZeroDivisionError, ValueError):
        #         # Not enough admissible pairs (common during sanity check or with small batches)
        #         # Return 0.5 (random predictor) as default
        #         auroc.append(0.5)
        # return torch.tensor(auroc)
        auroc = []
        # For each disease, calculate AUROC at 6-year follow-up (time-dependent)
        for i in range(self.num_classes):
            # Filter out zero times (invalid entries)
            valid_mask = event_time[:, i] > 0
            if valid_mask.sum() < 2:
                auroc.append(0.5)
                continue
            
            valid_scores = scores[valid_mask, i]
            valid_times = event_time[valid_mask, i]
            valid_events = is_event[valid_mask, i]
            
            # Time-dependent AUROC at measure_date:
            # - Samples with event before measure_date: y=1
            # - Samples with no event and observed until after measure_date: y=0
            # - Samples with censoring before measure_date: excluded (potentially informative censoring)
            
            # Consider only samples observed until measure_date
            observed_mask = valid_times >= self.measure_date
            # Or event occurred before measure_date
            event_before_mask = valid_events == 1
            
            # Use all samples with valid time info for AUROC
            # y_true: 1 if event before measure_date, 0 otherwise
            y_true = (valid_events == 1) & (valid_times <= self.measure_date)
            y_true = y_true.astype(int)
            y_scores = valid_scores
            
            try:
                # Check if there's variation in labels
                if len(np.unique(y_true)) < 2:
                    auroc.append(0.5)
                else:
                    c = roc_auc_score(y_true, y_scores)
                    auroc.append(c)
            except (ZeroDivisionError, ValueError) as e:
                # Not enough admissible pairs
                auroc.append(0.5)
        return torch.tensor(auroc)
    

def get_layer_decay_param_groups(model, base_lr, weight_decay, layer_decay):
    """
    Create parameter groups with layer-wise learning rate decay.
    Args:
        model: The model whose parameters are grouped.
        base_lr: Base learning rate.
        weight_decay: Weight decay for regularization.
        layer_decay: Layer decay factor (e.g., 0.75).
    Returns:
        A list of parameter groups for the optimizer.
    """
    param_groups = []
    num_layers = len(list(model.children()))  # Number of layers in the model

    for i, layer in enumerate(model.children()):
        scale = layer_decay ** (num_layers - i - 1)  # Scale learning rate for this layer
        for param in layer.parameters():
            if param.requires_grad:
                param_groups.append({
                    'params': param,
                    'lr': base_lr * scale,
                    'weight_decay': weight_decay
                })

    return param_groups

class WarmupCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, warmup_steps, max_steps, eta_min=1e-8, last_epoch=-1):
        """
        Step-based Warmup Cosine Annealing Learning Rate Scheduler.

        Args:
            optimizer: The optimizer for which to schedule the learning rate.
            warmup_steps: Number of steps for the warmup phase.
            max_steps: Total number of steps for the scheduler.
            eta_min: Minimum learning rate at the end of the schedule.
            last_epoch: The index of the last epoch (default: -1).
        """
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.eta_min = eta_min
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup phase
            return [base_lr * (self.last_epoch + 1) / self.warmup_steps for base_lr in self.base_lrs]
        else:
            # Cosine annealing phase
            progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            return [self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2 for base_lr in self.base_lrs]