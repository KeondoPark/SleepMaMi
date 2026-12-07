from functools import partial
import torch.nn as nn

from models.mae import MultiMaskedAutoencoderConv1d
from models.classification import ClassificationMultiConv1d, ClassificationMultiConv1dMamba
from models.transformer_modules import RMSNorm

# --------------------------------------------------------------------------- #
# Model size presets for the scaling study (Micro and Macro scaled together).
# 'B' is main's default architecture (the released SleepMaMi): Micro embed_dim
# [32, 64, 128, 384], depth [4, 4], Macro seq_dim 512, seq_depth 1.
#   embed_dim: [conv stage 1, conv stage 2, lower private, higher private / shared]
#   specific_depth: private encoder depth [lower, higher]
#   depth: shared encoder depth per stage
# Each width in embed_dim[2:] must be divisible by num_heads with an even head dim (RoPE).
# --------------------------------------------------------------------------- #
MICRO_SIZES = {
    'XS': dict(embed_dim=[16, 32, 64, 192], specific_depth=[2, 1], depth=[4, 2], num_heads=4, fusion_heads=4, fusion_depth=2),
    'S': dict(embed_dim=[32, 64, 128, 256], specific_depth=[2, 2], depth=[4, 2], num_heads=8, fusion_heads=8, fusion_depth=2),
    'B': dict(embed_dim=[32, 64, 128, 384], specific_depth=[2, 2], depth=[4, 4], num_heads=8, fusion_heads=8, fusion_depth=4),
    'L': dict(embed_dim=[32, 64, 192, 576], specific_depth=[2, 3], depth=[4, 6], num_heads=12, fusion_heads=12, fusion_depth=4),
}
MACRO_SIZES = {
    'XS': dict(seq_dim=128, seq_depth=1),
    'S': dict(seq_dim=256, seq_depth=1),
    'B': dict(seq_dim=512, seq_depth=1),
    'L': dict(seq_dim=1024, seq_depth=2),
}
# Reference widths for learning-rate scaling (the configs' `lr` is the one tuned for size 'B').
MICRO_REF_WIDTH = MICRO_SIZES['B']['embed_dim'][-1]
MACRO_REF_WIDTH = MACRO_SIZES['B']['seq_dim']


def micro_size_kwargs(cfg):
    """Micro-Encoder size from cfg: `micro_size` preset (default 'B') updated by `micro_arch` overrides."""
    cfg = cfg or {}
    kw = dict(MICRO_SIZES[cfg.get('micro_size', 'B')])
    kw.update(cfg.get('micro_arch', {}) or {})
    return kw


def macro_size_kwargs(cfg):
    """Macro-Encoder size from cfg: `macro_size` preset (default 'B') updated by `macro_arch` overrides."""
    cfg = cfg or {}
    kw = dict(MACRO_SIZES[cfg.get('macro_size', 'B')])
    kw.update(cfg.get('macro_arch', {}) or {})
    return kw


def arch_kwargs(cfg, full_night=False):
    """
    Size kwargs for the model builders below. The same size keys must be used in every
    stage (Micro pretraining, Macro pretraining, probing) so that checkpoints match.
    full_night: also include the Macro-Encoder size (classification_multi_full_night).
    """
    kw = micro_size_kwargs(cfg)
    if full_night:
        kw.update(macro_size_kwargs(cfg))
    return kw


def width_scaled_lr(cfg, stage):
    """
    Learning rate scaled inversely with model width (AdamW, lr ~ 1/width), relative to size 'B'.
    `cfg['lr']` is the LR tuned for 'B'; set `lr_width_scaling: False` to use it unchanged.
    stage: 'micro' (Micro pretraining) or 'macro' (Macro pretraining).
    """
    lr = float(cfg['lr'])
    if not cfg.get('lr_width_scaling', True):
        return lr
    if stage == 'micro':
        width, ref = micro_size_kwargs(cfg)['embed_dim'][-1], MICRO_REF_WIDTH
    elif stage == 'macro':
        width, ref = macro_size_kwargs(cfg)['seq_dim'], MACRO_REF_WIDTH
    else:
        raise ValueError(stage)
    return lr * ref / width


def inherit_size_keys(cfg, pretrain_cfg):
    """Copy the size keys of the upstream (pretraining) config into `cfg` when `cfg` does not set them."""
    for k in ('micro_size', 'macro_size', 'micro_arch', 'macro_arch'):
        if k not in cfg and pretrain_cfg and k in pretrain_cfg:
            cfg[k] = pretrain_cfg[k]
    return cfg


def _micro_defaults(kwargs):
    base = dict(MICRO_SIZES['B'])
    base.update(fusion_method='cross_attn', mlp_ratio=4, norm_layer=partial(RMSNorm, eps=1e-8), pos_enc='rope')
    base.update(kwargs)
    return base


def convmae1d_multi(**kwargs):
    kwargs = _micro_defaults(dict(decoder_embed_dim=64, decoder_depth=2, decoder_num_heads=4, **kwargs))
    return MultiMaskedAutoencoderConv1d(**kwargs)


def classification_multi(**kwargs):
    for k in MACRO_SIZES['B']:
        kwargs.pop(k, None)
    return ClassificationMultiConv1d(**_micro_defaults(kwargs))


def classification_multi_full_night(**kwargs):
    base = dict(MACRO_SIZES['B'])
    base.update(kwargs)
    return ClassificationMultiConv1dMamba(**_micro_defaults(base))
