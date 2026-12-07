"""
Tests for the scaling study (run from the repo root, one GPU):

    WANDB_MODE=offline python scripts/test_scaling.py [--sizes XS S B L] [--skip_data]

1. Parameter counts per size (Micro MAE, Macro pretraining model, 30-s probe, full-night probe).
2. Size 'B' state_dict keys / shapes identical to main's default models (git show main:models/factory.py).
3. Strict checkpoint chain per size, with the real loaders of pretrain_seq.py / finetune.py:
   Micro MAE ckpt -> Macro pretraining model -> full-night probe; Micro ckpt -> 30-s probe.
4. Forward / backward on real data at a small batch (bf16 autocast) for every model.
5. Nested data fractions (1% c 10% c 30% c 100%, >= 1 subject per split).
"""
import argparse
import os
import subprocess
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('WANDB_MODE', 'offline')

import numpy as np
import torch
import yaml

import models
from models.factory import MICRO_SIZES, MACRO_SIZES, arch_kwargs, width_scaled_lr
from train_utils import get_datasets, get_pretrain_datasets, subsample_subjects
import data.data_loader as data_loader

PT_SPLITS = ['shhs1', 'shhs2', 'kiss', 'kvss', 'mesa', 'mesa-val', 'mesa-te', 'mros1', 'mros1-val', 'mros1-te',
             'mros2', 'mros2-val', 'mros2-te']
MODS = ["EEG", "EOG", "ECG", "RESP", "EMG", "SaO2"]


def load_yaml(name):
    with open(os.path.join('configs', name + '.yaml')) as f:
        return yaml.safe_load(f)


def micro_cfg(size):
    cfg = load_yaml('PT_6mod_9ds_CL')
    cfg.update(micro_size=size, macro_size=size, use_shared=True, use_moe=True, use_revin=True)
    return cfg


def macro_cfg(size):
    cfg = load_yaml('PTseq_6mod_CL_full_night')
    cfg.update(micro_size=size, macro_size=size, pretrain_checkpoint=None)
    return cfg


def ft_cfg(size, full_night):
    cfg = load_yaml('FT_6mod_CL_full_night' if full_night else 'FT_6mod_CL')
    cfg.update(micro_size=size, macro_size=size, pretrain_checkpoint=None)
    return cfg


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build_micro_module(size):
    from pretrain import ConvMAE1d_Pretrain
    cfg = micro_cfg(size)
    cfg.setdefault('loss', 'MSE')
    return ConvMAE1d_Pretrain(cfg)


def build_macro_module(size):
    from pretrain_seq import ConvMAE1d_PretrainSeq
    from configs.global_cfg import TARGET_RESAMPLE
    cfg = macro_cfg(size)
    return ConvMAE1d_PretrainSeq(
        model_name=cfg['model_name'], num_classes=cfg['num_classes'], modalities=cfg['modalities'],
        num_experts=cfg['num_experts'], num_experts_per=cfg['num_experts_per'],
        sig_len=cfg['sig_len_target'] * TARGET_RESAMPLE, use_shared=True, use_moe=True,
        full_finetune=False, optimizer_name='AdamW', lr=width_scaled_lr(cfg, 'macro'),
        weight_decay=0.05, scheduler_name=cfg['scheduler_name'], num_epochs=cfg['num_epochs'],
        use_revin=True, patch_size=cfg['patch_size'], cfg=cfg)


def build_ft_module(size, full_night):
    from finetune import ConvMAE1d_Finetune
    from configs.global_cfg import TARGET_RESAMPLE
    cfg = ft_cfg(size, full_night)
    return ConvMAE1d_Finetune(
        model_name=cfg['model_name'], num_classes=cfg['num_classes'], modalities=cfg['modalities'],
        num_experts=cfg['num_experts'], num_experts_per=cfg['num_experts_per'], loss=cfg['loss'],
        class_weights=np.ones(cfg['num_classes']), sig_len=cfg['sig_len_target'] * TARGET_RESAMPLE,
        use_shared=True, use_moe=True, full_finetune=False, optimizer_name='AdamW', lr=cfg['lr'],
        weight_decay=1e-4, scheduler_name=cfg['scheduler_name'], num_epochs=cfg['num_epochs'],
        use_revin=True, ft_task='sleep_staging', patch_size=cfg['patch_size'],
        from_seq_pretrain=cfg.get('from_seq_pretrain', False), full_night=full_night, cfg=cfg)


def main_factory():
    """main's original models/factory.py as a module (for the 'B' identity check)."""
    src = subprocess.check_output(['git', 'show', 'main:models/factory.py'], text=True)
    mod = types.ModuleType('main_factory')
    exec(compile(src, 'main:models/factory.py', 'exec'), mod.__dict__)
    return mod


def same_state_dict(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    if list(sa.keys()) != list(sb.keys()):
        return False, f"keys differ: only new {sorted(set(sa) - set(sb))[:5]}, only main {sorted(set(sb) - set(sa))[:5]}"
    bad = [k for k in sa if sa[k].shape != sb[k].shape]
    return (not bad), (f"shape mismatches {bad[:5]}" if bad else f"{len(sa)} tensors identical keys/shapes")


def test_b_identity():
    mf = main_factory()
    common = dict(modalities=MODS, num_experts=4, num_experts_per=2, use_shared=True, use_moe=True,
                  use_revin=True, patch_size=50)
    ok_all = True
    pairs = [
        ('convmae1d_multi', dict(sig_len=6000, contrastive_training=True, koleo_training=True, mask_ratio=0.5), False),
        ('classification_multi', dict(sig_len=3000, ft_task='sleep_staging', num_classes=5), False),
        ('classification_multi_full_night', dict(sig_len=3000, num_classes=5, pretrain=True, demo_keys=['age', 'sex', 'bmi'],
                                                 cycle_len=180, use_transformer=False, bidi=True, simclr=False, dino=False), True),
        ('classification_multi_full_night', dict(sig_len=3000, ft_task='sleep_staging', num_classes=5, use_micro=False,
                                                 use_lstm=False, use_transformer=False, bidi=True), True),
    ]
    for name, kw, fn in pairs:
        torch.manual_seed(0)
        new = getattr(models, name)(**common, **kw, **arch_kwargs({'micro_size': 'B', 'macro_size': 'B'}, full_night=fn))
        torch.manual_seed(0)
        old = getattr(mf, name)(**common, **kw)
        ok, msg = same_state_dict(new, old)
        same_vals = ok and all(torch.equal(new.state_dict()[k], old.state_dict()[k]) for k in new.state_dict())
        print(f"[B == main] {name}{' (pretrain)' if kw.get('pretrain') else ''}: {'OK' if ok else 'FAIL'} ({msg}); "
              f"same init values with same seed: {same_vals}")
        ok_all &= ok
    return ok_all


def save_ckpt(module, path):
    torch.save({'state_dict': module.state_dict()}, path)


def real_batches(device):
    """Small real batches: Micro 60-s windows, Macro full nights (8: main's DGCL loss needs batch >= #cycles), SHHS1 30-s / full-night labelled."""
    root = 'datasets'
    cfg = {'modalities': MODS}
    out = {}
    mesa = get_datasets(['mesa'], cfg, root, ['train'])['train'][:12]
    shhs_tr = get_datasets(['shhs1'], cfg, root, ['train'])['train'][:2]
    shhs_val = get_datasets(['shhs1'], cfg, root, ['val'])['val'][:2]
    ld = data_loader.build_loader(root, shhs_tr + mesa[:2], batch_size=4, shuffle=True, num_workers=1,
                                  split='train', pretrain_micro=True, modalities=MODS, sig_len_target=60)
    out['micro'] = next(iter(ld))
    ld = data_loader.build_loader(root, mesa, batch_size=8, shuffle=False, sampler=None, num_workers=1, split='train',
                                  modalities=MODS, sig_len_target=30, full_night=True, pretrain_macro=True, seq_truncate=True)
    out['macro'] = next(iter(ld))
    ld = data_loader.build_loader(root, shhs_val, batch_size=8, shuffle=False, sampler=None, num_workers=1, split='val',
                                  modalities=MODS, sig_len_target=30, ft_task='sleep_staging')
    out['probe'] = next(iter(ld))
    ld = data_loader.build_loader(root, shhs_val, batch_size=2, shuffle=False, sampler=None, num_workers=1, split='val',
                                  modalities=MODS, sig_len_target=30, ft_task='sleep_staging', full_night=True, seq_truncate=False)
    out['fnprobe'] = next(iter(ld))
    return out


def to_dev(x, device):
    if isinstance(x, dict):
        return {k: to_dev(v, device) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.to(device)
    return x


def fwd_bwd(size, batches, device, tmpdir):
    res = {}
    ac = dict(device_type='cuda', dtype=torch.bfloat16)
    # Micro MAE
    mic = build_micro_module(size).to(device)
    inputs = to_dev(dict(batches['micro']), device)
    with torch.autocast(**ac):
        losses, moe_loss, contr, koleo, _, _, _ = mic(inputs)
        lw = mic.loss_weights
        loss = sum(losses[m] for m in inputs) / len(inputs) * lw['mae'] + lw['moe'] * moe_loss \
            + lw['contrastive'] * contr + lw['koleo'] * koleo
    loss.backward()
    res['micro_loss'] = float(loss)
    mic_ckpt = os.path.join(tmpdir, f'{size}_micro.ckpt')
    save_ckpt(mic, mic_ckpt)
    del mic
    # Macro pretraining (loads the Micro ckpt strictly)
    mac = build_macro_module(size).to(device)
    mac.load_pretrained(mic_ckpt)
    mac.configure_optimizers_freeze = None
    for p in mac.model.encoder.parameters():
        p.requires_grad = False
    for p in mac.model.fuser.parameters():
        p.requires_grad = False
    mac.train()
    inputs, _, mask, demo, _ = batches['macro']
    with torch.autocast(**ac):
        loss = mac(to_dev(dict(inputs), device), mask=mask.to(device), demo=to_dev(dict(demo), device))
    loss.backward()
    res['macro_loss'] = float(loss)
    res['macro_trainable'] = sum(p.numel() for p in mac.parameters() if p.requires_grad)
    mac_ckpt = os.path.join(tmpdir, f'{size}_macro.ckpt')
    save_ckpt(mac, mac_ckpt)
    del mac
    # Full-night probe (loads the Macro ckpt strictly)
    fn = build_ft_module(size, True).to(device)
    fn.load_pretrained(mac_ckpt)
    inputs, labels, mask, demo, _ = batches['fnprobe']
    with torch.autocast(**ac):
        pred = fn(to_dev(dict(inputs), device), mask=mask.to(device))
        m = mask.to(device)
        loss = torch.nn.functional.cross_entropy(pred[m].float(), labels.to(device)[m])
    loss.backward()
    res['fnprobe_loss'] = float(loss)
    del fn
    # 30-s probe (loads the Micro ckpt strictly)
    pr = build_ft_module(size, False).to(device)
    pr.load_pretrained(mic_ckpt)
    inputs, labels = batches['probe'][0], batches['probe'][1]
    with torch.autocast(**ac):
        pred = pr(to_dev(dict(inputs), device))
        loss = torch.nn.functional.cross_entropy(pred.float(), labels.to(device))
    loss.backward()
    res['probe_loss'] = float(loss)
    del pr
    torch.cuda.empty_cache()
    return res


def test_fractions():
    cfg = {'modalities': MODS}
    ok = True
    for ds in PT_SPLITS:
        subs = get_datasets([ds], cfg, 'datasets', ['train'])['train']
        prev = None
        sizes = []
        for f in [0.01, 0.1, 0.3, 1.0]:
            kept = subsample_subjects(subs, f, seed=0, key=ds)
            sizes.append(len(kept))
            exp = len(subs) if f >= 1 else max(1, int(round(f * len(subs))))
            ok &= len(kept) == exp and len(set(kept)) == len(kept)
            if prev is not None:
                ok &= set(prev) <= set(kept)
            prev = kept
        other_seed = subsample_subjects(subs, 0.1, seed=1, key=ds)
        print(f"[fraction] {ds:10s} n={len(subs):5d} kept 1/10/30/100% = {sizes}; seed1 10% overlap with seed0: "
              f"{len(set(other_seed) & set(subsample_subjects(subs, 0.1, seed=0, key=ds)))}/{len(other_seed)}")
    # get_pretrain_datasets is the path used by pretrain.py / pretrain_seq.py
    s10, c10 = get_pretrain_datasets(PT_SPLITS, {'modalities': MODS, 'data_fraction': 0.1, 'data_seed': 0}, 'datasets')
    s100, _ = get_pretrain_datasets(PT_SPLITS, {'modalities': MODS}, 'datasets')
    ok &= set(s10['train']) <= set(s100['train'])
    print(f"[fraction] nested and correctly sized: {ok}; 10% total {len(s10['train'])} / {len(s100['train'])}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', nargs='+', default=['XS', 'S', 'B', 'L'])
    ap.add_argument('--skip_data', action='store_true')
    ap.add_argument('--skip_fractions', action='store_true')
    args = ap.parse_args()
    device = torch.device('cuda')

    print("=== B identity vs main")
    ok_b = test_b_identity()

    print("=== parameter counts")
    for size in args.sizes:
        mic = build_micro_module(size)
        mac = build_macro_module(size)
        pr = build_ft_module(size, False)
        fn = build_ft_module(size, True)
        enc = n_params(pr.model.encoder) + n_params(pr.model.fuser) + (n_params(pr.model.revin) if hasattr(pr.model, 'revin') else 0)
        macro_only = sum(p.numel() for n, p in fn.model.named_parameters() if n.startswith(('proj.', 'sequence_encoder.')))
        print(f"[params] {size:2s}: Micro encoder (+fusion) {enc / 1e6:6.2f}M | Micro MAE (with decoders) {n_params(mic) / 1e6:6.2f}M | "
              f"Macro-Encoder {macro_only / 1e6:6.2f}M | Macro PT model {n_params(mac) / 1e6:6.2f}M | "
              f"30-s probe {n_params(pr) / 1e6:6.2f}M | full-night probe {n_params(fn) / 1e6:6.2f}M | "
              f"lr micro {width_scaled_lr(micro_cfg(size), 'micro'):.2e} macro {width_scaled_lr(macro_cfg(size), 'macro'):.2e}")
        del mic, mac, pr, fn

    if not args.skip_fractions:
        print("=== data fractions")
        test_fractions()

    if not args.skip_data:
        print("=== strict checkpoint chain + forward/backward on real data")
        batches = real_batches(device)
        print({k: (list(v[0].keys()) if isinstance(v, (list, tuple)) else list(v.keys())) for k, v in batches.items()})
        with tempfile.TemporaryDirectory() as tmp:
            for size in args.sizes:
                torch.manual_seed(0)
                r = fwd_bwd(size, batches, device, tmp)
                print(f"[chain+fwd/bwd] {size}: OK {r}")
    print("B identity OK" if ok_b else "B identity FAILED")


if __name__ == '__main__':
    main()
