"""
Export the 100%-data scaling checkpoints (Micro + Macro) to safetensors for release.

The Micro-Encoder is frozen during Macro pretraining, so the Macro checkpoint already holds the exact
Micro weights: one file per size serves both `--task micro` and `--task macro_micro` in inference.py.
Kept: encoder.*, fuser.* (Micro-Encoder), sequence_encoder.*, proj.* (Macro-Encoder).
Dropped: pretraining-only heads (MAE decoders, contrastive head) and pos_embed buffers (rebuilt at load).

Sizes S and L are exported. Size B is not: inference.py loads
the main release (checkpoints/micro.safetensors, checkpoints/macro_micro.safetensors) for it.

    python scripts/export_scaling_safetensors.py          # -> checkpoints/sleepmami_{S,L}_macro_micro.safetensors
"""
import argparse
import json
import os

import torch
from safetensors.torch import save_file, load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = ['S', 'L']                                   # models.factory presets (B: main release)
KEEP = ('encoder.', 'fuser.', 'sequence_encoder.', 'proj.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_dir', default=os.path.join(ROOT, 'experiments', 'scaling'))
    ap.add_argument('--out_dir', default=os.path.join(ROOT, 'checkpoints'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for name in SIZES:
        micro = torch.load(os.path.join(args.exp_dir, f'sc_{name}_f100_s0_micro-final.ckpt'),
                           map_location='cpu', weights_only=False)['state_dict']
        macro = torch.load(os.path.join(args.exp_dir, f'sc_{name}_f100_s0_macro-final.ckpt'),
                           map_location='cpu', weights_only=False)['state_dict']
        sd = {}
        for k, v in macro.items():
            k = k[len('model.'):] if k.startswith('model.') else k
            if k.startswith(KEEP) and 'pos_embed' not in k:
                sd[k] = v.contiguous()
        # the Micro weights inside the Macro checkpoint must equal the Micro pretraining result
        for k, v in micro.items():
            kk = k[len('model.'):]
            if kk in sd:
                assert torch.equal(sd[kk], v), f'{name}: {kk} differs between Micro and Macro checkpoints'
        n_micro = sum(v.numel() for k, v in sd.items() if k.startswith(('encoder.', 'fuser.')))
        n_macro = sum(v.numel() for k, v in sd.items() if k.startswith(('sequence_encoder.', 'proj.')))
        meta = {'model': 'SleepMaMi', 'size': name, 'pretraining_data': '100%',
                'micro_params': str(n_micro), 'macro_params': str(n_macro)}
        out = os.path.join(args.out_dir, f'sleepmami_{name}_macro_micro.safetensors')
        save_file(sd, out, metadata=meta)
        back = load_file(out)
        assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd)
        print(f'{out}: {len(sd)} tensors, Micro {n_micro / 1e6:.1f}M + Macro {n_macro / 1e6:.1f}M, '
              f'{os.path.getsize(out) / 2**20:.0f} MiB  {json.dumps(meta)}')


if __name__ == '__main__':
    main()
