"""
Per-split data census for the scaling study (CPU only; run from the repo root):

    python scripts/scaling_data_census.py [--out experiments/scaling/data_census.json] [--seeds 0]

For every pretraining split: training subjects, Micro 30-s windows (one sample per 30-s epoch,
Pretrain_Dataset), Macro full nights that Macro pretraining keeps (Seq_Dataset with pretrain_macro,
seq_truncate: > EPOCH_LEN_MIN epochs and valid age / sex / BMI), and the same for each data fraction.
It also loads the first and last sample of each split (Micro window, Macro night) to check the files.
"""
import argparse
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data.data_loader as data_loader
from train_utils import get_datasets, subsample_subjects

PT_SPLITS = ['shhs1', 'shhs2', 'kiss', 'kvss', 'mesa', 'mesa-val', 'mesa-te', 'mros1', 'mros1-val', 'mros1-te',
             'mros2', 'mros2-val', 'mros2-te']
MODS = ["EEG", "EOG", "ECG", "RESP", "EMG", "SaO2"]
FRACTIONS = [0.01, 0.1, 0.3, 1.0]


def census(root='datasets', seeds=(0,), check_items=True):
    out = {'splits': {}, 'fractions': {}}
    per_subject = {}
    for ds in PT_SPLITS:
        rec = {}
        try:
            subs = get_datasets([ds], {'modalities': MODS}, root, ['train'])['train']
            rec['subjects'] = len(subs)
            mic = data_loader.Pretrain_Dataset(root, subs, split='train', modalities=MODS, sig_len_target=60)
            m0 = MODS[0]
            info = mic.sig_info_dict[f'{ds}/{m0}/{mic.chn_grp_map[f"{ds}/{m0}"][0]}']['sig_info']
            n_win = {s: info[s]['pos'][1] - info[s]['pos'][0] for _, s in subs}
            rec['micro_windows'] = len(mic)
            assert sum(n_win.values()) == len(mic)
            # per-modality channel groups available
            rec['channels'] = {m: mic.chn_grp_map[f'{ds}/{m}'] for m in MODS}
            if check_items:
                for i in (0, len(mic) - 1):
                    x = mic[i]
                    assert all(x[m].shape[0] == 6000 for m in MODS), {m: tuple(x[m].shape) for m in MODS}
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                mac = data_loader.Seq_Dataset(root, subs, split='train', modalities=MODS, sig_len_target=30,
                                              pretrain_macro=True, seq_truncate=True)
            log = buf.getvalue()
            kept = set(s for _, s in mac.index_map)
            rec['macro_nights'] = len(kept)
            rec['macro_skipped_short'] = log.count('Sequence length < EPOCH_LEN_MIN')
            rec['macro_skipped_demo'] = sum(log.count(f'Warning: {k}') for k in ('Age is', 'Sex is', 'BMI is'))
            if check_items and len(mac):
                for i in (0, len(mac) - 1):
                    inputs, _, mask, demo, pid = mac[i]
                    assert all(inputs[m].shape[0] == mask.shape[0] * 3000 for m in MODS), {m: tuple(inputs[m].shape) for m in MODS}
            rec['status'] = 'ok'
            per_subject[ds] = (sorted(subs), n_win, kept)
        except Exception as e:  # report and continue
            rec['status'] = f'FAILED: {type(e).__name__}: {e}'
        out['splits'][ds] = rec
        print(ds, {k: v for k, v in rec.items() if k != 'channels'}, flush=True)

    for seed in seeds:
        for f in FRACTIONS:
            tot = {'subjects': 0, 'micro_windows': 0, 'macro_nights': 0, 'per_split': {}}
            for ds, (subs, n_win, kept) in per_subject.items():
                sel = subsample_subjects(subs, f, seed=seed, key=ds)
                r = {'subjects': len(sel), 'micro_windows': sum(n_win[s] for _, s in sel),
                     'macro_nights': sum(1 for _, s in sel if s in kept)}
                tot['per_split'][ds] = r
                for k in r:
                    tot[k] += r[k]
            out['fractions'][f'seed{seed}_f{f}'] = tot
            print(f'seed {seed} fraction {f}:', {k: v for k, v in tot.items() if k != 'per_split'}, flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/scaling/data_census.json')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--no_item_check', action='store_true')
    a = ap.parse_args()
    res = census(seeds=a.seeds, check_items=not a.no_item_check)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', a.out)
