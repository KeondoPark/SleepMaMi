import os, sys
import numpy as np
from tqdm import tqdm

BASE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets')

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', default='physionet_2018/signals_MAE_processed', help='Physionet 2018 raw data location')
parser.add_argument('--output_dir', default='physionet_2018/mmap_signals_MAE_processed', help='mmap save path')

cfg = parser.parse_args()

os.makedirs(os.path.join(BASE_PATH, cfg.output_dir), exist_ok=True)

mmap_dict = {}

for chn_grp in os.listdir(os.path.join(BASE_PATH, cfg.data_dir)):
    for chn in os.listdir(os.path.join(BASE_PATH, cfg.data_dir, chn_grp)):
        print(f"Processing {chn_grp}/{chn}")
        os.makedirs(os.path.join(BASE_PATH, cfg.output_dir, chn_grp), exist_ok=True)
        mmap_path = os.path.join(BASE_PATH, cfg.output_dir, chn_grp, f'{chn}.mmap')        
        signals = []
        for sig in tqdm(sorted(os.listdir(os.path.join(BASE_PATH, cfg.data_dir, chn_grp, chn)))):
            signal_path = os.path.join(BASE_PATH, cfg.data_dir, chn_grp, chn, sig)            
            signal = np.load(signal_path)
            signals.append(signal)
        signals_cat = np.concatenate(signals, axis=0).astype(np.float32)
        data = np.memmap(mmap_path, dtype=np.float32, mode='w+', shape=signals_cat.shape)
        data[:] = signals_cat
        data.flush()