"""
Model-size x data-size scaling study runner (run from the repo root).

For one (size, fraction, seed) it writes the configs and runs, skipping every stage whose output exists:
  1. micro   : Micro pretraining  (pretrain.py,     PT_6mod_9ds_CL on the 13 PTseq splits)  -> <name>_micro-final.ckpt
  2. macro   : Macro pretraining  (pretrain_seq.py, PTseq_6mod_CL_full_night)               -> <name>_macro-final.ckpt
  3. fnprobe : SHHS1 full-night linear probe on Micro + Macro (FT_6mod_CL_full_night)      -> <name>_fnprobe-results.json
  4. mprobe  : SHHS1 Micro-only 30-s linear probe (FT_6mod_CL)                             -> <name>_mprobe-results.json
and collects all results into experiments/scaling/results_summary.json.

    WANDB_MODE=offline python scripts/scaling.py --size B --fraction 100 --seed 0
    python scripts/scaling.py --collect          # only collect the results
    python scripts/scaling.py --size S --fraction 1 --dry_run   # write configs, print the plan

Budget: every fraction trains for the optimizer steps of 100% data (Micro 3 epochs, Macro 4 epochs at 100%,
counted from experiments/scaling/data_census.json); the LR schedule spans those steps, smaller fractions
repeat their data. Data fractions are nested per split (same subjects for Micro and Macro); the probes
always use the full SHHS1 train / val / test splits. LRs: the main configs' values for size 'B',
scaled ~ 1/width for the other sizes (pretraining only; probes use main's probe LR).
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_SUB = 'scaling'                                   # experiments/scaling, configs/scaling
EXP_DIR = os.path.join(ROOT, 'experiments', EXP_SUB)
CFG_DIR = os.path.join(ROOT, 'configs', EXP_SUB)
LOG_DIR = os.path.join(EXP_DIR, 'logs')
CENSUS = os.path.join(EXP_DIR, 'data_census.json')

PT_SPLITS = ['shhs1', 'shhs2', 'kiss', 'kvss', 'mesa', 'mesa-val', 'mesa-te', 'mros1', 'mros1-val', 'mros1-te',
             'mros2', 'mros2-val', 'mros2-te']
SIZES = ['S', 'B', 'L']
FRACTIONS = [1, 10, 30, 100]          # percent
MICRO_EPOCHS_100 = 3
MACRO_EPOCHS_100 = 4
STAGES = ['micro', 'macro', 'fnprobe', 'mprobe']


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run_name(size, pct, seed):
    # no '-' or '.' in names: main's scripts derive the config dir with split('-') / split('.')
    return f'sc_{size}_f{pct:03d}_s{seed}'


def census():
    if not os.path.exists(CENSUS):
        print(f'{CENSUS} missing: running scripts/scaling_data_census.py (CPU, ~10-20 min)', flush=True)
        subprocess.run([sys.executable, 'scripts/scaling_data_census.py', '--out', CENSUS, '--no_item_check'],
                       cwd=ROOT, check=True)
    c = load_yaml(CENSUS) if CENSUS.endswith('.yaml') else json.load(open(CENSUS))
    bad = {k: v['status'] for k, v in c['splits'].items() if v.get('status') != 'ok'}
    if bad:
        raise RuntimeError(f'splits failed in the data census: {bad}')
    return c


def budget(c, micro_bs, macro_bs, world):
    """Optimizer steps of 100% data (per-rank batches, as Lightning / DistributedSampler count them)."""
    n_win = sum(v['micro_windows'] for v in c['splits'].values())
    n_night = sum(v['macro_nights'] for v in c['splits'].values())
    # Micro: Lightning's DistributedSampler pads to ceil(N / world), DataLoader drop_last=False
    micro_spe = math.ceil(math.ceil(n_win / world) / micro_bs)
    # Macro: build_loader's DistributedSampler (ceil(N / world)), DataLoader drop_last=True
    macro_spe = math.ceil(n_night / world) // macro_bs
    return {'micro_windows_100': n_win, 'macro_nights_100': n_night,
            'micro_steps_per_epoch_100': micro_spe, 'macro_steps_per_epoch_100': macro_spe,
            'micro_max_steps': micro_spe * MICRO_EPOCHS_100, 'macro_max_steps': macro_spe * MACRO_EPOCHS_100}


def common_keys(cfg, args, name):
    cfg.update(
        experiment_name=name,
        config_save_path=f'experiments/{EXP_SUB}',
        results_save_path=f'experiments/{EXP_SUB}',
        ckpt_save_path=f'experiments/{EXP_SUB}',
        micro_size=args.size, macro_size=args.size,
        gpus=args.gpus, seed=42 + args.seed,                 # seed 0 -> main's global seed 42
        previous_run_id=None, previous_checkpoint=None,
        final_ckpt_name=None,                                # keep <name>-final.ckpt (main configs set micro.ckpt / macro_micro.ckpt)
    )
    return cfg


def write_configs(args, b):
    base = run_name(args.size, args.fraction, args.seed)
    frac = args.fraction / 100.0
    names = {s: f'{base}_{s}' for s in STAGES}
    cfgs = {}

    c = load_yaml(os.path.join(ROOT, 'configs', 'PT_6mod_9ds_CL.yaml'))
    common_keys(c, args, names['micro'])
    c.update(datasets=PT_SPLITS, num_epochs=MICRO_EPOCHS_100, batch_size_t=args.micro_bs,
             data_fraction=frac, data_seed=args.seed, max_steps=b['micro_max_steps'],
             ckpt_every_n_steps=args.ckpt_every, ckpt_keep=1, project_name='SleepMaMi_scaling')
    if args.micro_lr is not None:
        c['lr'] = args.micro_lr
    if args.micro_workers:
        c['num_workers'] = args.micro_workers
    cfgs['micro'] = c

    c = load_yaml(os.path.join(ROOT, 'configs', 'PTseq_6mod_CL_full_night.yaml'))
    common_keys(c, args, names['macro'])
    c.update(datasets=PT_SPLITS, num_epochs=MACRO_EPOCHS_100, pretrain_checkpoint=f'{EXP_SUB}/{names["micro"]}-final.ckpt',
             data_fraction=frac, data_seed=args.seed, max_steps=b['macro_max_steps'], project_name='SleepMaMi_scaling',
             sched_as_main=True)  # main's Macro LR schedule length, kept on purpose (user decision 2026-12-07)
    if args.macro_workers:
        c['num_workers'] = args.macro_workers
    cfgs['macro'] = c

    c = load_yaml(os.path.join(ROOT, 'configs', 'FT_6mod_CL_full_night.yaml'))
    common_keys(c, args, names['fnprobe'])
    c.update(pretrain_checkpoint=f'{EXP_SUB}/{names["macro"]}-final.ckpt', project_name='SleepMaMi_scaling_FT')
    cfgs['fnprobe'] = c

    c = load_yaml(os.path.join(ROOT, 'configs', 'FT_6mod_CL.yaml'))
    common_keys(c, args, names['mprobe'])
    c.update(pretrain_checkpoint=f'{EXP_SUB}/{names["micro"]}-final.ckpt', project_name='SleepMaMi_scaling_FT')
    cfgs['mprobe'] = c

    os.makedirs(CFG_DIR, exist_ok=True)
    for s, c in cfgs.items():
        with open(os.path.join(CFG_DIR, names[s] + '.yaml'), 'w') as f:
            yaml.safe_dump(c, f, sort_keys=False)
    return names, cfgs


def stage_output(stage, name):
    if stage in ('micro', 'macro'):
        return os.path.join(EXP_DIR, f'{name}-final.ckpt')
    return os.path.join(EXP_DIR, f'{name}-results.json')


def latest_periodic_ckpt(name):
    """Latest periodic Micro checkpoint (<name>-step=XXXXX-...ckpt) for resuming an interrupted run."""
    ck = glob.glob(os.path.join(EXP_DIR, f'{name}-step=*.ckpt'))
    return max(ck, key=os.path.getmtime) if ck else None


def run_stage(stage, name, cfg, args):
    script = {'micro': 'pretrain.py', 'macro': 'pretrain_seq.py', 'fnprobe': 'finetune.py', 'mprobe': 'finetune.py'}[stage]
    if stage == 'micro':
        resume = latest_periodic_ckpt(name)
        if resume:
            cfg['previous_checkpoint'] = os.path.relpath(resume, ROOT)
            with open(os.path.join(CFG_DIR, name + '.yaml'), 'w') as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            print(f'  resuming from {resume}', flush=True)
    cmd = [sys.executable, script, '--config', f'{EXP_SUB}/{name}']
    os.makedirs(LOG_DIR, exist_ok=True)
    log = os.path.join(LOG_DIR, f'{name}.log')
    print(f'[{time.strftime("%F %T")}] {stage}: {" ".join(cmd)}  (log {log})', flush=True)
    if args.dry_run:
        return True
    env = dict(os.environ, WANDB_MODE='offline', MASTER_PORT=str(args.master_port))
    t0 = time.time()
    with open(log, 'a') as f:
        f.write(f'\n===== {time.strftime("%F %T")} {" ".join(cmd)}\n')
        f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    ok = rc == 0 and os.path.exists(stage_output(stage, name))
    print(f'[{time.strftime("%F %T")}] {stage}: {"done" if ok else f"FAILED (rc {rc})"} in {dt / 3600:.2f} h', flush=True)
    with open(os.path.join(EXP_DIR, 'stage_times.jsonl'), 'a') as f:
        f.write(json.dumps({'name': name, 'stage': stage, 'rc': rc, 'ok': ok, 'hours': dt / 3600,
                            'end': time.strftime('%F %T')}) + '\n')
    if ok and stage == 'micro':
        for p in glob.glob(os.path.join(EXP_DIR, f'{name}-step=*.ckpt')):   # periodic resume ckpts no longer needed
            os.remove(p)
    return ok


def collect():
    rows = []
    for size in SIZES:
        for pct in FRACTIONS:
            for path in sorted(glob.glob(os.path.join(EXP_DIR, f'{run_name(size, pct, 0)[:-1]}*_fnprobe-results.json'))
                               + glob.glob(os.path.join(EXP_DIR, f'{run_name(size, pct, 0)[:-1]}*_mprobe-results.json'))):
                r = json.load(open(path))
                name = r['experiment_name']
                probe = name.rsplit('_', 1)[1]
                seed = int(name.split('_')[3][1:])
                val, test = r.get('val') or {}, r.get('test') or {}
                rows.append({'size': size, 'fraction': pct, 'seed': seed, 'probe': probe,
                             'val_f1': val.get('val_f1'), 'val_acc': val.get('val_acc'), 'val_kappa': val.get('val_kappa'),
                             'test_f1': test.get('test_f1'), 'test_acc': test.get('test_acc'),
                             'test_kappa': test.get('test_kappa'), 'file': os.path.relpath(path, ROOT)})
    os.makedirs(EXP_DIR, exist_ok=True)
    with open(os.path.join(EXP_DIR, 'results_summary.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    for r in rows:
        print(f"{r['size']:2s} {r['fraction']:3d}% s{r['seed']} {r['probe']:7s} "
              f"val F1 {r['val_f1'] if r['val_f1'] is None else round(r['val_f1'], 4)}  "
              f"test F1 {r['test_f1'] if r['test_f1'] is None else round(r['test_f1'], 4)} "
              f"acc {r['test_acc'] if r['test_acc'] is None else round(r['test_acc'], 4)} "
              f"kappa {r['test_kappa'] if r['test_kappa'] is None else round(r['test_kappa'], 4)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', choices=SIZES)
    ap.add_argument('--fraction', type=int, choices=FRACTIONS, help='percent of the subjects of each split')
    ap.add_argument('--seed', type=int, default=0, help='data-subset seed; training seed = 42 + seed')
    ap.add_argument('--stages', nargs='+', default=STAGES, choices=STAGES)
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--micro_bs', type=int, default=512, help="Micro batch per GPU (paper: 512; main's PT_6mod_9ds_CL: 128)")
    ap.add_argument('--micro_lr', type=float, default=None, help="Micro LR for size B (default main's 5e-4)")
    ap.add_argument('--micro_workers', type=int, default=16, help="DataLoader workers per GPU for Micro pretraining (main: 6; 16 for batch 512)")
    ap.add_argument('--macro_workers', type=int, default=None, help="DataLoader workers per GPU for Macro pretraining (main: 8)")
    ap.add_argument('--ckpt_every', type=int, default=10000, help='periodic Micro checkpoint (resume) every N steps')
    ap.add_argument('--master_port', type=int, default=29588)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='end-to-end smoke test (tiny budgets, experiments/scaling_smoke)')
    ap.add_argument('--collect', action='store_true', help='only collect the results JSONs')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ['WANDB_MODE'] = 'offline'
    if args.collect:
        collect()
        return
    assert args.size and args.fraction, '--size and --fraction are required'

    macro_bs = load_yaml(os.path.join(ROOT, 'configs', 'PTseq_6mod_CL_full_night.yaml'))['batch_size_t']
    b = budget(census(), args.micro_bs, macro_bs, len(args.gpus))
    if args.smoke:
        # end-to-end smoke test: tiny budgets, separate output dirs
        global EXP_SUB, EXP_DIR, CFG_DIR, LOG_DIR
        EXP_SUB = 'scaling_smoke'
        EXP_DIR, CFG_DIR = os.path.join(ROOT, 'experiments', EXP_SUB), os.path.join(ROOT, 'configs', EXP_SUB)
        LOG_DIR = os.path.join(EXP_DIR, 'logs')
        b = dict(b, micro_max_steps=60, macro_max_steps=12)
    names, cfgs = write_configs(args, b)
    if args.smoke:
        cfgs['micro']['ckpt_every_n_steps'] = 25
        for s in ('fnprobe', 'mprobe'):
            cfgs[s].update(num_epochs=2, limit_train_batches=20, limit_val_batches=3, limit_test_batches=5)
        for s, c in cfgs.items():
            with open(os.path.join(CFG_DIR, names[s] + '.yaml'), 'w') as f:
                yaml.safe_dump(c, f, sort_keys=False)
    print(f'{run_name(args.size, args.fraction, args.seed)}: budget {b}', flush=True)

    ok = True
    for stage in STAGES:
        if stage not in args.stages:
            continue
        out = stage_output(stage, names[stage])
        if os.path.exists(out):
            print(f'{stage}: output exists, skipped ({out})', flush=True)
            continue
        dep = {'macro': 'micro', 'fnprobe': 'macro', 'mprobe': 'micro'}.get(stage)
        if dep and not os.path.exists(stage_output(dep, names[dep])) and not args.dry_run:
            print(f'{stage}: skipped, {dep} output missing', flush=True)
            ok = False
            continue
        ok &= run_stage(stage, names[stage], cfgs[stage], args)
    if not args.smoke:
        collect()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
