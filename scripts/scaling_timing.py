"""
Short timing pass for the scaling study (DDP on GPUs 0,1). Writes timing configs to configs/scaling_timing/
(experiments/scaling_timing/) from the runner's configs at 100% data and runs one stage under a time limit:

    WANDB_MODE=offline python scripts/scaling_timing.py --size XS --stage micro --minutes 12

Macro timing needs a Micro checkpoint of the same size: a randomly initialised one is written
(the speed does not depend on the weights). The throughput is read from the Lightning progress bar.
"""
import argparse, os, re, subprocess, sys, time, signal
import yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.scaling as sc

ap = argparse.ArgumentParser()
ap.add_argument('--size', required=True)
ap.add_argument('--stage', required=True, choices=['micro', 'macro', 'fnprobe', 'mprobe'])
ap.add_argument('--minutes', type=float, default=12)
ap.add_argument('--micro_bs', type=int, default=128)
ap.add_argument('--workers', type=int, default=None)
a = ap.parse_args()
os.chdir(sc.ROOT)
sc.EXP_SUB = 'scaling_timing'
sc.EXP_DIR = os.path.join(sc.ROOT, 'experiments', 'scaling_timing')
sc.CFG_DIR = os.path.join(sc.ROOT, 'configs', 'scaling_timing')
os.makedirs(sc.EXP_DIR, exist_ok=True)
args = argparse.Namespace(size=a.size, fraction=100, seed=0, gpus=[0, 1], micro_bs=a.micro_bs, micro_lr=None,
                          ckpt_every=10 ** 9, micro_workers=a.workers, macro_workers=a.workers)
b = sc.budget(sc.json.load(open(os.path.join(sc.ROOT, 'experiments/scaling/data_census.json'))), a.micro_bs, 40, 2)
names, cfgs = sc.write_configs(args, b)
name = names[a.stage]
def random_ckpt(stage):
    """Randomly initialised checkpoint + config of an upstream stage (speed does not depend on the weights)."""
    import torch
    sys.argv = ['x']
    from scripts.test_scaling import build_micro_module, build_macro_module
    ck = os.path.join(sc.EXP_DIR, f'{names[stage]}-final.ckpt')
    if not os.path.exists(ck):
        mod = build_micro_module(a.size) if stage == 'micro' else build_macro_module(a.size)
        torch.save({'state_dict': mod.state_dict()}, ck)
    os.makedirs(os.path.join(sc.EXP_DIR, names[stage]), exist_ok=True)
    with open(os.path.join(sc.EXP_DIR, names[stage], 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfgs[stage], f)


if a.stage in ('macro', 'mprobe'):
    random_ckpt('micro')
if a.stage == 'fnprobe':
    random_ckpt('macro')
script = {'micro': 'pretrain.py', 'macro': 'pretrain_seq.py', 'fnprobe': 'finetune.py', 'mprobe': 'finetune.py'}[a.stage]
log = os.path.join(sc.EXP_DIR, f'{name}_w{a.workers}_bs{a.micro_bs}.log')
env = dict(os.environ, WANDB_MODE='offline', MASTER_PORT='29588')
t0 = time.time()
with open(log, 'w') as f:
    p = subprocess.Popen([sys.executable, script, '--config', f'scaling_timing/{name}'], stdout=f, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    print('started pid', p.pid, 'log', log, flush=True)
    try:
        p.wait(timeout=a.minutes * 60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)   # own process group: the launcher and its DDP rank-1 child
        time.sleep(15)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
txt = open(log, errors='ignore').read()
t_setup = None
bars = re.findall(r'Epoch (\d+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:]+),\s*([\d.]+)(it/s|s/it)', txt)
if bars:
    ep, done, total, el, rem, rate, unit = bars[-1]
    its = float(rate) if unit == 'it/s' else 1 / float(rate)
    print(f'{a.size} {a.stage}: {done}/{total} steps of epoch {ep} in {el}; {its:.3f} it/s -> {int(total) / its / 3600:.2f} h per epoch')
else:
    print('no progress bar found; tail:\n', txt[-3000:])
print(f'wall {(time.time() - t0) / 60:.1f} min')
