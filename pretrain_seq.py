import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import torch
import torch.nn as nn
import logging
import sys
import time
from tqdm import tqdm
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR
import os
from sklearn.metrics import classification_report
import wandb
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
import numpy as np
import data.data_augments as data_augments
import data.data_loader as data_loader
import yaml
import math
import pandas as pd
import pickle
# from models.movinets import build_MoViNet
#os.environ["WANDB_MODE"]="disabled"


# import models_convmae1d
import models

import random
import argparse
from configs.global_cfg import TARGET_RESAMPLE, DATASET_PATH

torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(42)
random.seed(42)


from torch.optim.lr_scheduler import LambdaLR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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
    layers = list(model.children())
    num_layers = len(layers)

    # We use named_parameters to filter by name (e.g., A_log, dt, bias)
    # But we need to map them back to their layer index for LR decay.
    for i, layer in enumerate(layers):
        layer_scale = layer_decay ** (num_layers - i - 1)
        curr_lr = base_lr * layer_scale
        
        # We split parameters in each layer into 'decay' and 'no_decay'
        params_to_decay = []
        params_no_decay = []

        for name, param in layer.named_parameters():
            if not param.requires_grad:
                continue
            
            # Check if it's a Mamba-specific parameter or a standard "no-decay" candidate
            # Common Mamba names: A_log, D, dt_proj, x_proj, in_proj, conv1d
            # Standard no-decay: bias, norm weights
            is_ssm_param = any(ssm_name in name for ssm_name in ['A_log', 'D', 'dt', 'B', 'C'])
            is_bias_or_norm = name.endswith("bias") or "norm" in name
            
            if is_ssm_param or is_bias_or_norm:
                params_no_decay.append(param)
            else:
                params_to_decay.append(param)

        # Add groups for this specific layer
        if params_to_decay:
            param_groups.append({
                "params": params_to_decay,
                "lr": curr_lr,
                "weight_decay": weight_decay,
            })
        if params_no_decay:
            param_groups.append({
                "params": params_no_decay,
                "lr": curr_lr,
                "weight_decay": 0.0,
            })

    return param_groups


class WarmupCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, max_epochs, eta_min=1e-8, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.eta_min = eta_min
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            return [self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2 for base_lr in self.base_lrs]


class PretrainDataModule(pl.LightningDataModule):
    def __init__(self,                    
                data_root,                            
                batch_size_t,                 
                transforms_t,
                num_workers, 
                proportion_t,                 
                num_classes=5, 
                splits_set=None,
                modalities=["EEG"],
                sig_len_target=30,
                seq_truncate=True,
                dual_views=False
                ):
        super().__init__()                        
        self.data_root = data_root
        self.transforms_t = transforms_t        
        self.batch_size_t = batch_size_t        
        self.num_workers = num_workers
        self.proportion_t = proportion_t        
        self.num_classes = num_classes
        self.splits_set = splits_set        
        self.modalities = modalities
        self.sig_len_target = sig_len_target
        self.seq_truncate = seq_truncate
        self.dual_views = dual_views

    def setup(self, stage=None):
        # Split data into train and validation sets
        # all_data_list = os.listdir(self.video_path)

        self.train_data_list = self.splits_set['train']               
        
        print("_"*50)
        print("Number of training subjects: ", len(self.train_data_list))        

        is_distributed = self.trainer.num_devices > 1 and self.trainer.strategy.root_device.type == "cuda"
    
        sampler = None
        
        if is_distributed and not self.dual_views:
            sampler = 'distributed'            
        
        self.train_loader = data_loader.build_loader(
            self.data_root, self.train_data_list,
            batch_size=self.batch_size_t, shuffle=False,
            transforms=self.transforms_t, sampler=sampler, 
            num_workers=self.num_workers, proportion=self.proportion_t,
            split='train',
            num_classes=self.num_classes, modalities=self.modalities,
            sig_len_target=self.sig_len_target,
            full_night=True, pretrain_macro=True, seq_truncate=self.seq_truncate, dual_views=self.dual_views)

        print("Train loader ready")
        print("Length of train_loader: ", len(self.train_loader))

    def train_dataloader(self):
        return self.train_loader

    

class ConvMAE1d_PretrainSeq(pl.LightningModule):
    def __init__(self, 
                model_name='convmae1d_multi',                
                num_classes=5,                                 
                modalities=["EEG"],
                num_experts=4,
                num_experts_per=2,                
                sig_len=6000,
                use_shared=True,
                use_moe=True,
                use_revin=False,
                full_finetune=False,
                optimizer_name='AdamW',
                lr=0.0005,
                weight_decay=0.05,
                scheduler_name='CosineAnnealingLR',
                num_epochs=10,
                loss='MSE',
                patch_size=10,
                cfg=None
                ):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()
        single_channel = True                
        self.num_classes = num_classes
        self.modalities = modalities       
        self.num_experts = num_experts
        self.num_experts_per = num_experts_per        
        self.sig_len = sig_len
        self.use_shared = use_shared
        self.use_moe = use_moe
        self.use_revin = use_revin
        self.patch_size = patch_size
        self.full_finetune = full_finetune
        self.simclr = cfg.get('simclr', False) if cfg is not None else False
        self.dino = cfg.get('dino', False) if cfg is not None else False

        kwargs = {'demo_keys': cfg.get('demo_keys', ['age','bmi','sex'])} if cfg is not None else {}        
        kwargs['cycle_len'] = cfg.get('cycle_len', 180)
        kwargs['use_transformer'] = cfg.get('use_transformer', False)
        kwargs['bidi'] = False if kwargs['use_transformer'] else cfg.get('bidi', True)
        kwargs['simclr'] = self.simclr
        kwargs['dino'] = self.dino

        self.model = models.__dict__[model_name](modalities=self.modalities,
                                                        num_experts=self.num_experts,
                                                        num_experts_per=self.num_experts_per,                                                        
                                                        sig_len=self.sig_len,
                                                        use_shared=self.use_shared,
                                                        use_moe=self.use_moe,
                                                        use_revin=self.use_revin,
                                                        # ft_task=ft_task,
                                                        patch_size=self.patch_size,
                                                        num_classes=self.num_classes,
                                                        pretrain=True,
                                                        **kwargs)        

    def train(self, mode: bool = True):
        """
        Override the default .train() method to keep the encoder in eval mode.
        """
        # Set the train mode for the whole model (including head and encoder)
        super().train(mode)
        
        # Now, *force* the encoder back to eval mode
        if not self.full_finetune:
            self.model.encoder.eval()
            self.model.fuser.eval()            
        
    def forward(self, s, mask=None, demo=None):
        return self.model(s, mask=mask, demo=demo)   
    
    def training_step(self, batch, batch_idx):
        inputs, labels, mask, demo, pids = batch          
        
        # signals = inputs["EEG"].to(self.device, non_blocking=True)
        
        if self.simclr or self.dino:
            inputs1, inputs2 = inputs
            for key in inputs1.keys():                            
                inputs1[key] = inputs1[key].to(self.device, non_blocking=True)
                inputs2[key] = inputs2[key].to(self.device, non_blocking=True)
            inputs = (inputs1, inputs2)
        else:        
            for key in inputs.keys():                            
                inputs[key] = inputs[key].to(self.device, non_blocking=True) 
        
        for key in demo.keys():
            demo[key] = demo[key].to(self.device, non_blocking=True)

        if (mask is not None) and (mask.numel() > 0):
            mask = mask.to(self.device, non_blocking=True)                    
            
        loss = self(inputs, mask=mask, demo=demo) 
        
        
        # print("loss", loss.item())
        # print("Demographics: ", demo)
        if loss.abs() > 1e4:
            print("PIDs: ", pids)
            # exit(0)
        
        self.log('learning_rate', self.trainer.optimizers[0].param_groups[0]['lr'], on_step=True, on_epoch=True, sync_dist=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, sync_dist=True)
        # wandb.log({"train_loss_every_step": loss.item()})

        return loss
        
    def load_pretrained(self, ckpt):
        # Load the pretrained model checkpoint
        checkpoint = torch.load(ckpt, map_location=self.device, weights_only=False)
        new_state_dict = {}
        for k in self.model.state_dict().keys():
            if 'pos_embed' in k:
                print("Skipping key (pos_embed): ", k)
                continue
            if k in checkpoint['state_dict']:
                # print("Matching key: ", k)   
                new_state_dict[k] = checkpoint['state_dict'][k]         
            else:
                # print(f"Missing key (Only in the current model), tries to find model.{k}")
                if f"model.{k}" in checkpoint['state_dict']:
                    # print("Matching key, starts with 'model.' in the checkpoint, delete 'model. prefix': ", k)
                    new_state_dict[k] = checkpoint['state_dict'][f"model.{k}"]  # Remove 'model.' prefix
                else:
                    print("Missing key (Only in the current model): ", k)
                    
        
        for k in checkpoint['state_dict'].keys():
            if  not (k.startswith('model.') and k[6:] in self.model.state_dict()) and not k in self.model.state_dict():                
                print("Missing key (Only in the Checkpoint): ", k)
        
        msg = self.model.load_state_dict(new_state_dict, strict=False)
        # Initialize teacher weights for DINO if applicable
        if self.dino:
            self.model.init_teacher()
        print(f"Loaded pretrained model from {ckpt}")
        print(msg)

    def configure_optimizers(self):
        # Base learning rate and weight decay
        base_lr = self.hparams.lr
        weight_decay = float(self.hparams.weight_decay) if hasattr(self.hparams, 'weight_decay') else 0.05
        layer_decay = float(self.hparams.layer_decay) if hasattr(self.hparams, 'layer_decay') else 1.0
        if not self.full_finetune:
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            if self.use_revin:
                for param in self.model.revin.parameters():
                    param.requires_grad = False
            if self.use_shared:                                
                for param in self.model.fuser.parameters():
                    param.requires_grad = False                               
                

        # Create parameter groups with layer-wise learning rate decay
        param_groups = get_layer_decay_param_groups(self.model, base_lr, weight_decay, layer_decay)
        optimizer = getattr(torch.optim, self.hparams.optimizer_name)(param_groups)        
        
        if self.hparams.scheduler_name == 'CosineAnnealingLR':
            steps_per_epoch = len(self.trainer.datamodule.train_dataloader())
            max_steps = int(steps_per_epoch * self.hparams.num_epochs) + 1
            print("max steps", max_steps, steps_per_epoch, self.hparams.num_epochs)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-8),
                    "interval": "step",
                    "frequency": 1                
                }
            }
        elif self.hparams.scheduler_name == 'WarmupCosineAnnealingLR':
            steps_per_epoch = len(self.trainer.datamodule.train_dataloader())
            max_steps = steps_per_epoch * self.hparams.num_epochs
            warmup_steps = int(max_steps * 0.1)  # 10% of total steps for warmup
            
            scheduler = WarmupCosineAnnealingLR(
                optimizer,
                warmup_epochs=warmup_steps,  # Number of warmup steps
                max_epochs=max_steps,
                eta_min=1e-8
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1                
                }
            }

        else:
            return optimizer

import yaml
def get_all_configs_from_yaml(file_path):
    with open(file_path, 'r') as file:
        configs = yaml.safe_load(file)
    return configs

def main():
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Pretrain singal convMAE Model")
    parser.add_argument('--config', type=str, required=True, help="Name of the configuration file (without .py)")
    parser.add_argument('--no_wandb', action='store_true', default=False, help="Disable Weights and Biases logging")
    
    args = parser.parse_args()       
    
    all_configs = get_all_configs_from_yaml(os.path.join("configs", args.config + ".yaml"))
    print(all_configs)


    print("Starting Experiment: ", all_configs['experiment_name'])    
        
    config_save_path = os.path.join(all_configs['config_save_path'], all_configs['experiment_name'])
     
    os.makedirs(config_save_path, exist_ok=True)
    with open(os.path.join(config_save_path, 'config.yaml'), 'w') as file:
        yaml.dump(all_configs, file)        
    

    # Set data paths     
    data_root = os.path.join(BASE_DIR, all_configs['data_root'])
    

    # Load data
    print("Loading Data")
    splits_set = dict()     
    splits_set['train'] = []
    datasets = all_configs.get('datasets', ['phy'])
        
    for ds in datasets:
        # Use Physionet 2018 dataset        
        if ds == 'phy-tr':
            sample_modality = all_configs.get('modalities', ['EEG'])[0]
            sample_dir = os.path.join(data_root, DATASET_PATH[ds], sample_modality)
            chns = [f.split('.')[0] for f in os.listdir(sample_dir) if f.endswith('mmap')]
            info_path = os.path.join(sample_dir, f'{chns[0]}.pickle')
            with open(info_path, 'rb') as f:
                sig_info = pickle.load(f)

            all_subjects = [sub for sub in sig_info['sig_info'].keys()]    
            all_subjects.sort()    

            train_files = np.load(os.path.join("data", "physionet_2018_folds.npy"), allow_pickle=True)     
            
            new_train_files = []
            for fold_id in range(1):        
                fnames = [f for f in train_files[fold_id] if f in all_subjects]
                new_train_files.append(fnames)    

            all_subjects = list(set(all_subjects) - set(new_train_files[0]))  # Fold 0
            splits_set['train'].extend([('phy-tr', f) for f in all_subjects])

        elif ds in ['phy-te', 'mros1-val', 'mros1-te','mros2-val','mros2-te','mesa-val','mesa-te']:
            sample_modality = all_configs.get('modalities', ['EEG'])[0]
            sample_dir = os.path.join(data_root, DATASET_PATH[ds], sample_modality)
            chns = [f.split('.')[0] for f in os.listdir(sample_dir) if f.endswith('mmap')]
            info_path = os.path.join(sample_dir, f'{chns[0]}.pickle')
            with open(info_path, 'rb') as f:
                sig_info = pickle.load(f)

            all_subjects = [sub for sub in sig_info['sig_info'].keys()]    
            all_subjects.sort()    

            train_files = np.load(os.path.join("data", "physionet_2018_folds.npy"), allow_pickle=True)     
            
            splits_set['train'].extend([(ds, f) for f in all_subjects])
        
        elif ds == 'shhs1':
            sample_modality = all_configs.get('modalities', ['EEG'])[0]
            sample_dir = os.path.join(data_root, DATASET_PATH[ds], 'train', sample_modality)
            chns = [f.split('.')[0] for f in os.listdir(sample_dir) if f.endswith('mmap')]
            info_path = os.path.join(sample_dir, f'{chns[0]}.pickle')
            with open(info_path, 'rb') as f:
                sig_info = pickle.load(f)
            
            all_subjects = [sub for sub in sig_info['sig_info'].keys()]    
            all_subjects.sort()

            def get_shhs_lists(shhs_split_file):
                ids = pd.read_csv(os.path.join("data","shhs_meta_data", shhs_split_file), header=None, names=['a'])
                ids = ids['a'].values.tolist()    
                list_files = ["shhs1-20"+id[11:15] for id in ids]
                return list_files
            
            list_files_val = get_shhs_lists("eval_list.txt")
            list_files_test = get_shhs_lists("test_list.txt")

            all_subjects = set(all_subjects) - set(list_files_val) - set(list_files_test)
            all_subjects = list(all_subjects)
            all_subjects.sort()

            splits_set['train'].extend([('shhs1', f) for f in all_subjects])
        

        elif ds in ['shhs2', 'kiss','kvss','mros1','mros2','mesa']:
            sample_modality = all_configs.get('modalities', ['EEG'])[0]
            sample_dir = os.path.join(data_root, DATASET_PATH[ds], 'train', sample_modality)
            chns = [f.split('.')[0] for f in os.listdir(sample_dir) if f.endswith('mmap')]
            info_path = os.path.join(sample_dir, f'{chns[0]}.pickle')
            with open(info_path, 'rb') as f:
                sig_info = pickle.load(f)
            
            all_subjects = [sub for sub in sig_info['sig_info'].keys()]    
            all_subjects.sort()            

            splits_set['train'].extend([(ds, f) for f in all_subjects])
            

    # splits_set['train'] = splits_set['train'][:20]
    print("Number of train subjects: ", len(splits_set['train']))

    if all_configs['pretrain_checkpoint']:
        pretrain_exp_name = all_configs['pretrain_checkpoint'].split('-')[0]
        pretrain_config = get_all_configs_from_yaml(os.path.join("experiments", pretrain_exp_name, "config.yaml"))        
        use_shared = pretrain_config.get('use_shared', all_configs.get('use_shared', True))
        use_moe = pretrain_config.get('use_moe', all_configs.get('use_moe', True))
    else:        
        use_shared = all_configs.get('use_shared', True)
        use_moe = all_configs.get('use_moe', True)


    sig_len_target = all_configs.get('sig_len_target', 60)
    data_module = PretrainDataModule(        
        data_root = all_configs['data_root'],
        transforms_t = None,
        batch_size_t = all_configs['batch_size_t'],        
        num_workers = all_configs['num_workers'],
        proportion_t = all_configs['proportion_t'],        
        num_classes = all_configs['num_classes'],
        splits_set = splits_set,        
        modalities = all_configs['modalities'],
        sig_len_target = sig_len_target,
        seq_truncate = all_configs.get('seq_truncate', True),
        dual_views = all_configs.get('simclr', False) or all_configs.get('dino', False)
        )
    
    print("Data Loaded")
    
    
    print("Model Loading ...")
    kwargs = {
        'model_name': all_configs['model_name'],
        'num_classes': all_configs['num_classes'],
        'modalities': all_configs['modalities'],
        'num_experts': all_configs['num_experts'],
        'num_experts_per': all_configs['num_experts_per'],
        'sig_len': sig_len_target * TARGET_RESAMPLE,
        'use_shared': use_shared,
        'use_moe': use_moe,
        'full_finetune': all_configs.get('full_finetune', False), 
        'optimizer_name': all_configs['optimizer_name'],
        'lr': all_configs['lr'],
        'weight_decay': all_configs.get('weight_decay', 0.05),
        'scheduler_name': all_configs['scheduler_name'],
        'num_epochs': all_configs['num_epochs'],
        'use_revin': all_configs.get('use_revin', False),
        'patch_size': all_configs.get('patch_size', 10),

    }

    model = ConvMAE1d_PretrainSeq(
        **kwargs,
        cfg=all_configs
    )

    if all_configs['pretrain_checkpoint']:
        ckpt_file = os.path.join('experiments', all_configs['pretrain_checkpoint'])
        model.load_pretrained(ckpt_file)
    
    print("Model Loaded")    
    
    checkpoint_callback = ModelCheckpoint(
        monitor='train_loss',
        mode='min',
        save_top_k=1,
        dirpath=all_configs['ckpt_save_path'],
        filename=all_configs['experiment_name'] + '-{epoch:02d}-{train_loss:.2f}',
        verbose=True
    )
    class SaveLastEpochCheckpoint(Callback):
        def on_train_end(self, trainer, pl_module):
            # 마지막 epoch의 체크포인트 저장
            final_checkpoint_path = f"{all_configs['ckpt_save_path']}/{all_configs['experiment_name']}-final.ckpt"
            trainer.save_checkpoint(final_checkpoint_path)
            print(f"Final checkpoint saved at {final_checkpoint_path}")

    class ReshuffleDatasetCallback(pl.Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            # Reshuffle the dataset at the start of each epoch
            if hasattr(trainer.datamodule, 'train_loader') and hasattr(trainer.datamodule.train_loader.dataset, 'reshuffle_full_night_index'):
                trainer.datamodule.train_loader.dataset.reshuffle_full_night_index()
                print(f"Reshuffled full night index for epoch {trainer.current_epoch}")

    class MemoryMonitorCallback(pl.Callback):
        def __init__(self, log_every_n_steps=10, monitor_layers=None):
            super().__init__()
            self.log_every_n_steps = log_every_n_steps
            self.monitor_layers = monitor_layers or {}
            self.hooks = []
            self.layer_memory_before = {}  # Store memory BEFORE each layer
            self.layer_memory = {}
            self.layer_memory_bwd = {}
            self.layer_memory_after_fwd = {}
            self.layer_memory_bwd_only = {}
            self.layer_memory_before_bwd = {}
            
        def on_train_start(self, trainer, pl_module):
            """Register hooks on specific layers"""
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                
            # Register hooks for layers we want to monitor
            for layer_name, layer in self.monitor_layers.items():
                # Register pre-hook (before forward)
                pre_hook = layer.register_forward_pre_hook(
                    self._make_pre_hook(layer_name)
                )
                self.hooks.append(pre_hook)
                
                # Register post-hook (after forward)
                post_hook = layer.register_forward_hook(
                    self._make_post_hook(layer_name)
                )
                self.hooks.append(post_hook)

                # Register backward hook (after backward for this module)
                bwd_pre_hook = layer.register_full_backward_pre_hook(
                    self._make_backward_pre_hook(layer_name)
                )
                self.hooks.append(bwd_pre_hook)

                bwd_hook = layer.register_full_backward_hook(
                    self._make_backward_hook(layer_name)
                )
                self.hooks.append(bwd_hook)
        
        def _make_pre_hook(self, layer_name):
            """Hook that runs BEFORE layer forward pass"""
            def pre_hook(module, input):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    self.layer_memory_before[layer_name] = torch.cuda.memory_allocated() / 1024**3
            return pre_hook
        
        def _make_post_hook(self, layer_name):
            """Hook that runs AFTER layer forward pass"""
            def post_hook(module, input, output):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    mem_after = torch.cuda.memory_allocated() / 1024**3
                    mem_before = self.layer_memory_before.get(layer_name, 0)
                    mem_used_by_layer = mem_after - mem_before
                    
                    # mem_after is total memory, mem_before is memory before this layer
                    print(f"\n[{layer_name}] Memory Delta: {mem_used_by_layer:+.3f} GB")
                    print(f"  Before: {mem_before:.3f} GB, After: {mem_after:.3f} GB (Total GPU)")
                    self.layer_memory[layer_name] = mem_used_by_layer
                    self.layer_memory_after_fwd[layer_name] = mem_after
            return post_hook

        def _make_backward_hook(self, layer_name):
            """Hook that runs AFTER backward pass for the layer"""
            def backward_hook(module, grad_input, grad_output):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    mem_after = torch.cuda.memory_allocated() / 1024**3
                    mem_before = self.layer_memory_before.get(layer_name, 0)
                    mem_before_bwd = self.layer_memory_before_bwd.get(layer_name, mem_before)
                    mem_used_bwd = mem_after - mem_before
                    mem_used_bwd_only = mem_after - mem_before_bwd
                    print(f"\n[{layer_name}] {mem_before:+.3f} GB, {mem_before_bwd:+.3f} GB, {mem_after:+.3f} GB")
                    print(f"\n[{layer_name}] Memory Delta (FWD+BWD): {mem_used_bwd:+.3f} GB")
                    print(f"[{layer_name}] Memory Delta (BWD-only): {mem_used_bwd_only:+.3f} GB")
                    self.layer_memory_bwd[layer_name] = mem_used_bwd
                    self.layer_memory_bwd_only[layer_name] = mem_used_bwd_only
            return backward_hook

        def _make_backward_pre_hook(self, layer_name):
            """Hook that runs BEFORE backward pass for the layer"""
            def backward_pre_hook(module, grad_output):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    self.layer_memory_before_bwd[layer_name] = torch.cuda.memory_allocated() / 1024**3
            return backward_pre_hook
        
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % self.log_every_n_steps == 0 and torch.cuda.is_available():
                mem_allocated = torch.cuda.memory_allocated() / 1024**3
                mem_peak = torch.cuda.max_memory_allocated() / 1024**3
                
                # Get batch size from the batch (batch is a tuple: inputs, labels, mask, demo, pids)
                # The inputs is a dict, get first modality to determine batch size
                inputs = batch[0]
                first_modality = list(inputs.keys())[0]
                batch_size = inputs[first_modality].shape[0]
                
                # Use PyTorch Lightning's logging mechanism instead of direct wandb logging
                if trainer.logger:
                    pl_module.log("memory/allocated_gb", mem_allocated, on_step=True, on_epoch=False, sync_dist=True, batch_size=batch_size)
                    pl_module.log("memory/peak_gb", mem_peak, on_step=True, on_epoch=False, sync_dist=True, batch_size=batch_size)
                    if 'SeqEncoder' in self.layer_memory:
                        pl_module.log("memory/SeqEncoder_fwd", self.layer_memory['SeqEncoder'], on_step=True, on_epoch=False, sync_dist=True, batch_size=batch_size)
                    if 'SeqEncoder' in self.layer_memory_bwd:
                        pl_module.log("memory/SeqEncoder_fwd_bwd", self.layer_memory_bwd['SeqEncoder'], on_step=True, on_epoch=False, sync_dist=True, batch_size=batch_size)
                    if 'SeqEncoder' in self.layer_memory_bwd_only:
                        pl_module.log("memory/SeqEncoder_bwd_only", self.layer_memory_bwd_only['SeqEncoder'], on_step=True, on_epoch=False, sync_dist=True, batch_size=batch_size)
                
                print(f"Step {batch_idx} - Memory: {mem_allocated:.3f} GB (Peak: {mem_peak:.3f} GB)")
        
        def on_train_end(self, trainer, pl_module):
            """Remove all hooks"""
            for hook in self.hooks:
                hook.remove()

    # Usage in main():
    memory_callback = MemoryMonitorCallback(
        log_every_n_steps=10,
        monitor_layers={
            'SeqEncoder': model.model.sequence_encoder,
            'Encoder': model.model.encoder,
            'Fuser': model.model.fuser,
        }
    )


    # if previous_run_id is not None, load the best model from the previous run
    previous_run_id = all_configs['previous_run_id']
    
    if args.no_wandb:
        wandb_logger = None
    elif previous_run_id:
        wandb_logger = WandbLogger(
            project=all_configs['project_name'],
            entity='gundo0102',
            name=all_configs['experiment_name'],
            config=all_configs,
            resume='must',  # 이전 실험을 이어서 진행
            id=previous_run_id  # 이전 실험의 run_id
        )
    else:
        wandb_logger = WandbLogger(
            project=all_configs['project_name'],
            entity='gundo0102',
            name=all_configs['experiment_name'],
            config=all_configs            
        )        

    trainer = pl.Trainer(
        devices=all_configs['gpus'],
        max_epochs=all_configs['num_epochs'],
        accelerator='gpu',
        logger=wandb_logger,
        precision = 'bf16-mixed',
        callbacks=[checkpoint_callback, SaveLastEpochCheckpoint(), ReshuffleDatasetCallback()],
        # strategy= 'ddp', #'ddp_find_unused_parameters_true',
        strategy= 'ddp_find_unused_parameters_true',
        accumulate_grad_batches=all_configs['accumulate_grad_batches'],
        # No sanity check
        num_sanity_val_steps=0,
        # val_check_interval=10,        
        # check_val_every_n_epoch=1,
        log_every_n_steps=1
    )
    if all_configs['previous_checkpoint']:
        trainer.fit(model, datamodule=data_module, ckpt_path=all_configs['previous_checkpoint'])
    else:
        trainer.fit(model, datamodule=data_module)
        
    wandb_logger.experiment.finish()
    
    
if __name__ == '__main__':    
    main()


