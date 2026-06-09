from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.transformer_modules import Block, MoEBlockFlashAttn, BlockFlashAttn, \
                                    PatchEmbed, PatchMergeConv, freq_pos_enc
from models.utils import get_1d_sincos_pos_embed
from einops import rearrange

class MultiEncoder(nn.Module):
    def __init__(self, sig_len=6000, patch_size=10, 
                 embed_dim=[16,32,64,128], depth=[2,2,4], num_heads=8,
                 specific_depth=[2,2,4],
                 mlp_ratio=4, norm_layer=nn.LayerNorm,
                 modalities=["EEG","EOG"], num_experts=2, num_experts_per=1,
                 use_shared=True, use_moe=True, mask_ratio=0.5, pos_enc='sinusoidal'):
        super().__init__()
        
        self.conv_encoders = nn.ModuleDict()
        self.modalities = modalities        
        self.patch_size = patch_size        
        self.use_shared = use_shared
        self.use_moe = use_moe
        self.mask_ratio = mask_ratio
        self.pos_enc = pos_enc

        self.depth = depth
        self.specific_depth = specific_depth
        self.num_heads = num_heads
        
        for m in self.modalities:            
            
            if m == 'SaO2':
                self.conv_encoders[m] = PatchEmbed(sig_len=sig_len, 
                                                        conv_patch_sizes=[1, 1, 1], 
                                                        in_chans=1, 
                                                        embed_dim=[embed_dim[0], embed_dim[1], embed_dim[2]], 
                                                        norm_layer=norm_layer)
                
            else:
                self.conv_encoders[m] = PatchEmbed(sig_len=sig_len, 
                                                        conv_patch_sizes=[10, patch_size // 10, 1], 
                                                        in_chans=1, 
                                                        embed_dim=[embed_dim[0], embed_dim[1], embed_dim[2]], 
                                                        norm_layer=norm_layer)


        # (# small patches, # large patches)
        self.num_patches = sig_len // self.patch_size        

        patch_dim = embed_dim[2]
    
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, patch_dim), requires_grad=False)
        self.rope_lst = []
        
        # max_seq_len = self.num_patches
        max_seq_len = 60 * 2
        self.num_merge = [5] + [2] * (len(self.specific_depth) - 1)
        for idx, sd in enumerate(self.specific_depth):                    
            self.rope_lst.append(freq_pos_enc(dim = embed_dim[2+idx] // num_heads, max_seq_len = max_seq_len))
            
            if idx == 0: 
                max_seq_len = round(max_seq_len / self.num_merge[idx] * (1 - mask_ratio))                
            else:
                max_seq_len = round(max_seq_len / self.num_merge[idx])
            

        self.specific_encoders = nn.ModuleDict()
        self.specific_norms = nn.ModuleDict()
        self.specific_patch_merge = nn.ModuleDict()
        for m in self.modalities:                
            block_list, patch_merge_list, norm_layer_list = [], [], []
            
            for idx, sd in enumerate(self.specific_depth):
                dim_curr = embed_dim[2+idx]
                block_list.extend([
                    BlockFlashAttn(
                        dim=dim_curr, num_heads=num_heads, mlp_ratio=mlp_ratio,  qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
                    for i in range(sd)])
                dw = self.num_merge[idx]
                
                if idx < len(self.specific_depth) - 1:
                    patch_merge_list.append(PatchMergeConv(embed_dim=dim_curr, exp_dim=embed_dim[2+idx+1], downsample=dw, norm_layer=norm_layer))
                else:
                    patch_merge_list.append(nn.Identity())                

                norm_layer_list.append(norm_layer(dim_curr))
                    
            self.specific_encoders[m] = nn.ModuleList(block_list)
            self.specific_patch_merge[m] = nn.ModuleList(patch_merge_list)
            self.specific_norms[m] = nn.ModuleList(norm_layer_list)      
                      
        if self.use_shared:
            block = MoEBlockFlashAttn if self.use_moe else BlockFlashAttn

            block_list, patch_merge_list, norm_layer_list = [], [], []
            kwargs = dict(
                    num_experts=num_experts, num_experts_per=num_experts_per                            
                ) if self.use_moe else {}                        
            
            for idx, d in enumerate(self.depth):
                dim_curr = embed_dim[2+idx]
                block_list.extend([
                    block(
                        dim=dim_curr, num_heads=num_heads, mlp_ratio=mlp_ratio,  qkv_bias=True, qk_scale=None, norm_layer=norm_layer,
                        **kwargs)
                    for i in range(d)])
                norm_layer_list.append(norm_layer(dim_curr))                
                
                dw = self.num_merge[idx]
                # dw = 2
                if idx < len(self.depth) - 1:                            
                    patch_merge_list.append(PatchMergeConv(embed_dim=dim_curr, exp_dim=embed_dim[2+idx+1], downsample=dw, norm_layer=norm_layer))
                else:
                    patch_merge_list.append(nn.Identity())

            self.shared_encoder = nn.ModuleList(block_list)
            self.shared_patch_merge = nn.ModuleList(patch_merge_list)
            self.shared_norm = nn.ModuleList(norm_layer_list)
                

        self.initialize_weights()

    def initialize_weights(self):
        # initialization               
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], self.num_patches, cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))        

    def forward(self, inputs, mask_dict, ids_keep_dict, modalities_to_use):        
        
        conv_embeddings = []        
        ids_keep = []
        latents_specific = []
        latents_shared = None             
        
        pe_list_0 = []

        for i, m in enumerate(modalities_to_use):            
            x_raw, mask = inputs[m], mask_dict[m]
            mask = mask.view(x_raw.shape[0], -1, 1)  # (N, L, 1)            
            N = x_raw.shape[0]
            
            x_proj = self.conv_encoders[m](x_raw)                 
            if m == 'SaO2':
                repeat_factor = 100 // self.patch_size
                x_proj = x_proj.repeat_interleave(repeat_factor, dim=1)
            x_proj = x_proj * (1.0 - mask)
            ids_keep_m = ids_keep_dict[m]
            # lg_ids_keep.append(lg_ids_keep_m)
            
            # Will be combined with shared small     
            if self.pos_enc == 'sinusoidal':           
                x_proj = x_proj + self.pos_embed      
            
            
            x_proj = torch.gather(x_proj, dim=1, index=ids_keep_m.unsqueeze(-1).repeat(1, 1, x_proj.shape[-1]))  # shuffle and filter # (N, number of keep large patches, projected dim)
            conv_embeddings.append(x_proj)
            
        ii= 0
        latents = conv_embeddings
        latents_sh = []
        for j, curr_depth in enumerate(self.specific_depth):
            specific_list = []
            for i,m in enumerate(modalities_to_use):                
                x_proj = latents[i]
                # latents_sh.append(self.specific_patch_merge[m][j](x_proj))
                if j > 0:
                    x_proj = self.specific_patch_merge[m][j-1](x_proj)                             
                    if j == len(self.specific_depth) -1:
                        latents_sh.append(x_proj)
                if self.pos_enc == 'rope':
                    pe = self.rope_lst[j].unsqueeze(0).to(dtype=x_proj.dtype, device=x_proj.device)  # (1, max_seq_len, dim)                            
                    pe = pe.repeat(N, 1, 1)  # (N, max_seq_len, dim)
                    if j == 0:
                        ids_keep_m = ids_keep_dict[m]
                        pe = torch.gather(pe, dim=1, index=ids_keep_m.unsqueeze(-1).repeat(1, 1, pe.shape[-1]))  # filter only large patches
                        pe_list_0.append(pe)                    
                else:
                    pe = None
                    
                for blk in self.specific_encoders[m][ii:ii+curr_depth]:                    
                    x_proj, _ = blk(x_proj, rope=pe)
  
                x_proj = self.specific_norms[m][j](x_proj)                   
                specific_list.append(x_proj)                                
  
            latents = specific_list
            ii += curr_depth                

            latents_specific.append(specific_list)

        gating_scores = []        
        M = len(modalities_to_use)        
        
        if self.use_shared:                        
            x_shared = torch.stack(latents_sh, dim=0)  # (M ,N, L, D)                                                
            # x_shared = torch.stack(latents_sh, dim=1)  # (N ,M, L, D)                                                
            
            ii = self.depth[0]
            shared_list = []
            for j, curr_depth in enumerate(self.depth):                
                if j < len(self.depth) - 1: continue
                if self.pos_enc == 'rope':                    
                    pe = self.rope_lst[j].unsqueeze(0).to(dtype=x_shared.dtype, device=x_shared.device)  # (1, max_seq_len, dim)
                    pe = pe.repeat(N * M, 1, 1)  # (N, max_seq_len, dim)
                    # pe = pe.repeat(N, M, 1)  # (N, max_seq_len, dim)
                    pe = rearrange(pe, '(n m) l d -> n (m l) d', m = M)                    
                    
                x_shared = rearrange(x_shared, 'm n l d -> n (m l) d', m = M)                
                              
                for blk in self.shared_encoder[ii:ii+curr_depth]:                    
                    x_shared, score = blk(x_shared, rope=pe if self.pos_enc == 'rope' else None)
                    gating_scores.append(score)                     
               
                x_shared = self.shared_norm[j](x_shared)
                x_shared = rearrange(x_shared, 'n (m l) d -> m n l d', m = M)
                    
                shared_list.append(x_shared)                   
                
            latents_shared = shared_list     
            
        return latents_shared, latents_specific, gating_scores
    
    
    
    
    
    
    
class MultiEncoderClassification(MultiEncoder):
    def __init__(self, sig_len=6000, patch_size=10,
                 embed_dim=[32,64,128], depth=[2,2,4], num_heads=8,
                 specific_depth=[2,2,2],
                 mlp_ratio=4, norm_layer=nn.LayerNorm,
                 modalities=["EEG","EOG"], num_experts=2, num_experts_per=1,
                 use_shared=True, use_moe=True, pos_enc='sinusoidal'):
        super().__init__(sig_len=sig_len, patch_size=patch_size,
                 embed_dim=embed_dim, depth=depth, num_heads=num_heads,
                 specific_depth=specific_depth,
                 mlp_ratio=mlp_ratio, norm_layer=norm_layer,
                 modalities=modalities, num_experts=num_experts, num_experts_per=num_experts_per,
                 use_shared=use_shared, use_moe=use_moe, pos_enc=pos_enc)
    
    def forward(self, inputs, modalities_to_use):        
        
        conv_embeddings = []        
        latents_specific = []
        gating_scores = []
        latents_shared = []
        M = len(modalities_to_use)
        
        for i, m in enumerate(modalities_to_use):
            x_raw = inputs[m]                       
            
            x_proj = self.conv_encoders[m](x_raw)
            
            if m == 'SaO2':
                repeat_factor = 100 // self.patch_size
                x_proj = x_proj.repeat_interleave(repeat_factor, dim=1)                
                
            # Will be combined with shared small
            if self.pos_enc == 'sinusoidal':
                x_proj = x_proj + self.pos_embed                        
            
            conv_embeddings.append(x_proj)
            
        ii  = 0
        latents = conv_embeddings
        latents_sh = []
        for j, curr_depth in enumerate(self.specific_depth):
            specific_list = []
            for i,m in enumerate(modalities_to_use): 
                x_proj = latents[i]
                N, L, D = x_proj.shape                
                # latents_sh.append(self.specific_patch_merge[m][j](x_proj.view(N, -1, 2, D).mean(2)))
                
                if j > 0:
                    x_proj = self.specific_patch_merge[m][j-1](x_proj)
                    if j == len(self.specific_depth) -1:
                        latents_sh.append(x_proj)
                
                if self.pos_enc == 'rope':
                    pe = self.rope_lst[j].unsqueeze(0).to(dtype=x_proj.dtype, device=x_proj.device)  # (1, max_seq_len, dim)                            
                    lj = x_proj.shape[1]
                    pe = pe[:, :lj]
                    pe = pe.repeat(N, 1, 1)  # (N, max_seq_len, dim)                    

                else:
                    pe = None
                    
                for blk in self.specific_encoders[m][ii:ii+curr_depth]:                    
                    x_proj, _ = blk(x_proj, rope=pe) 
                x_proj = self.specific_norms[m][j](x_proj)                                       
                
                if j == 0:
                    x_proj = x_proj.view(N, -1, 2, D).mean(2)
                specific_list.append(x_proj)

                # x_proj = self.specific_patch_merge[m][j](x_proj)
                
                # latents_sh.append(x_proj)
            latents = specific_list                                       
            ii += curr_depth
            
            latents_specific.append(specific_list)
            
        if self.use_shared:                               
            
            x_shared = torch.stack(latents_sh, dim=0)  # (M ,N, L, D)            
            
            ii = self.depth[0]
            shared_list = []
            
            for j, curr_depth in enumerate(self.depth):                
                if j < len(self.depth) - 1: continue
                if self.pos_enc == 'rope':
                    pe = self.rope_lst[1].unsqueeze(0).to(dtype=x_shared.dtype, device=x_shared.device)  # (1, max_seq_len, dim)
                    lj = x_shared.shape[2]
                    pe = pe[:, :lj]
                    pe = pe.repeat(N*M, 1, 1)  # (N, max_seq_len, dim)                                    
                    pe = rearrange(pe, '(n m) l d -> n (m l) d', m = M)
                    
                x_shared = rearrange(x_shared, 'm n l d ->  n (m l) d')  # (N*M, L, D)                

                for blk in self.shared_encoder[ii:ii+curr_depth]:                    
                    x_shared, _ = blk(x_shared, rope=pe if self.pos_enc == 'rope' else None)                        
                
                x_shared = self.shared_norm[j](x_shared) # (N, M * L, D)                                    
                x_shared = rearrange(x_shared, 'n (m l) d -> m n l d', m = M)
                latents_shared.append(x_shared)                                     
                
        return latents_shared, latents_specific, gating_scores