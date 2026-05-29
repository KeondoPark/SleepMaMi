# SleepMaMi
This is the code respository for **SleepMaMi: A Universal Sleep Foundation Model for Integrating Macro- and Micro-structures**

## Abstract
>While the shift toward unified foundation models has revolutionized many deep learning domains, sleep medicine remains largely restricted to task-specific models that focus on localized micro-structure features. These approaches often neglect the rich, multi-modal context of Polysomnography (PSG) and fail to capture the global macro-structure of a full night's sleep. To address this, we introduce SleepMaMi, a Sleep Foundation Model engineered to master both hour-long sleep architectures and fine-grained signal morphologies. Our framework utilizes a hierarchical dual-encoder design: a Macro-Encoder to model full-night temporal dependencies and a Micro-Encoder to capture short-term characteristics from biosignals. Macro-Encoder is trained via Demographic-Guided Contrastive Learning, which aligns overnight sleep patterns with objective subject metadata, such as age and sex, to refine global representations. Micro-Encoder is optimized via a hybrid Masked Autoencoder (MAE) and multi-modal contrastive objective. Pre-trained on a massive corpus of >20,000 PSG recordings (15.8K hours), SleepMaMi outperforms existing foundation models across a diverse suite of downstream tasks, demonstrating superior generalizability and label-efficient adaptation for clinical sleep analysis.


## Prerequisites
```
conda create -n sleepmami python==3.9
conda activate sleepmami
pip install -r requirements.txt

# conda install -c "nvidia/label/cuda-12.1.1" cuda-nvcc cuda-cudart-dev libcublas-dev libcurand-dev # if necessary
pip install flash-attn==2.7.4.post1 --no-build-isolation --cache-dir /tmp/pip_cache
apt update
apt install libgl1-mesa-glx
pip install mamba-ssm==2.2.3.post2 --no-build-isolation
```


## Data preprocessing
Please prepare pretraining and finetuning data, following [README](data/README.md) in `data` directory.

## Pretraining
### Micro-Encoder pretraining
After pretraining dataset is prepared, prepare a config file(`*.yaml`) in `configs` directory.

Example config files are provided in `configs` directory.

Use the following command to start pretraining:
```
python pretrain.py --config PT_6mod_9ds_CL
```


### Macro-Encoder pretraining
Similar to Micro-Encoder pretraining, prepare a config file in `configs` directory.

Then use the following command to start Macro-Encoder pretraining
```
python pretrain_seq.py --config PTseq_6mod_9ds_CL_full_night
```


### Downstream tasks
After pretraining is completed, finetuning on downstream tasks can be done with the following command:
```
python finetune.py --config FT_6mod_CL
```
The config file should be located in `configs` directory. `ft_task` variable should be set to specify the finetuning task (e.g. sleep_staging, apnea_seg, diag, etc.)


### Pretrained checkpoints and Inference
To be completed.


## BibTeX
Please use the below bibtex when you reference our work!
```
@inproceedings{
park2026sleepmami,
title={SleepMaMi: A Universal Sleep Foundation Model for Integrating Macro- and Micro-structures},
author={Park, Keondo and Na, Younghoon and Choi, You Rim and Ryu, Hyunwoo and Shin, Hyun-Woo and Kim, Hyung-Sin},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=e9hvlHlUas}
}
```