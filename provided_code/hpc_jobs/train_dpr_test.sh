#!/bin/bash
# first SQuAD runs (CLS + mean, 20 epochs), trained before the fixed seed was added
#BSUB -J dpr_test
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 00:30
#BSUB -o logs/dpr_test_%J.out
#BSUB -e logs/dpr_test_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code

python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('gpu math ok:', (torch.ones(2, device='cuda') * 2).tolist())"
python train_dpr.py device=cuda training.epochs=1 training.save_dir=weights_test

