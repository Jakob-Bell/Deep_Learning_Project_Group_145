#!/bin/bash
# DPR with pretrained BERT-base on FiQA, fine-tuned with our training setup
#BSUB -J dpr_bert
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -M 16GB
#BSUB -W 04:00
#BSUB -o logs/bert_%J.out
#BSUB -e logs/bert_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
export HF_HUB_OFFLINE=1  # model already downloaded on login node

mkdir -p ../dpr_training_results/fiqa_experiments ../evaluation_results/fiqa_experiments

# lr 2e-5 = usual BERT fine-tuning lr, ours (2e-4) would wreck the pretrained weights
# batch 32 since two 110M encoders don't fit at 64
python train_dpr.py device=cuda dataset=fiqa model=bert training.lr=2e-5 training.batch_size=32 training.epochs=10 training.save_dir=exp_fiqa/bert > ../dpr_training_results/fiqa_experiments/bert.log 2>&1
python main.py device=cuda dataset=fiqa retriever=dpr model=bert model.query_encoder_weights_path=exp_fiqa/bert/query_encoder.pt model.document_encoder_weights_path=exp_fiqa/bert/document_encoder.pt > ../evaluation_results/fiqa_experiments/bert.txt 2>&1

echo "done"
