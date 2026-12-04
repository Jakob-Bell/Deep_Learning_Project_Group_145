#!/bin/bash
# DPR with pretrained BERT-base on SQuAD, same setup as the FiQA bert run
#BSUB -J dpr_bert_squad
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -M 16GB
#BSUB -W 08:00
#BSUB -o logs/bert_squad_%J.out
#BSUB -e logs/bert_squad_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
export HF_HUB_OFFLINE=1

mkdir -p ../dpr_training_results/squad_experiments ../evaluation_results/squad_experiments

# 5 epochs ~ 12.5k steps, FiQA plateaued after ~850 so this is plenty (best val loss checkpoint is kept anyway)
python train_dpr.py device=cuda dataset=squad model=bert training.lr=2e-5 training.batch_size=32 training.epochs=5 training.save_dir=exp_squad/bert > ../dpr_training_results/squad_experiments/bert.log 2>&1
python main.py device=cuda dataset=squad retriever=dpr model=bert model.query_encoder_weights_path=exp_squad/bert/query_encoder.pt model.document_encoder_weights_path=exp_squad/bert/document_encoder.pt > ../evaluation_results/squad_experiments/bert.txt 2>&1

echo "done"
