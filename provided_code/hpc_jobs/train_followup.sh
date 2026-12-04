#!/bin/bash
# follow-up: lower learning rates with 40 epochs on FiQA, best candidates on SQuAD
#BSUB -J dpr_followup
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 04:00
#BSUB -o logs/followup_%J.out
#BSUB -e logs/followup_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
mkdir -p ../dpr_training_results/fiqa_experiments ../evaluation_results/fiqa_experiments
mkdir -p ../dpr_training_results/squad_experiments ../evaluation_results/squad_experiments

# trains one model and evaluates it right after
# first argument is the dataset, second the run name, the rest are settings we change for that run
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data model.pooling_type=mean training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.pooling_type=mean model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# FiQA: the lower learning rates were still improving at epoch 20, so give them more epochs
run fiqa lr_1e-4_ep40 training.lr=0.0001 training.epochs=40
run fiqa lr_5e-5_ep40 training.lr=0.00005 training.epochs=40

# SQuAD: check if the best FiQA candidates also help here (bigger val set, less noise)
run squad base training.epochs=12
run squad lr_1e-4 training.lr=0.0001 training.epochs=12
run squad layers_2 model.n_layers=2 training.epochs=12

echo "all runs finished"
