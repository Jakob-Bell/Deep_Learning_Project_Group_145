#!/bin/bash
# FiQA experiments: one setting changed per run, seed 0, evaluated right after training
#BSUB -J fiqa_exp
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 03:00
#BSUB -o logs/fiqa_exp_%J.out
#BSUB -e logs/fiqa_exp_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
mkdir -p ../dpr_training_results/fiqa_experiments ../evaluation_results/fiqa_experiments

# trains one model and evaluates it right after
# first argument is the run name, the rest are settings we change for that run
# the settings also go to main.py, otherwise it builds the wrong model size (e.g. for n_layers)
run () {
  name=$1; shift
  echo "starting $name"
  python train_dpr.py device=cuda dataset=fiqa model.pooling_type=mean training.save_dir=exp_fiqa/$name "$@" > ../dpr_training_results/fiqa_experiments/$name.log 2>&1
  python main.py dataset=fiqa retriever=dpr model.pooling_type=mean model.query_encoder_weights_path=exp_fiqa/$name/query_encoder.pt model.document_encoder_weights_path=exp_fiqa/$name/document_encoder.pt "$@" > ../evaluation_results/fiqa_experiments/$name.txt 2>&1
}

# baseline, plus two other seeds to see how much results change by chance
run base
run base_seed1 seed=1
run base_seed2 seed=2

# learning rate
run lr_5e-5 training.lr=0.00005
run lr_1e-4 training.lr=0.0001
run lr_5e-4 training.lr=0.0005

# weight decay
run wd_0.1 training.weight_decay=0.1

# batch size (more or fewer in-batch negatives)
run bs_32 training.batch_size=32
run bs_128 training.batch_size=128

# number of encoder layers
run layers_2 model.n_layers=2
run layers_4 model.n_layers=4

echo "all runs finished"
