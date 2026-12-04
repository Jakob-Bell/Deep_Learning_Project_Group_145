#!/bin/bash
# rerun the two FiQA settings that looked good (2 layers, lr 1e-4) with seeds 1 and 2
# to see if they still beat the baseline or if it was just noise
# submit from provided_code: bsub < train_fiqa_seeds.sh
#BSUB -J dpr_fiqa_seeds
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 02:00
#BSUB -o logs/fiqa_seeds_%J.out
#BSUB -e logs/fiqa_seeds_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code

mkdir -p ../dpr_training_results/{fiqa,squad}_experiments ../evaluation_results/{fiqa,squad}_experiments

# train + eval one model (mean pooling)
# usage: run <dataset> <name> [overrides...]
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data model.pooling_type=mean training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.pooling_type=mean model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# 2 layers (seed 0 = layers_2)
run fiqa layers_2_seed1 model.n_layers=2 seed=1
run fiqa layers_2_seed2 model.n_layers=2 seed=2

# lr 1e-4 (seed 0 = lr_1e-4)
run fiqa lr_1e-4_seed1 training.lr=0.0001 seed=1
run fiqa lr_1e-4_seed2 training.lr=0.0001 seed=2

# extra SQuAD baseline seed for variance, ~35 min
# run squad base_seed1 seed=1 training.epochs=12

echo "done"
