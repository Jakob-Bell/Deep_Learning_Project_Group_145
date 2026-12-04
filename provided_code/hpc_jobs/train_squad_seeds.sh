#!/bin/bash
# final SQuAD setting with 2 more seeds, so both datasets get a 3-seed mean
#BSUB -J dpr_squad_seeds
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 04:00
#BSUB -o logs/squad_seeds_%J.out
#BSUB -e logs/squad_seeds_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code

mkdir -p ../dpr_training_results/squad_experiments ../evaluation_results/squad_experiments

# train + eval one model
# usage: run <dataset> <name> [overrides...]
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data model.pooling_type=mean training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.pooling_type=mean model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# same as squad base, just different seeds
run squad base_seed1 training.epochs=12 seed=1
run squad base_seed2 training.epochs=12 seed=2

echo "done"
