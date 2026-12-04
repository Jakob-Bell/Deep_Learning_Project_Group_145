#!/bin/bash
# last seed repeats: max pooling (both datasets) and lr 1e-4 on SQuAD, seeds 1 and 2
#BSUB -J dpr_last_seeds
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 06:00
#BSUB -o logs/last_seeds_%J.out
#BSUB -e logs/last_seeds_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
mkdir -p ../dpr_training_results/squad_experiments ../evaluation_results/squad_experiments
mkdir -p ../dpr_training_results/fiqa_experiments ../evaluation_results/fiqa_experiments

# train + eval one model; pooling is passed per run
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# SQuAD: lr 1e-4 (seed 0 = lr_1e-4)
run squad lr_1e-4_seed1 model.pooling_type=mean training.lr=0.0001 training.epochs=12 seed=1
run squad lr_1e-4_seed2 model.pooling_type=mean training.lr=0.0001 training.epochs=12 seed=2

# max pooling at baseline settings (seed 0 = max)
run squad max_seed1 model.pooling_type=max training.epochs=12 seed=1
run squad max_seed2 model.pooling_type=max training.epochs=12 seed=2
run fiqa max_seed1 model.pooling_type=max seed=1
run fiqa max_seed2 model.pooling_type=max seed=2

echo "done"
