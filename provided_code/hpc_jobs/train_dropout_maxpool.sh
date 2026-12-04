#!/bin/bash
# last batch: dropout 0.3 (FiQA x3 seeds, SQuAD x1) + max pooling on both
# submit from provided_code: bsub < train_dropout_maxpool.sh
#BSUB -J dpr_dropout_max
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 03:00
#BSUB -o logs/dropout_max_%J.out
#BSUB -e logs/dropout_max_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code

mkdir -p ../dpr_training_results/{fiqa,squad}_experiments ../evaluation_results/{fiqa,squad}_experiments

# train + eval one model, pooling set per run
# usage: run <dataset> <name> [overrides...]
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# max pooling, baseline settings (same as the cls/mean runs)
run fiqa max model.pooling_type=max
run squad max model.pooling_type=max training.epochs=12

# dropout 0.3 on the final settings, compare against lr_1e-4 / squad base (dropout 0.1)
run fiqa dropout_0.3 model.pooling_type=mean model.dropout=0.3 training.lr=0.0001 training.epochs=30
run fiqa dropout_0.3_seed1 model.pooling_type=mean model.dropout=0.3 training.lr=0.0001 training.epochs=30 seed=1
run fiqa dropout_0.3_seed2 model.pooling_type=mean model.dropout=0.3 training.lr=0.0001 training.epochs=30 seed=2
run squad dropout_0.3 model.pooling_type=mean model.dropout=0.3 training.epochs=12

echo "done"
