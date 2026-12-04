#!/bin/bash
# CLS runs with seed, so CLS vs mean is compared on the same setup
# submit from provided_code: bsub < train_cls_seeded.sh
#BSUB -J dpr_cls_seeded
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -M 8GB
#BSUB -W 02:00
#BSUB -o logs/cls_seeded_%J.out
#BSUB -e logs/cls_seeded_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code

mkdir -p ../dpr_training_results/{fiqa,squad}_experiments ../evaluation_results/{fiqa,squad}_experiments

# like in train_followup.sh, except pooling isn't hardcoded to mean
run () {
  data=$1; name=$2; shift 2
  echo "starting $data $name"
  python train_dpr.py device=cuda dataset=$data training.save_dir=exp_$data/$name "$@" > ../dpr_training_results/${data}_experiments/$name.log 2>&1
  python main.py dataset=$data retriever=dpr model.query_encoder_weights_path=exp_$data/$name/query_encoder.pt model.document_encoder_weights_path=exp_$data/$name/document_encoder.pt "$@" > ../evaluation_results/${data}_experiments/$name.txt 2>&1
}

# epochs match the seeded mean runs (fiqa 20, squad 12)
run fiqa cls model.pooling_type=cls
run squad cls model.pooling_type=cls training.epochs=12

echo "done"
