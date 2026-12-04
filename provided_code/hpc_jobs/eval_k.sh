#!/bin/bash
# Evaluation only: final models at k = 25 and 50 (weights from earlier training runs)
#BSUB -J dpr_eval_k
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -M 16GB
#BSUB -W 06:00
#BSUB -o logs/eval_k_%J.out
#BSUB -e logs/eval_k_%J.err

module load python3/3.11.9
source ~/dpr-env/bin/activate
cd ~/deep_learning/provided_code
export HF_HUB_OFFLINE=1

for k in 25 50; do
  # BERT-base
  python main.py device=cuda dataset=fiqa retriever=dpr model=bert top_k=$k model.query_encoder_weights_path=exp_fiqa/bert/query_encoder.pt model.document_encoder_weights_path=exp_fiqa/bert/document_encoder.pt > ../evaluation_results/fiqa_experiments/bert_k$k.txt 2>&1
  python main.py device=cuda dataset=squad retriever=dpr model=bert top_k=$k model.query_encoder_weights_path=exp_squad/bert/query_encoder.pt model.document_encoder_weights_path=exp_squad/bert/document_encoder.pt > ../evaluation_results/squad_experiments/bert_k$k.txt 2>&1
  # own encoder (final configuration, seed 0)
  python main.py device=cuda dataset=fiqa retriever=dpr top_k=$k model.query_encoder_weights_path=exp_fiqa/lr_1e-4/query_encoder.pt model.document_encoder_weights_path=exp_fiqa/lr_1e-4/document_encoder.pt > ../evaluation_results/fiqa_experiments/lr_1e-4_k$k.txt 2>&1
done
# own encoder on SQuAD: k = 25 already done on the Mac
python main.py device=cuda dataset=squad retriever=dpr top_k=50 model.query_encoder_weights_path=exp_squad/base/query_encoder.pt model.document_encoder_weights_path=exp_squad/base/document_encoder.pt > ../evaluation_results/squad_experiments/base_k50.txt 2>&1

echo "done"
