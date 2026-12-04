import hydra
import random
import torch
from torch.utils.data import DataLoader
from src.data_utils.corpus import Corpus
from src.data_utils.dataset import DPRTrainingDataset, DPRCollator
from src.retrievers.dpr import DPR
from src.training.trainer import Trainer

@hydra.main(config_path='config', config_name='full_experiment.yaml', version_base=None)
def main(cfg):
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    corpus=Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    dpr=DPR(cfg) 
    collator=DPRCollator(dpr.tokenizer, cfg)
    train_loader=DataLoader(DPRTrainingDataset(corpus.train), batch_size=cfg.training.batch_size, shuffle=True, drop_last=True, collate_fn=collator) #random batches per epoch
    val_loader= DataLoader(DPRTrainingDataset(corpus.val.shuffle(seed=0)), batch_size=cfg.training.batch_size, shuffle=False, drop_last=True, collate_fn=collator) # shuffled once to undo the sorting by paragraph
    trainer=Trainer(cfg, train_loader, val_loader)
    trainer.train(dpr.query_encoder, dpr.document_encoder)

if __name__ =='__main__': # Start main() only if this file is run directly, not when it’s imported
    main()