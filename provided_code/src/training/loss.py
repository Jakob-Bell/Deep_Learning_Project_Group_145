import torch
import torch.nn as nn
import torch.nn.functional as F # provides cross_entropy (softmax + negative LL)
import math

class DPRLoss(nn.Module):
    # DPR's in-batch-negatives constrative loss: each question's own passage is the positive, the other passages in the same batch are treated as negatives
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """
        scores=queries @ documents.T / math.sqrt(queries.size(-1)) # saves the dot product of every question with every passage in the batch. scaled by 1/sqrt(d) as in Vaswani et al. 2017
        labels=torch.arange(queries.size(0), device=queries.device) 
        return F.cross_entropy(scores, labels, reduction="none") # -log softmax of the correct passage per pair 