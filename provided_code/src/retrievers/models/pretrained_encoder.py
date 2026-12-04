import torch
import torch.nn as nn
from transformers import AutoModel

# this wraps BERT-base (pre-trained encoder) behind the same interface as the TransformerEncoder.
# Trainer, loss, dataset, collator, DPR and evaluation stay unchanged.

class PretrainedEncoder(nn.Module):
    def __init__(self, model_name, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = AutoModel.from_pretrained(model_name) # pretrained weights from Hugging Face

    def pool(self, x, attention_mask):  # same pooling as in TransformerEncoder (cls / mean)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        if self.cfg.model.pooling_type == 'cls':
            return x[:, 0]
        if self.cfg.model.pooling_type == 'mean':
            return (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        raise ValueError(f"Unknown pooling_type: {self.cfg.model.pooling_type}")

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(x)
        h = self.model(input_ids=x, attention_mask=attention_mask).last_hidden_state  # batch x tokens x 768
        return self.pool(h, attention_mask)