import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
import math
import copy

def clones(module, N): #N layers
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class Embeddings(nn.Module): # embedding weights are multiplied by the square root od d_model so that word information and position information enter the model with about the same strength (Vaswani et al. (2017)
    def __init__(self, d_model, vocab):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model #stored for the scaling in forward

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model) # word vectors are scaled so that they are as large as the positional encoding

class PositionalEncoding(nn.Module): #Fixed sinusoidal position vectors added to the embeddings (course notebook 6.1) so attention knows the token order
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) # applied after adding positions to the word vectors
        pe = torch.zeros(max_len, d_model) # one row per position, one column per embedding dimension
        position = torch.arange(0, max_len).unsqueeze(1) 
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term) # even dimensions: sine
        pe[:, 1::2] = torch.cos(position * div_term) # odd dimensions: cosine
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])
    
def attention(query, key, value, mask=None, dropout=None):
    #Scaled dot-product attention (course notebook 6.1, cell 46)
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -math.inf)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    #Multi-head attention (course notebook 6.1, cell 47) executed by explicit per-head dimension d_k. Stores the attention maps in self.attn.

    def __init__(self, h, d_model, d_k, dropout=0.1):
        super().__init__()
        self.d_k = d_k
        self.h = h
        self.linears = clones(nn.Linear(d_model, h*d_k), 3)
        self.linears.append(nn.Linear(h*d_k,d_model))
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears, (query, key, value))]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


class SublayerConnection(nn.Module):
    #Residual connection around a sublayer, with LayerNorm applied first (pre-norm)
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    #FFN(x) = W2 · ReLU(W1 x), same weights for every token
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    #Self-attention and feed-forward
    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class Encoder(nn.Module):
    #Stack of N encoder layers + final LayerNorm (needed because of pre-norm).
    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, cfg, vocab_size: int, dropout:float = 0.1, max_len: int=512): #dropout parameter as in the course
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.vocab_size = vocab_size
        self.cfg=cfg
        self.dropout_p = dropout
        self.max_len=max_len
        self.setup_model()

    def setup_model(self):
        self.embed = nn.Sequential(
            Embeddings(self.emb_dim, self.vocab_size), 
            PositionalEncoding(self.emb_dim, self.dropout_p, self.max_len))
        layer=EncoderLayer(self.emb_dim, MultiHeadedAttention(self.n_heads, self.emb_dim, self.hidden_dim, self.dropout_p),PositionwiseFeedForward(self.emb_dim, self.feed_forward_dim, self.dropout_p),self.dropout_p)
        self.model = Encoder(layer, self.n_layers)
        for p in self.parameters(): 
            if p.dim() > 1:
                nn.init.xavier_uniform_(p) # keeps embedding too small
                nn.init.normal_(self.embed[0].lut.weight, mean=0.0, std=self.emb_dim ** -0.5)  #std 1/sqrt(d), so after the x sqrt(d) scaling in Embeddings words are as strong as the positional encoding

    def pool(self, x, attention_mask=None):            #Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension and returns a pooled vector of shape batch_size x emb_dim
        if attention_mask is None:
            attention_mask = torch.ones(x.shape[:2], device=x.device)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        if self.cfg.model.pooling_type == 'cls':
            return x[:,0]
        
        if self.cfg.model.pooling_type == 'max':
            return x.masked_fill(mask==0, -math.inf).max(dim=1).values
        
        if self.cfg.model.pooling_type == 'mean':
            return (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        raise ValueError(f"Unknown pooling_type: {self.cfg.model.pooling_type}")

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:   # Run a forward pass
       
        if attention_mask is None:
            attention_mask = torch.ones_like(x)
        h = self.embed(x)
        h = self.model(h, attention_mask.unsqueeze(1))
        return self.pool(h, attention_mask)

    def attention_maps(self):
        return [layer.self_attn.attn for layer in self.model.layers] 