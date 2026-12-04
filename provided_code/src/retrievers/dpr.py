
from src.retrievers.models.encoder import TransformerEncoder # TransformerEncoder (from encoder.py) turns a text into a vector of 128 dimensions
from src.retrievers.base_retriever import Retriever # this is the common class for all search methods
from src.retrievers.models.pretrained_encoder import PretrainedEncoder # set pretrained Bert-base encoder
from transformers import AutoTokenizer # like in the course notebook 6.1 - we use the tokenizer of the BERT model "bert-base-uncased"

# "bert-base-uncased" knows 30.522 words and words it doesn't know are split into known parts and rest. No word is lost.
# BERT's weights are not use

import torch
import numpy as np


class DPR(Retriever): # every DPR object gets the methods written in the Retriever calss (in base_retriever.py). 
    def __init__(self, cfg, documents=None, index_path=None): #documents and index_path are added for searching, training can do without
        self.cfg = cfg #stores the confic on the object so the other methods can read it too
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model.tokenizer) # loads the bert-base-uncased tokenizer; turns text into token IDs
        self.query_encoder, self.document_encoder = self.__load_models() # builds one transformer encoder for passages and one for questions
        self.document_embeddings=None  # empty slot for passage vectors
        if documents is not None or index_path is not None: # checks whether there's anything to search through
            super().__init__(documents,index_path) # runs Retriever.__init__ that builds self.index
            self.BuildDocumentEmbeddings() # encodes every passage in self.index into a 128 dimension vector
    
    def __load_models(self):
        # n_layers, n_heads, emb_in, hidden_dim, feed_forward_dim
        # all settings adapted from encoder.yaml
        pretrained_name = self.cfg.model.get('pretrained_name', None) # NEW: only set in model/bert.yaml
        if pretrained_name: # NEW: pretrained BERT-base instead of our own encoder
            query_encoder = PretrainedEncoder(pretrained_name, self.cfg)
            document_encoder = PretrainedEncoder(pretrained_name, self.cfg)
        else: # our own encoder (default, unchanged)
            query_encoder = TransformerEncoder(self.cfg.model.n_layers, self.cfg.model.n_heads, self.cfg.model.emb_dim, self.cfg.model.hidden_dim, self.cfg.model.feed_forward_dim, cfg= self.cfg, vocab_size=self.tokenizer.vocab_size, dropout=self.cfg.model.dropout)
            document_encoder = TransformerEncoder(self.cfg.model.n_layers, self.cfg.model.n_heads, self.cfg.model.emb_dim, self.cfg.model.hidden_dim, self.cfg.model.feed_forward_dim, cfg=self.cfg, vocab_size=self.tokenizer.vocab_size, dropout=self.cfg.model.dropout)
        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
            
        if query_weights_path: query_encoder.load_state_dict(torch.load(query_weights_path))  # runs after training
        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None) 
        if document_weights_path: document_encoder.load_state_dict(torch.load(document_weights_path))
        device = torch.device(self.cfg.device) # cpu by default, cuda when run with device=cuda
        return query_encoder.to(device), document_encoder.to(device)
    
    
    def Tokenize(self, texts, max_length):
        #turns a list of strings into a dictionary with input_ids and attention_mask that the encoder can read, max_length differs between passages and questions
        return self.tokenizer(texts, padding= True, truncation= True, max_length=max_length, return_tensors="pt") #returns PyTorch tesnors instead of Python list

    @torch.no_grad() #Turns off gradient tracking for the whole method because this is only used for the encoder, not for training
    def Encode(self, texts, encoder, max_length, batch_size=128): 
        encoder.eval() # switches the encoder to evaluation mode, which turns off dropout. Like this, the same text produces the same vector each time.
        device = next(encoder.parameters()).device #same device as the encoder 
        vectors=[] 
        for start in range(0, len(texts), batch_size): # collection of each batch's vectors
            batch_texts = texts[start: start + batch_size]
            batch=self.Tokenize(batch_texts, max_length).to(device) 
            batch_vectors = encoder(batch["input_ids"], batch["attention_mask"])
            vectors.append(batch_vectors.cpu())

        return torch.cat(vectors)

    def BuildDocumentEmbeddings(self):
        texts = [document.GetText() for document in self.index.GetDocuments()] # encodes every passage once and implements the vector database
        self.document_embeddings = self.Encode(texts, self.document_encoder, self.cfg.model.document_max_length) 

    def CalculateScores(self, queries):
        query_embeddings = self.Encode(queries, self.query_encoder, self.cfg.model.query_max_length) # encodes every question
        return (query_embeddings @self.document_embeddings.T).numpy() # numpy() converts the result to a NumPy array, because Lookup in the starter works with NumPy to sort the scores
