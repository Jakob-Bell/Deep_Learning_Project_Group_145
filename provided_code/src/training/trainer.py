import torch
import torch.nn as nn
from src.training.loss import DPRLoss
import os

class Trainer:
    def __init__(self, cfg, train_loader, val_loader): 
        self.criterion = DPRLoss() # creates the loss function once and stores it in the trainer, so the training loop can use it on every batch
        self.cfg = cfg # training setting
        self.train_loader = train_loader # batches of questions and passages
        self.val_loader = val_loader 
        self.device = torch.device(cfg.device)

    def compute_loss(self, query_encoder, document_encoder, queries, documents): # computes the loss for one batch
        queries, documents = queries.to(self.device), documents.to(self.device) #pytorch needs tensors and encoders on the same device, so they are moved 
        query_vectors = query_encoder(queries["input_ids"], queries["attention_mask"]) # questions are encoded. result has the shape (64, 128)
        document_vectors= document_encoder(documents["input_ids"], documents["attention_mask"]) # passages are encoded. The result has shape (64, 128)
        return self.criterion(query_vectors, document_vectors).mean() # returns one number for the whole batch, which backward() needs
    

    def train(self, query_encoder: nn.Module, document_encoder: nn.Module):
        query_encoder.to(self.device)
        document_encoder.to(self.device)
        params=list(query_encoder.parameters()) + list(document_encoder.parameters()) # stores all trainable weights of both encoders into one list
        optimizer = torch.optim.AdamW(params, lr=self.cfg.training.lr, weight_decay=self.cfg.training.weight_decay) # same optimiser used as in notebook 6.1; keeps a running avergae of each weight's recent gradient, so it makes steadier steps than plain gradient descent. lr is the sep size from config
        os.makedirs(self.cfg.training.save_dir, exist_ok=True) # creates a folder where the trained weights will be saved
        best_val_loss=float("inf")

        for epoch in range(self.cfg.training.epochs): # the actual training loops: outer loop (epochs)
            query_encoder.train()
            document_encoder.train()
            total_loss=0.0

            for queries, documents in self.train_loader: # inner loop (batches of questions)
                loss= self.compute_loss(query_encoder, document_encoder, queries, documents) #encode 64 questions and 64 passages, build the 64 × 64 score table, and compute how bad the model is on this batch
                optimizer.zero_grad() # clear all gradients when looping through a new batch, so that gradients from previous batches do not pile up
                loss.backward() # compute the direction for each weight which will make the loss smaller (stored in .grad)
                optimizer.step() #AdamW moves every weight a small step in the direction calculated before
                total_loss += loss.item() # adds this batch's loss to the epoch's total loss. .Item() turns the loss into a plain number
            train_loss=total_loss / len(self.train_loader) # average loss of this epoch
            val_loss = self.evaluate(query_encoder, document_encoder) # loss on the validation question 
            print(f"epoch {epoch +1}/{self.cfg.training.epochs} | train loss {train_loss: .4f} | val loss {val_loss: .4f}")
            if val_loss < best_val_loss: # Save weights only if the epoch has the lowest validation loss so far.
                best_val_loss= val_loss
                self.save(query_encoder, "query_encoder.pt")
                self.save(document_encoder, "document_encoder.pt")
                print(" saved best val loss so far")
        return query_encoder, document_encoder
    
    @torch.no_grad() # turns off gradient tracking because nothing is learned here
    def evaluate(self, query_encoder, document_encoder):  
        query_encoder.eval() # encoders are set to evaluation mode. Dropout is turned off.
        document_encoder.eval()
        total_loss=0.0
        for queries, documents in self.val_loader: # running total of the validation losses
            total_loss += self.compute_loss(query_encoder, document_encoder, queries, documents).item()
        return total_loss / len(self.val_loader)
    def save(self, encoder, filename):
        state= {name:tensor.cpu() for name, tensor in encoder.state_dict().items()}
        torch.save(state, os.path.join(self.cfg.training.save_dir, filename))
    