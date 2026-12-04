from src.data_utils.document import Document
import random
from torch.utils.data import Dataset

class DocumentDataset:
    def __init__(self, documents: list[dict]) -> None:
        self.documents: list[Document] = self.__BuildDocuments(documents)
        
    def __BuildDocuments(self, documents):
        
        return [Document(text=text, _id=_id) for entries in documents 
                    for (text, _id) in zip(entries['text'], entries['document_id'])
                ]
        
    def GetDocuments(self) -> list[Document]:
        return self.documents
    

# turning the training split into question-passsage pairs
# in case of multiple positives, they are randomly spread over epochs so that false negatives are avoided

class DPRTrainingDataset(Dataset): 
    def __init__(self, split): #builds the format for the training loop
        questions=list(split['question'])
        passages = list(split['text']) #relevant passages for each question

        self.examples = [(q, p) for q, p in zip(questions, passages) if len(p) > 0] # whoel list of correct passages
        
    def __len__(self):
    # DataLoader uses this to know the batch size of an epoche
        return len(self.examples)

    def __getitem__(self, idx): #turns into one question-passage pair
        question, positives = self.examples[idx]
        if isinstance(positives, str):
            positives = [positives] # for the SQuAD data, each passage needs to be turned into a list first, to make the random selecter work and not ouptut just a single letter from the string
        return question, random.choice(positives)

class DPRCollator: #sotres the bert-base-uncased tokenizer and the two length limits
    def __init__(self, tokenizer, cfg):
        self.tokenizer=tokenizer
        self.query_max_length=cfg.model.query_max_length # 64 for questions
        self.document_max_length=cfg.model.document_max_length # 256 for passages

    def __call__(self, batch):
        questions, passages=zip(*batch)
        queries=self.tokenizer(list(questions), padding=True, truncation=True, max_length=self.query_max_length, return_tensors="pt")
        documents=self.tokenizer(list(passages), padding=True, truncation=True, max_length=self.document_max_length, return_tensors="pt")
        return queries, documents
