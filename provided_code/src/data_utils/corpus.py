import os
import shutil
import json
import random
from datasets import Dataset, DatasetDict, load_from_disk
from src.data_utils.download_retrieval_datasets import get_fiqa_dataset, get_squad_dataset

class Corpus: # essentially turns FiQA/SQuAD into one format (questions, relevant passages, IDs)
    def __init__(self, dataset_name: str, base_dir: str):
        self.dataset_name = dataset_name
        if not os.path.exists(f'{base_dir}/{self.dataset_name}'): # builds the dataset
            raw_data_dir = f'{base_dir}/raw'
            os.makedirs(raw_data_dir, exist_ok=True)
            # load and process data, splitting into train, validation and test
            self.ds = self.__load_data(base_dir=raw_data_dir)
            self.__rename_columns()
            self.relevant_ids = self.__assign_ids()
            os.makedirs(f'{base_dir}/{self.dataset_name}', exist_ok=True)
            DatasetDict(self.ds).save_to_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'w') as f:
                json.dump(self.relevant_ids, f)
            
            print(f'Saved {self.dataset_name} dataset to path {base_dir}/{self.dataset_name}.')
            shutil.rmtree(f'{base_dir}/raw')
        else: # when database already exists
            self.ds = load_from_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'r') as f:
                self.relevant_ids = json.load(f)


    @property # allows writing corpus.train and so on....
    def train(self):
        return self.ds.get('train', None) #None if the splits don't exist
    
    @property
    def val(self):
        return self.ds.get('validation', None)

    @property
    def test(self):
        return self.ds.get('test', None)

    @property
    def all_documents(self): # corpus the retrievers search: every passage from all splits
        train_text, train_ids = list(self.train['text']), list(self.train['document_id']) # collect from all three splits
        val_text, val_ids =     list(self.val['text']), list(self.val['document_id'])
        
        all_text = train_text + val_text
        all_ids = train_ids   + val_ids

        if self.test is not None:
            test_text, test_ids = list(self.test['text']), list(self.test['document_id'])
            all_text += test_text
            all_ids  += test_ids

        unique_text, unique_ids, seen_ids = [], [], set() 
        for texts, ids in zip(all_text, all_ids):
            for text, doc_id in zip(texts, ids):
                if doc_id not in seen_ids:  # keep one paragrpah per question for SQuAD
                    seen_ids.add(doc_id)
                    unique_text.append([text])
                    unique_ids.append([doc_id])

        return Dataset.from_dict({'text': unique_text, #return a Dataset format of the collection of passages for each question
                                  'document_id': unique_ids}) #keep every document only once because several questions shar ethe same paragraph in SQuAD


    def __load_data(self, base_dir) -> dict[Dataset]:        #loads the raw data and returns the splits 
        assert self.dataset_name in ['squad', 'fiqa'], f'Dataset {self.dataset_name} not supported. Options are ["squad", "fiqa"]'
        if self.dataset_name == 'fiqa':
            ds = get_fiqa_dataset(base_dir) # fiqa comes with the splits already

        elif self.dataset_name == 'squad':
            ds = get_squad_dataset(base_dir) #  SQuAD comes without the test split
            titles=sorted(set(ds['train']['title']))
            val_titles= set(random.Random(0).sample(titles, k=len(titles)//10))
            ds = {'train': ds['train'].filter(lambda x: x['title'] not in val_titles),  # since SQuAD comes without the test split, we hold out 10% of training set as validation and use the official validation set as test
                  'validation':ds['train'].filter(lambda x: x['title'] in val_titles),
                  'test': ds['validation']}

        return {key: ds[key] for key in ds.keys()}

    def __rename_columns(self) -> dict[Dataset]:
        column_mapping = {'fiqa':  'ground_truths',
                          'squad': 'context'
                         }
        
        for key in self.ds:
            self.ds[key] = self.ds[key].rename_column(column_mapping[self.dataset_name], 'text')
        return self.ds

    def __assign_ids(self): #gives every question and passage an ID
        q_id_counter = 0 #counters run across all splits, so IDs are unique in the whole dataset
        doc_id_counter = 0 
        relevant_document_ids = {}
        paragraph_ids={} # one paragraph shared by several questions gets one ID for SQuAD

        for key in self.ds:
            if self.dataset_name== 'squad': # wrap paragraphs as a list so it becomes the same foramt as FiQA
                contexts=list(self.ds[key]['text'])
                self.ds[key]= self.ds[key].remove_columns('text').add_column('text', [[context] for context in contexts])
    
            query_ids = []
            document_ids = []
            for i in range(len(self.ds[key])):
                query_ids.append(f'q{q_id_counter}')
                documents = self.ds[key]['text'][i]
                relevant_ids = []
                for doc in documents:
                    if self.dataset_name == 'squad' and doc in paragraph_ids: #paragraph already has an id 
                        relevant_ids.append(paragraph_ids[doc])
                    else: # new passage gets a new ID
                        relevant_ids.append(f'doc{doc_id_counter}')
                        paragraph_ids[doc]= f'doc{doc_id_counter}'
                        doc_id_counter += 1
                
                document_ids.append(relevant_ids)
                
                relevant_document_ids[f'q{q_id_counter}'] = relevant_ids
                q_id_counter += 1
                
            self.ds[key] = self.ds[key].add_column('query_id', query_ids) # new col: question ID and IDs of its relevant passages
            self.ds[key] = self.ds[key].add_column('document_id', document_ids)

        return relevant_document_ids
            