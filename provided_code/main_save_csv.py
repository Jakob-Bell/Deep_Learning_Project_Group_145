import hydra
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.dpr import DPR

# I gotta import these so I can run the tf-idf expermients
from src.retrievers.tf_idf_noidf import TFIDF as TFIDFNoIDF
from src.retrievers.tf_idf_notf import TFIDF as TFIDFNoTF


# Importing pandas so I can save as a csv
import pandas as pd

# Making a new hydra yaml that uses a custom config
@hydra.main(config_path='config', config_name='full_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    test_queries =  [Query(corpus.test['question'][idx], 
                           id=corpus.test['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           ) 
                        for idx in range(corpus.test.num_rows)
                    ]

    # getting config stuff so we can print it with the results
    retriever_type = cfg.retriever.method
    top_k = cfg.top_k
    dataset = cfg.dataset.name


    ### Initialize TF-IDF or BM25 class based on the retriever chosen
    if retriever_type == "tf_idf":
        tf_idf = TFIDF(documents=corpus.all_documents)
    
    elif retriever_type == "bm25":
        # we added the k1=cfg.retriever.k1, b=cfg.retriever.b since I put it in the yaml and we can change it
        tf_idf = BM25(documents=corpus.all_documents, k1=cfg.retriever.k1, b=cfg.retriever.b)

    elif retriever_type == 'dpr': # encodes every passage once with the trained document encoder
        tf_idf = DPR(cfg, documents= corpus.all_documents)
   
    # These two below are the two for the tfidf tests
    elif retriever_type == "tf_idf_noidf":
        tf_idf = TFIDFNoIDF(documents=corpus.all_documents)
    elif retriever_type == "tf_idf_notf":
        tf_idf = TFIDFNoTF(documents=corpus.all_documents)
    
    else: 
        print('No retriever matches that')
    
    ### Retrieve top-k relevant queries
    tfidf_train_relevancies = retrieveQueryAndGetRelevancies(tf_idf, train_queries, k=cfg.top_k)
    tfidf_val_relevancies = retrieveQueryAndGetRelevancies(tf_idf, val_queries, k=cfg.top_k)
    tfidf_test_relevancies = retrieveQueryAndGetRelevancies(tf_idf, test_queries, k=cfg.top_k)

    ### Evaluate
    train_scores = Evaluate(tfidf_train_relevancies, train_queries)
    val_scores = Evaluate(tfidf_val_relevancies, val_queries)
    test_scores = Evaluate(tfidf_test_relevancies, test_queries)

    # Printing results
    #print(f"\nRetriever configuration:", {"type": retriever_type, "top_k": top_k, "dataset": dataset})
    if retriever_type == "bm25":
        print(f"\nRetriever configuration:", {"type": retriever_type, "top_k": top_k, "dataset": dataset, "k1": cfg.retriever.k1, "b": cfg.retriever.b})
    else:
        print(f"\nRetriever configuration:", {"type": retriever_type, "top_k": top_k, "dataset": dataset})
    print(f'Train results: {train_scores}')
    print(f'Val results: {val_scores}')
    print(f'Test results: {test_scores}')

    print(cfg.retriever.method)

    # making my csv of results
        # I know that this doesn't rewrite the whole csv each time, I wanted it like that so I could keep doing it
        # final csv will be started fresh

    # adds a row at the end of the df with the new data
    new_results_row = [
        retriever_type, top_k, dataset, cfg.retriever.get("k1"), cfg.retriever.get("b"),train_scores["recall"], train_scores["precision"], train_scores["mrr"],
        val_scores["recall"], val_scores["precision"], val_scores["mrr"], test_scores["recall"], test_scores["precision"], test_scores["mrr"],
    ]

    # now we save as a new row of the csv
    pd.DataFrame([new_results_row]).to_csv("../evaluation_results/bm25_tfidf_all_results.csv", mode="a", header=False, index=False)

if __name__ == '__main__':
    main()