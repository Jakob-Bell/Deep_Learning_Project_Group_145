from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool], query: Query):
    # tp is sum(relevancies) since it is a boolean list (0,1,0,1,1...) so adding it up gives the True positives
    # fp is len(relevancies) - the sum(relevancies) (tp) 
    # since we do tp / (fp: len(relevancies) - sum(relevancies)(tp)) + (tp: sum(relevancies)) the sum(relevancies) in the denominator cancel out
    # so we can just do sum(relevancies) / len(relevancies) for precision
    return sum(relevancies) / len(relevancies)

def calculateRR(relevancies: list[bool], query: Query):
    # We do the mean part of MMR in the evaulate step
    # Here we just return 1 over the position of the first relevant document 
    for i, doc in enumerate(relevancies, start=1):
        if doc:
            return 1 / i
    
    # returns 0.0 if no relevant documents
    return 0.0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None,
              'precision': None, # Added this
              'mrr': None # Added this
              } 
    n_queries = len(queries)

    # calculating recall, prec, and mmr for everything 
    total_recall = 0
    total_prec = 0
    total_mrr = 0

    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_prec += calculatePrecision(relevancies[i], queries[i])
        total_mrr += calculateRR(relevancies[i], queries[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_prec / n_queries
    scores['mrr'] = total_mrr / n_queries

    return scores
