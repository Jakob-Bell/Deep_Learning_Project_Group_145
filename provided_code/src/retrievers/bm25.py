from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np # need it for the np.float dtype part

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.bm25_matrix = self.GetDocumentBM25Vectors()
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        # retruns a dict of the document lengths and and single value that is our avg document length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    # TODO: Add methods for computing self.bm25_matrix
    def GetInverseDocumentFrequenciesBM25(self) -> dict[str, float]:
            """
            Returns a dict with terms and their corresponding inverse document frequencies.
            """
            # Counting how many documents we have in the corpus
            N = len(self.index.GetDocuments())

            # How many documents the terms shows up in (it is a dictionary so we gotta index with [])
            q_i = self.GetDocumentFrequencies()

            # Returns the dictionary with the term as a key and the bm25 idf as the value 
            # we add 1 to N and 0.5 to the term frequency 
            return {term: np.log((N + 1)/(q_i[term] + 0.5)) for term in self.corpus_vocabulary}
            #raise NotImplementedError()


    def GetDocumentBM25Vectors(self):
        '''
        
        '''
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        bm25_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # getting the average number of terms in a document
        d_lens, d_avg = self.GetDocumentLengths()

        # getting the BM25 IDF part
        bm25_idf = self.GetInverseDocumentFrequenciesBM25()

        # getting the documents 
        docs = self.index.GetDocuments()

        # Getting the term Frequencies (TF: bm25) for the docs (D)
        for i, doc in enumerate(docs):
            # dict of the terms and their frequencies in the doc
            term_freq = self.GetDocumentTermCounts(doc)

            # One of the documents is empty so max gets an error if we don't skip that document with this
            if not term_freq:
                continue

            # Getting the right document length
            d_j_len = d_lens[doc]
            
            # now go through each term to get the tf(term (q_i), document (D_i))
            for term, n in term_freq.items():
                # dividing the times the term q_i appears in the document D by count of the most appearing term 
                # n + k1 * (1 - b + b * |D|/avg)
                tf_q_i = (n * (self.k1 + 1)) / (n + self.k1 * (1 - self.b + self.b * (d_j_len / d_avg)))

                # computing the tf * idf part
                tf_idf = tf_q_i * bm25_idf[term]

                # adding the score with i being the index for the document 
                # Using the term_to_index to map the term to the position in the matrix
                # so it should go to document row i, then column for the term then we set it to the tf_idf value we made
                bm25_matrix[i, self.term_to_index[term]] = tf_idf

            
        return bm25_matrix.tocsr()   # Convert to CSR format for efficient row slicing

    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores