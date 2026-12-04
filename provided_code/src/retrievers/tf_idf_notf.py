from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix
import re
# importing this so I don't have to do the manual counting loops
from collections import Counter


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        # this calls it and stores it so we don't have to rerun it each time in GetDocumentFrequencies
        # so you can just do self.corpus_vocabulary cause it is saved when we do the init
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """

        # We are using regex here to remove punctuation and to lowercase
        text_clean_char = re.findall(r"\b\w+\b", text.lower()) # the findall returns a list of all the cleaned words (tokens)

        return text_clean_char 

        #raise NotImplementedError()
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        # Set should return only unique stuff and no duplicates
        # we use the PreprocessText to clean everything and get rid of cap and unwanted characters
        unique_words = list(set(self.PreprocessText(query)))

        return unique_words
        # raise NotImplementedError()

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        # We get the processed words then put it in a set which won't have any duplicates
        # Set should return only unique stuff and no duplicates
        # then we put it into a list 
        unique_words = list(set(self.PreprocessText(document.GetText())))

        return unique_words
        
        #raise NotImplementedError()
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        # making an empty dictionary (setting all values to zero and self.corpus_vocabulary.. should be the terms as keys)
        # Remeber the self.corpus_vocabulary is run in init and holds all the vocab
        term_counts = {term: 0 for term in self.corpus_vocabulary}

        # loading the documnets
        docs = self.index.GetDocuments()

        for doc in docs:
            # checking if a term appears in the doc then updating the count
            # we get the vocab from the document with self.GetDoc..(doc)
            for term in self.GetDocumentVocabulary(doc):
                if term in term_counts.keys():
                    term_counts[term] += 1
        

        return term_counts
        #raise NotImplementedError()
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        # Counting how many documents we have in the corpus
        N = len(self.index.GetDocuments())

        # How many documents the terms shows up in (it is a dictionary so we gotta index with [])
        q_i = self.GetDocumentFrequencies()

        # Returns the dictionary with the term as a key and the idf as the value
        return {term: np.log(N/q_i[term]) for term in self.corpus_vocabulary}
        #raise NotImplementedError()
    
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        # Gets a list of all the words in the text. Preproc.. should return a list
        doc_text = self.PreprocessText(document.GetText())

        # here I decided to use Counter instead of making the for loop to count
        # I felt like it was simpler to do it this way
        # Also we wrap it in dict because otherwise we keeps a Counter trace thing and dict() makes it go away
        return dict(Counter(doc_text))

        #raise NotImplementedError()

    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # TODO: Add tf-idf code

        # getting the documents
        docs = self.index.GetDocuments()

        # Getting the Term frequencies (TF) for the docs (D)
        for i, doc in enumerate(docs):
            # dict of the terms and their frequencies in the doc
            term_freq = self.GetDocumentTermCounts(doc)

            # One of the documents is empty so max encounters an error if we don't skip that document with this
            if not term_freq:
                continue

            # getting the max amount of term count so we can use it as a denominator
            max_freq = max(term_freq.values())

            # now go through each term to get the tf(term (q_i), document (D_i))
            for term, n in term_freq.items():
                # dividing the times the term q_i appears in the document D by count of the most appearing term 
                # f_ji / max_k f_kj

                # Change this to 1 so TF stays constant and we don't use it in TF-IDF
                tf_q_i = 1

                # computing the tf * idf part
                tf_idf = tf_q_i * self.idf[term]

                # adding the score with i being the index for the document 
                # Using the term_to_index to map the term to the position in the matrix
                # so it should go to document row i, then column for the term then we set it to the tf_idf value we made
                tfidf_matrix[i, self.term_to_index[term]] = tf_idf


        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # TODO: add code

        # looping over the query to get how many times a word is in it
        for i, query in enumerate(queries):

            # getting the terms in the query
            terms = self.PreprocessText(query)

            # counting how many times the term shows up in the query
            # same way as we did for the documents
            term_counts = dict(Counter(terms))

            # adding the count to the matrix
            for term, n in term_counts.items():
                # we have to ignore the terms that aren't in the corpus vocabulary otherwise we get an error
                # For instance 'budjet' is incorrectly spelled and isn't in our corpus so it raises a keyError
                if term in self.corpus_vocabulary:
                    query_vector[i, self.term_to_index[term]] = n


        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    