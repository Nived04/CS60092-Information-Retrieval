import math
import pickle
import sys, os, re
import nltk
from nltk.corpus import stopwords as nltk_stopwords
from typing import Dict, List
import numpy as np
from collections import Counter

class TIMEFormatPreProcessor:
    def __init__(self, doc_file):
        self.raw_doc = []
        self.processed_doc = {}
        self.doc_file = doc_file

        self.STOP_WORDS = set(nltk_stopwords.words('english'))

        # self.STOP_WORDS = set()
        # with open('stop_words_english.txt', 'r') as f:
        #     for line in f:
        #         self.STOP_WORDS.add(line.strip())

        self.PUNCTUATIONS = set([
            '.', ',', ';', ':', '!', '?', 
            '(', ')', '[', ']', '{', '}', 
            '"', "'", '-', '_', '/', '\\', 
            '|', '@', '#', '$', '%', '^', 
            '&', '*', '~', '`', '<', '>'
        ])

        self.extractContent()


    def extractContent(self):
        doc = open(self.doc_file, 'r')
        content = doc.readlines()
        doc.close()

        # match .I and .W demarcations
        id_regex = re.compile(r'^\s*\.I\s+(\d+)\s*$')
        w_regex = re.compile(r'^\s*\.W\s*$')
        
        current_id = None
        collecting_text = False
        current_text = []

        for line in content:
            # line = lines.text

            id = id_regex.match(line)

            # .I encountered, thus save collected text for previous id, and reset for new id
            if id:
                if current_id is not None:
                    if collecting_text:
                        self.raw_doc.append((current_id, ' '.join(current_text).rstrip('\n')))
                    else:
                        self.raw_doc.append((current_id, ''))

                current_id = int(id.group(1))
                collecting_text = False
                current_text = []
                continue

            # .W encountered, thus start collecting text for current id
            if current_id is not None and not collecting_text and w_regex.match(line):  
                collecting_text = True
                continue

            if collecting_text:
                current_text.append(line)

        if current_id is not None:
            if collecting_text:
                self.raw_doc.append((current_id, ' '.join(current_text).rstrip('\n')))
            else:
                self.raw_doc.append((current_id, ''))

    def processDoc(self, type):
        cnt = 1
        self.doc_id_mapping = {}
        for doc_id, text in self.raw_doc:
            processed_text = list(self.preprocessText(text))
            if type == 1:
                self.processed_doc[cnt] = processed_text
                self.doc_id_mapping[cnt] = doc_id
            else:
                self.processed_doc[doc_id] = processed_text
            cnt += 1

        if type == 1:
            with open('mapping.txt', 'w') as f:
                for k in self.doc_id_mapping:
                    f.write(f"{k}\t{self.doc_id_mapping[k]}\n")

        return self.processed_doc

    '''
    Preprocess the text by tokenizing, removing  punctuations, lemmatizing and removing stop words
    '''    
    def preprocessText(self, text: str) -> List[str]:
        text = text.lower()
        
        text = re.sub(r"[’‘`´]", "'", text)
        text = re.sub(r"(?<=\w)'s\b", "", text)
        text = text.replace("'", " ")
        text = re.sub(r'(?<=\d),(?=\d)', '', text)
        text = re.sub(r'[^a-z0-9\.\s]', ' ', text)

        pattern = r"[a-z]+(?:\.[a-z]+)*|\d+(?:\.\d+)?|[a-z0-9]+"
        tokenizer = nltk.RegexpTokenizer(pattern)
        tokens = tokenizer.tokenize(text)

        lemmatizer = nltk.WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in self.STOP_WORDS]

        return tokens

class DocumentRanker:
    def __init__(self, processed_docs, ddd = "lnc", inverted_index = {}, isCustom = False):
        self.processed_docs = processed_docs
        self.number_of_documents = len(self.processed_docs)
        self.ddd = ddd

        if not inverted_index:
            pass

        self.inverted_index = inverted_index
        self.vocab_size = len(self.inverted_index)
        self.term_to_index = {term: i for i, term in enumerate(self.inverted_index.keys())}
        self.index_to_term = {i: term for i, term in enumerate(self.inverted_index.keys())}

        # self.df = {term: len(self.inverted_index[term]) for term in self.inverted_index}
        self.df = np.array([len(self.inverted_index[term]) for term in self.inverted_index], dtype=np.float32)
        self.idf = np.log10(self.number_of_documents / self.df)
        self.prob_idf = self.getProbIDFVec()

        self.weighted_doc_vectors = self.getWeightedDocVectors()

        # Build doc-term matrix, doc lengths, collection stats for extra rankers once
        # (moved from lazy calls - user asked to avoid calling ensure in each function)
        if isCustom:
            self.EnsureCustomIndexing()

    def getTermFreqVec(self, term_list):
        tfvec = [0] * self.vocab_size
        for term in term_list:
            if term in self.inverted_index:
                tfvec[self.term_to_index[term]] += 1
        return np.array(tfvec, dtype=np.float32)


    def logarithmicTF(self, tfvec):
        mask = tfvec > 0
        tfvec[mask] = 1 + np.log10(tfvec[mask])
        return tfvec

    def augmentedTF(self, tfvec):
        max_tf = np.max(tfvec)
        if max_tf == 0:
            return tfvec
        return 0.5 + 0.5 * (tfvec / max_tf)

    def getProbIDFVec(self):
        idfvec = [0] * self.vocab_size
        for term in self.inverted_index:
            term_index = self.term_to_index[term]
            idfvec[term_index] = max(0, math.log10((self.number_of_documents - self.df[term_index]) / self.df[term_index]))

        return idfvec

    def getWeightedDocVectors(self):
        doc_ids = list(self.processed_docs.keys())
        doc_matrix = np.zeros((self.number_of_documents, self.vocab_size), dtype=float)

        for i, doc_id in enumerate(doc_ids):
            doc_matrix[i] = self.getTermFreqVec(self.processed_docs[doc_id])

        # Apply TF weighting
        if self.ddd[0] == "a":
            max_tf = np.max(doc_matrix, axis=1, keepdims=True)
            max_tf[max_tf == 0] = 1
            doc_matrix = 0.5 + 0.5 * (doc_matrix / max_tf)
        else:
            mask = doc_matrix > 0
            doc_matrix[mask] = 1 + np.log10(doc_matrix[mask])

        # Normalize all document vectors at once
        norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        doc_matrix /= norms

        return {doc_id: doc_matrix[i] for i, doc_id in enumerate(doc_ids)}
    

    def getRankedResult(self, query, qqq="ltc"):
        unique_docs = self.getCandidateDocs(query)

        subset_weighted_doc_vecs = {}
        for doc in self.weighted_doc_vectors:
            if doc in unique_docs:
                subset_weighted_doc_vecs[doc] = self.weighted_doc_vectors[doc]

        query_vec = self.getTermFreqVec(query)

        if qqq[0] == "a":
            query_vec = self.augmentedTF(query_vec)
        else:
            query_vec = self.logarithmicTF(query_vec)

        idf_vec = np.array(self.prob_idf if qqq[1] == "p" else self.idf)
        weighted_query_vec = query_vec * idf_vec
        weighted_query_vec = weighted_query_vec / np.linalg.norm(weighted_query_vec)

        doc_matrix = np.stack(list(subset_weighted_doc_vecs.values()))
        doc_ids = list(subset_weighted_doc_vecs.keys())

        scores = doc_matrix @ weighted_query_vec

        return dict(zip(doc_ids, scores))
    
    # Builds doc-term matrix, lengths, collection stats for custom rankers
    def EnsureCustomIndexing(self):
        if getattr(self, "_custom_ready", False):
            return

        self.doc_ids = list(self.processed_docs.keys())
        self.docid_to_row = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}

        # Build doc-term frequency matrix using existing getTermFreqVec to ensure same ordering
        doc_tf = np.zeros((self.number_of_documents, self.vocab_size), dtype=np.float32)
        for i, doc_id in enumerate(self.doc_ids):
            doc_tf[i] = self.getTermFreqVec(self.processed_docs[doc_id])
        self.doc_tf = doc_tf

        # document lengths (token counts per doc)
        self.doc_lengths = np.sum(self.doc_tf, axis=1)
        self.avg_doc_len = float(np.mean(self.doc_lengths)) if self.number_of_documents > 0 else 0.0

        # collection stats
        self.collection_tf = np.sum(self.doc_tf, axis=0)
        self.total_collection_tokens = float(np.sum(self.collection_tf)) if self.collection_tf.size > 0 else 0.0

        self._bm25_cache = {}
        self._custom_ready = True

    def getCandidateDocs(self, query):
        cand = set()
        for t in query:
            if t in self.inverted_index:
                for d in self.inverted_index[t]:
                    cand.add(d)
        return cand

    def RowsForDocIds(self, docid_list):
        rows = [self.docid_to_row[d] for d in docid_list if d in self.docid_to_row]
        return rows

    def NormalizeScores(self, scores):
        if not scores:
            return {}
        
        vals = np.array(list(scores.values()), dtype=np.float32)

        vmin, vmax = vals.min(), vals.max()
        if vmax == vmin:
            return {d: 0.0 for d in scores}
        out = {}
        for d, s in scores.items():
            out[d] = float((s - vmin) / (vmax - vmin))
        return out

    def BM25(self, query, k1=1.2, b=0.75):
        qvec = self.getTermFreqVec(query)
        q_indices = np.where(qvec > 0)[0]
        if q_indices.size == 0:
            return {}

        candidate_docs = self.getCandidateDocs(query)
        if len(candidate_docs) == 0:
            return {}

        rows = self.RowsForDocIds(candidate_docs)
        if len(rows) == 0:
            return {}

        doc_lens = self.doc_lengths[rows]
        avgdl = self.avg_doc_len if self.avg_doc_len > 0 else 1.0

        scores = np.zeros(len(rows), dtype=np.float32)
        N = float(self.number_of_documents)

        for idx in q_indices:
            qf = float(qvec[idx])
            f_td = self.doc_tf[rows, idx]  # counts of term in candidate docs
            df_t = float(np.count_nonzero(self.doc_tf[:, idx]))
            idf = math.log((N - df_t + 0.5) / (df_t + 0.5) + 1e-9)
            denom = f_td + k1 * (1 - b + b * (doc_lens / avgdl))
            numer = f_td * (k1 + 1.0)
            contrib = idf * (numer / (denom + 1e-12))
            scores += qf * contrib  # multiply by query frequency (qf)

        out = {self.doc_ids[row]: float(scores[i]) for i, row in enumerate(rows)}
        return out

    def DirichletLM(self, query, mu=1500.0):
        qvec = self.getTermFreqVec(query)
        q_indices = np.where(qvec > 0)[0]
        if q_indices.size == 0:
            return {}

        candidate_docs = self.getCandidateDocs(query)
        if len(candidate_docs) == 0:
            return {}

        rows = self.RowsForDocIds(candidate_docs)
        if len(rows) == 0:
            return {}

        doc_lens = self.doc_lengths[rows]
        scores = np.zeros(len(rows), dtype=np.float32)

        for idx in q_indices:
            qf = float(qvec[idx])
            f_td = self.doc_tf[rows, idx]
            cf = float(self.collection_tf[idx])
            p_coll = (cf / self.total_collection_tokens) if self.total_collection_tokens > 0 else 1e-12
            numer = f_td + mu * p_coll
            denom = doc_lens + mu
            scores += qf * np.log((numer / (denom + 1e-12)) + 1e-12)

        out = {self.doc_ids[row]: float(scores[i]) for i, row in enumerate(rows)}
        return out

    def PivotedTFIDF(self, query, s=0.2):
        qvec = self.getTermFreqVec(query)
        if qvec.sum() == 0:
            return {}
        
        # Build pivoted tf' = tf / ((1-s) + s * doc_len/avg_len)
        denom = (1.0 - s) + s * (self.doc_lengths / (self.avg_doc_len + 1e-12))
        denom = denom.reshape(-1, 1)
        tf_prime = self.doc_tf / (denom + 1e-12)
        doc_tfidf = tf_prime * self.idf.reshape(1, -1)

        # normalize docs
        norms = np.linalg.norm(doc_tfidf, axis=1)
        norms[norms == 0] = 1.0
        doc_normed = doc_tfidf / norms.reshape(-1, 1)
        
        # query tf-idf
        q_tfidf = qvec * self.idf
        qnorm = np.linalg.norm(q_tfidf)
        if qnorm == 0:
            return {}
        
        qnormed = q_tfidf / qnorm
        # candidate docs that share any query term
        candidate_docs = self.getCandidateDocs(query)
        rows = self.RowsForDocIds(candidate_docs)
        if len(rows) == 0:
            return {}
        sims = doc_normed[rows] @ qnormed
        out = {self.doc_ids[row]: float(sims[i]) for i, row in enumerate(rows)}
        return out

    def CombSumEnsemble(self, query, k1=1.2, b=0.75, mu=1500.0, s=0.2):
        s1 = self.NormalizeScores(self.BM25(query, k1=k1, b=b))
        s2 = self.NormalizeScores(self.DirichletLM(query, mu=mu))
        s3 = self.NormalizeScores(self.PivotedTFIDF(query, s=s))
        all_docs = set(s1.keys()) | set(s2.keys()) | set(s3.keys())
        
        combsum = {}
        for d in all_docs:
            combsum[d] = float(s1.get(d, 0.0) + s2.get(d, 0.0) + s3.get(d, 0.0))

        combmnz = {}
        for d, s in combsum.items():
            lists_returned = sum([1 for sdict in (s1, s2, s3) if d in sdict])
            combmnz[d] = float(s * lists_returned)

        return combmnz

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: py ranker.py <path to TIME folder> <path to model_queries.bin>")
        sys.exit(1)
        
    time_folder = sys.argv[1]
    model_queries_path = sys.argv[2]

    # Load processed queries
    with open(model_queries_path, "rb") as f:
        inverted_index = pickle.load(f)

    doc_file = os.path.join(time_folder, 'TIME_Documents.txt')
    preprocessed_docs = TIMEFormatPreProcessor(doc_file)
    processed_docs = preprocessed_docs.processDoc(1)

    # SCHEME 1: lnc.ltc
    rankerLNC = DocumentRanker(processed_docs, ddd="lnc", inverted_index=inverted_index)
    # SCHEME 2: anc.apc
    rankerANC = DocumentRanker(processed_docs, ddd="anc", inverted_index=inverted_index) 
    rankerCustom = DocumentRanker(processed_docs, ddd="lnc", inverted_index=inverted_index, isCustom=True)
    
    query_file = os.path.join(time_folder, 'TIME_Queries.txt')
    processed_queries = TIMEFormatPreProcessor(query_file).processDoc(0)

    fA = open(f'Assignment2_22CS10049_ranked_list_A.txt', 'w')
    fB = open(f'Assignment2_22CS10049_ranked_list_B.txt', 'w')
    fC = open(f'Assignment2_22CS10049_ranked_list_C.txt', 'w')

    k = 50

    for query_id in processed_queries:
        scoresLNC = rankerLNC.getRankedResult(processed_queries[query_id], qqq="ltc")
        scoresANC = rankerANC.getRankedResult(processed_queries[query_id], qqq="apc")
        scoresCustom = rankerCustom.CombSumEnsemble(processed_queries[query_id], k1=1.6, b=0.5, mu=500, s=0.2)

        scoresLNC = sorted(scoresLNC.items(), key=lambda x: x[1], reverse=True)[:k]
        scoresANC = sorted(scoresANC.items(), key=lambda x: x[1], reverse=True)[:k]
        scoresCustom = sorted(scoresCustom.items(), key=lambda x: x[1], reverse=True)[:k]

        # print <query_id> : <space separated list of doc_ids>
        fA.write(f"{query_id} : ")
        for doc_id, _ in scoresLNC:
            fA.write(f"{doc_id} ")
        fA.write("\n")

        fB.write(f"{query_id} : ")
        for doc_id, _ in scoresANC:
            fB.write(f"{doc_id} ")
        fB.write("\n")

        fC.write(f"{query_id} : ")
        for doc_id, _ in scoresCustom:
            fC.write(f"{doc_id} ")
        fC.write("\n")

    # optimal parameters tuning/searching for custom ranker
    # cnt = 1 
    # for k1 in [0.8, 1.2, 1.6, 2.0]:
    #     for b in [0.5, 0.75, 0.9]:
    #         for u in [500, 1000, 1500, 2000]:
    #             for s in [0.2, 0.3, 0.5]:
    #                 fC_param = open(f'Assignment2_22CS10049_ranked_list_C_k1_{k1}_b_{b}_u_{u}_s_{s}_{cnt}.txt', 'w')
    #                 for query_id in processed_queries:
    #                     scoresCustom = rankerCustom.CombSumEnsemble(
    #                         processed_queries[query_id], k1=k1, b=b, mu=u, s=s
    #                     )
    #                     scoresCustom = sorted(scoresCustom.items(), key=lambda x: x[1], reverse=True)[:k]
    #                     fC_param.write(f"{query_id} : ")
    #                     for doc_id, _ in scoresCustom:
    #                         fC_param.write(f"{doc_id} ")
    #                     fC_param.write("\n")

    #                 cnt+=1 

    fA.close()
    fB.close()
    fC.close()
