import sys, os
import pickle

class BooleanRetrieval:
    inverted_index = {}
    doc_freq = {}

    '''
    Initializes a document frequency for the query tokens, so it can be used for query optimization
    '''
    def __init__(self, inverted_index):
        self.doc_freq = {term: len(postings) for term, postings in inverted_index.items()}
        self.inverted_index = inverted_index

    '''
    Retrieve documents matching the query.
    Sorts the query tokens in increasing order of frequency so that least frequent terms are processed first (better merge complexity)
    '''
    def retrieve(self, query):
        query = query.split()
        query.sort(key=lambda x: self.doc_freq.get(x, 0))

        # print(query)
        doclist = self.inverted_index.get(query[0], [])
        # print(doclist)

        for i in range(len(query) - 1):
            doclist = self.intersect(query[i + 1], doclist)
            # print(f"{i}\t{doclist}")

        return doclist

    '''
    Finds intersection of the sorted document list by using 2 pointers
    '''
    def intersect(self, term, qlist1):
        intx = []
        qlist2 = self.inverted_index.get(term, [])
        p1 = 0
        p2 = 0

        while p1 < len(qlist1) and p2 < len(qlist2):
            if qlist1[p1] == qlist2[p2]:
                intx.append(qlist1[p1])
                p1 += 1
                p2 += 1
            elif qlist1[p1] < qlist2[p2]:
                p1 += 1
            else:
                p2 += 1

        return intx


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: py Assignment1_22CS10049_bool.py <path to model bin file> <path to query txt file>")
        sys.exit(1)

    if not os.path.exists(sys.argv[1]):
        print(f"File not found: {sys.argv[1]}")
        sys.exit(1)

    if not os.path.exists(sys.argv[2]):
        print(f"File not found: {sys.argv[2]}")
        sys.exit(1)

    with open(sys.argv[1], "rb") as f:
        inverted_index = pickle.load(f)

    boolean_retrieval = BooleanRetrieval(inverted_index)

    result_file = "Assignment1_22CS10049_results.txt"

    with open(sys.argv[2], "r") as f:
        for i, line in enumerate(f):
            query = line.split('\t', 1)[1]
            # print(f"Processing query {i}: {query}")
            results = boolean_retrieval.retrieve(query)
            with open(result_file, "a") as rf:
                rf.write(f"{i+1}: ")
                for doc_id in results:
                    rf.write(f"{doc_id} ")
                rf.write("\n")
