22CS10049 - Nived Roshan Shah

PYTHON VERSION: 
	3.10.7

LIBRARY REQUIREMENTS
    click==8.3.0
    colorama==0.4.6
    joblib==1.5.2
    nltk==3.9.2
    numpy==2.2.6
    regex==2025.10.23
    tqdm==4.67.1

DESIGN DETAILS:
	Object Oriented Design: 2 Classes TIMEFormatPreProcessor and DocumentRanker to provide custom functionalities for ranking and processing.

	TIMEFormatPreProcessor Class:
		- The purpose of this class is to parse the TIME format corpus (both documents and queries)
		- The parser initializes a list of STOP WORDS and PUNCTUATIONS which are used during pre-processing the text
		- It next uses an 'extractContent' function with custom logic to extract all documents into a dictionary storing <doc_id, text>
		- Next for the pre-processing of the text, the 'preprocessText' function is called which returns the processed tokens

	DocumentRanker Class:
		- It takes preprocessed documents and an inverted index as input and constructs DF and IDF vector for each term. It uses a function 
		getProbIDF() to get the Probabilistic IDF for each term. Since DFs and IDFs do not change, they are constructed during object creation
		- The DF vector is weighted using logarithmic or augmented weighting, according to the flag ddd set during object creation. 
		- For cosine similarity ranking, the following steps are followed:
			1. The candidate set of documents are found (docs which contain at least 1 term of the query)
			2. The TF vector for the query is found. It is weighted as per the required qqq scheme
			3. The weighted query vector is found by taking the product of TF and IDF, and normalizing them by the L2 norm	
			4. Using the candidate documents and their TFs, a doc_matrix is formed.
			5. To get the query-document score: Matrix-Vector product of the weighted_query_vector and the doc_matrix is taken
		- For custom ranking scheme, an ensemble method is used which makes use of 3 ranking methods: BM25, Dirichlet LM and Pivoted Doc Length Normalization
			1. BM25:  probabilistic, term-saturation aware scoring function that bounds TF growth
			2. Dirichlet LM: query-likelihood model with Dirichlet prior smoothing
			3. Pivoted TF-IDF:  variant that first pivots/normalizes TF by a function of doc length and then applies IDF and cosine normalization. 
		

DOCUMENT CHARACTERISTICS:
	Vocabulary: 18981 tokens