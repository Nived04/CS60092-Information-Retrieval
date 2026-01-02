22CS10049 - Nived Roshan Shah

PYTHON VERSION: 
	3.10.7

LIBRARY REQUIREMENTS:
	click==8.2.1
	colorama==0.4.6
	joblib==1.5.2
	lxml==6.0.1
	nltk==3.9.1
	pillow==11.3.0
	python-docx==1.2.0
	regex==2025.7.34
	tqdm==4.67.1
	typing_extensions==4.15.0

DESIGN DETAILS:
	TIMEFormatPreProcessor Class:
		- The purpose of this class is to parse the TIME format corpus (both documents and queries)
		- This is a common parser in both the Document indexer and Query processor codes.
		- The parser initializes a list of STOP WORDS and PUNCTUATIONS which are used during pre-processing the text
		- It next uses an 'extractContent' function wiht custom logic to extract all documents into a dictionary storing <doc_id, text>
			1. id_regex = ^\s*\.I\s+(\d+)\s*$
			2. w_regex = ^\s*\.W\s*$
			3. Track whether we are still collecting text within one document (used a collecting_text flag)
			4. If current line matches the ID regex, append all collected text to the list stored for the 'current_id' key in the dictionary, and
		       start a new collection for the id of this line.
			5. If current line matches the W regex, signify that the text document text will begin and we need to start collecting the text.
		- Next for the pre-processing of the text, the 'preprocessText' function is called which does the following set of actions in order:
			1. Convert all text to lowercase
			2. Substitutes all special quotes such as ` to single inverted quote '
			3. Handles possesive portion of words by removing the trailing 's
			4. Preserves integer value of large integers like 1,000 by making them 1000 and preventing separation into 1 and 000
			5. Removes all punctuations except in words like "u.s" or "u.n"
			6. Uses the RegexpTokenizer from nltk to tokenize the text using the expression: [a-z]+(?:\.[a-z]+)*|\d+(?:\.\d+)?|[a-z0-9]+ (handles u.n or 1.5 type tokens)
			7. Lemmatize the tokens using nltk.WordNetLemmatizer, using default (or no) POS tagging (noun)
			8. Ignore all the stop words from the list of tokens
			
	Indexer Class:
		Uses a 'generateInvertedIndex' to do the generate the Inverted Index dictionary. The inverted index stores the list of documents (postings) in a sorted fashion
		
	Query Parser:
		The code for the query parser does not use any other interface, since the TIME pre-processor output is the required output for the processed queries.
	
	BooleanRetrieval Class
		- This class is needs an inverted index as input (constructor). From this inverted index, a 'doc_freq' dictionary is initialized which stores the frequency of each
		  token in the inverted index.
		- Next, the class provides a 'retrieve' function that does the following actions:
			1. It takes the query string as input (excluding the query number), and creates a list of the tokens
			2. It next sorts the query tokens based on the document frequency of the tokens (so as to optimize the query answering)
			3. Finally it performs a 'intersect' operation pairs of consecutive tokens and updates a doclist initialized with the least frequent token's documents
		- 'intersect' routine:
			1. Initializes an empty 'intx' list
			2. Initializes two points p1 and p2.
			3. While p1 < len(list1) and p2 < len(list2)
				a. if list1[p1] == list2[p2]
					add the document to the intx answer
					increment p1 and p2 
				b. if list1[p1] < list2[p2]
					increment p1
				c. else 
					increment p2
					
	After all the above steps, the Boolean Retrieval for the queries is complement and the result is stored in a text file.
	

DOCUMENT CHARACTERISTICS:
	Vocabulary: 19001 tokens
	
				
			
	
		
		
