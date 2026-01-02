22CS10049 - Nived Roshan Shah

PYTHON VERSION: 
	3.10.7

LIBRARY REQUIREMENTS
    click==8.3.0
    colorama==0.4.6
    joblib==1.5.2
    nltk==3.9.2
    numpy==2.2.6
    regex==2025.11.3
    tqdm==4.67.1

USAGE:
    The Assignment3_22CS10049_summarizer.py can be run in two ways:
    1. If the second command-line argument is "-generate_all", it generates the summary of all documents, 
       and the third argument is the path to the folder containing the 5 categories of news articles ("News Articles")
    
    2. If the second command-line argument is a text file, it will generate the summary for that particular text file in
       Assignment3_22CS10049_summary.txt 

    The Assignment3_22CS10049_evaluator.py is run in similar fashion:
    1. If the second command-line argument is "-generate_all", it generates the evaluation result for all summaries individually, 
       using the overall summary file: Assignment3_22CS10049_summary_all.txt. Individual summaries are written to 
       Assignment3_22CS10049_detailed_scores.txt, and the average outputs are written to the console.

    2. Otherwise, the file can be in the format mentioned in the Problem Statement: <path_to_reference_summary> <path_to_individual_summary>
       This generates the individual Rouge score for that particular file and prints it to the console.

    Example Usage for 1:
    python Assignment3_22CS10049_summarizer.py -generate_all 'News Articles'
    python Assignment3_22CS10049_evaluator.py -generate_all 'Summaries\' .\Assignment3_22CS10049_summary_all.txt

    Example Usage for 2:
    python Assignment3_22CS10049_summarizer.py 'News Articles\business\1.txt' 
    python Assignment3_22CS10049_evaluator.py .\Summaries\business\1.txt .\Assignment3_22CS10049_summary.txt


DESIGN DETAILS:
    Object Oriented Design: 2 Classes BBCFormatParser and Summarizer to provide custom functionalities for parsing and summarizing.

    BBCFormatParser Class:
        - The purpose of this class is to parse BBC news text files and perform all preprocessing needed before summarization.
        - It first reads the file and splits the text into sentences.
        - It tokenizes each sentence, detects common bigram collocations (like “new_york”), and merges them into single tokens to preserve phrase meaning.
        - Each sentence is POS tagged, lemmatized, and cleaned by removing stopwords and punctuation.
        - Finally, it returns a list of sentence objects, each containing tokens, POS tags, lemmas, and filtered words for later processing
    
    Summarizer Class:
        - It builds a WordNet subgraph by mapping words in the text to their synsets (word senses) and connecting related synsets based on similarity.
        - It applies a PageRank-like algorithm on this graph to rank synsets by importance.
        - Each sentence is scored by summing the scores of its synsets.
        - The top candidate sentences are then passed through PCA (using SVD) to pick the most representative and non-redundant ones for the final summary.
        - The selected sentences are ordered by their original position and returned as the summary text.

    Evaluator Class:
        - The Evaluator class is used to measure how good the generated summary is compared to a reference summary.
        - It takes both summaries as input and computes ROUGE-1 and ROUGE-2 metrics (based on unigram and bigram overlaps).
        - It calculates precision, recall, and F1-score for each metric and prints them clearly.
        - The idea is to quantify how much content from the reference is captured in the generated summary.
