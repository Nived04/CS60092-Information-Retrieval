import pickle
import docx
import sys, os, re
import nltk
from typing import List, Dict
import unicodedata

class TIMEFormatPreProcessor:
    def __init__(self, doc_file):
        self.raw_doc = []
        self.processed_doc = []
        self.doc_file = doc_file

        self.STOP_WORDS = set([
            "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
            "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
            "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
            "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
            "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's",
            "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in",
            "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
            "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
            "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should",
            "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
            "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", 
            "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
            "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", 
            "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
            "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
        ])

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
        doc = docx.Document(self.doc_file)

        # match .I and .W demarcations
        id_regex = re.compile(r'^\s*\.I\s+(\d+)\s*$')
        w_regex = re.compile(r'^\s*\.W\s*$')
        
        current_id = None
        collecting_text = False
        current_text = []

        for lines in doc.paragraphs:
            line = lines.text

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

    def processDoc(self):
        for doc_id, text in self.raw_doc:
            processed_text = list(set(self.preprocessText(text)))
            self.processed_doc.append((doc_id, processed_text))
        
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

class Indexer:
    def __init__(self):
        self.inverted_index = {}
    
    def generateInvertedIndex(self, doc_file):
        preprocessor = TIMEFormatPreProcessor(doc_file)
        processed_docs = preprocessor.processDoc()

        # Create an inverted index from the processed documents
        for doc_id, tokens in processed_docs:
            for token in tokens:
                if token not in self.inverted_index:
                    self.inverted_index[token] = set()
                self.inverted_index[token].add(doc_id)

        # Sort the document IDs for each term
        for token in self.inverted_index:
            self.inverted_index[token] = sorted(list(self.inverted_index[token]))

        return self.inverted_index


if __name__ == "__main__":
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)

    if len(sys.argv) < 2:
        print("Usage: py Assignment1_22CS10049_indexer.py <path to corpus file>")
        sys.exit(1)

    doc_file = sys.argv[1]

    if not os.path.exists(doc_file):
       print(f"File not found: {doc_file}")
       sys.exit(1)

    indexer = Indexer()
    inverted_index = indexer.generateInvertedIndex(doc_file)

    inverted_index = dict(sorted(inverted_index.items()))

    # with open("inverted_index.txt", "w") as f:
    #     for term, postings in inverted_index.items():
    #         f.write(f"{term}\t\t{postings}\n")

    with open("model_queries_22CS10049.bin", "wb") as f:
        pickle.dump(inverted_index, f)
