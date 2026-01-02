import os
import sys
from collections import defaultdict, Counter, OrderedDict
import numpy as np
import nltk

nltk_packages = [
    'punkt', 'averaged_perceptron_tagger_eng', 'wordnet', 'omw-1.4', 'stopwords'
]

for pkg in nltk_packages:
    nltk.download(pkg, quiet=True)

from nltk.corpus import wordnet as wn
from nltk.corpus import stopwords
from nltk import sent_tokenize, word_tokenize, pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def pos_tag_to_wordnet_pos(tag):
    tag = tag.upper()
    if tag.startswith('J'):
        return wn.ADJ
    elif tag.startswith('V'):
        return wn.VERB
    elif tag.startswith('N'):
        return wn.NOUN
    elif tag.startswith('R'):
        return wn.ADV
    else:
        return None

class BBCFormatParser:
    def __init__(self, docpath, collocation_topn=30):
        self.docpath = docpath
        self.collocation_topn = collocation_topn

    def detect_collocations(self, tokenized_sentences):
        all_tokens = [t.lower() for sent in tokenized_sentences for t in sent]
        
        finder = BigramCollocationFinder.from_words(all_tokens)
        measures = BigramAssocMeasures()
        bigrams = finder.nbest(measures.pmi, self.collocation_topn)
       
        return set((a.lower(), b.lower()) for a, b in bigrams)

    def merge_collocations_in_sentence(self, sent_tokens, collocations):
        i = 0
        merged = []
        n = len(sent_tokens)
        while i < n:
            if i < n - 1:
                a = sent_tokens[i].lower()
                b = sent_tokens[i + 1].lower()
                if (a, b) in collocations:
                    merged.append(a + '_' + b)
                    i += 2
                    continue
            merged.append(sent_tokens[i])
            i += 1

        return merged

    def preprocess_sentence(self, tokens, sent_text):
        pos_tags = pos_tag(tokens)

        lemmas = []
        for token, tag in pos_tags:
            wn_pos = pos_tag_to_wordnet_pos(tag)
            toklow = token.lower()
            if wn_pos:
                lemma = LEMMATIZER.lemmatize(toklow, wn_pos)
            else:
                lemma = LEMMATIZER.lemmatize(toklow)
            lemmas.append(lemma)

        is_word = [any(c.isalnum() for c in t) for t in tokens]

        tokens_clean = [t for t, ok in zip(tokens, is_word) if ok]
        pos_tags_clean = [p for p, ok in zip(pos_tags, is_word) if ok]
        lemmas_clean = [l for l, ok in zip(lemmas, is_word) if ok]

        filtered = [l for l in lemmas_clean if l not in STOPWORDS and len(l) > 1]

        return {
            'text': sent_text.strip(),
            'tokens': tokens_clean,
            'pos': pos_tags_clean,
            'lemmas': lemmas_clean,
            'filtered_lemmas': filtered
        }

    def parse(self):
        text = ''
        with open(self.docpath, 'r', encoding='utf-8', errors='replace') as f:
            text = f.read()

        text = ' '.join(text.split())
        raw_sentences = sent_tokenize(text)

        tokenized_for_coll = [word_tokenize(s) for s in raw_sentences]
        collocations = self.detect_collocations(tokenized_for_coll)

        sentences = []
        for idx, s in enumerate(raw_sentences):
            tokens = word_tokenize(s)
            merged_tokens = self.merge_collocations_in_sentence(tokens, collocations)
            
            proc = self.preprocess_sentence(merged_tokens, s)
            proc['index'] = idx
            sentences.append(proc)

        return sentences


class Summarizer:
    def __init__(self, sentences, summary_size=5, sim_threshold=0.1, max_synsets=2):
        self.sentences = sentences
        self.summary_size = int(summary_size)
        self.sim_threshold = sim_threshold
        self.max_synsets = max_synsets

        self.word_synsets = {}
        self.synset_index = {}
        self.adj = defaultdict(dict)
        self.synset_scores = {}

    def choose_synsets_for_word(self, word, pos_tag=None):
        wn_pos = None
        if pos_tag:
            wn_pos = pos_tag_to_wordnet_pos(pos_tag[1] if isinstance(pos_tag, tuple) else pos_tag)
        
        valid_pos = {wn.NOUN, wn.VERB, wn.ADJ, wn.ADV}
        if wn_pos in valid_pos:
            syns = wn.synsets(word, pos=wn_pos)
        else:
            syns = wn.synsets(word)

        return syns[:self.max_synsets]

    def build_synset_subgraph(self):
        words = []
        word_pos_map = {}
        for s in self.sentences:
            for token, tag in s['pos']:
                # if token contains '_' (collocation), keep as is but map to words separated by underscore for synset lookup attempts
                tok = token.lower()
                words.append(tok)
                if tok not in word_pos_map:
                    word_pos_map[tok] = tag

        unique_words = list(OrderedDict.fromkeys(words))
        
        for w in unique_words:
            pos = word_pos_map.get(w)
            # For collocations like 'new_york', try both as joined token and as components
            synsets = self.choose_synsets_for_word(w, pos_tag=(w, pos))
            if not synsets and '_' in w:               
                parts = w.split('_')
                for p in parts:
                    syns_p = self.choose_synsets_for_word(p, pos_tag=(p, pos))
                    if syns_p:
                        synsets.extend(syns_p)
            if not synsets:
                synsets = wn.synsets(w)[:self.max_synsets]
            if synsets:
                self.word_synsets[w] = synsets

        synset_list = []
        for syns in self.word_synsets.values():
            for s in syns:
                if s not in synset_list:
                    synset_list.append(s)
        self.synset_index = {s: i for i, s in enumerate(synset_list)}

        n = len(synset_list)
        for i in range(n):
            s1 = synset_list[i]
            for j in range(i + 1, n):
                s2 = synset_list[j]
            
                sim = s1.path_similarity(s2)
                if sim is None:
                    sim = s1.wup_similarity(s2)
                
                if sim is None:
                    sim = 0.0

                if sim >= self.sim_threshold:
                    self.adj[s1][s2] = sim
                    self.adj[s2][s1] = sim

        if not self.adj and synset_list:
            base = synset_list[0]
            for s in synset_list[1:]:
                self.adj[base][s] = 0.01
                self.adj[s][base] = 0.01

    def rank_synsets(self, damping=0.85, max_iter=100, tol=1e-6):
        nodes = list(self.synset_index.keys())
        if not nodes:
            return
        N = len(nodes)
        
        scores = {node: 1.0 / N for node in nodes}
        
        for it in range(max_iter):
            new_scores = {}
            diff = 0.0
            for node in nodes:
                rank_sum = 0.0
                
                for nbr, w in self.adj.get(node, {}).items():
                    sum_w = sum(self.adj[nbr].values()) if self.adj.get(nbr) else 0.0
                    if sum_w > 0:
                        rank_sum += (scores[nbr] * (w / sum_w))

                new_score = (1 - damping) / N + damping * rank_sum
                new_scores[node] = new_score
                diff += abs(new_score - scores[node])
            
            scores = new_scores
            if diff < tol:
                break
        # normalize
        total = sum(scores.values()) or 1.0
        for k in scores:
            scores[k] /= total
        self.synset_scores = scores

    def score_sentences_by_synsets(self):
        sent_scores = []
        for s in self.sentences:
            score = 0.0
            seen_synsets = set()
            for token, pos in s['pos']:
                tok = token.lower()
                syns = self.word_synsets.get(tok, [])

                if not syns:
                    for lemma in s.get('lemmas', []):
                        if lemma in self.word_synsets:
                            syns = self.word_synsets[lemma]
                            break
                for syn in syns:
                    if syn in self.synset_scores and syn not in seen_synsets:
                        score += self.synset_scores[syn]
                        seen_synsets.add(syn)
            sent_scores.append((s['index'], score))
        return sent_scores

    def select_sentences_initial(self, sent_scores, multiplier=3):
        # Pick top-K candidate sentences by synset-score where K = summary_size * multiplier.
        k = max(1, int(self.summary_size * multiplier))
        sorted_by_score = sorted(sent_scores, key=lambda x: x[1], reverse=True)
        selected_indices = [idx for idx, sc in sorted_by_score[:k]]

        return set(selected_indices)

    def apply_pca_and_select(self, candidate_indices):
        # build list of all synsets (index order)
        synsets = list(self.synset_index.keys())
        if not synsets:
            return sorted(candidate_indices)[:self.summary_size]

        synset_pos = {syn: i for i, syn in enumerate(synsets)}
        cand_sentences = [s for s in self.sentences if s['index'] in candidate_indices]
        if not cand_sentences:
            return []

        M = np.zeros((len(cand_sentences), len(synsets)), dtype=float)
        for i, s in enumerate(cand_sentences):
            for token, _ in s['pos']:
                tok = token.lower()
                syns = self.word_synsets.get(tok, [])
                for syn in syns:
                    if syn in synset_pos:
                        M[i, synset_pos[syn]] += self.synset_scores.get(syn, 0.0)

        if not M.any():
            return [s['index'] for s in cand_sentences][:self.summary_size]

        M_centered = M - M.mean(axis=0, keepdims=True)

        try:
            U, S, Vt = np.linalg.svd(M_centered, full_matrices=False)
        except np.linalg.LinAlgError:
            row_sums = M.sum(axis=1)
            top_idx = np.argsort(-row_sums)[:self.summary_size]
            return [cand_sentences[i]['index'] for i in top_idx]

        projections = U * S[np.newaxis, :]
        num_components = min(self.summary_size, projections.shape[1])

        selected = []
        picked = set()
        # pick highest absolute projection sentence
        for comp in range(num_components):
            comp_proj = projections[:, comp]
            order = np.argsort(-np.abs(comp_proj))
            for idx in order:
                sent_idx = cand_sentences[idx]['index']
                if sent_idx not in picked:
                    selected.append(sent_idx)
                    picked.add(sent_idx)
                    break
            if len(selected) >= self.summary_size:
                break

        # if still short, add top-scoring sentences by synset-score among candidates
        if len(selected) < self.summary_size:
            sent_scores = []
            for s in cand_sentences:
                sc = sum(self.synset_scores.get(syn, 0) for token, _ in s['pos']
                         for syn in self.word_synsets.get(token.lower(), []))
                sent_scores.append((s['index'], sc))
            for idx, sc in sorted(sent_scores, key=lambda x: x[1], reverse=True):
                if idx not in picked:
                    selected.append(idx)
                    picked.add(idx)
                if len(selected) >= self.summary_size:
                    break
        
        return selected[:self.summary_size]

    # Runs the whole summarization pipeline
    def summarize(self):
        self.build_synset_subgraph()

        self.rank_synsets()

        sent_scores = self.score_sentences_by_synsets()

        candidates = self.select_sentences_initial(sent_scores, multiplier=4)

        selected_indices = self.apply_pca_and_select(candidates)

        selected_indices_sorted = sorted(selected_indices)
        selected_sent_texts = []
        idx_set = set(selected_indices_sorted)

        for s in self.sentences:
            if s['index'] in idx_set:
                selected_sent_texts.append(s['text'])

        return ' '.join(selected_sent_texts)

CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]
summary_len = 5

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python Assignment3_22CS10049_summarizer.py [-generate_all] <path>")
        sys.exit(1)

    if sys.argv[1] == "-generate_all":
        if len(sys.argv) != 3:
            print("Usage: python Assignment3_22CS10049_summarizer.py -generate_all <path_to_NewsArticles>")
            sys.exit(1)

        base_dir = sys.argv[2]
        categories = ["business", "entertainment", "politics", "sport", "tech"]
        output_path = "Assignment3_22CS10049_summary_all.txt"

        with open(output_path, "w", encoding="utf-8") as out:
            out.write("")

        with open(output_path, "a", encoding="utf-8") as out:
            for cat in categories:
                cat_path = os.path.join(base_dir, cat)
                files = sorted([f for f in os.listdir(cat_path) if f.endswith(".txt")])
                for fname in files:
                    fpath = os.path.join(cat_path, fname)
                    parser = BBCFormatParser(fpath)
                    sentences = parser.parse()
                    summarizer = Summarizer(sentences, summary_size=5)
                    summary = summarizer.summarize()
                    out.write(f"=== FILE: {cat}/{fname} ===\n")
                    out.write(summary.strip() + "\n\n")
                    out.write("--- END ---\n\n")

                    print(f"Processed {cat}/{fname}")

        print(f"All summaries written to {output_path}")
        sys.exit(0)

    else:
        path = sys.argv[1]
        if not os.path.exists(path):
            print(f"File not found: {path}")
            sys.exit(1)

        parser = BBCFormatParser(path)
        sentences = parser.parse()
        summarizer = Summarizer(sentences, summary_size=5)
        summary = summarizer.summarize()

        with open("Assignment3_22CS10049_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)

        print("Summary written to Assignment3_22CS10049_summary.txt")