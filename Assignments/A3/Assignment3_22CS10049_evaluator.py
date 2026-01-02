import sys
import os
import re
from collections import Counter
from nltk import word_tokenize
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class Evaluator:
    def __init__(self, ref_summary, generated_summary):
        self.ref_summary = self.normalize(ref_summary)
        self.generated_summary = self.normalize(generated_summary)

        self.ref_tokens = word_tokenize(self.ref_summary)
        self.generated_tokens = word_tokenize(self.generated_summary)

    def normalize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def get_Ngrams(self, tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    def compute_rouge(self, n):
        ref_ngrams = self.get_Ngrams(self.ref_tokens, n)
        generated_ngrams = self.get_Ngrams(self.generated_tokens, n)

        ref_count = Counter(ref_ngrams)
        generated_count = Counter(generated_ngrams)

        overlap = sum(min(ref_count[g], generated_count[g]) for g in ref_count)

        ref_total = sum(ref_count.values()) or 1
        generated_total = sum(generated_count.values()) or 1

        precision = overlap / generated_total
        recall = overlap / ref_total
        f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)

        return precision, recall, f1

    def evaluate(self):
        rouge1 = self.compute_rouge(1)
        rouge2 = self.compute_rouge(2)

        return {
            'ROUGE-1': {
                'Precision': rouge1[0],
                'Recall': rouge1[1],
                'F1': rouge1[2]
            },
            'ROUGE-2': {
                'Precision': rouge2[0],
                'Recall': rouge2[1],
                'F1': rouge2[2]
            }
        }

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python Assignment3_22CS10049_evaluator.py [-generate_all] <paths>")
        sys.exit(1)

    print("The 3 values are: Precision, Recall, F1-Score\n")

    if sys.argv[1] == "-generate_all":
        if len(sys.argv) != 4:
            print("Usage: python Assignment3_22CS10049_evaluator.py -generate_all <path_to_Summaries_root> <summary_all_file>")
            sys.exit(1)

        ref_root = sys.argv[2]
        gen_all_path = sys.argv[3]

        with open(gen_all_path, 'r', encoding='utf-8') as f:
            data = f.read()

        pattern = r"=== FILE: (.+?/.+?) ===\n(.*?)\n--- END ---"
        matches = re.findall(pattern, data, flags=re.DOTALL)

        categories = ["business", "entertainment", "politics", "sport", "tech"]
        stats = {cat: [] for cat in categories}

        for filepath, gen_summary in matches:
            category, filename = filepath.split("/")
            ref_file = os.path.join(ref_root, category, filename)
            
            if not os.path.exists(ref_file):
                continue

            with open(ref_file, 'r', encoding='utf-8') as f:
                ref_summary = f.read()
            
            ev = Evaluator(ref_summary, gen_summary)
            score = ev.evaluate()
            stats[category].append(score)

            with open("Assignment3_22CS10049_detailed_scores.txt", 'a', encoding='utf-8') as out_f:
                out_f.write(f"FILE: {filepath}\n")
                for metric, vals in score.items():
                    out_f.write(f"{metric}: {vals['Precision']:.4f} {vals['Recall']:.4f} {vals['F1']:.4f}\n")
                out_f.write("\n")        

        print("Individual file scores written to Assignment3_22CS10049_detailed_scores.txt")

        for category in categories:
            if len(stats[category]) == 0:
                continue
            metrics = list(stats[category][0].keys())
            
            print(f"\n{category.upper()}:")
            for metric in metrics:
                p = sum(s[metric]["Precision"] for s in stats[category]) / len(stats[category])
                r = sum(s[metric]["Recall"] for s in stats[category]) / len(stats[category])
                f1 = sum(s[metric]["F1"] for s in stats[category]) / len(stats[category])
                print(f"{metric}: {p:.4f} {r:.4f} {f1:.4f}")

        print("\nOverall Scores (average of all):")
        all_stats = []
        for cat in categories:
            all_stats.extend(stats[cat])

        metrics = list(all_stats[0].keys())
        for metric in metrics:
            p = sum(s[metric]["Precision"] for s in all_stats) / len(all_stats)
            r = sum(s[metric]["Recall"] for s in all_stats) / len(all_stats)
            f1 = sum(s[metric]["F1"] for s in all_stats) / len(all_stats)
            print(f"{metric}: {p:.4f} {r:.4f} {f1:.4f}")

        sys.exit(0)
    else:
        if len(sys.argv) != 3:
            print("Usage: python Assignment3_22CS10049_evaluator.py <ref_file> <generated_file>")
            sys.exit(1)

        ref_path = sys.argv[1]
        gen_path = sys.argv[2]

        if not os.path.exists(ref_path) or not os.path.exists(gen_path):
            print("File not found.")
            sys.exit(1)

        with open(ref_path, 'r', encoding='utf-8') as f:
            ref_text = f.read()
        with open(gen_path, 'r', encoding='utf-8') as f:
            gen_text = f.read()

        ev = Evaluator(ref_text, gen_text)
        scores = ev.evaluate()

        for metric, vals in scores.items():
            print(f"{metric}: {vals['Precision']:.4f} {vals['Recall']:.4f} {vals['F1']:.4f}")

