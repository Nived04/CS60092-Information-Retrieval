import os, sys
import math
import re

class RankingEvaluator:
    def __init__(self, relevance_file, ranked_list_file):
        self.relevance_judgments = self.getRelevanceJudgements(relevance_file)
        self.ranked_lists = self.getRankedLists(ranked_list_file)
        
    def getRelevanceJudgements(self, filepath):
        relevance = {}
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    query_id = int(parts[0])
                    relevant_docs = [int(doc_id) for doc_id in parts[1].split(',')]
                    relevance[query_id] = relevant_docs

        return relevance

    def getRankedLists(self, filepath):
        ranked_lists = {}
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(' : ')
                if len(parts) >= 2:
                    query_id = int(parts[0])
                    doc_list_str = parts[1].strip()
                    if doc_list_str:
                        ranked_docs = [int(doc_id) for doc_id in doc_list_str.split(' ')]
                        ranked_lists[query_id] = ranked_docs

        return ranked_lists

    def calcAvgPrecision(self, query_id, k):
        relevant_docs = self.relevance_judgments[query_id]
        ranked_docs = self.ranked_lists[query_id]

        topK = ranked_docs[:k]

        rel_seen = 0
        sum_precision = 0.0
        
        for i, doc_id in enumerate(topK):
            if doc_id in relevant_docs:
                rel_seen += 1
                precision_at_i = rel_seen / (i + 1)
                sum_precision += precision_at_i

                # if rel_seen == len(relevant_docs):
                #     break
        
        ap = sum_precision / len(relevant_docs) 
        return ap

    def calcNDCG(self, query_id, k):
        relevant_docs = self.relevance_judgments[query_id]
        ranked_docs = self.ranked_lists[query_id]

        num_relevant = min(len(relevant_docs), k)
        topK = ranked_docs[:k]
        
        dcg = 0.0
        for i, doc_id in enumerate(topK):
            if doc_id in relevant_docs:
                rel = 1
                dcg += rel / math.log2(i + 2)  # i+2 because i starts from 0
     
        # In the ideal case, all relevant documents appear first
        idcg = 0.0
        for i in range(num_relevant):
            rel = 1 
            idcg += rel / math.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        ndcg = dcg / idcg
        return ndcg

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python Assignment2_22CS10049_evaluator.py <path_to_TIME_Relevance_txt_file> <path_to_Assignment2_22CS10049_ranked_list_<K>.txt>")
        sys.exit(1)
    
    relevance_file = sys.argv[1]
    ranked_list_file = sys.argv[2]
    
    # Extract K (A, B or C) from the ranked list filename
    basename = os.path.basename(ranked_list_file)
    k_value = basename[-5]

    output_file = f"Assignment2_22CS10049_metrics_{k_value}.txt"

    evaluator = RankingEvaluator(relevance_file, ranked_list_file)
    ap_10_list = []
    ap_20_list = []
    ndcg_10_list = []
    ndcg_20_list = []
    metrics = {}
    for query_id in sorted(evaluator.ranked_lists.keys()):
        if query_id not in evaluator.relevance_judgments:
            print(f"No relevance judgments for query {query_id}")
            continue

        ap_10 = evaluator.calcAvgPrecision(query_id, 10)
        ap_20 = evaluator.calcAvgPrecision(query_id, 20)
        ndcg_10 = evaluator.calcNDCG(query_id, 10)
        ndcg_20 = evaluator.calcNDCG(query_id, 20)

        metrics[query_id] = {
            'AP@10': ap_10,
            'AP@20': ap_20,
            'NDCG@10': ndcg_10,
            'NDCG@20': ndcg_20
        }
        
        ap_10_list.append(ap_10)
        ap_20_list.append(ap_20)
        ndcg_10_list.append(ndcg_10)
        ndcg_20_list.append(ndcg_20)

    mean_metrics = {
        'mAP@10': sum(ap_10_list) / len(ap_10_list) if ap_10_list else 0.0,
        'mAP@20': sum(ap_20_list) / len(ap_20_list) if ap_20_list else 0.0,
        'avgNDCG@10': sum(ndcg_10_list) / len(ndcg_10_list) if ndcg_10_list else 0.0,
        'avgNDCG@20': sum(ndcg_20_list) / len(ndcg_20_list) if ndcg_20_list else 0.0
    }

    with open(output_file, 'w', encoding='utf-8') as out_f:
        out_f.write("EVALUATION METRICS\n\n")
        out_f.write("QUERY-WISE METRICS:\n")
        out_f.write("-" * 80 + "\n")
        out_f.write(f"{'Query ID':<12} {'AP@10':<12} {'AP@20':<12} {'NDCG@10':<12} {'NDCG@20':<12}\n")
        out_f.write("-" * 80 + "\n")

        for query_id in sorted(metrics.keys()):
            query_metrics = metrics[query_id]
            out_f.write(f"{query_id:<12} {query_metrics['AP@10']:<12.4f} {query_metrics['AP@20']:<12.4f} {query_metrics['NDCG@10']:<12.4f} {query_metrics['NDCG@20']:<12.4f}\n")

        out_f.write("-" * 80 + "\n\n")

        out_f.write("MEAN METRICS (AVERAGED OVER ALL QUERIES):\n")
        out_f.write("-" * 80 + "\n")
        out_f.write(f"mAP@10: {mean_metrics['mAP@10']:.4f}\n")
        out_f.write(f"mAP@20: {mean_metrics['mAP@20']:.4f}\n")
        out_f.write(f"avgNDCG@10: {mean_metrics['avgNDCG@10']:.4f}\n")
        out_f.write(f"avgNDCG@20: {mean_metrics['avgNDCG@20']:.4f}\n")
        out_f.write("-" * 80 + "\n")
