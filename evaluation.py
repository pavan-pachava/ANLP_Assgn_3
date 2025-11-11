"""
Evaluation metrics for summarization
Implements ROUGE, BLEU, and other metrics from scratch
"""
import re
from collections import Counter
from typing import List, Dict, Tuple
import math


class RougeScorer:
    """ROUGE metric implementation from scratch"""
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenization"""
        # Convert to lowercase and split on whitespace and punctuation
        text = text.lower()
        # Keep alphanumeric and spaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        tokens = text.split()
        return tokens
    
    @staticmethod
    def _get_ngrams(tokens: List[str], n: int) -> Counter:
        """Get n-grams from tokens"""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams.append(ngram)
        return Counter(ngrams)
    
    def rouge_n(self, prediction: str, reference: str, n: int = 1) -> Dict[str, float]:
        """
        Calculate ROUGE-N score
        
        Args:
            prediction: Generated summary
            reference: Reference summary
            n: N-gram size
            
        Returns:
            Dictionary with precision, recall, and f1
        """
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)
        
        pred_ngrams = self._get_ngrams(pred_tokens, n)
        ref_ngrams = self._get_ngrams(ref_tokens, n)
        
        # Count overlapping n-grams
        overlap = 0
        for ngram, count in pred_ngrams.items():
            if ngram in ref_ngrams:
                overlap += min(count, ref_ngrams[ngram])
        
        # Calculate metrics
        pred_total = sum(pred_ngrams.values())
        ref_total = sum(ref_ngrams.values())
        
        if pred_total == 0 or ref_total == 0:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        precision = overlap / pred_total if pred_total > 0 else 0
        recall = overlap / ref_total if ref_total > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {'precision': precision, 'recall': recall, 'f1': f1}
    
    def rouge_l(self, prediction: str, reference: str) -> Dict[str, float]:
        """
        Calculate ROUGE-L score (Longest Common Subsequence)
        
        Args:
            prediction: Generated summary
            reference: Reference summary
            
        Returns:
            Dictionary with precision, recall, and f1
        """
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)
        
        # Calculate LCS length using dynamic programming
        m, n = len(pred_tokens), len(ref_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_tokens[i-1] == ref_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        lcs_length = dp[m][n]
        
        # Calculate metrics
        if m == 0 or n == 0:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        precision = lcs_length / m if m > 0 else 0
        recall = lcs_length / n if n > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {'precision': precision, 'recall': recall, 'f1': f1}
    
    def score(self, prediction: str, reference: str) -> Dict[str, Dict[str, float]]:
        """
        Calculate all ROUGE scores
        
        Args:
            prediction: Generated summary
            reference: Reference summary
            
        Returns:
            Dictionary with ROUGE-1, ROUGE-2, and ROUGE-L scores
        """
        return {
            'rouge-1': self.rouge_n(prediction, reference, n=1),
            'rouge-2': self.rouge_n(prediction, reference, n=2),
            'rouge-l': self.rouge_l(prediction, reference)
        }


class BleuScorer:
    """BLEU metric implementation from scratch"""
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenization"""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        tokens = text.split()
        return tokens
    
    @staticmethod
    def _get_ngrams(tokens: List[str], n: int) -> Counter:
        """Get n-grams from tokens"""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams.append(ngram)
        return Counter(ngrams)
    
    def calculate_bleu(
        self,
        prediction: str,
        reference: str,
        max_n: int = 4,
        weights: List[float] = None
    ) -> float:
        """
        Calculate BLEU score
        
        Args:
            prediction: Generated summary
            reference: Reference summary
            max_n: Maximum n-gram size
            weights: Weights for each n-gram (default: uniform)
            
        Returns:
            BLEU score
        """
        if weights is None:
            weights = [1.0 / max_n] * max_n
        
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)
        
        # Calculate n-gram precisions
        precisions = []
        for n in range(1, max_n + 1):
            pred_ngrams = self._get_ngrams(pred_tokens, n)
            ref_ngrams = self._get_ngrams(ref_tokens, n)
            
            # Count matches
            matches = 0
            for ngram, count in pred_ngrams.items():
                if ngram in ref_ngrams:
                    matches += min(count, ref_ngrams[ngram])
            
            total = sum(pred_ngrams.values())
            precision = matches / total if total > 0 else 0
            precisions.append(precision)
        
        # Calculate geometric mean of precisions
        if min(precisions) == 0:
            return 0.0
        
        log_precision_sum = sum(w * math.log(p) for w, p in zip(weights, precisions) if p > 0)
        geometric_mean = math.exp(log_precision_sum)
        
        # Brevity penalty
        pred_len = len(pred_tokens)
        ref_len = len(ref_tokens)
        
        if pred_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1 - ref_len / pred_len) if pred_len > 0 else 0
        
        bleu = bp * geometric_mean
        return bleu


class BertScorer:
    """Placeholder for BERTScore - requires embeddings"""
    
    def score(self, prediction: str, reference: str) -> float:
        """
        Note: Actual BERTScore requires BERT embeddings.
        This is a placeholder that returns a dummy score.
        """
        # In a real implementation, you would:
        # 1. Encode both texts with BERT
        # 2. Compute cosine similarity between token embeddings
        # 3. Apply greedy matching
        # For now, return 0 as placeholder
        return 0.0


def calculate_compression_ratio(summary: str, document: str) -> float:
    """
    Calculate compression ratio
    
    Args:
        summary: Generated summary
        document: Original document
        
    Returns:
        Compression ratio (summary_len / document_len)
    """
    summary_words = len(summary.split())
    document_words = len(document.split())
    
    if document_words == 0:
        return 0.0
    
    return summary_words / document_words


def calculate_extractiveness(summary: str, document: str) -> float:
    """
    Calculate extractiveness - percentage of summary words that appear in document
    
    Args:
        summary: Generated summary
        document: Original document
        
    Returns:
        Extractiveness score (0 to 1)
    """
    # Tokenize
    summary_words = set(summary.lower().split())
    document_words = set(document.lower().split())
    
    # Remove functional words
    functional_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
                        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                        'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this',
                        'that', 'these', 'those'}
    
    summary_words = summary_words - functional_words
    
    if len(summary_words) == 0:
        return 0.0
    
    # Count overlapping words
    overlap = len(summary_words.intersection(document_words))
    
    return overlap / len(summary_words)


def evaluate_predictions(predictions: List[str], references: List[str], documents: List[str] = None) -> Dict:
    """
    Evaluate predictions against references
    
    Args:
        predictions: List of generated summaries
        references: List of reference summaries
        documents: Optional list of source documents for additional metrics
        
    Returns:
        Dictionary with all evaluation metrics
    """
    rouge_scorer = RougeScorer()
    bleu_scorer = BleuScorer()
    
    # Initialize accumulators
    rouge_scores = {
        'rouge-1': {'precision': 0, 'recall': 0, 'f1': 0},
        'rouge-2': {'precision': 0, 'recall': 0, 'f1': 0},
        'rouge-l': {'precision': 0, 'recall': 0, 'f1': 0}
    }
    bleu_scores = []
    compression_ratios = []
    extractiveness_scores = []
    
    # Calculate scores for each prediction
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        # ROUGE scores
        rouge_result = rouge_scorer.score(pred, ref)
        for metric in rouge_scores:
            for key in rouge_scores[metric]:
                rouge_scores[metric][key] += rouge_result[metric][key]
        
        # BLEU score
        bleu = bleu_scorer.calculate_bleu(pred, ref)
        bleu_scores.append(bleu)
        
        # Additional metrics if documents provided
        if documents:
            doc = documents[i]
            compression_ratios.append(calculate_compression_ratio(pred, doc))
            extractiveness_scores.append(calculate_extractiveness(pred, doc))
    
    # Average scores
    n = len(predictions)
    for metric in rouge_scores:
        for key in rouge_scores[metric]:
            rouge_scores[metric][key] /= n
    
    results = {
        'rouge': rouge_scores,
        'bleu': sum(bleu_scores) / n if bleu_scores else 0,
        'num_samples': n
    }
    
    if compression_ratios:
        results['compression_ratio'] = sum(compression_ratios) / len(compression_ratios)
    
    if extractiveness_scores:
        results['extractiveness'] = sum(extractiveness_scores) / len(extractiveness_scores)
    
    return results


def print_evaluation_results(results: Dict):
    """Pretty print evaluation results"""
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print(f"\nNumber of samples: {results['num_samples']}")
    
    print("\n--- ROUGE Scores ---")
    for metric, scores in results['rouge'].items():
        print(f"\n{metric.upper()}:")
        print(f"  Precision: {scores['precision']:.4f}")
        print(f"  Recall:    {scores['recall']:.4f}")
        print(f"  F1:        {scores['f1']:.4f}")
    
    print(f"\n--- BLEU Score ---")
    print(f"  BLEU: {results['bleu']:.4f}")
    
    if 'compression_ratio' in results:
        print(f"\n--- Document Metrics ---")
        print(f"  Compression Ratio: {results['compression_ratio']:.4f}")
    
    if 'extractiveness' in results:
        print(f"  Extractiveness: {results['extractiveness']:.4f}")
    
    print("\n" + "="*50)


if __name__ == '__main__':
    # Example usage
    prediction = "The cat sat on the mat."
    reference = "A cat was sitting on a mat."
    document = "There was a very fluffy cat that decided to sit on a comfortable mat in the living room."
    
    # ROUGE scores
    rouge = RougeScorer()
    rouge_scores = rouge.score(prediction, reference)
    print("ROUGE Scores:")
    for metric, scores in rouge_scores.items():
        print(f"  {metric}: {scores}")
    
    # BLEU score
    bleu = BleuScorer()
    bleu_score = bleu.calculate_bleu(prediction, reference)
    print(f"\nBLEU Score: {bleu_score:.4f}")
    
    # Compression ratio
    comp_ratio = calculate_compression_ratio(prediction, document)
    print(f"\nCompression Ratio: {comp_ratio:.4f}")
    
    # Extractiveness
    extractiveness = calculate_extractiveness(prediction, document)
    print(f"Extractiveness: {extractiveness:.4f}")
